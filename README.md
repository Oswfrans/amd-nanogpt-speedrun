# AMD nanoGPT Speedrun (`gfx1151` / Radeon 8060S)

Single-chip AMD ROCm port and overnight speedrun of [`kellerjordan/modded-nanogpt`](https://github.com/kellerjordan/modded-nanogpt) on an **AMD Ryzen AI MAX+ 395 w/ Radeon 8060S** (Strix Halo, `gfx1151`, RDNA 3.5, 40 CUs, 31.04 GiB unified GTT).

| Peak Sustained Throughput | Tier 1 Speedup (`val <= 5.25`) | Official 10.49M-Token Hero Val Loss |
| :---: | :---: | :---: |
| **`30,514 tok/s`**<br>*(+55.8% vs v0 `19,581 tok/s`)* | **`2.69×`**<br>*(`602.43s → 223.90s`)* | **`3.5177`** *(raw `3.5203`)*<br>*(`477.76M` unique tokens in `5.10h`, zero wrap)* |

> **Hardware baseline** (`scripts/bench_hw.py`): ~40 TFLOPS BF16 WMMA, ~214 GB/s LPDDR5X D2D bandwidth, `9.55 GiB` peak GPU memory during hero training.

## Quickstart (Zero-Sudo AMD TheRock `gfx1151` Setup)

No system `/opt/rocm` install or `sudo` required (only `/dev/kfd` and `/dev/dri/renderD128` access + [`uv`](https://docs.astral.sh/uv/)).

```bash
# 1. Create a self-contained ROCm 7.13 + PyTorch + Triton venv for gfx1151
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python \
  --index-url https://rocm.nightlies.amd.com/v2/gfx1151/ \
  --extra-index-url https://pypi.org/simple \
  --index-strategy unsafe-best-match \
  "torch==2.9.1+rocm7.13.0a20260513" \
  rocm-sdk-core rocm-sdk-libraries-gfx1151 triton numpy huggingface_hub tiktoken

# 2. Download FineWeb10B GPT-2 shards (val + first 8 train shards)
mkdir -p data/fineweb10B
BASE="https://huggingface.co/datasets/kjj0/fineweb10B-gpt2/resolve/main"
for f in fineweb_val_000000.bin fineweb_train_00000{1..8}.bin; do
  [ -f "data/fineweb10B/$f" ] || curl -sSL -o "data/fineweb10B/$f" "$BASE/$f"
done

# 3. Verify hardware & attention backends
TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 HIP_VISIBLE_DEVICES=0 \
  .venv/bin/python scripts/bench_hw.py
```

### Running Training

Always set `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` (unlocks AOTriton FlashAttention — 6× faster than math SDPA on `gfx1151`) and `TORCH_BLAS_PREFER_HIPBLASLT=0` (rocBLAS beats hipBLASLt by ~17% on `gfx1151`):

```bash
# Fast Tier 1 run (~3.7 min, targets val_loss <= 5.25 on 1.05M val tokens)
TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 \
TORCH_BLAS_PREFER_HIPBLASLT=0 \
HIP_VISIBLE_DEVICES=0 \
PYTORCH_HIP_ALLOC_CONF=expandable_segments:True \
  .venv/bin/python train_gpt.py \
  --steps 275 --micro-batch 16 --grad-accum 1 --seq-len 1024 \
  --val-tokens 1048576 --val-seq-len 2048 --no-ema

# Official 10,485,760-token Hero Run v5b (3600 steps, 477.76M unique tokens, ~5.10h -> 3.5177 canon / 3.5203 raw)
TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 \
TORCH_BLAS_PREFER_HIPBLASLT=0 \
HIP_VISIBLE_DEVICES=0 \
PYTORCH_HIP_ALLOC_CONF=expandable_segments:True \
  .venv/bin/python train_gpt.py \
  --steps 3600 --val-tokens 10485760 \
  --batch-schedule 32k_65k_131k_262k --seq-schedule 1024_2048 --yarn-frac 0.65 \
  --muon-lr 0.032 --muon-wd 0.35 \
  --adam-embed-lr 0.012 --adam-head-lr 0.012 --adam-ve-lr 0.05 --adam-scalar-lr 0.015 --adam-wd 0.004 \
  --grad-clip 1.0 --untie-frac 0.70 --cooldown-frac 0.50 --ema-frac 0.20 \
  --twin-rail --mtp --prefix-loss --no-paired-heads --adam-every-2 --canon-mask --ema \
  --val-every 900 --log-every 180 --save-ckpt logs/hero_v5b_ckpt.pt --run-name tier3_hero_v5b
```

## Key Optimizations for `gfx1151`

- **Wave32 Triton Fused Softcap + MTP + Prefix Token CE**: Custom `@triton.jit` kernel (`BLOCK_V=4096, num_warps=8, num_stages=1`) computes online FP32 `logsumexp`, asymmetric `23 * sigmoid((x + 5) / 7.5)` logit softcapping, and fused `t+1, t+2, t+3` MTP + GPT-2 Prefix Token auxiliary loss with zero `[C, 50304]` FP32 logit materialization (critical on 214 GB/s unified LPDDR5X).
- **Record #92 Sparse 10L / 7-Attn Topology + Sprint 2 Convergence**: 10 transformer layers (`model_dim=768, num_heads=6, head_dim=128, mlp_dim=2816`) with attention on 7 layers, ReLU² MLPs, half-truncate RoPE + YaRN staged `1024 → 2048` context, QK-norm, per-head `ve_gate` value embeddings (`std=0.01`), tied-then-untied `embed`/`lm_head`, smear, U-Net skips, gated XSA, and partial key offsets (**Sprint 2 Tier 2 gate: `4.2154 → 4.1361`** at `39.32M` tokens, collapsing the train/val gap from `+0.153 → +0.050`).
- **Twin-Rail ANVIL6 / NorMuon + Fused AdamW**: Shape-batched 6-step quintic Newton–Schulz orthogonalization with per-lane energy equalization, cautious weight decay, twin-rail momentum (`0.85`/`0.98`), and `AdamW(fused=True)` for embeddings/head/scalars.
- **AOTriton FlashAttention + Async Ring Loader**: Native `F.scaled_dot_product_attention` over AOTriton (`13.97 ms` fwd+bwd vs `83.90 ms` math SDPA) paired with an event-fenced 64-slot pinned `uint16` ring buffer.

## Experiment Ledger & Artifacts

- [`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md) — Detailed wave-by-wave engineering log, hardware notes, and Tier 1 / Tier 2 / Tier 3 Hero results.
- [`results.tsv`](results.tsv) — Append-only TSV ledger of every run, commit hash, throughput, memory, validation loss, and keep/revert decision.
- [`scripts/bench_hw.py`](scripts/bench_hw.py) — Standalone `gfx1151` GEMM, bandwidth, SDPA/FlexAttention, and `torch.compile` benchmark.
