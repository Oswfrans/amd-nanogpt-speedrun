# AMD nanoGPT Speedrun — Experiment Log (`gfx1151` / Radeon 8060S)

## Hardware & Environment
- **GPU/APU**: AMD Ryzen AI MAX+ 395 w/ Radeon 8060S (`gfx1151`, RDNA 3.5, 40 CUs, 31.04 GiB GTT unified memory, ~214 GB/s D2D, ~40 TFLOPS BF16 WMMA)
- **Software**: Python 3.12.15, PyTorch `2.9.1+rocm7.13.0a20260513`, HIP `7.13`, Triton `3.5.1`
- **Mandatory Env**: `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 HIP_VISIBLE_DEVICES=0 PYTORCH_HIP_ALLOC_CONF=expandable_segments:True`

## Evaluation Protocol
- **Dataset**: FineWeb10B GPT-2 tokens (`kjj0/fineweb10B-gpt2`), exact `.bin` shard format.
- **Validation**: Exact sequential cross-entropy over `fineweb_val_000000.bin` (first `10,485,760` tokens for official/hero evaluation; any fast proxy target will be frozen and documented here).
- **Timing**: Always log BOTH `train_time_s` (post-warmup training loop, matching upstream `modded-nanogpt`) AND `total_wall_s` (including compile warmup + validation).

## Runs

### `v0_smoke` — Initial Single-GPU `gfx1151` Baseline Smoke Test
- **Config**: 12 layers, `model_dim=768`, `num_heads=6`, `head_dim=128`, `mlp_dim=3072`, half-truncate RoPE, QK-norm, ReLU², 3 shared value embeddings (layers 0-2, 9-11), U-Net skips, `x0` residual lambdas, `30*tanh(x/30)` softcap, exact `ChunkedSoftcapLinearCE` (`chunk=2048`), Muon (5-step NS) + AdamW, `torch.compile(mode="default")`, AOTriton SDPA.
- **Batch**: `micro_batch=8, seq_len=1024, grad_accum=16` (`131,072` tok/step, 20 steps = `2.62M` tokens).
- **Results**:
  - `train_loss`: `10.8258 -> 6.4160`
  - `val_loss` (first `1,048,576` tokens of `fineweb_val_000000.bin`): **`6.3508`** (`val_time = 14.90s`)
  - `step_time_ms`: **`6657.5 ms/step`** | `tokens_per_sec`: **`19,688 tok/s`**
  - `train_time_s`: `133.15s` | `compile_warmup_s`: `48.25s` | `total_wall_s`: `196.31s`
  - `peak_mem_gib`: **`5.81 GiB`** (out of 31.04 GiB GTT)
- **Bug caught & fixed**: AOTriton SDPA backward under `torch.compile` threw a stride assertion when `q, k` (contiguous after RoPE) and `v` (non-contiguous transposed `[B,H,T,D]`) had mismatched strides. Fixed by making `q, k, v` contiguous `[B, H, T, D]`.
- **Projected time to `<= 3.28`**: At `19,688 tok/s`, 500M tokens ≈ **7.05 hours** (350M tokens at ~30k tok/s ≈ **3.2 hours**). Full `10,485,760`-token val pass ≈ `149s` (`2.5 min`).

### `v0_cal` — 90-Step Calibration Baseline (`8e6d133`)
- **Config**: Identical to `v0_smoke` (`131,072` tok/step), 90 steps (`11.80M` tokens), eval every 15 steps on first `1,048,576` tokens (`val_seq_len=2048`).
- **Calibration Curve** (pure `train_time_s` excluding intermediate evals):
  | Step | Tokens | Pure `train_time_s` | `val_loss` |
  |---:|---:|---:|---:|
  | 15 | 1.97M | 100.10s | 6.6327 |
  | 30 | 3.93M | 199.97s | 6.1795 |
  | 45 | 5.90M | 299.86s | 5.8687 |
  | 60 | 7.86M | 399.81s | 5.6079 |
  | 75 | 9.83M | 501.25s | 5.3738 |
  | 90 | 11.80M | **602.43s** | **5.2261** |
- **Throughput**: `19,581 tok/s` (`6693.7 ms/step`), `compile_warmup_s = 3.43s` (cached), `peak_mem_gib = 5.81 GiB`.

### Wave 1 — Systems & Kernel Optimization Sprint (`45b64e8` -> `cbe4584`)
- **Audit Fixes & Core Systems (`45b64e8`)**:
  - Fixed periodic `val_dt` contamination of `train_time_s` and shard-0 warmup reload.
  - Eliminated 16×/step `.item()` host syncs inside `grad_accum`.
  - Replaced 2-GEMM recomputed `ChunkedSoftcapLinearCE` with exact 1-GEMM forward-backward fused chunked CE (grad-checked `loss_diff=0.0, dx_diff=1.9e-6`).
  - Batched 48 Muon NS calls into 4 shape-grouped 3D NS calls + `AdamW(fused=True)` + 64-slot pinned `uint16` ring buffer (caught & fixed a 1-slot async DMA race during parity check!).
- **Micro-Benchmark Sweep Findings on `gfx1151`**:
  - `micro_batch=16, grad_accum=8, ce_chunk_size=4096, adam=fused` beat `mb=8`, `mb=32`, `T=2048`, and `c=8192`.
  - **`TORCH_BLAS_PREFER_HIPBLASLT=1` is 17% slower (`18,208` vs `21,929 tok/s`)** than rocBLAS on `gfx1151` — explicitly pinned `HIPBLASLT=0`.
  - `PYTORCH_TUNABLEOP_ENABLED=1` stalled >5 min in tuning with 0-byte CSV — aborted in favor of custom Triton CE.
- **Wave32 Triton Fused Softcap-CE Kernel (`cbe4584`)**:
  - Profiling showed `ce_fwd_bwd` was 26% of step time (`194.4 ms/mb`), with ~21 ms/chunk spent on un-fused FP32 logit/softmax memory traffic.
  - Wrote custom `@triton.jit` `_softcap_ce_kernel` (`BLOCK_V=4096, num_warps=8, num_stages=1`), online FP32 `logsumexp` + in-place BF16 `draw` overwrite (zero FP32 `[C, V]` allocation; grad-checked `loss_diff=0.0, dx/dw_diff=3.05e-5`). Cut CE from `194.4 -> 128.7 ms/mb`.
- **Wave 1 Tier 1 Verification (`w1_tier1`, `cbe4584`)**:
  - **`train_time_s = 515.17s` (`8.59 min`)** vs v0 **`602.43s` (`10.04 min`)** — **-87.3s (-14.5%)** pure wall-clock speedup!
  - **`val_loss = 5.2263`** vs v0 `5.2261` (exact parity), **`22,898 tok/s`** (**+16.9%** sustained), `peak_mem = 8.72 GiB`, `compile_warmup_s = 3.87s`.
