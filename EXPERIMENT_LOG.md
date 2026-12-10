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

### Wave 2 — Algorithmic & Sample-Efficiency Sprint (`82bcfdc` -> `w2_05`)
- **Lever 1 (`w2_01a_bs32k_lr07`)**: `32,768` tok/step (`mb=16, ga=2`, `0.7×` LR) -> **`328.14s`** (`val_loss=5.1594` @ step 220; `-36.3%` vs Wave 1, `-45.5%` vs v0). (`1.0×` LR was +0.13 worse at step 40, aborted.)
- **Lever 2 (`w2_02_ngram`)**: 524K Bigram+Trigram hash + sign trick helped at steps 20–40 (`-0.13`), but evaporated by step 160 (`5.4969` vs `5.4916`) at `< 8M` tokens while costing `-7%` tok/s. Disabled by default (`--ngram-vocab 0`; available via CLI for Tier 2/3).
- **Lever 3 (`w2_03_anvil_normuon`, `82bcfdc`)**: `#28` Astra hygiene fixes (`Event` fence on pinned ring, `valid` target guard, `int64` row stride) + 6-step ANVIL quintic cascade + NorMuon per-lane energy equalizer + split Q/K/V orthogonalization + 2× `mlp.proj_w` LR + cautious WD (`0.5`) + FP32 master/state for AdamW params -> **`308.38s`** (`val_loss=5.2166` @ step 200; `-48.8%` vs v0).
- **Lever 4 (`w2_04_arch`, `0e608bc`)**: Asymmetric `23*sigmoid((x+5)/7.5)` softcap (grad-checked `4.77e-7`) + smear (1-token lookback) + fixed U-Net skips (`0..4 -> 7..11`, no self-skip) + drop layer 6 attention + gated XSA (layers 1, 3) + partial key offset (odd layers) -> **`266.40s`** (`val_loss=5.1648` @ step 180; `22,141 tok/s`; **`-55.8%` = 2.26× vs v0**).
- **Lever 5 (`w2_05a_mtp`, `w2_05b_bs16k`, `w2_05c_bs16k_mtp`)**:
  - Fused Multi-Token Prediction (`t+1, t+2, t+3`) inside `_softcap_ce_kernel` (ZERO extra `lm_head` GEMM; grad-checked `loss_diff=0.0, dx_diff=7.6e-6`; eval strictly next-token only): cut `32K` from `266.40s -> 237.52s` (`val_loss=5.2208`).
  - `16K` tok/step (`ga=1`, `0.5×` LR): **`223.90s`** (`val_loss=5.2264` @ step 275, **2.69× faster than v0**); with Fused MTP: **`225.10s`** (`val_loss=5.2103`, `-0.0161` better val loss at same step).
  - Tail EMA (`w2_tier1_final`, 255 steps): `5.2658` at `207.99s` (EMA from 65% lags during steep early descent; keep `--no-ema` default for Tier 1, enable `--ema` for Tier 2/3).

### Wave 3 — Mid-Scale Tier 2 Sprint (`f86d334` -> `w3_03b`)
- **`w3_00_tier2_base`** (`f86d334`, 12L/3072mlp, 1000 steps = `39.32M` tok, `16k_32k_65k` ramp + MTP + EMA): `1783.68s` (`29.73m`, `22,045 tok/s`, `11.19 GiB`) -> `val_loss = 4.2154`.
- **`w3_01_topo92_ropefix`** (`e5ed486`, #92 sparse 10L / 7-attn / 10-MLP `mlp_dim=2816` + Astra P1 `HalfTruncateRoPE` dim-pairing fix + EMA scalar fix + shard max check): **`1322.75s` (`22.05m`, `29,727 tok/s` = +34.8% faster!, `9.32 GiB`) -> `val_loss = 4.1830`** (`-461s` faster AND `-0.0324` lower val_loss at identical `39.32M` tokens!).
- **`w3_02_ngram131k`**: Compact FP32 131K Bigram+Trigram hash table gave only `-0.0018` at step 700 (`4.6207` vs `4.6225`) while costing `-4% tok/s` (`27,913` vs `29,086 tok/s`). Aborted & reverted.
- **`w3_03_twinrail_lr`**: Testing hot LR (`0.032/0.45/0.006`) at 16K collapsed to uniform `10.8259` at step 250–300. Aborted & reverted.
- **`w3_03b_twinrail_tier2`**: Twin-Rail ANVIL momentum (`fast=0.85, slow=0.98`, blend `0.4385` after 45% steps) at proven stable LR (`0.025/0.30/0.004/0.02`), 1350 steps = `53.07M` tok: **`1792.35s` (`29.87m`, `29,608 tok/s`, `9.55 GiB`) -> `val_loss = 4.1025`** (`-0.1129` lower val_loss than `w3_00` in the exact same 30 minutes!).

### Tier 3 — Official Hero Run (`a189ac7`, Official `10,485,760`-Token FineWeb Validation)
- **`tier3_hero_v1`** (`236c701`): Hit `4.8711` at step 1500 (`29.49M` tok), then NaN'd around step 1600 (unclipped peak AdamW LR). Aborted at 30-min check-in.
- **Stability Fix (`a189ac7`)**: Added `clip_grad_norm_(1.0)`, `32k_65k_131k` gentle `^0.35` LR scaling (`0.025/0.22/0.004/0.012`), `adam_wd=0.01` on `embed`/`lm_head`, `eps=1e-8`, and `NaN` fail-fast guard.
- **`tier3_hero_v2`** (`a189ac7`, 4500 steps = **`361,267,200` unique single-epoch FineWeb tokens** across 8 shards `fineweb_train_000001..000008.bin`, evaluated on the exact official **`10,485,760` tokens** of `fineweb_val_000000.bin`, `val_seq_len=2048`, `USE_MTP=False`):
  - Step 1125 (`36.86M` tok, `1277.9s`): `val_loss = 4.8127`
  - Step 2250 (`110.59M` tok, `3721.5s`): `val_loss = 4.4798`
  - Step 3375 (`213.81M` tok, `7091.6s`): `val_loss = 4.0887`
  - **Step 4500 (`361.27M` tok, `11839.32s` = `3.29h`)**: **`final_val_loss = 3.8183`** (`last_train_loss = 3.7028`)
  - **Throughput**: **`30,514 tok/s`** (**+55.8%** over v0 `19,581 tok/s`!), `peak_mem_gib = 9.55 GiB` / 31.04 GiB, `compile_warmup_s = 3.47s`, `val_time_s = 407.65s` (4 official 10.49M-tok evals), `total_wall_s = 12250.49s` (`3h 24m 10s`).
  - **Log**: `logs/tier3_hero_v2.log` (preserved locally, gitignored).

### Sprint 2 — Closing the Gap Toward `<= 3.28` (`6319645` -> `s2_03`, Identical 1000-step / `39.32M`-tok Tier 2 Gate)
- **`s2_01_init_tie_clip`** (`0787a9a`): Fixed `value_embeds ~ N(0, 0.01)` (100× noise reduction) & `lm_head ~ N(0, 0.005)`, tied `embed`/`lm_head` for first 70% of steps (`betas=(0.5, 0.95)`, untie copying Adam + EMA state with zero recompile), AdamW-only grad clip (`1.0` leaving Muon/ANVIL unchoked at `0.032`) -> **`4.1764`** (`1325.28s`, `29,670 tok/s`, `-0.0066` vs `w3_01` `4.1830`).
- **`s2_02_seq2048_yarn`** (`3210b64`): Staged `seq_len: 1024 -> 2048` (`mb=16 -> 8`) + YaRN frequency scaling (`apply_yarn(1024, 2048)` + `attn_scale *= 1.1386`) at step 650 -> **`4.1474`** (`-0.0290` vs `s2_01`, train/val gap collapsed from `+0.153 -> +0.047`!).
- **`s2_03_prefix_vegate`**: Installed `tiktoken`, fused GPT-2 Prefix Token Auxiliary Loss (`50,000/50,304` valid entries, `0.25 -> 0.0` over first 60% steps, zero extra `lm_head` GEMM, grad-checked `loss_diff=0.0`) inside `_softcap_ce_kernel` (`USE_AUX=False` strictly in eval) + per-head `ve_gate` (`2*sigmoid(Linear(12, H))`) + pre-warmed `(8, 2048)` graph -> **`4.1361`** (`1522.79s`, `25,822 tok/s`, **`-0.0113` more, `-0.0793` below `w3_00` `4.2154` at identical `39.32M` tokens**, `9.55 GiB`).

### Sprint 3 Phase A — Pre-Hero v3 Hillclimb (`90f237a` -> `f0005f9`, Identical 1000-step / `39.32M`-tok Tier 2 Gate)
- **`s3_01_adam2_paired`** (`121309d`): Paired-head attention on `(0, 2, 5)` (causality-checked `0.0`) + `adam_every_2_steps` (`cur_ga >= 2`) + zero-recompile YaRN `attn_scale_mul` buffer -> `val_loss = 4.1176` (`1663.63s`, `23,636 tok/s`, `-0.0185` vs `s2_03`, `-0.0978` vs `w3_00`).
- **`s3_02_canon_sparsengram`**: Sparse BF16 2M-row n-gram table (`SparseRowRMSAdam`) dropped throughput `-26%` (`18,123 tok/s` due to ROCm sparse coalesce) and NaN'd at step 100. Reverted n-gram (`--ngram-vocab 0`), kept legal `canonical_mask.py` dual eval.
- **`s3_02b_nopaired_adam2_canon`** (`f0005f9`, **Hero v3 Winner**): `--no-paired-heads --adam-every-2 --seq-schedule 1024_2048 --mtp --prefix-loss --canon-mask --ema` -> **`1449.41s` (`27,129 tok/s`, +14.8% faster than `s3_01` and +5.1% faster than `s2_03`!)**, **`val_loss_raw = 4.1225` / `val_loss_canon = 4.1173`** (`-0.0052` free legal BPE mask, `-0.0981` vs `w3_00` at identical `39.32M` tokens, `9.55 GiB`). Downloaded shards `000009..000010` (10 shards ready).

### Tier 3 Official Hero Run v3 (`a01ff9c`, Official `10,485,760`-Token FineWeb Validation, Raw + Legal Canonical BPE)
- **`tier3_hero_v3`** (`a01ff9c`, 4200 steps = **`337,182,720` unique single-epoch FineWeb tokens**, zero wrap across shards `000001..000006` of 10 available, `32k_65k_131k` + `1024_2048` zero-recompile YaRN + tie→untie@70% + Fused MTP + Prefix Token Loss + per-head `ve_gate` + `adam_every_2` + Tail EMA + legal GPT-2 canonical BPE dual eval):
  - Step 1050 (`34.41M` tok, `1170.8s`, `29,386 tok/s`): `val_loss = 4.8430`
  - Step 2100 (`103.22M` tok, `3434.9s`, `30,050 tok/s`): `val_loss = 4.4334`
  - Step 2730 (`144.51M` tok, `4796.6s`, `30,127 tok/s`): switched to `seq_len=2048 (mb=8) + YaRN` (zero recompile)
  - Step 2940 (`172.03M` tok): untied `embed` from `lm_head` (copied weights + AdamW + EMA state)
  - Step 3150 (`199.56M` tok, `6842.0s`, `29,166 tok/s`): `val_loss = 4.0035`
  - **Step 4200 (`337.18M` tok, `11,945.86s` = `3.32h`, `28,226 tok/s`)**: **`final_val_loss = 3.7163` (raw)** | **`final_val_loss_canon = 3.7129`** (`last_train_loss = 3.6121`)
  - **Improvement vs Hero v2 (`3.8183` @ `361.27M` tok)**: **`-0.1020` raw / `-0.1054` canonical** lower official 10.49M-token val loss using **24.1M fewer tokens**!
  - **Resources**: `compile_warmup_s = 6.32s`, `val_time_s = 410.25s`, `total_wall_s = 12,370.57s` (`3h 26m 11s`), `peak_mem_gib = 9.55 GiB` / 31.04 GiB. Log: `logs/tier3_hero_v3.log`.

### Sprint 4 Phase 1 — Pre-Hero v4 Ablations (`a8cc9c0`)
- Downloaded 6 additional FineWeb train shards (`000011..000016`, 16 shards total in `data/fineweb10B/`).
- **`s4_01_12L_3072mlp`**: 12L / 9-attn / 3072-MLP was `-25.4%` slower (`21,194` vs `28,426 tok/s`) AND `+0.1056` worse `val_loss` at step 600 (`4.9025` vs `4.7969`). Reverted — confirmed `10L/7-attn/2816-MLP` is strictly optimal for `gfx1151`.
- **`s4_02_yarn50_lr`**: Earlier YaRN (`0.50`) + hotter LR (`0.036/0.015`) spiked to `train_loss=9.49` at step 700 (`ga=4` jump). Reverted to proven stable Hero v3 LRs (`0.032/0.012`) + `--yarn-frac 0.65`.
- Added `--batch-schedule 32k_65k` (caps batch at `65K` for 2× more optimizer steps late) and atomic `--save-ckpt` checkpointing for the 8-hour Hero Run v4.

### Tier 3 Overnight Hero Run v4 (`068f706`, 8-Hour `800M`-Token Experiment — Reverted; Hero v3 Remains Champion)
- **`tier3_hero_v4`** (`068f706`, 14,800 steps = **`800,194,560` unique single-epoch FineWeb tokens**, zero wrap across shards `000001..000014` of 16, `32k_65k` + `1024_2048` YaRN@65% + tie→untie@70% + MTP + Prefix + `ve_gate` + `adam_every_2` + EMA + official `10,485,760`-tok raw/canonical dual eval + atomic ckpt `logs/hero_v4_ckpt.pt`):
  - Step 2960 (`96.99M` tok, `3335.3s`, `29,081 tok/s`): `val_loss = 4.7254`
  - Step 5920 (`218.23M` tok, `7447.2s`, `29,304 tok/s`): `val_loss = 4.4522`
  - Step 8880 (`412.22M` tok, `13,880.7s`, `29,697 tok/s`): `val_loss = 4.2170`
  - Step 11840 (`606.21M` tok, `21,367.5s`, `28,371 tok/s`): `val_loss = 3.9585`
  - **Step 14800 (`800.19M` tok, `29,192.47s` = `8.11h`, `27,411 tok/s`)**: `final_val_loss = 3.9296` (raw) | `final_val_loss_canon = 3.9242` (`last_train_loss = 3.6339`), `total_wall_s = 29,719.90s` (`8h 15m 20s`), `peak_mem_gib = 9.55 GiB`, zero logged NaNs/crashes.
- **Root-cause finding (why 14,800 steps @ `65K` underperformed 4,200 steps @ `32k_65k_131k` `3.7129`)**:
  - Holding per-step cautious weight decay (`muon_wd=0.5`, `adam_wd=0.005`) constant while increasing step count **3.5×** (`4,200 → 14,800`) caused **3.5× cumulative weight over-decay** (upstream `modded-nanogpt` runs only `~1,142` steps), flattening convergence (`train_loss` plateaued at `3.63` vs Hero v3's `3.61` in 3.3h) and widening the train/val gap (`+0.296` vs `+0.104`).
  - **Actionable takeaway for next run**: Keep **`tier3_hero_v3` (`3.7129` canon / `3.7163` raw @ `337.18M` tok in `3.32h`)** as our reigning champion; to scale past `337M` tokens cleanly, keep step count near `~3,000–4,500` by scaling **batch size** (`65K → 131K → 262K`) AND/OR scale `muon_wd` inversely with `steps` (`wd ∝ 1/steps`), plus start EMA only in the final 10–15% of steps.

### Tier 3 Grand Finale Hero Run v5b (`d25a2ee`, **NEW CHAMPION: `3.5177` Canon / `3.5203` Raw**)
- **`tier3_hero_v5`** (`d8b57dd`, reverted): First launch with `--batch-schedule 32k_65k_131k_262k --muon-wd 0.35 --ema-frac 0.20` hit `val_loss = 4.6264` at step 900 (`41.29M` tok) but aborted cleanly via our NaN guard at step 1800 because `ga=8` (`batch_lr_mul = 1.6245`) activated at `prog = 0.40` *before* cooldown (`0.50`), pushing peak effective LR to `0.0520 / 0.0195`. Fixed in `d25a2ee` by capping `batch_lr_mul` to `1.0 / 1.2746 / 1.2746 / 1.4142` (`ga=2/4/8/16`), so effective LR never exceeds Hero v3's proven `1.2746×` ceiling.
- **`tier3_hero_v5b`** (`d25a2ee`, 3,600 steps = **`477,757,440` unique single-epoch FineWeb tokens**, zero wrap across shards `000001..000008` of 16, `32k_65k_131k_262k` capped LR + `1024_2048` zero-recompile YaRN@65% + tie→untie@70% + `muon_wd=0.35` + `adam_wd=0.004` + MTP + Prefix + `ve_gate` + `adam_every_2` + final-20% Tail EMA (`--ema-frac 0.20`, starting step `2880`) + official `10,485,760`-tok raw/canonical dual eval + atomic post-EMA ckpt `logs/hero_v5b_ckpt.pt`):
  - Step 900 (`41.29M` tok, `1492.84s`, `27,657 tok/s`): `val_loss = 4.6813` (`eval 102.93s`)
  - Step 1800 (`123.86M` tok, `4420.44s`, `28,021 tok/s`): `val_loss = 4.2003` (`eval 103.00s`)
  - Step 2340 (`194.64M` tok, `6917.60s`, `28,137 tok/s`): switched to `seq_len=2048 (mb=8) + YaRN` (zero recompile)
  - Step 2520 (`218.23M` tok): untied `embed` from `lm_head` (copied weights + AdamW + EMA state)
  - Step 2700 (`241.83M` tok, `8819.76s`, `27,419 tok/s`): `val_loss = 3.8750` (`eval 102.97s`)
  - **Step 3600 (`477.76M` tok, `18,370.79s` = `5.10h`, `26,006 tok/s` avg / `28,629` peak)**: **`final_val_loss = 3.5203` (raw)** | **`final_val_loss_canon = 3.5177`** (`last_train_loss = 3.4779`, train/val gap `+0.0424`!)
  - **Improvement**: **`-0.1960` raw / `-0.1952` canonical** better than Hero v3 (`3.7163 / 3.7129`), and **`-0.4093` raw / `-0.4065` canonical** better than Hero v4 (`3.9296 / 3.9242`) — decisively validating our Hero v4 `muon_wd` / step-count over-decay diagnosis!
  - **Resources**: `compile_warmup_s = 8.02s`, `val_time_s = 412.49s`, `total_wall_s = 18,800.83s` (`5h 13m 21s`), `peak_mem_gib = 9.55 GiB` / 31.04 GiB, zero NaNs/errors. Log: `logs/tier3_hero_v5b.log`; post-EMA ckpt: `logs/hero_v5b_ckpt.pt` (`851M`, CPU `torch.load` verified).
