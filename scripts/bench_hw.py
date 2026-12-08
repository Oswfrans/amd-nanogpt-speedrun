#!/usr/bin/env python3
"""Hardware & PyTorch ROCm characterization benchmark for AMD Strix Halo (gfx1151)."""

import gc
import os
import time
import traceback
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def sync():
    torch.cuda.synchronize()


def bench_fn(fn, warmup=5, iters=20):
    for _ in range(warmup):
        fn()
    sync()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    sync()
    return (time.perf_counter() - t0) / iters


def section(title):
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}", flush=True)


def check_device_and_memory():
    section("1. Device & Memory")
    print(f"torch: {torch.__version__} | hip: {torch.version.hip}")
    try:
        import triton
        print(f"triton: {triton.__version__}")
    except Exception as e:
        print(f"triton: unavailable ({e})")

    if not torch.cuda.is_available():
        raise RuntimeError("torch.cuda.is_available() is False!")

    props = torch.cuda.get_device_properties(0)
    free_b, total_b = torch.cuda.mem_get_info(0)
    print(f"Device 0: {props.name} (gcnArchName={getattr(props, 'gcnArchName', 'n/a')})")
    print(f"CUs/MPs: {props.multi_processor_count} | cap: {props.major}.{props.minor}")
    print(f"Reported total_memory: {props.total_memory / 1024**3:.2f} GiB")
    print(f"mem_get_info: free={free_b / 1024**3:.2f} GiB / total={total_b / 1024**3:.2f} GiB")

    max_ok_gib = 0
    for gib in [4, 8, 12, 16, 20, 24, 28]:
        try:
            n_elems = (gib * 1024**3) // 4
            t = torch.empty(n_elems, dtype=torch.float32, device="cuda")
            t[0] = 1.0
            t[-1] = 2.0
            sync()
            max_ok_gib = gib
            del t
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"Alloc {gib} GiB failed: {type(e).__name__}: {e}")
            gc.collect()
            torch.cuda.empty_cache()
            break
    print(f"Max safely allocated single GPU tensor (tested up to 28 GiB): {max_ok_gib} GiB")


def bench_gemm():
    section("2. GEMM TFLOPS (BF16, FP16, FP8)")
    shapes = [
        ("MLP_up [4096,768]x[768,2816]", 4096, 768, 2816),
        ("LM_head [4096,768]x[768,50304]", 4096, 768, 50304),
        ("Square [4096,4096]x[4096,4096]", 4096, 4096, 4096),
    ]
    for name, m, k, n in shapes:
        flops = 2.0 * m * k * n
        for dtype_name, dtype in [("bf16", torch.bfloat16), ("fp16", torch.float16)]:
            a = torch.randn(m, k, device="cuda", dtype=dtype)
            b = torch.randn(k, n, device="cuda", dtype=dtype)
            dt = bench_fn(lambda: a @ b, warmup=10, iters=30)
            tflops = flops / dt / 1e12
            print(f"  {name:32s} {dtype_name:4s}: {dt * 1e3:7.3f} ms | {tflops:6.2f} TFLOPS")
            del a, b

    # Test FP8 / torch._scaled_mm
    print("  Testing FP8 (torch._scaled_mm)...")
    for fp8_name in ["float8_e4m3fn", "float8_e4m3fnuz"]:
        dtype = getattr(torch, fp8_name, None)
        if dtype is None:
            continue
        try:
            m, k, n = 4096, 768, 2816
            a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16).to(dtype)
            b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16).to(dtype).t()
            sa = torch.tensor(1.0, device="cuda", dtype=torch.float32)
            sb = torch.tensor(1.0, device="cuda", dtype=torch.float32)
            dt = bench_fn(
                lambda: torch._scaled_mm(a, b, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16),
                warmup=5,
                iters=20,
            )
            tflops = (2.0 * m * k * n) / dt / 1e12
            print(f"  FP8 {fp8_name:16s} _scaled_mm: {dt * 1e3:7.3f} ms | {tflops:6.2f} TFLOPS")
        except Exception as e:
            print(f"  FP8 {fp8_name:16s} _scaled_mm: UNSUPPORTED ({type(e).__name__}: {str(e).splitlines()[0]})")


def bench_bandwidth():
    section("3. Device-to-Device Memory Bandwidth")
    for mb in [256, 512, 1024]:
        n_bytes = mb * 1024 * 1024
        src = torch.empty(n_bytes // 4, device="cuda", dtype=torch.float32)
        dst = torch.empty_like(src)
        dt = bench_fn(lambda: dst.copy_(src), warmup=5, iters=30)
        gbps = (2.0 * n_bytes) / dt / 1e9
        print(f"  D2D copy {mb:4d} MiB: {dt * 1e3:6.3f} ms | {gbps:6.1f} GB/s")
        del src, dst
    torch.cuda.empty_cache()


def bench_attention():
    section("4. Attention Backends (B=4, H=6, T=2048, D=128, causal, BF16)")
    B, H, T, D = 4, 6, 2048, 128

    def run_sdpa(backend_name, backend_enum):
        q = torch.randn(B, H, T, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(B, H, T, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        v = torch.randn(B, H, T, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        try:
            with sdpa_kernel(backend_enum):
                def fwd():
                    with torch.no_grad():
                        return F.scaled_dot_product_attention(q, k, v, is_causal=True)

                dt_fwd = bench_fn(fwd, warmup=3, iters=10)

                def fwd_bwd():
                    q.grad = k.grad = v.grad = None
                    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                    out.sum().backward()

                dt_fb = bench_fn(fwd_bwd, warmup=3, iters=10)
            print(f"  SDPA {backend_name:18s}: fwd={dt_fwd*1e3:7.2f} ms | fwd+bwd={dt_fb*1e3:7.2f} ms")
        except Exception as e:
            print(f"  SDPA {backend_name:18s}: FAILED ({type(e).__name__}: {str(e).splitlines()[0]})")

    run_sdpa("FLASH_ATTENTION", SDPBackend.FLASH_ATTENTION)
    run_sdpa("EFFICIENT_ATTENTION", SDPBackend.EFFICIENT_ATTENTION)
    run_sdpa("MATH", SDPBackend.MATH)

    # FlexAttention: causal + sliding window (window=512)
    try:
        from torch.nn.attention.flex_attention import flex_attention, create_block_mask

        def sliding_window_causal(b, h, q_idx, kv_idx):
            return (q_idx >= kv_idx) & ((q_idx - kv_idx) <= 512)

        block_mask = create_block_mask(sliding_window_causal, B=None, H=None, Q_LEN=T, KV_LEN=T, device="cuda")

        for label, kopts in [
            ("default", None),
            ("warps4_stages2", {"num_warps": 4, "num_stages": 2}),
        ]:
            torch._dynamo.reset()
            q = torch.randn(B, H, T, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            k = torch.randn(B, H, T, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            v = torch.randn(B, H, T, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)

            compiled_flex = torch.compile(flex_attention, dynamic=False)
            try:
                t_c0 = time.perf_counter()
                out = compiled_flex(q, k, v, block_mask=block_mask, kernel_options=kopts)
                out.sum().backward()
                sync()
                t_compile = time.perf_counter() - t_c0

                def fwd():
                    with torch.no_grad():
                        return compiled_flex(q, k, v, block_mask=block_mask, kernel_options=kopts)

                def fwd_bwd():
                    q.grad = k.grad = v.grad = None
                    out = compiled_flex(q, k, v, block_mask=block_mask, kernel_options=kopts)
                    out.sum().backward()

                dt_fwd = bench_fn(fwd, warmup=3, iters=10)
                dt_fb = bench_fn(fwd_bwd, warmup=3, iters=10)
                print(
                    f"  FlexAttn ({label:14s}): fwd={dt_fwd*1e3:7.2f} ms | fwd+bwd={dt_fb*1e3:7.2f} ms (compile={t_compile:.1f}s)"
                )
            except Exception as e:
                print(f"  FlexAttn ({label:14s}): FAILED ({type(e).__name__}: {str(e).splitlines()[0]})")
    except Exception as e:
        print(f"  FlexAttn import/setup FAILED: {e}")


class MiniBlock(nn.Module):
    def __init__(self, dim=768, n_heads=6, mlp_dim=2816):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.fc1 = nn.Linear(dim, mlp_dim, bias=False)
        self.fc2 = nn.Linear(mlp_dim, dim, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        h = F.rms_norm(x, (C,))
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.proj(y)
        h2 = F.rms_norm(x, (C,))
        x = x + self.fc2(F.relu(self.fc1(h2)).square())
        return x


def bench_compile():
    section("5. torch.compile Smoke Test (2-layer Transformer, B=4, T=1024, D=768, BF16)")
    B, T, D = 4, 1024, 768
    x = torch.randn(B, T, D, device="cuda", dtype=torch.bfloat16)

    # Eager baseline
    model_eager = nn.Sequential(MiniBlock(D), MiniBlock(D)).to(device="cuda", dtype=torch.bfloat16)

    def run_step(m):
        m.zero_grad(set_to_none=True)
        out = m(x)
        out.sum().backward()

    dt_eager = bench_fn(lambda: run_step(model_eager), warmup=3, iters=10)
    print(f"  eager                        : {dt_eager*1e3:7.2f} ms/step")

    for mode in ["default", "max-autotune-no-cudagraphs"]:
        torch._dynamo.reset()
        m = nn.Sequential(MiniBlock(D), MiniBlock(D)).to(device="cuda", dtype=torch.bfloat16)
        try:
            cm = torch.compile(m, mode=mode, dynamic=False)
            t0 = time.perf_counter()
            run_step(cm)
            sync()
            t_compile = time.perf_counter() - t0
            dt = bench_fn(lambda: run_step(cm), warmup=3, iters=10)
            print(f"  compile({mode:24s}): {dt*1e3:7.2f} ms/step (compile={t_compile:.1f}s)")
        except Exception as e:
            print(f"  compile({mode:24s}): FAILED ({type(e).__name__}: {str(e).splitlines()[0]})")


if __name__ == "__main__":
    print("ENV:", {k: v for k, v in os.environ.items() if any(p in k for p in ["ROCM", "HIP", "HSA", "TORCH", "TRITON", "PYTORCH"])})
    check_device_and_memory()
    bench_gemm()
    bench_bandwidth()
    bench_attention()
    bench_compile()
