"""Single-GPU AMD ROCm (gfx1151 / Strix Halo) nanoGPT Speedrun.

Clean, self-contained PyTorch implementation adapting modded-nanogpt
(half-truncate RoPE, QK-norm, ReLU^2 MLP, value embeddings, U-Net skips,
x0 residual scaling, logit softcap, single-GEMM fused chunked softcap CE,
BOS-aligned FineWeb loader, batched Muon + AdamW, torch.compile + AOTriton SDPA).
"""
import os

# Mandatory gfx1151 ROCm env defaults (must be set before importing torch)
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
os.environ.setdefault("HIP_VISIBLE_DEVICES", "0")
os.environ.setdefault("TORCH_BLAS_PREFER_HIPBLASLT", "0")
os.environ.setdefault("ROCBLAS_USE_HIPBLASLT", "0")
os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import argparse
import gc
import glob
import math
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tiktoken
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import Tensor


def build_prefix_table(vocab_size: int) -> Tensor:
    """Map each GPT-2 token to its longest proper byte-prefix token (-1 if none)."""
    byte_to_id = tiktoken.get_encoding("gpt2")._mergeable_ranks
    table = np.full(vocab_size, -1, dtype=np.int64)
    stack: list[bytes] = []
    stack_ids: list[int] = []
    for b, tid in sorted(byte_to_id.items()):
        while stack and not b.startswith(stack[-1]):
            stack.pop()
            stack_ids.pop()
        if stack_ids:
            table[tid] = stack_ids[-1]
        stack.append(b)
        stack_ids.append(tid)
    return torch.from_numpy(table)


# -----------------------------------------------------------------------------
# Data loading (exact modded-nanogpt FineWeb .bin format)

HEADER_BYTES = 256 * 4
BOS_ID = 50256


def load_data_shard(file: Path) -> Tensor:
    header = torch.from_file(str(file), False, 256, dtype=torch.int32)
    assert int(header[0]) == 20240520, f"magic mismatch in {file}: {header[0]}"
    assert int(header[1]) == 1, f"unsupported version in {file}: {header[1]}"
    num_tokens = int(header[2])
    with file.open("rb", buffering=0) as f:
        f.seek(HEADER_BYTES)
        tokens = torch.empty(num_tokens, dtype=torch.uint16, pin_memory=True)
        nbytes = f.readinto(tokens.numpy())
        assert nbytes == 2 * num_tokens, f"short read in {file}: {nbytes} != {2 * num_tokens}"
    assert int(tokens.numpy().max()) < 50304, f"token id out of vocab range in {file}"
    return tokens


class BOSAlignedDataLoader:
    """BOS-aligned FineWeb training loader with reusable pinned uint16 staging + on-GPU cast."""

    def __init__(self, filename_pattern: str, batch_size: int, seq_len: int, device: torch.device):
        self.files = [Path(f) for f in sorted(glob.glob(filename_pattern))]
        assert self.files, f"No files matched {filename_pattern}"
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.device = device
        self.file_idx = 0
        self.ring_size = 64
        self.ring_idx = 0
        self.pinned_bufs = [
            torch.empty((batch_size, seq_len + 1), dtype=torch.uint16, pin_memory=True)
            for _ in range(self.ring_size)
        ]
        self.pinned_nps = [buf.numpy() for buf in self.pinned_bufs]
        self.slot_events = [torch.cuda.Event() for _ in range(self.ring_size)]
        self.slot_used = [False] * self.ring_size
        self._load_shard(self.files[self.file_idx])

    def _load_shard(self, path: Path):
        self.tokens = load_data_shard(path)
        self.tokens_np = self.tokens.numpy()
        self.size = self.tokens.numel()
        self.bos_idx = np.flatnonzero(self.tokens_np == BOS_ID).astype(np.int64)
        self.bos_pos = 0

    def reset(self):
        if self.file_idx != 0:
            self.file_idx = 0
            self._load_shard(self.files[0])
        else:
            self.bos_pos = 0

    def set_shape(self, batch_size: int, seq_len: int):
        if batch_size == self.batch_size and seq_len == self.seq_len:
            return
        for s in range(self.ring_size):
            if self.slot_used[s]:
                self.slot_events[s].synchronize()
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.ring_idx = 0
        self.pinned_bufs = [
            torch.empty((batch_size, seq_len + 1), dtype=torch.uint16, pin_memory=True)
            for _ in range(self.ring_size)
        ]
        self.pinned_nps = [buf.numpy() for buf in self.pinned_bufs]
        self.slot_events = [torch.cuda.Event() for _ in range(self.ring_size)]
        self.slot_used = [False] * self.ring_size

    def next_batch(self) -> tuple[Tensor, Tensor]:
        B, T = self.batch_size, self.seq_len
        n_bos = len(self.bos_idx)
        slot = self.ring_idx
        self.ring_idx = (slot + 1) % self.ring_size
        if self.slot_used[slot]:
            self.slot_events[slot].synchronize()
        out_np = self.pinned_nps[slot]
        for b in range(B):
            cur_len = 0
            while cur_len < T + 1:
                if self.bos_pos >= n_bos:
                    self.file_idx = (self.file_idx + 1) % len(self.files)
                    self._load_shard(self.files[self.file_idx])
                    n_bos = len(self.bos_idx)
                start = int(self.bos_idx[self.bos_pos])
                self.bos_pos += 1
                next_bos = int(self.bos_idx[self.bos_pos]) if self.bos_pos < n_bos else self.size
                take = min(next_bos - start, (T + 1) - cur_len)
                out_np[b, cur_len : cur_len + take] = self.tokens_np[start : start + take]
                cur_len += take
        gpu_buf = self.pinned_bufs[slot].to(self.device, non_blocking=True)
        self.slot_events[slot].record()
        self.slot_used[slot] = True
        inputs = gpu_buf[:, :-1].to(dtype=torch.int32)
        targets = gpu_buf[:, 1:].to(dtype=torch.int64)
        return inputs, targets


class SequentialValLoader:
    """Exact sequential validation stream over the first `val_tokens` of fineweb_val_000000.bin."""

    def __init__(self, filename_pattern: str, val_tokens: int, batch_size: int, seq_len: int, device: torch.device):
        files = [Path(f) for f in sorted(glob.glob(filename_pattern))]
        assert files, f"No val files matched {filename_pattern}"
        self.tokens = load_data_shard(files[0])
        assert val_tokens + 1 <= self.tokens.numel(), "val_tokens exceeds shard size"
        assert val_tokens % (batch_size * seq_len) == 0, (
            f"val_tokens ({val_tokens}) must be divisible by batch_size*seq_len ({batch_size * seq_len})"
        )
        self.val_tokens = val_tokens
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.device = device
        self.num_batches = val_tokens // (batch_size * seq_len)

    def __iter__(self):
        B, T = self.batch_size, self.seq_len
        stride = B * T
        for i in range(self.num_batches):
            pos = i * stride
            buf = self.tokens[pos : pos + stride + 1].to(self.device, non_blocking=True)
            x = buf[:-1].view(B, T).to(dtype=torch.int32)
            y = buf[1:].view(B, T).to(dtype=torch.int64)
            yield x, y


# -----------------------------------------------------------------------------
# Model components

def norm(x: Tensor) -> Tensor:
    return F.rms_norm(x, (x.size(-1),))


class HalfTruncateRoPE(nn.Module):
    """Half-truncate RoPE: rotates dims 0:64 as (0:32, 32:64), leaving 64:128 truly stationary, with YaRN."""

    def __init__(self, head_dim: int, max_seq_len: int, rotary_dim: int = 64):
        super().__init__()
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.rotary_dim = min(rotary_dim, head_dim)
        angular_freq = (1.0 / 1024.0) ** torch.linspace(0.0, 1.0, steps=self.rotary_dim // 2, dtype=torch.float32)
        self.register_buffer("angular_freq", angular_freq, persistent=False)
        self.register_buffer("cos", torch.empty(max_seq_len, self.rotary_dim // 2, dtype=torch.bfloat16), persistent=False)
        self.register_buffer("sin", torch.empty(max_seq_len, self.rotary_dim // 2, dtype=torch.bfloat16), persistent=False)
        self._rebuild()

    def _rebuild(self):
        t = torch.arange(self.max_seq_len, device=self.angular_freq.device, dtype=torch.float32)
        theta = torch.outer(t, self.angular_freq)
        self.cos.copy_(theta.cos().bfloat16())
        self.sin.copy_(theta.sin().bfloat16())

    def apply_yarn(self, old_window: int, new_window: int, alpha: int = 1, beta: int = 32):
        rotations = old_window * self.angular_freq / (2.0 * math.pi)
        scaling_factor = old_window / new_window
        interp = torch.clamp((rotations - alpha) / (beta - alpha), 0.0, 1.0)
        self.angular_freq.mul_(scaling_factor + interp * (1.0 - scaling_factor))
        self._rebuild()

    def forward(self, x: Tensor) -> Tensor:
        # x: [B, H, T, D]
        T = x.size(2)
        cos = self.cos[:T].unsqueeze(0).unsqueeze(0)
        sin = self.sin[:T].unsqueeze(0).unsqueeze(0)
        x_rot = x[..., : self.rotary_dim]
        x_pass = x[..., self.rotary_dim :]
        x1, x2 = x_rot.chunk(2, dim=-1)
        y1 = x1 * cos + x2 * sin
        y2 = x1 * (-sin) + x2 * cos
        return torch.cat((y1, y2, x_pass), dim=-1)


class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, head_dim: int, has_ve: bool,
                 has_xsa: bool = False, key_offset: bool = False, paired: bool = False):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.hdim = num_heads * head_dim
        self.has_ve = has_ve
        self.has_xsa = has_xsa
        self.key_offset = key_offset
        self.paired = paired
        std = 0.5 * (dim ** -0.5)
        bound = (3 ** 0.5) * std
        self.qkv_w = nn.Parameter(torch.empty(3 * self.hdim, dim, dtype=torch.bfloat16).uniform_(-bound, bound))
        self.o_w = nn.Parameter(torch.zeros(dim, self.hdim, dtype=torch.bfloat16))
        self.xsa_alpha = nn.Parameter(torch.zeros(num_heads, dtype=torch.float32)) if has_xsa else None
        self.ve_gate = nn.Linear(12, num_heads, bias=False, dtype=torch.float32) if has_ve else None
        if self.ve_gate is not None:
            nn.init.zeros_(self.ve_gate.weight)
        self.attn_scale = 0.12
        self.register_buffer("attn_scale_mul", torch.tensor(1.0, dtype=torch.bfloat16), persistent=False)

    def forward(self, x: Tensor, rope: HalfTruncateRoPE, ve: Tensor | None, ve_lambdas: Tensor | None) -> Tensor:
        B, T, C = x.shape
        qkv = F.linear(x, self.qkv_w)
        q, k, v = qkv.view(B, T, 3, self.num_heads, self.head_dim).unbind(dim=2)
        if ve is not None and ve_lambdas is not None:
            ve_h = ve.view(B, T, self.num_heads, self.head_dim)
            if self.ve_gate is not None:
                vg = (2.0 * torch.sigmoid(self.ve_gate(x[..., :12].float()))).to(v.dtype).unsqueeze(-1)
                v = ve_lambdas[0].to(v.dtype) * v + (ve_lambdas[1].to(v.dtype) * vg) * ve_h
            else:
                v = ve_lambdas[0].to(v.dtype) * v + ve_lambdas[1].to(v.dtype) * ve_h
        v_bthd = v
        if self.paired:
            # Interleave adjacent head pairs along sequence axis: [B, T, H, D] -> [B, H//2, 2*T, D]
            H2 = self.num_heads // 2
            q = norm(q).reshape(B, 2 * T, H2, self.head_dim).transpose(1, 2)
            k = norm(k).reshape(B, 2 * T, H2, self.head_dim).transpose(1, 2)
            v = v.reshape(B, 2 * T, H2, self.head_dim).transpose(1, 2).contiguous()
            q = (rope(q) * self.attn_scale_mul).contiguous()
            k = rope(k).contiguous()
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.attn_scale)
            y = y.transpose(1, 2).contiguous().reshape(B, T, self.num_heads, self.head_dim)
        else:
            q = norm(q).transpose(1, 2)
            k = norm(k).transpose(1, 2)
            v = v.transpose(1, 2).contiguous()
            q = (rope(q) * self.attn_scale_mul).contiguous()
            k = rope(k)
            if self.key_offset:
                # Shift stationary half (dims 64..128) by 1 token backward
                k_rot = k[..., :64]
                k_stat = k[..., 64:]
                k_stat_shifted = torch.cat([k_stat[:, :, :1, :], k_stat[:, :, :-1, :]], dim=2)
                k = torch.cat([k_rot, k_stat_shifted], dim=-1)
            k = k.contiguous()
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.attn_scale)
            y = y.transpose(1, 2).contiguous()  # [B, T, H, D]
        if self.xsa_alpha is not None:
            dot = (y * v_bthd).sum(dim=-1, keepdim=True)
            denom = v_bthd.square().sum(dim=-1, keepdim=True).clamp_min(1e-8)
            y = y - torch.tanh(self.xsa_alpha).view(1, 1, self.num_heads, 1).to(y.dtype) * (dot / denom) * v_bthd
        return F.linear(y.view(B, T, self.hdim), self.o_w)


class MLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        std = 0.5 * (dim ** -0.5)
        bound = (3 ** 0.5) * std
        self.fc_w = nn.Parameter(torch.empty(hidden_dim, dim, dtype=torch.bfloat16).uniform_(-bound, bound))
        self.proj_w = nn.Parameter(torch.zeros(dim, hidden_dim, dtype=torch.bfloat16))

    def forward(self, x: Tensor) -> Tensor:
        x = F.linear(x, self.fc_w)
        x = F.relu(x).square()
        return F.linear(x, self.proj_w)


class Block(nn.Module):
    def __init__(self, dim: int, num_heads: int, head_dim: int, mlp_dim: int,
                 has_attn: bool = True, has_ve: bool = False, has_xsa: bool = False,
                 key_offset: bool = False, paired: bool = False):
        super().__init__()
        self.attn = CausalSelfAttention(
            dim, num_heads, head_dim, has_ve, has_xsa=has_xsa, key_offset=key_offset, paired=paired
        ) if has_attn else None
        self.mlp = MLP(dim, mlp_dim)

    def forward(self, x: Tensor, rope: HalfTruncateRoPE, ve: Tensor | None, ve_lambdas: Tensor | None) -> Tensor:
        if self.attn is not None:
            x = x + self.attn(norm(x), rope, ve, ve_lambdas)
        x = x + self.mlp(norm(x))
        return x


@triton.jit
def _softcap_ce_kernel(
    raw_ptr,
    targets0_ptr,
    targets1_ptr,
    targets2_ptr,
    targets_pref_ptr,
    losses_ptr,
    stride_row,
    V,
    softcap: tl.constexpr,
    inv_n,
    w1,
    w2,
    w_pref,
    USE_AUX: tl.constexpr,
    COMPUTE_GRAD: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Wave32-tuned Triton fused asymmetric-sigmoid softcap 23*sigmoid((x+5)/7.5) + CE (+ optional MTP & Prefix)."""
    row = tl.program_id(0).to(tl.int64)
    row_ptr = raw_ptr + row * stride_row
    t0 = tl.load(targets0_ptr + row)
    valid0 = (t0 >= 0) & (t0 < V)
    if USE_AUX:
        t1 = tl.load(targets1_ptr + row)
        t2 = tl.load(targets2_ptr + row)
        tp = tl.load(targets_pref_ptr + row)
        valid1 = (w1 > 0.0) & (t1 >= 0) & (t1 < V)
        valid2 = (w2 > 0.0) & (t2 >= 0) & (t2 < V)
        validp = (w_pref > 0.0) & (tp >= 0) & (tp < V)
        w1_eff = tl.where(valid1, w1, 0.0)
        w2_eff = tl.where(valid2, w2, 0.0)
        wp_eff = tl.where(validp, w_pref, 0.0)
    else:
        t1 = 0
        t2 = 0
        tp = 0
        valid1 = False
        valid2 = False
        validp = False
        w1_eff = 0.0
        w2_eff = 0.0
        wp_eff = 0.0

    inv_75 = 1.0 / 7.5
    dscale = softcap * inv_75

    # Pass 1: online logsumexp in FP32 without materializing [C, V] FP32 logits
    m = -float("inf")
    s = 0.0
    for col in range(0, V, BLOCK_V):
        offs = col + tl.arange(0, BLOCK_V)
        mask = offs < V
        r = tl.load(row_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid((r + 5.0) * inv_75)
        logits = softcap * sig
        logits = tl.where(mask, logits, -float("inf"))
        m_blk = tl.max(logits, axis=0)
        m_new = tl.maximum(m, m_blk)
        s = s * tl.exp(m - m_new) + tl.sum(tl.exp(logits - m_new), axis=0)
        m = m_new
    lse = m + tl.log(s)

    safe_t0 = tl.where(valid0, t0, 0)
    r_t0 = tl.load(row_ptr + safe_t0, mask=valid0, other=0.0).to(tl.float32)
    loss_val = tl.where(valid0, lse - softcap * tl.sigmoid((r_t0 + 5.0) * inv_75), 0.0)
    if USE_AUX:
        safe_t1 = tl.where(valid1, t1, 0)
        r_t1 = tl.load(row_ptr + safe_t1, mask=valid1, other=0.0).to(tl.float32)
        loss_val = loss_val + w1_eff * (lse - softcap * tl.sigmoid((r_t1 + 5.0) * inv_75))
        safe_t2 = tl.where(valid2, t2, 0)
        r_t2 = tl.load(row_ptr + safe_t2, mask=valid2, other=0.0).to(tl.float32)
        loss_val = loss_val + w2_eff * (lse - softcap * tl.sigmoid((r_t2 + 5.0) * inv_75))
        safe_tp = tl.where(validp, tp, 0)
        r_tp = tl.load(row_ptr + safe_tp, mask=validp, other=0.0).to(tl.float32)
        loss_val = loss_val + wp_eff * (lse - softcap * tl.sigmoid((r_tp + 5.0) * inv_75))
    tl.store(losses_ptr + row, loss_val)

    # Pass 2: overwrite raw in-place with BF16 d(loss)/d(raw)
    if COMPUTE_GRAD:
        w0_eff = tl.where(valid0, 1.0, 0.0)
        w_sum = w0_eff + w1_eff + w2_eff + wp_eff
        row_scale = inv_n * dscale
        for col in range(0, V, BLOCK_V):
            offs = col + tl.arange(0, BLOCK_V)
            mask = offs < V
            r = tl.load(row_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            sig = tl.sigmoid((r + 5.0) * inv_75)
            logits = softcap * sig
            prob = tl.exp(logits - lse) * w_sum
            prob = tl.where(valid0 & (offs == t0), prob - 1.0, prob)
            if USE_AUX:
                prob = tl.where(valid1 & (offs == t1), prob - w1_eff, prob)
                prob = tl.where(valid2 & (offs == t2), prob - w2_eff, prob)
                prob = tl.where(validp & (offs == tp), prob - wp_eff, prob)
            draw = prob * sig * (1.0 - sig) * row_scale
            tl.store(row_ptr + offs, draw.to(tl.bfloat16), mask=mask)


from canonical_mask import build_canonical_mask


@triton.jit
def _softcap_ce_eval_dual_kernel(
    raw_ptr,
    prev_ptr,
    targets_ptr,
    mask_ptr,
    losses_raw_ptr,
    losses_canon_ptr,
    stride_row,
    stride_mask_row,
    V,
    softcap: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Single-pass Triton eval kernel returning BOTH raw CE and legal GPT-2 canonical-masked CE."""
    row = tl.program_id(0).to(tl.int64)
    row_ptr = raw_ptr + row * stride_row
    prev_tok = tl.load(prev_ptr + row).to(tl.int64)
    t0 = tl.load(targets_ptr + row)
    valid0 = (t0 >= 0) & (t0 < V)
    mask_row_ptr = mask_ptr + prev_tok * stride_mask_row
    inv_75 = 1.0 / 7.5

    m_raw = -float("inf")
    s_raw = 0.0
    m_can = -float("inf")
    s_can = 0.0
    for col in range(0, V, BLOCK_V):
        offs = col + tl.arange(0, BLOCK_V)
        in_v = offs < V
        r = tl.load(row_ptr + offs, mask=in_v, other=0.0).to(tl.float32)
        logits = softcap * tl.sigmoid((r + 5.0) * inv_75)

        logits_raw = tl.where(in_v, logits, -float("inf"))
        mb_r = tl.max(logits_raw, axis=0)
        mn_r = tl.maximum(m_raw, mb_r)
        s_raw = s_raw * tl.exp(m_raw - mn_r) + tl.sum(tl.exp(logits_raw - mn_r), axis=0)
        m_raw = mn_r

        byte_idx = offs >> 3
        bit_idx = offs & 7
        m_byte = tl.load(mask_row_ptr + byte_idx, mask=in_v, other=0).to(tl.int32)
        is_banned = ((m_byte >> bit_idx) & 1) != 0
        logits_can = tl.where(in_v & (~is_banned), logits, -float("inf"))
        mb_c = tl.max(logits_can, axis=0)
        mn_c = tl.maximum(m_can, mb_c)
        s_can = s_can * tl.exp(m_can - mn_c) + tl.sum(tl.exp(logits_can - mn_c), axis=0)
        m_can = mn_c

    lse_raw = m_raw + tl.log(s_raw)
    lse_can = m_can + tl.log(s_can)
    safe_t0 = tl.where(valid0, t0, 0)
    r_t0 = tl.load(row_ptr + safe_t0, mask=valid0, other=0.0).to(tl.float32)
    t_logit = softcap * tl.sigmoid((r_t0 + 5.0) * inv_75)
    tl.store(losses_raw_ptr + row, tl.where(valid0, lse_raw - t_logit, 0.0))
    tl.store(losses_canon_ptr + row, tl.where(valid0, lse_can - t_logit, 0.0))


def _softcap_ce_chunk_fwd_dual(
    x_c: Tensor, weight: Tensor, prev_c: Tensor, t_c: Tensor, canon_mask: Tensor, softcap: float
) -> tuple[Tensor, Tensor]:
    raw = F.linear(x_c, weight)
    C, V = raw.shape
    l_raw = torch.empty((C,), device=raw.device, dtype=torch.float32)
    l_can = torch.empty((C,), device=raw.device, dtype=torch.float32)
    _softcap_ce_eval_dual_kernel[(C,)](
        raw, prev_c, t_c, canon_mask, l_raw, l_can,
        raw.stride(0), canon_mask.stride(0), V,
        softcap=softcap, BLOCK_V=4096, num_warps=8, num_stages=1,
    )
    return l_raw.sum(), l_can.sum()


def _softcap_ce_chunk_fwd(x_c: Tensor, weight: Tensor, t_c: Tensor, softcap: float) -> Tensor:
    raw = F.linear(x_c, weight)
    C, V = raw.shape
    losses = torch.empty((C,), device=raw.device, dtype=torch.float32)
    _softcap_ce_kernel[(C,)](
        raw, t_c, t_c, t_c, t_c, losses, raw.stride(0), V,
        softcap=softcap, inv_n=1.0, w1=0.0, w2=0.0, w_pref=0.0,
        USE_AUX=False, COMPUTE_GRAD=False,
        BLOCK_V=4096, num_warps=8, num_stages=1,
    )
    return losses.sum()


def _softcap_ce_chunk_fwd_bwd(
    x_c: Tensor, weight: Tensor, t0_c: Tensor, t1_c: Tensor | None, t2_c: Tensor | None,
    tp_c: Tensor | None, softcap: float, inv_n: float,
    w1: float = 0.0, w2: float = 0.0, w_pref: float = 0.0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Single-GEMM Triton fused chunk forward+backward (+ optional MTP & Prefix) with zero FP32 logit alloc."""
    raw = F.linear(x_c, weight)  # [C, V] bf16, overwritten in-place with draw
    C, V = raw.shape
    losses = torch.empty((C,), device=raw.device, dtype=torch.float32)
    use_aux = (w1 > 0.0 or w2 > 0.0 or w_pref > 0.0)
    _softcap_ce_kernel[(C,)](
        raw, t0_c,
        t1_c if t1_c is not None else t0_c,
        t2_c if t2_c is not None else t0_c,
        tp_c if tp_c is not None else t0_c,
        losses, raw.stride(0), V,
        softcap=softcap, inv_n=inv_n, w1=w1, w2=w2, w_pref=w_pref,
        USE_AUX=use_aux, COMPUTE_GRAD=True,
        BLOCK_V=4096, num_warps=8, num_stages=1,
    )
    dx_c = raw @ weight
    dw_c = raw.T @ x_c
    return losses.sum(), dx_c, dw_c


class ChunkedSoftcapLinearCE(torch.autograd.Function):
    """Exact single-GEMM chunked lm_head + softcap + CE (+ optional MTP & Prefix), zero recompute."""

    @staticmethod
    def forward(ctx, x: Tensor, weight: Tensor, targets0: Tensor, softcap: float, chunk_size: int,
                targets1: Tensor | None = None, targets2: Tensor | None = None,
                targets_pref: Tensor | None = None,
                w1: float = 0.0, w2: float = 0.0, w_pref: float = 0.0) -> Tensor:
        N = x.size(0)
        inv_n = 1.0 / N
        loss_sum = x.new_zeros((), dtype=torch.float32)
        w_bf16 = weight.bfloat16() if weight.dtype != torch.bfloat16 else weight
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            dx = torch.empty_like(x)
            dw = torch.zeros_like(weight, dtype=torch.float32)
            for start in range(0, N, chunk_size):
                end = min(start + chunk_size, N)
                loss_c, dx_c, dw_c = _softcap_ce_chunk_fwd_bwd(
                    x[start:end], w_bf16, targets0[start:end],
                    targets1[start:end] if targets1 is not None else None,
                    targets2[start:end] if targets2 is not None else None,
                    targets_pref[start:end] if targets_pref is not None else None,
                    softcap, inv_n, w1, w2, w_pref,
                )
                loss_sum = loss_sum + loss_c
                dx[start:end] = dx_c
                dw.add_(dw_c)
            ctx.save_for_backward(dx, dw if weight.dtype == torch.float32 else dw.to(weight.dtype))
        else:
            for start in range(0, N, chunk_size):
                end = min(start + chunk_size, N)
                loss_sum = loss_sum + _softcap_ce_chunk_fwd(x[start:end], w_bf16, targets0[start:end], softcap)
        return loss_sum * inv_n

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        dx, dw = ctx.saved_tensors
        return (dx * grad_output.to(dx.dtype), dw * grad_output.to(dw.dtype),
                None, None, None, None, None, None, None, None, None)


@dataclass
class GPTConfig:
    vocab_size: int = 50304
    num_layers: int = 10
    num_heads: int = 6
    head_dim: int = 128
    model_dim: int = 768
    mlp_dim: int = 2816
    max_seq_len: int = 2048
    softcap: float = 23.0
    ce_chunk_size: int = 4096
    ngram_vocab_size: int = 0
    ngram_sign_pool_rows: int = 8192
    paired_heads: bool = True


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        assert cfg.num_layers in (10, 12), "Supported sparse topologies: 10L (7 attn) or 12L (9 attn)"

        # FP32 master weights for AdamW-updated embeddings & lm_head (prevents BF16 ULP swamping)
        self.embed = nn.Embedding(cfg.vocab_size, cfg.model_dim, dtype=torch.float32)
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.005)
        self.value_embeds = nn.ModuleList([
            nn.Embedding(cfg.vocab_size, cfg.model_dim, dtype=torch.float32) for _ in range(3)
        ])
        for ve in self.value_embeds:
            nn.init.normal_(ve.weight, mean=0.0, std=0.01)

        if cfg.num_layers == 10:
            self.ve_layer_map = {0: 0, 1: 1, 2: 2, 7: 1, 9: 2}
            self.attn_layers = {0, 1, 2, 3, 5, 7, 9}
            self.key_offset_base = {1, 3, 5, 7, 9}
            self.enc_skip_end = 4
            self.dec_skip_start = 6
            self.num_skips = 4
        else:  # 12L / 9-attn sparse topology
            self.ve_layer_map = {0: 0, 1: 1, 2: 2, 9: 0, 10: 1, 11: 2}
            self.attn_layers = {0, 1, 2, 3, 5, 7, 9, 10, 11}
            self.key_offset_base = {1, 3, 5, 7, 9, 11}
            self.enc_skip_end = 5
            self.dec_skip_start = 7
            self.num_skips = 5

        # Smear (1-token lookback gate)
        self.smear_gate = nn.Linear(12, 1, bias=False, dtype=torch.float32)
        nn.init.zeros_(self.smear_gate.weight)
        self.smear_lambda = nn.Parameter(torch.zeros(1, dtype=torch.float32))

        # Single-GPU Sparse BF16 Bigram + Trigram hash table + sign trick
        self.ngram_layers = {0, 1, 4, 5, 8}
        if cfg.ngram_vocab_size > 0:
            assert cfg.ngram_vocab_size % 2 == 0
            self.ngram_embed = nn.Embedding(cfg.ngram_vocab_size, cfg.model_dim, dtype=torch.bfloat16, sparse=True)
            nn.init.zeros_(self.ngram_embed.weight)
            sign_pool = torch.randn(cfg.ngram_sign_pool_rows, cfg.model_dim).sign().bfloat16()
            sign_pool[sign_pool == 0] = 1.0
            self.register_buffer("ngram_sign_pool", sign_pool, persistent=False)
            self.ngram_lambdas = nn.Parameter(torch.full((cfg.num_layers,), 0.05, dtype=torch.float32))
        else:
            self.ngram_embed = None
            self.ngram_lambdas = None

        self.rope = HalfTruncateRoPE(cfg.head_dim, cfg.max_seq_len * 2)
        self.xsa_layers = {1, 3}
        self.paired_layers = {0, 2, 5} if cfg.paired_heads else set()
        self.key_offset_layers = self.key_offset_base - self.paired_layers
        self.blocks = nn.ModuleList([
            Block(
                cfg.model_dim, cfg.num_heads, cfg.head_dim, cfg.mlp_dim,
                has_attn=(i in self.attn_layers),
                has_ve=(i in self.ve_layer_map),
                has_xsa=(i in self.xsa_layers),
                key_offset=(i in self.key_offset_layers),
                paired=(i in self.paired_layers),
            )
            for i in range(cfg.num_layers)
        ])
        self.lm_head = nn.Parameter(torch.empty(cfg.vocab_size, cfg.model_dim, dtype=torch.float32))
        nn.init.normal_(self.lm_head, mean=0.0, std=0.005)

        # Per-layer learnable scalars (fp32)
        self.resid_lambdas = nn.Parameter(torch.ones(cfg.num_layers, dtype=torch.float32))
        self.x0_lambdas = nn.Parameter(torch.full((cfg.num_layers,), 0.1, dtype=torch.float32))
        self.skip_weights = nn.Parameter(torch.ones(self.num_skips, dtype=torch.float32))
        self.ve_lambdas = nn.Parameter(torch.full((cfg.num_layers, 2), 0.5, dtype=torch.float32))

    def compute_ngram(self, idx: Tensor) -> Tensor | None:
        if self.ngram_embed is None:
            return None
        T = idx.size(1)
        half = self.cfg.ngram_vocab_size // 2
        mod = half - 1
        sign_mask = self.cfg.ngram_sign_pool_rows - 1
        x0 = idx.to(torch.int64)
        x1 = F.pad(x0[:, :-1], (1, 0), value=0)
        x2 = F.pad(x0[:, :-2], (2, 0), value=0)
        pos = torch.arange(T, device=idx.device, dtype=torch.int64).unsqueeze(0)
        bi_id = torch.where(pos >= 1, ((36313 * x0) ^ (27191 * x1)) % mod, mod)
        tri_id = torch.where(pos >= 2, (((17351 * x0) ^ (60961 * x1) ^ (45259 * x2)) % mod) + half, half + mod)
        bi_sign = ((48271 * x0) ^ (30011 * x1)) & sign_mask
        tri_sign = ((58699 * x0) ^ (39779 * x1) ^ (26801 * x2)) & sign_mask
        return (
            self.ngram_embed(bi_id) * self.ngram_sign_pool[bi_sign]
            + self.ngram_embed(tri_id) * self.ngram_sign_pool[tri_sign]
        )

    def forward_trunk(self, idx: Tensor, embed_w: Tensor, x_ngram: Tensor | None = None) -> Tensor:
        x = F.embedding(idx, embed_w.bfloat16())
        # Smear: 1-token lookback before initial RMSNorm
        gate = torch.sigmoid(self.smear_gate(x[:, 1:, :12].float())).to(x.dtype)
        x = torch.cat([x[:, :1], x[:, 1:] + self.smear_lambda.to(x.dtype) * gate * x[:, :-1]], dim=1)
        x = norm(x)
        x0 = x
        ve_list = [ve(idx).bfloat16() for ve in self.value_embeds]
        skip_connections: list[Tensor] = []

        for i in range(self.cfg.num_layers):
            if i >= self.dec_skip_start:
                x = x + self.skip_weights[i - self.dec_skip_start].to(x.dtype) * skip_connections.pop()
            x = self.resid_lambdas[i].to(x.dtype) * x + self.x0_lambdas[i].to(x.dtype) * x0
            if x_ngram is not None and i in self.ngram_layers:
                x = x + self.ngram_lambdas[i].to(x.dtype) * x_ngram
            ve = ve_list[self.ve_layer_map[i]] if i in self.ve_layer_map else None
            vl = self.ve_lambdas[i] if i in self.ve_layer_map else None
            x = self.blocks[i](x, self.rope, ve, vl)
            if i < self.enc_skip_end:
                skip_connections.append(x)

        return norm(x)


# -----------------------------------------------------------------------------
# ANVIL / NorMuon Optimizer (6-step quintic cascade + per-lane equalizer + split Q/K/V)

ANVIL_MAPS = (
    (3.923798038567, -6.095026865488, 3.905234618423),
    (3.278126713798, -3.328923386476, 0.989127286973),
    (3.505298394150, -5.137358782410, 1.968325560615),
    (2.815058591845, -3.685181239622, 1.417196497642),
    (2.245503932403, -2.443826979899, 0.963091710461),
    (2.256537145403, -2.166840097229, 0.929501253245),
)


def zeropower_via_anvil6(G: Tensor) -> Tensor:
    """6-step ANVIL quintic spectral whitening cascade in BF16."""
    X = G.bfloat16()
    transposed = G.size(-2) > G.size(-1)
    if transposed:
        X = X.mT
    d = X.float().norm(dim=(-2, -1), keepdim=True) * 1.05 + 1e-6
    X = (X.float() / d).bfloat16()
    for a, b, c in ANVIL_MAPS:
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X


class Muon(torch.optim.Optimizer):
    """ANVIL / NorMuon with twin-rail momentum, split Q/K/V, shape-batched 3D cascade, lane equalizer, cautious WD."""

    def __init__(self, params, lr: float = 0.035, momentum: float = 0.95, nesterov: bool = True,
                 weight_decay: float = 0.0, beta2: float = 0.9, batched: bool = True,
                 split_qkv: bool = True, normuon: bool = True,
                 fast_beta: float = 0.85, slow_beta: float = 0.98, fast_weight: float = 1.0):
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov,
                        weight_decay=weight_decay, beta2=beta2, batched=batched,
                        split_qkv=split_qkv, normuon=normuon,
                        fast_beta=fast_beta, slow_beta=slow_beta, fast_weight=fast_weight)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            nesterov = group["nesterov"]
            wd = group["weight_decay"]
            beta2 = group["beta2"]
            split_qkv = group["split_qkv"]
            normuon = group["normuon"]
            fast_beta = group["fast_beta"]
            slow_beta = group["slow_beta"]
            fast_weight = group["fast_weight"]

            # Collect 2D slices by shape (splitting fused [3*D, D] qkv_w into 3x [D, D])
            buckets: dict[tuple[int, int], list[tuple[Tensor, Tensor, int, int]]] = defaultdict(list)
            for p in group["params"]:
                g = p.grad
                if g is None:
                    continue
                state = self.state[p]
                if "vel_fast" not in state:
                    state["vel_fast"] = torch.zeros_like(g, dtype=torch.float32)
                    state["vel_slow"] = torch.zeros_like(g, dtype=torch.float32)
                vf = state["vel_fast"]
                vs = state["vel_slow"]
                g_f = g.float()
                vf.lerp_(g_f, 1.0 - fast_beta)
                vs.lerp_(g_f, 1.0 - slow_beta)
                blend = vf if fast_weight >= 0.9999 else (fast_weight * vf + (1.0 - fast_weight) * vs)
                g_eff = g_f.lerp(blend, momentum) if nesterov else blend

                if split_qkv and p.size(0) == 3 * p.size(1):
                    d = p.size(1)
                    for k in range(3):
                        buckets[(d, d)].append((p, g_eff[k * d : (k + 1) * d], k * d, (k + 1) * d))
                else:
                    buckets[(p.size(0), p.size(1))].append((p, g_eff, 0, p.size(0)))

            for (rows, cols), items in buckets.items():
                stacked = torch.stack([g_slice for _, g_slice, _, _ in items], dim=0)
                updates = zeropower_via_anvil6(stacked)
                scale = max(1.0, rows / cols) ** 0.5
                red_dim = -1 if rows >= cols else -2

                for idx_i, (p, _, r0, r1) in enumerate(items):
                    u = updates[idx_i]
                    if normuon:
                        key = f"lane_e_{r0}"
                        state = self.state[p]
                        lp = u.float().square().mean(dim=red_dim, keepdim=True)
                        if key not in state:
                            state[key] = lp.clone()
                        lane_e = state[key]
                        pre = (lp.sum(dim=(-2, -1), keepdim=True) * u.size(red_dim)).sqrt()
                        lane_e.lerp_(lp, 1.0 - beta2)
                        gain = lane_e.clamp_min(1e-10).rsqrt()
                        post = (lp * u.size(red_dim) * gain.square()).sum(dim=(-2, -1), keepdim=True).sqrt()
                        u = (u.float() * (gain * (pre / post.clamp_min(1e-10)))).to(p.dtype)
                    else:
                        u = u.to(p.dtype)

                    p_slice = p[r0:r1]
                    if wd > 0.0:
                        # Cautious weight decay: only decay where update & weight share sign
                        mask = (u * p_slice) > 0
                        p_slice.add_(p_slice * mask, alpha=-lr * wd)
                    p_slice.add_(u, alpha=-lr * scale)


class SparseRowRMSAdam(torch.optim.Optimizer):
    """Sparse row-RMS Adam (beta1=0, 1 FP32 scalar/row) for large BF16 n-gram tables (<1ms/step)."""

    def __init__(self, params, lr: float = 0.05, beta2: float = 0.95, weight_decay: float = 0.02, eps: float = 1e-8):
        super().__init__(params, dict(lr=lr, beta2=beta2, weight_decay=weight_decay, eps=eps))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, beta2, wd, eps = group["lr"], group["beta2"], group["weight_decay"], group["eps"]
            for p in group["params"]:
                g = p.grad
                if g is None:
                    continue
                g = g.coalesce()
                idx = g.indices()[0]
                if idx.numel() == 0:
                    continue
                vals = g.values().float()
                state = self.state[p]
                if "v" not in state:
                    state["v"] = torch.zeros(p.size(0), device=p.device, dtype=torch.float32)
                v_row = state["v"][idx]
                v_row = beta2 * v_row + (1.0 - beta2) * vals.square().mean(dim=-1)
                state["v"][idx] = v_row
                upd = vals * (v_row + eps).rsqrt().unsqueeze(-1)
                w_old = p.data[idx].float()
                w_new = w_old * (1.0 - lr * wd) - lr * upd
                p.data[idx] = w_new.to(p.dtype)


# -----------------------------------------------------------------------------
# Training & Evaluation

def get_lr_mul(step: int, total_steps: int, cooldown_frac: float = 0.4) -> float:
    x = step / max(total_steps, 1)
    if x < 1.0 - cooldown_frac:
        return 1.0
    w = (1.0 - x) / cooldown_frac
    return w * 1.0 + (1.0 - w) * 0.1


@torch.no_grad()
def evaluate(model: GPT, trunk_fn, val_loader: SequentialValLoader, ce_chunk_size: int,
             embed_w: Tensor, canon_mask: Tensor | None = None) -> tuple[float, float]:
    model.eval()
    loss_raw_sum = torch.zeros((), device=val_loader.device, dtype=torch.float32)
    loss_can_sum = torch.zeros((), device=val_loader.device, dtype=torch.float32)
    w_bf16 = model.lm_head.bfloat16()
    total_tokens = 0
    for x, y in val_loader:
        x_ng = model.compute_ngram(x)
        h = trunk_fn(x, embed_w, x_ng)
        h_flat = h.reshape(-1, h.size(-1))
        x_flat = x.reshape(-1)
        y_flat = y.reshape(-1)
        N = h_flat.size(0)
        for start in range(0, N, ce_chunk_size):
            end = min(start + ce_chunk_size, N)
            if canon_mask is not None:
                lr_c, lc_c = _softcap_ce_chunk_fwd_dual(
                    h_flat[start:end], w_bf16, x_flat[start:end], y_flat[start:end], canon_mask, model.cfg.softcap
                )
                loss_raw_sum += lr_c
                loss_can_sum += lc_c
            else:
                loss_raw_sum += _softcap_ce_chunk_fwd(h_flat[start:end], w_bf16, y_flat[start:end], model.cfg.softcap)
        total_tokens += N
    model.train()
    raw_val = (loss_raw_sum / total_tokens).item()
    can_val = (loss_can_sum / total_tokens).item() if canon_mask is not None else float("nan")
    return raw_val, can_val


def parse_args():
    p = argparse.ArgumentParser(description="AMD gfx1151 nanoGPT Speedrun")
    p.add_argument("--data-dir", type=str, default="data/fineweb10B")
    p.add_argument("--steps", type=int, default=240)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--micro-batch", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--val-tokens", type=int, default=1048576)
    p.add_argument("--val-batch", type=int, default=8)
    p.add_argument("--val-seq-len", type=int, default=2048)
    p.add_argument("--val-every", type=int, default=0, help="0 = only at end")
    p.add_argument("--target-val-loss", type=float, default=0.0, help="Stop early if val_loss <= target")
    p.add_argument("--ce-chunk-size", type=int, default=4096)
    p.add_argument("--ngram-vocab", type=int, default=0)
    p.add_argument("--ngram-lr", type=float, default=0.25)
    p.add_argument("--ngram-wd", type=float, default=0.05)
    p.add_argument("--muon-lr", type=float, default=0.032)
    p.add_argument("--muon-wd", type=float, default=0.5)
    p.add_argument("--adam-embed-lr", type=float, default=0.012)
    p.add_argument("--adam-ve-lr", type=float, default=0.05)
    p.add_argument("--adam-head-lr", type=float, default=0.012)
    p.add_argument("--adam-scalar-lr", type=float, default=0.015)
    p.add_argument("--untie-frac", type=float, default=0.70, help="Fraction of steps to keep embed tied to lm_head (0 = untied from start)")
    p.add_argument("--adam-mode", type=str, default="fused", choices=["default", "foreach", "fused"])
    p.add_argument("--batched-muon", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--mtp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--prefix-loss", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--paired-heads", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--adam-every-2", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--canon-mask", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--ema", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--ema-start-frac", type=float, default=0.65)
    p.add_argument("--ema-frac", type=float, default=None, help="Optional tail fraction for EMA (e.g. 0.20 = final 20%%; overrides --ema-start-frac)")
    p.add_argument("--ema-blend", type=float, default=0.55)
    p.add_argument("--num-layers", type=int, default=10, choices=[10, 12])
    p.add_argument("--mlp-dim", type=int, default=2816)
    p.add_argument("--batch-schedule", type=str, default="none",
                   choices=["none", "16k_32k_65k", "16k_32k_65k_131k", "32k_65k_131k", "32k_65k", "32k_65k_131k_262k"])
    p.add_argument("--seq-schedule", type=str, default="none", choices=["none", "1024_2048"])
    p.add_argument("--yarn-frac", type=float, default=0.65)
    p.add_argument("--save-ckpt", type=str, default="", help="Optional path to save periodic/final checkpoint")
    p.add_argument("--twin-rail", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--adam-wd", type=float, default=0.01)
    p.add_argument("--cooldown-frac", type=float, default=0.45)
    p.add_argument("--warmup-steps", type=int, default=2)
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--run-name", type=str, default="w1_run")
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    assert torch.cuda.is_available(), "ROCm/CUDA device not available!"
    device = torch.device("cuda:0")
    dev_name = torch.cuda.get_device_name(0)
    tokens_per_step = args.micro_batch * args.seq_len * args.grad_accum
    total_tokens = tokens_per_step * args.steps

    print(f"=== AMD nanoGPT Speedrun [{args.run_name}] ===")
    print(f"Device: {dev_name} | PyTorch: {torch.__version__} | HIP: {torch.version.hip}")
    print(f"Config: steps={args.steps}, micro_batch={args.micro_batch}, seq_len={args.seq_len}, "
          f"grad_accum={args.grad_accum} -> {tokens_per_step:,} tok/step ({total_tokens/1e6:.2f}M total tok)")
    print(f"Val: {args.val_tokens:,} tokens (batch={args.val_batch}, seq={args.val_seq_len}) | "
          f"compile={args.compile} | chunk={args.ce_chunk_size} | adam={args.adam_mode} | batched_muon={args.batched_muon}")

    if args.seq_schedule == "1024_2048":
        assert args.micro_batch % 2 == 0, "--seq-schedule 1024_2048 requires even --micro-batch"
    cfg = GPTConfig(
        num_layers=args.num_layers,
        mlp_dim=args.mlp_dim,
        max_seq_len=max(args.seq_len * (2 if args.seq_schedule == "1024_2048" else 1), args.val_seq_len),
        ce_chunk_size=args.ce_chunk_size,
        ngram_vocab_size=args.ngram_vocab,
        paired_heads=args.paired_heads,
    )
    model = GPT(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params/1e6:.2f}M (layers={cfg.num_layers}, dim={cfg.model_dim}, "
          f"heads={cfg.num_heads}x{cfg.head_dim}, mlp={cfg.mlp_dim}, ngram={cfg.ngram_vocab_size})")

    muon_proj_params = [p for n, p in model.named_parameters() if "blocks." in n and n.endswith("mlp.proj_w")]
    muon_other_params = [p for n, p in model.named_parameters() if "blocks." in n and p.ndim == 2 and not n.endswith("mlp.proj_w") and "ve_gate" not in n]
    embed_params = [model.embed.weight]
    ve_params = [ve.weight for ve in model.value_embeds]
    head_params = [model.lm_head]
    xsa_params = [p for n, p in model.named_parameters() if n.endswith("xsa_alpha")]
    ve_gate_params = [p for n, p in model.named_parameters() if "ve_gate" in n]
    scalar_params = [
        model.resid_lambdas, model.x0_lambdas, model.skip_weights, model.ve_lambdas,
        model.smear_gate.weight, model.smear_lambda, *xsa_params, *ve_gate_params,
    ]
    ngram_params = []
    if model.ngram_embed is not None:
        ngram_params.append(model.ngram_embed.weight)
        scalar_params.append(model.ngram_lambdas)
    assert len(muon_proj_params) + len(muon_other_params) + len(embed_params) + len(ve_params) + len(head_params) + len(scalar_params) + len(ngram_params) == len(list(model.parameters()))

    opt_muon = Muon([
        {"params": muon_other_params, "lr": args.muon_lr},
        {"params": muon_proj_params, "lr": args.muon_lr * 2.0},
    ], lr=args.muon_lr, momentum=0.95, nesterov=True, weight_decay=args.muon_wd, batched=args.batched_muon)
    adam_common = dict(eps=1e-8)
    if args.adam_mode == "fused":
        adam_common["fused"] = True
    elif args.adam_mode == "foreach":
        adam_common["foreach"] = True
        adam_common["fused"] = False
    else:
        adam_common["foreach"] = False
        adam_common["fused"] = False

    opt_adam_emb = torch.optim.AdamW([
        {"params": embed_params, "lr": args.adam_embed_lr, "weight_decay": args.adam_wd},
        {"params": head_params, "lr": args.adam_head_lr, "weight_decay": args.adam_wd},
        {"params": ve_params, "lr": args.adam_ve_lr, "weight_decay": args.adam_wd},
    ], betas=(0.5, 0.95), **adam_common)
    opt_adam_scalar = torch.optim.AdamW([
        {"params": scalar_params, "lr": args.adam_scalar_lr, "weight_decay": 0.0},
    ], betas=(0.8, 0.95), **adam_common)
    adam_clip_params = embed_params + ve_params + head_params + scalar_params
    optimizers = [opt_muon, opt_adam_emb, opt_adam_scalar]
    if ngram_params:
        opt_ngram = SparseRowRMSAdam(ngram_params, lr=args.ngram_lr, beta2=0.95, weight_decay=args.ngram_wd)
        optimizers.append(opt_ngram)
    else:
        opt_ngram = None
    for opt in optimizers:
        for g in opt.param_groups:
            g["initial_lr"] = g["lr"]

    global zeropower_via_anvil6
    if args.compile:
        trunk_fn = torch.compile(model.forward_trunk, dynamic=False, mode="default")
        zeropower_via_anvil6 = torch.compile(zeropower_via_anvil6, dynamic=False, mode="default")
    else:
        trunk_fn = model.forward_trunk

    train_pattern = os.path.join(args.data_dir, "fineweb_train_*.bin")
    val_pattern = os.path.join(args.data_dir, "fineweb_val_*.bin")
    train_loader = BOSAlignedDataLoader(train_pattern, args.micro_batch, args.seq_len, device)
    val_loader = SequentialValLoader(val_pattern, args.val_tokens, args.val_batch, args.val_seq_len, device)
    prefix_table = build_prefix_table(cfg.vocab_size).to(device) if args.prefix_loss else None

    t_wall_start = time.perf_counter()

    # One-time compile warmup (excluded from train_time_s, included in total_wall_s)
    if args.warmup_steps > 0:
        t_warm0 = time.perf_counter()
        init_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        for _ in range(args.warmup_steps):
            wx, wy = train_loader.next_batch()
            w_ng = model.compute_ngram(wx)
            h = trunk_fn(wx, model.lm_head if args.untie_frac > 0.0 else model.embed.weight, w_ng)
            wy_flat = wy.reshape(-1)
            if args.mtp or args.prefix_loss:
                wy1 = F.pad(wy[:, 1:], (0, 1), value=-1).reshape(-1) if args.mtp else None
                wy2 = F.pad(wy[:, 2:], (0, 2), value=-1).reshape(-1) if args.mtp else None
                wyp = prefix_table[wy_flat] if prefix_table is not None else None
                loss = ChunkedSoftcapLinearCE.apply(
                    h.reshape(-1, h.size(-1)), model.lm_head, wy_flat, cfg.softcap, cfg.ce_chunk_size,
                    wy1, wy2, wyp, 0.5 if args.mtp else 0.0, 0.25 if args.mtp else 0.0, 0.25 if args.prefix_loss else 0.0,
                )
            else:
                loss = ChunkedSoftcapLinearCE.apply(
                    h.reshape(-1, h.size(-1)), model.lm_head, wy_flat, cfg.softcap, cfg.ce_chunk_size
                )
            loss.backward()
            for opt in optimizers:
                opt.step()
            model.zero_grad(set_to_none=True)
        # Pre-warm (mb//2, seq*2) train graph if using 1024->2048 schedule so compile never leaks into train_time_s
        if args.seq_schedule == "1024_2048":
            wx2 = torch.randint(0, 50256, (args.micro_batch // 2, args.seq_len * 2), device=device, dtype=torch.int32)
            wy2_t = torch.randint(0, 50256, (args.micro_batch // 2, args.seq_len * 2), device=device, dtype=torch.int64)
            w_ng2 = model.compute_ngram(wx2)
            h2 = trunk_fn(wx2, model.lm_head if args.untie_frac > 0.0 else model.embed.weight, w_ng2)
            loss2 = ChunkedSoftcapLinearCE.apply(
                h2.reshape(-1, h2.size(-1)), model.lm_head, wy2_t.reshape(-1), cfg.softcap, cfg.ce_chunk_size
            )
            loss2.backward()
            model.zero_grad(set_to_none=True)
            del wx2, wy2_t, w_ng2, h2, loss2
        if args.val_seq_len != args.seq_len or args.val_batch != args.micro_batch:
            with torch.no_grad():
                vx, vy = next(iter(val_loader))
                v_ng = model.compute_ngram(vx)
                vh = trunk_fn(vx, model.lm_head if args.untie_frac > 0.0 else model.embed.weight, v_ng)
                _ = _softcap_ce_chunk_fwd(
                    vh.reshape(-1, vh.size(-1))[: cfg.ce_chunk_size],
                    model.lm_head.bfloat16(),
                    vy.reshape(-1)[: cfg.ce_chunk_size],
                    cfg.softcap,
                )
        torch.cuda.synchronize()
        model.load_state_dict(init_state)
        del init_state
        for opt in optimizers:
            opt.state.clear()
        train_loader.reset()
        torch.cuda.reset_peak_memory_stats()
        compile_warmup_s = time.perf_counter() - t_warm0
        print(f"Compile warmup ({args.warmup_steps} steps): {compile_warmup_s:.2f}s")
    else:
        compile_warmup_s = 0.0

    # Timed training loop (pure training time strictly excludes intermediate val evals)
    gc.disable()
    torch.cuda.synchronize()
    train_time_s = 0.0
    total_val_time_s = 0.0
    t_seg_start = time.perf_counter()
    last_train_loss = float("nan")
    final_val_loss = float("nan")
    steps_done = 0
    inv_ga = 1.0 / args.grad_accum

    # Optional Tail Weight Averaging (FP32 EMA + decontraction)
    ema_state: dict[str, Tensor] | None = None
    if args.ema_frac is not None:
        assert 0.0 < args.ema_frac <= 1.0, "--ema-frac must be in (0, 1]"
        ema_start_frac = 1.0 - args.ema_frac
    else:
        ema_start_frac = args.ema_start_frac
    ema_start_step = int(args.steps * ema_start_frac)
    ema_count = 0
    tokens_seen = 0
    untie_step = int(args.steps * args.untie_frac)
    is_tied = untie_step > 0
    yarn_applied = False

    for step in range(args.steps):
        prog = step / max(args.steps, 1)
        if args.seq_schedule == "1024_2048" and not yarn_applied and prog >= args.yarn_frac:
            torch.cuda.synchronize()
            train_loader.set_shape(args.micro_batch // 2, args.seq_len * 2)
            model.rope.apply_yarn(args.seq_len, args.seq_len * 2)
            scale_mul = 0.2 * math.log(2.0) + 1.0
            for blk in model.blocks:
                if blk.attn is not None:
                    blk.attn.attn_scale_mul.fill_(scale_mul)
            yarn_applied = True
            print(f"  [yarn @ step {step}] Switched to seq_len={args.seq_len*2} (mb={args.micro_batch//2}) + YaRN (attn_scale*={scale_mul:.4f})")

        if is_tied and step >= untie_step:
            with torch.no_grad():
                model.embed.weight.copy_(model.lm_head)
                if model.lm_head in opt_adam_emb.state:
                    opt_adam_emb.state[model.embed.weight] = {
                        k: v.clone() if torch.is_tensor(v) else v
                        for k, v in opt_adam_emb.state[model.lm_head].items()
                    }
                if ema_state is not None and "lm_head" in ema_state:
                    ema_state["embed.weight"].copy_(ema_state["lm_head"])
            is_tied = False
            print(f"  [untie @ step {step}] Untied embed from lm_head (copied weights & Adam state)")
        cur_embed_w = model.lm_head if is_tied else model.embed.weight
        if args.batch_schedule == "16k_32k_65k":
            if prog < 0.30:
                cur_ga, batch_lr_mul = 1, 1.0
            elif prog < 0.65:
                cur_ga, batch_lr_mul = 2, 1.41421356
            else:
                cur_ga, batch_lr_mul = 4, 2.0
        elif args.batch_schedule == "16k_32k_65k_131k":
            if prog < 0.20:
                cur_ga, batch_lr_mul = 1, 1.0
            elif prog < 0.45:
                cur_ga, batch_lr_mul = 2, 1.41421356
            elif prog < 0.75:
                cur_ga, batch_lr_mul = 4, 2.0
            else:
                cur_ga, batch_lr_mul = 8, 2.82842712
        elif args.batch_schedule == "32k_65k_131k":
            if prog < 0.25:
                cur_ga, batch_lr_mul = 2, 1.0
            elif prog < 0.65:
                cur_ga, batch_lr_mul = 4, 1.27456063  # 2**0.35
            else:
                cur_ga, batch_lr_mul = 8, 1.62450479  # 4**0.35
        elif args.batch_schedule == "32k_65k":
            if prog < 0.35:
                cur_ga, batch_lr_mul = 2, 1.0
            else:
                cur_ga, batch_lr_mul = 4, 1.27456063  # 2**0.35
        elif args.batch_schedule == "32k_65k_131k_262k":
            if prog < 0.15:
                cur_ga, batch_lr_mul = 2, 1.0
            elif prog < 0.40:
                cur_ga, batch_lr_mul = 4, 1.27456063  # 2**0.35 (Hero v3 proven peak)
            elif prog < 0.75:
                cur_ga, batch_lr_mul = 8, 1.27456063  # capped at Hero v3 peak (avoids pre-cooldown >1.6x NaN cliff)
            else:
                cur_ga, batch_lr_mul = 16, 1.41421356  # 2**0.5 (during cooldown: <=0.707x base LR)
        else:
            cur_ga, batch_lr_mul = args.grad_accum, 1.0
        cur_inv_ga = 1.0 / cur_ga

        lr_mul = get_lr_mul(step, args.steps, args.cooldown_frac) * batch_lr_mul
        for opt in optimizers:
            for g in opt.param_groups:
                g["lr"] = g["initial_lr"] * lr_mul
        frac = min(step / max(min(300, args.steps // 4), 1), 1.0)
        mom_cur = (1.0 - frac) * 0.85 + frac * 0.95
        fast_w = 0.4385 if (args.twin_rail and prog >= 0.45) else 1.0
        for g in opt_muon.param_groups:
            g["momentum"] = mom_cur
            g["fast_beta"] = 0.85 if (args.twin_rail and prog >= 0.45) else mom_cur
            g["fast_weight"] = fast_w

        # MTP & Prefix loss weights decay linearly to 0 over first 70% / 60% of steps
        if args.mtp:
            mtp_prog = min(step / max(int(args.steps * 0.7), 1), 1.0)
            w1_mtp = 0.5 * (1.0 - mtp_prog)
            w2_mtp = 0.25 * (1.0 - mtp_prog)
        else:
            w1_mtp, w2_mtp = 0.0, 0.0
        if args.prefix_loss and prefix_table is not None:
            pref_prog = min(step / max(int(args.steps * 0.6), 1), 1.0)
            w_pref = 0.25 * (1.0 - pref_prog)
        else:
            w_pref = 0.0

        loss_accum_gpu = torch.zeros((), device=device, dtype=torch.float32)
        for _ in range(cur_ga):
            x, y = train_loader.next_batch()
            x_ng = model.compute_ngram(x)
            h = trunk_fn(x, cur_embed_w, x_ng)
            y_flat = y.reshape(-1)
            if w1_mtp > 0.0 or w2_mtp > 0.0 or w_pref > 0.0:
                y1 = F.pad(y[:, 1:], (0, 1), value=-1).reshape(-1) if w1_mtp > 0.0 else None
                y2 = F.pad(y[:, 2:], (0, 2), value=-1).reshape(-1) if w2_mtp > 0.0 else None
                yp = prefix_table[y_flat] if w_pref > 0.0 else None
                loss = ChunkedSoftcapLinearCE.apply(
                    h.reshape(-1, h.size(-1)), model.lm_head, y_flat, cfg.softcap, cfg.ce_chunk_size,
                    y1, y2, yp, w1_mtp, w2_mtp, w_pref,
                )
            else:
                loss = ChunkedSoftcapLinearCE.apply(
                    h.reshape(-1, h.size(-1)), model.lm_head, y_flat, cfg.softcap, cfg.ce_chunk_size
                )
            (loss * cur_inv_ga).backward()
            loss_accum_gpu.add_(loss.detach())

        # AdamW-only gradient norm clipping so Muon/ANVIL runs unchoked; optionally step large embed/head Adam every 2 steps
        step_adam_emb = (not args.adam_every_2) or (cur_ga < 2) or (step % 2 == 1) or (step == args.steps - 1) or (is_tied and step + 1 == untie_step)
        if args.grad_clip > 0.0:
            clip_list = adam_clip_params if step_adam_emb else scalar_params
            torch.nn.utils.clip_grad_norm_(clip_list, args.grad_clip)
        opt_muon.step()
        opt_adam_scalar.step()
        opt_muon.zero_grad(set_to_none=True)
        opt_adam_scalar.zero_grad(set_to_none=True)
        if step_adam_emb:
            opt_adam_emb.step()
            opt_adam_emb.zero_grad(set_to_none=True)
            if opt_ngram is not None:
                opt_ngram.step()
                opt_ngram.zero_grad(set_to_none=True)
        steps_done = step + 1
        tokens_seen += train_loader.batch_size * train_loader.seq_len * cur_ga

        if args.ema and steps_done >= ema_start_step and steps_done % 4 == 0:
            with torch.no_grad():
                if ema_state is None:
                    ema_state = {n: p.detach().float().clone() for n, p in model.named_parameters() if "ngram_embed" not in n}
                    ema_count = 1
                else:
                    ema_count += 1
                    rate = 2.0 / (ema_count + 1.0)
                    for n, p in model.named_parameters():
                        if n in ema_state:
                            ema_state[n].lerp_(p.detach().float(), rate)

        is_log = (steps_done % args.log_every == 0) or (step == 0) or (steps_done == args.steps)
        is_val = (args.val_every > 0 and steps_done % args.val_every == 0 and steps_done != args.steps)

        if is_log or is_val:
            torch.cuda.synchronize()
            now = time.perf_counter()
            train_time_s += now - t_seg_start
            last_train_loss = (loss_accum_gpu * cur_inv_ga).item()
            if not math.isfinite(last_train_loss):
                raise RuntimeError(f"Non-finite train_loss={last_train_loss} at step {steps_done}; aborting.")
            if is_log:
                ms_per_step = 1000.0 * train_time_s / steps_done
                tok_per_s = tokens_seen / train_time_s
                print(f"step {steps_done:4d}/{args.steps} (ga={cur_ga}, {tokens_seen/1e6:5.2f}M tok) | "
                      f"train_loss {last_train_loss:.4f} | train_time {train_time_s:7.2f}s | "
                      f"{ms_per_step:7.1f} ms/step | {tok_per_s:8,.0f} tok/s")
            if is_val:
                t_val0 = time.perf_counter()
                vl, _ = evaluate(model, trunk_fn, val_loader, cfg.ce_chunk_size, cur_embed_w)
                torch.cuda.synchronize()
                val_dt = time.perf_counter() - t_val0
                total_val_time_s += val_dt
                final_val_loss = vl
                print(f"  [val @ step {steps_done}] val_loss={vl:.4f} | pure_train_time={train_time_s:.2f}s (eval {val_dt:.2f}s)")
                if args.save_ckpt:
                    os.makedirs(os.path.dirname(args.save_ckpt) or ".", exist_ok=True)
                    tmp_p = args.save_ckpt + ".tmp"
                    torch.save({"step": steps_done, "tokens_seen": tokens_seen, "val_loss": vl,
                                "yarn_applied": yarn_applied, "is_tied": is_tied,
                                "model": model.state_dict()}, tmp_p)
                    os.replace(tmp_p, args.save_ckpt)
                if args.target_val_loss > 0.0 and vl <= args.target_val_loss:
                    print(f"  >>> REACHED TARGET val_loss <= {args.target_val_loss:.4f} at step {steps_done} in {train_time_s:.2f}s!")
                    t_seg_start = time.perf_counter()
                    break
            t_seg_start = time.perf_counter()

    torch.cuda.synchronize()
    train_time_s += time.perf_counter() - t_seg_start
    gc.enable()

    # Final validation if we didn't just evaluate on the last step
    final_val_loss_canon = float("nan")
    if not (args.target_val_loss > 0.0 and final_val_loss <= args.target_val_loss):
        if args.ema and ema_state is not None:
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if n not in ema_state:
                        continue
                    pf = p.detach().float()
                    blended = torch.lerp(pf, ema_state[n], args.ema_blend)
                    if p.ndim >= 2 and "ve_lambdas" not in n:
                        norm_before = pf.norm()
                        norm_after = blended.norm()
                        if norm_after > 0:
                            blended.mul_(norm_before / norm_after)
                    p.copy_(blended.to(p.dtype))
        final_embed_w = model.lm_head if is_tied else model.embed.weight
        canon_mask = None
        if args.canon_mask:
            t_cm0 = time.perf_counter()
            canon_mask = torch.from_numpy(build_canonical_mask(cfg.vocab_size)).to(device)
            print(f"Built canonical BPE mask ({canon_mask.shape}) in {time.perf_counter() - t_cm0:.2f}s")
        t_val0 = time.perf_counter()
        final_val_loss, final_val_loss_canon = evaluate(
            model, trunk_fn, val_loader, cfg.ce_chunk_size, final_embed_w, canon_mask=canon_mask
        )
        torch.cuda.synchronize()
        total_val_time_s += time.perf_counter() - t_val0
        if args.save_ckpt:
            os.makedirs(os.path.dirname(args.save_ckpt) or ".", exist_ok=True)
            tmp_p = args.save_ckpt + ".tmp"
            torch.save({"step": steps_done, "tokens_seen": tokens_seen, "val_loss": final_val_loss,
                        "val_loss_canon": final_val_loss_canon, "yarn_applied": yarn_applied,
                        "is_tied": is_tied, "ema_applied": args.ema and ema_state is not None,
                        "model": model.state_dict()}, tmp_p)
            os.replace(tmp_p, args.save_ckpt)

    total_wall_s = time.perf_counter() - t_wall_start
    peak_mem_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
    avg_step_ms = 1000.0 * train_time_s / max(steps_done, 1)
    avg_tok_s = tokens_seen / max(train_time_s, 1e-6)

    print("=== SUMMARY ===")
    print(f"run_name={args.run_name} | steps_done={steps_done} | tokens_seen={tokens_seen:,} | "
          f"final_val_loss={final_val_loss:.4f} | final_val_loss_canon={final_val_loss_canon:.4f} | last_train_loss={last_train_loss:.4f}")
    print(f"train_time_s={train_time_s:.2f} | compile_warmup_s={compile_warmup_s:.2f} | "
          f"val_time_s={total_val_time_s:.2f} | total_wall_s={total_wall_s:.2f}")
    print(f"step_time_ms={avg_step_ms:.1f} | tokens_per_sec={avg_tok_s:,.0f} | peak_mem_gib={peak_mem_gib:.2f}")


if __name__ == "__main__":
    main()
