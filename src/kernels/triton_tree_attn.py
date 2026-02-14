"""
Triton tree attention kernel for speculative decoding verification.

This kernel computes attention over tree-structured candidate tokens, supporting
non-causal attention masks required by the tree structure. It combines prefix
attention (KV cache up to the prompt) with tree attention (candidate tokens)
using sigmoid-weighted log-sum-exp merging.

Features:
- GQA (Grouped Query Attention) support
- Online softmax for numerical stability
- Auto-tuned block sizes for different GPU architectures (SM80, SM86)
- Returns log-sum-exp normalizers for prefix attention merging

Reference: LongSpec (https://arxiv.org/abs/2502.17421)
"""

import math
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

__all__ = ["attention"]


def maybe_contiguous(x: torch.Tensor) -> torch.Tensor:
    """Ensure inner-most dimension is contiguous for LDGSTS usage."""
    return x.contiguous() if x.stride(-1) != 1 else x


def rounded_multiple(a: int, b: int) -> int:
    """Round up `a` to the nearest multiple of `b`."""
    return (a + b - 1) // b * b


def attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tree_mask: torch.Tensor,
    sm_scale: Optional[float] = None,
    return_log_normalizer: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute tree-structured attention with optional log-normalizer output.

    This function computes attention where the mask is defined by a tree structure
    rather than the standard causal mask. This enables parallel verification of
    multiple candidate token paths in speculative decoding.

    Args:
        q: Query tensor of shape (B, H, M, D).
        k: Key tensor of shape (B, Hk, N, D).
        v: Value tensor of shape (B, Hv, N, D).
        tree_mask: Boolean/float attention mask of shape (B, M, N).
            Non-zero entries indicate positions that can attend to each other.
        sm_scale: Softmax scale factor. Defaults to 1/sqrt(D).
        return_log_normalizer: If True, returns (output, log_normalizer) tuple.
            The log normalizer is used for merging with prefix attention.

    Returns:
        If return_log_normalizer is True:
            Tuple of (output, log_normalizer) where output has shape (B, H, M, D)
            and log_normalizer has shape (B, H, M).
        Otherwise:
            Output tensor of shape (B, H, M, D).
    """
    Dq, Dk, Dv = q.shape[-1], k.shape[-1], v.shape[-1]
    assert Dq == Dk == Dv, "feature size of q, k, v should be equal"
    assert Dk in {16, 32, 64, 128}

    B, H, M, D = q.shape
    N = k.shape[2]
    Hk, Hv = k.shape[1], v.shape[1]
    assert Hk == Hv, "num of heads in k and v should be equal"
    assert H % Hk == 0, "number of heads in q must be a multiple of that in k & v"
    num_groups = H // Hk

    P_SEQ = N - M
    larger_m = M > N

    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(D)

    q, k, v = maybe_contiguous(q), maybe_contiguous(k), maybe_contiguous(v)

    device = torch.cuda.device_of(q)

    with torch.cuda.device(device):
        seed, offset = 0, 0

        config = get_fwd_config(B, H, M, N, D, causal=True)
        BLOCK_M, BLOCK_N, num_stages, num_warps = config

        divisible_m = M % BLOCK_M == 0
        divisible_n = N % BLOCK_N == 0
        grid = (triton.cdiv(M, BLOCK_M), H, B)
        o = torch.empty_like(q)
        L = torch.empty((B, H, M), device=q.device, dtype=torch.float32)
        _fwd_kernel[grid](
            q, k, v, tree_mask, sm_scale,
            seed, offset,
            L, o,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            tree_mask.stride(0), tree_mask.stride(1), tree_mask.stride(2),
            o.stride(0), o.stride(1), o.stride(2), o.stride(3),
            B, H, M, N, P_SEQ, num_groups,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_DMODEL=D, LARGER_M=larger_m,
            DIVISIBLE_M=divisible_m, DIVISIBLE_N=divisible_n,
            num_warps=num_warps, num_stages=num_stages,
        )

    if return_log_normalizer:
        return (o, L)
    return o


def get_fwd_config(
    B: int, H: int, M: int, N: int, D: int, causal: bool
) -> Tuple[int, int, int, int]:
    """
    Select optimal kernel configuration based on GPU architecture.

    Returns:
        Tuple of (BLOCK_M, BLOCK_N, num_stages, num_warps).
    """
    if torch.cuda.get_device_capability() == (8, 0):
        if not causal:
            if D <= 64:
                BLOCK_M, BLOCK_N, num_stages, num_warps = 128, 64, 3, 4
            else:
                if M <= 1024:
                    BLOCK_M, BLOCK_N, num_stages, num_warps = 128, 32, 3, 4
                else:
                    BLOCK_M, BLOCK_N, num_stages, num_warps = 128, 128, 3, 8
        else:
            if D <= 64:
                BLOCK_M, BLOCK_N, num_stages, num_warps = 128, 64, 4, 4
            else:
                if M <= 1024:
                    BLOCK_M, BLOCK_N, num_stages, num_warps = 128, 32, 2, 4
                else:
                    BLOCK_M, BLOCK_N, num_stages, num_warps = 128, 128, 3, 8
    elif torch.cuda.get_device_capability() == (8, 6):
        if not causal:
            if D <= 64:
                BLOCK_M, BLOCK_N, num_stages, num_warps = 128, 64, 3, 4
            else:
                BLOCK_M, BLOCK_N, num_stages, num_warps = 128, 32, 2, 4
        else:
            if D <= 64:
                BLOCK_M, BLOCK_N, num_stages, num_warps = 64, 64, 3, 4
            else:
                BLOCK_M, BLOCK_N, num_stages, num_warps = 128, 32, 2, 4
    else:
        BLOCK_M, BLOCK_N, num_stages, num_warps = 32, 32, 1, 4
    return (BLOCK_M, BLOCK_N, num_stages, num_warps)


@triton.jit
def _fwd_kernel(
    Q, K, V, MASK, sm_scale,
    seed,
    offset,
    L, O,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vn, stride_vk,
    stride_maskz, stride_maskm, stride_maskn,
    stride_oz, stride_oh, stride_om, stride_ok,
    Z, H, M, N, P_SEQ,
    num_groups,
    BLOCK_M: tl.constexpr, BLOCK_DMODEL: tl.constexpr, BLOCK_N: tl.constexpr,
    LARGER_M: tl.constexpr,
    DIVISIBLE_M: tl.constexpr, DIVISIBLE_N: tl.constexpr,
):
    """Triton JIT kernel for tree-structured attention forward pass."""
    input_dtype = Q.dtype.element_ty
    start_m = tl.program_id(0)
    off_h = tl.program_id(1)
    off_z = tl.program_id(2)

    # Scale by log_2(e) and use 2^x instead of exp for better CSE/LICM
    log2e: tl.constexpr = 1.4426950408889634
    qk_scale = sm_scale * log2e

    # Offset pointers for (batch, head) with GQA support
    off_hk = off_h // num_groups
    Q += off_z * stride_qz + off_h * stride_qh
    K += off_z * stride_kz + off_hk * stride_kh
    V += off_z * stride_vz + off_hk * stride_vh
    O += off_z * stride_oz + off_h * stride_oh
    MASK += off_z * stride_maskz
    L += (off_z * H + off_h) * M

    offs_m_base = tl.arange(0, BLOCK_M)
    offs_m = start_m * BLOCK_M + offs_m_base
    offs_n_base = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_DMODEL)

    # Initialize pointers to value-like data
    q_ptrs = Q + (offs_m[:, None] * stride_qm + offs_k[None, :] * stride_qk)
    o_ptrs = O + (offs_m[:, None] * stride_om + offs_k[None, :] * stride_ok)
    l_ptrs = L + offs_m

    # Initialize accumulators (fp32)
    m_i = tl.full([BLOCK_M], value=-float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_DMODEL], dtype=tl.float32)

    # Load q
    if DIVISIBLE_M:
        q = tl.load(q_ptrs, cache_modifier=".cg")
    else:
        mask_m = offs_m < M
        q = tl.load(q_ptrs, mask=mask_m[:, None], cache_modifier=".cg")

    # Dot I trick: place q in registers to save shared memory
    if BLOCK_DMODEL < 128:
        I = tl.where(
            offs_k[:, None] == offs_k,
            tl.full((BLOCK_DMODEL, BLOCK_DMODEL), 1.0, dtype=input_dtype),
            tl.full((BLOCK_DMODEL, BLOCK_DMODEL), 0.0, dtype=input_dtype),
        )
        q = tl.dot(q, I).to(input_dtype)

    hi = tl.minimum(N, P_SEQ + (start_m + 1) * BLOCK_M)
    if LARGER_M:
        hi = tl.maximum(0, hi)

    # Main loop over k, v blocks
    offs_n_init = offs_n_base
    k_ptrs = K + (offs_k[:, None] * stride_vk + offs_n_init[None, :] * stride_vn)
    v_ptrs = V + (offs_n_init[:, None] * stride_kn + offs_k[None, :] * stride_kk)
    mask_ptrs = MASK + (offs_m[:, None] * stride_maskm + offs_n_init[None, :] * stride_maskn)
    for start_n in range(0, hi, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        offs_n = start_n + offs_n_base

        # Load k, v, and tree mask
        if DIVISIBLE_N:
            k = tl.load(k_ptrs, cache_modifier=".cg")
            v = tl.load(v_ptrs, cache_modifier=".cg")
            tree_mask = tl.load(mask_ptrs, cache_modifier=".cg")
        else:
            mask_n = offs_n < N
            k = tl.load(k_ptrs, mask=mask_n[None, :], cache_modifier=".cg")
            v = tl.load(v_ptrs, mask=mask_n[:, None], cache_modifier=".cg")
            tree_mask = tl.load(mask_ptrs, mask=(mask_m[:, None] | mask_n[None, :]), cache_modifier=".cg")

        # Compute qk scores with tree mask
        s = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        s += tl.dot(q, k)
        tree_mask = tl.where(tree_mask, 0, float("-inf"))
        s += tree_mask
        if not DIVISIBLE_N:
            s = tl.where(mask_n[None, :], s, float("-inf"))
        causal_mask = (P_SEQ + offs_m[:, None]) >= offs_n[None, :]
        s = tl.where(causal_mask, s, float("-inf"))

        # Online softmax update
        m_i_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.math.exp2((m_i - m_i_new) * qk_scale)
        p = tl.math.exp2(s * qk_scale - m_i_new[:, None] * qk_scale)

        p_sum = tl.sum(p, 1)

        # Scale and update accumulator
        acc *= alpha[:, None]
        acc += tl.dot(p.to(input_dtype), v)

        # Update running max and sum
        l_i = l_i * alpha + p_sum
        m_i = m_i_new

        # Advance pointers
        k_ptrs += BLOCK_N * stride_kn
        v_ptrs += BLOCK_N * stride_vn
        mask_ptrs += BLOCK_N * stride_maskn

    # Write back output and log-normalizer
    if LARGER_M:
        is_empty_line = (offs_m + P_SEQ) < 0
        acc = tl.where(is_empty_line[:, None], 0.0, acc * (1.0 / l_i[:, None]))
        l = tl.where(is_empty_line, float("-inf"), m_i * sm_scale + tl.log(l_i))
    else:
        acc = acc * (1.0 / l_i[:, None])
        l = m_i * sm_scale + tl.log(l_i)

    if DIVISIBLE_M:
        tl.store(l_ptrs, l, cache_modifier=".cg")
        tl.store(o_ptrs, acc.to(input_dtype), cache_modifier=".cg")
    else:
        tl.store(l_ptrs, l, mask=mask_m, cache_modifier=".cg")
        tl.store(o_ptrs, acc.to(input_dtype), mask=mask_m[:, None], cache_modifier=".cg")
