"""
Attention Residuals (AttnRes) - Kimi/Moonshot AI

Replaces standard residual connections h_l = h_{l-1} + f_l(RMSNorm(h_{l-1}))
with softmax attention over depth for dynamic weighting:

  V = stack(blocks)           # [N, B, T, D]
  K = RMSNorm(V)              # per-block normalize
  scores = einsum(w, K)       # [N, B, T] — w is [D] learned query
  alpha = softmax(scores, 0)  # over block dim
  h = einsum(alpha, V)        # [B, T, D] — weighted sum

Solves PreNorm dilution: deep layer contributions being diluted.
Paper: https://arxiv.org/abs/2603.15031

Triton optimizations:
1. Single kernel fuses RMSNorm + dot + softmax + weighted sum
2. Each program handles one (batch, token) position
3. N is small (≤16 blocks), scores fit in registers
"""

import torch
import triton
import triton.language as tl
import vtc

from liger_kernel.ops.utils import ensure_contiguous
from liger_kernel.ops.utils import torch_to_triton_dtype

# ============================================================================
# Forward Kernel
# ============================================================================


@triton.jit
def _attn_res_fwd_kernel(
    V_ptr,  # [N, B*T, D] stacked block values
    W_query_ptr,  # [D] learned pseudo-query
    W_norm_ptr,  # [D] RMSNorm weight for keys
    Out_ptr,  # [B*T, D] output
    Alpha_ptr,  # [B*T, N] attention weights (saved for bwd)
    RSTD_ptr,  # [B*T, N] rstd per (token, block)
    n_blocks: tl.constexpr,  # N
    n_tokens,  # B*T
    D,  # hidden dim
    eps: tl.constexpr,
    BLOCK_D: tl.constexpr,
    MAX_BLOCKS: tl.constexpr,
    NORM_DTYPE: tl.constexpr = None,
):
    """Forward: one program per token position."""
    tok = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    d_mask = cols < D

    # Load shared vectors
    w_query = tl.load(W_query_ptr + cols, mask=d_mask, other=0.0).to(tl.float32)
    w_norm = tl.load(W_norm_ptr + cols, mask=d_mask, other=0.0)
    if NORM_DTYPE is not None:
        # The shared FP32 gradient storage must not promote key formation.
        w_norm = w_norm.to(NORM_DTYPE)

    # Pass 1: compute scores = dot(w_query, RMSNorm(v_i)) for each block
    # scores[i] is stored at register position i via tl.where (workaround for
    # Triton lacking true scalar indexing into a register-held vector; the
    # tl.where pattern compiles to a predicated move and keeps everything in
    # registers without spilling to global memory).
    scores = tl.zeros((MAX_BLOCKS,), dtype=tl.float32) + float("-inf")
    score_max = tl.full((), float("-inf"), dtype=tl.float32)

    for i in tl.static_range(0, MAX_BLOCKS):
        if i < n_blocks:
            v_off = (i * n_tokens + tok) * D
            v = tl.load(V_ptr + v_off + cols, mask=d_mask, other=0.0).to(tl.float32)

            # RMSNorm: k = v * rstd * w_norm
            ms = tl.sum(v * v, axis=0) / D
            rstd = tl.rsqrt(ms + eps)
            # Alpha/RSTD layout: [B*T, N] — contiguous along N for each token
            tl.store(RSTD_ptr + tok * n_blocks + i, rstd)

            k = (v * rstd).to(w_norm.dtype) * w_norm

            # score = dot(w_query, k)
            sc = tl.sum(w_query * k.to(tl.float32), axis=0)
            scores = tl.where(tl.arange(0, MAX_BLOCKS) == i, sc, scores)
            score_max = tl.maximum(score_max, sc)

    # Softmax over blocks
    exp_scores = tl.where(
        tl.arange(0, MAX_BLOCKS) < n_blocks,
        tl.exp(scores - score_max),
        0.0,
    )
    sum_exp = tl.sum(exp_scores, axis=0)
    alpha = exp_scores / sum_exp  # [MAX_BLOCKS]

    # Store alpha for backward — layout [B*T, N], contiguous along N
    for i in tl.static_range(0, MAX_BLOCKS):
        if i < n_blocks:
            a_i = tl.sum(tl.where(tl.arange(0, MAX_BLOCKS) == i, alpha, 0.0))
            tl.store(Alpha_ptr + tok * n_blocks + i, a_i)

    # Pass 2: weighted sum h = sum(alpha_i * v_i)
    h = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for i in tl.static_range(0, MAX_BLOCKS):
        if i < n_blocks:
            v_off = (i * n_tokens + tok) * D
            v = tl.load(V_ptr + v_off + cols, mask=d_mask, other=0.0).to(tl.float32)
            a_i = tl.sum(tl.where(tl.arange(0, MAX_BLOCKS) == i, alpha, 0.0))
            h += a_i * v

    # tl.store handles implicit dtype conversion
    tl.store(Out_ptr + tok * D + cols, h, mask=d_mask)


_attn_res_vjp = vtc.autodiff(
    _attn_res_fwd_kernel, fast_math=True, zeroed_grad_args=("V_ptr",), saved_output_args=("Alpha_ptr", "RSTD_ptr")
)


# ============================================================================
# Python wrappers
# ============================================================================


def _next_pow2(n):
    return triton.next_power_of_2(n)


def _get_max_blocks(n_blocks):
    """Round n_blocks up to a power-of-two constexpr.

    MAX_BLOCKS is the static trip count of the `tl.static_range(0, MAX_BLOCKS)`
    loops and the width of the register-held `scores`/`alpha` vectors, so it must
    be >= n_blocks or the trailing blocks are silently skipped. It also has to be
    a power of two for `tl.arange(0, MAX_BLOCKS)`.
    """
    return max(4, _next_pow2(n_blocks))


def attn_res_forward(blocks, w_query, w_norm, eps=1e-6):
    """
    Args:
        blocks: list of N tensors [B, T, D] or stacked [N, B, T, D]
        w_query: [D] learned pseudo-query
        w_norm: [D] RMSNorm weight for keys
    Returns:
        h: [B, T, D] weighted output
        V: [N, B*T, D] stacked (saved for bwd)
        alpha: [B*T, N] attention weights
        rstd: [B*T, N] per-token rstd
    """
    if isinstance(blocks, (list, tuple)):
        V = torch.stack(blocks)  # [N, B, T, D]
    else:
        V = blocks
    orig_shape = V.shape  # [N, B, T, D] or [N, B*T, D]
    N = V.shape[0]
    D = V.shape[-1]

    # Flatten to [N, B*T, D]
    V_3d = V.reshape(N, -1, D).contiguous()
    n_tokens = V_3d.shape[1]

    w_query = w_query.contiguous()
    w_norm = w_norm.contiguous()

    Out = torch.empty(n_tokens, D, device=V.device, dtype=V.dtype)
    # Layout [B*T, N] for coalesced access per token
    Alpha = torch.empty(n_tokens, N, device=V.device, dtype=torch.float32)
    RSTD = torch.empty(n_tokens, N, device=V.device, dtype=torch.float32)

    BLOCK_D = _next_pow2(D)
    MAX_BLOCKS = _get_max_blocks(N)
    nw = 4
    if BLOCK_D >= 2048:
        nw = 8
    if BLOCK_D >= 8192:
        nw = 16

    _attn_res_fwd_kernel[(n_tokens,)](
        V_3d,
        w_query,
        w_norm,
        Out,
        Alpha,
        RSTD,
        N,
        n_tokens,
        D,
        eps,
        BLOCK_D=BLOCK_D,
        MAX_BLOCKS=MAX_BLOCKS,
        NORM_DTYPE=None,
        num_warps=nw,
    )

    # Reshape output to match input spatial dims
    out_shape = list(orig_shape[1:])  # [B, T, D] or [B*T, D]
    return Out.view(out_shape), V_3d, Alpha, RSTD


def attn_res_backward(dh, V_3d, w_query, w_norm, Alpha, RSTD, eps=1e-6):
    """
    Returns: dV [N, B*T, D], dW_query [D], dW_norm [D]
    """
    dh = dh.contiguous()
    N, n_tokens, D = V_3d.shape
    dh_2d = dh.reshape(n_tokens, D)

    dV = torch.zeros_like(V_3d)
    dW_query = torch.zeros(D, dtype=torch.float32, device=dh.device)
    dW_norm = torch.zeros(D, dtype=torch.float32, device=dh.device)

    BLOCK_D = _next_pow2(D)
    MAX_BLOCKS = _get_max_blocks(N)
    nw = 4
    if BLOCK_D >= 2048:
        nw = 8
    if BLOCK_D >= 8192:
        nw = 16

    _attn_res_vjp[(n_tokens,)](
        vtc.Duplicated(V_3d, dV),
        vtc.Duplicated(w_query.float(), dW_query),
        vtc.Duplicated(w_norm.float(), dW_norm),
        vtc.DuplicatedNoNeed.from_seed(dh_2d),
        vtc.Const(Alpha),
        vtc.Const(RSTD),
        N,
        n_tokens,
        D,
        eps,
        BLOCK_D=BLOCK_D,
        NORM_DTYPE=torch_to_triton_dtype[w_norm.dtype],
        MAX_BLOCKS=MAX_BLOCKS,
        num_warps=nw,
    )

    return dV, dW_query.to(w_query.dtype), dW_norm.to(w_norm.dtype)


# ============================================================================
# PyTorch Autograd Function
# ============================================================================


class LigerAttnResFunction(torch.autograd.Function):
    @staticmethod
    @ensure_contiguous
    def forward(ctx, V_stacked, w_query, w_norm, eps):
        ctx.orig_shape = V_stacked.shape  # [N, B, T, D] or [N, B*T, D]
        h, V_3d, Alpha, RSTD = attn_res_forward(V_stacked, w_query, w_norm, eps)
        ctx.save_for_backward(V_3d, w_query, w_norm, Alpha, RSTD)
        ctx.eps = eps
        return h

    @staticmethod
    @ensure_contiguous
    def backward(ctx, dh):
        V_3d, w_query, w_norm, Alpha, RSTD = ctx.saved_tensors
        dV, dW_query, dW_norm = attn_res_backward(dh, V_3d, w_query, w_norm, Alpha, RSTD, ctx.eps)
        # Reshape dV back to original input shape
        dV = dV.view(ctx.orig_shape)
        return dV, dW_query, dW_norm, None
