import math

from typing import Any
from typing import Optional
from typing import Tuple
from typing import Union

import torch
import triton
import triton.language as tl
import vtc

from liger_kernel.ops.utils import ensure_contiguous


def _post_res_default_meta(c: int) -> Tuple[int, int, int, int]:
    """
    Returns default (block_n, block_c, num_warps, num_stages) for post_res kernels.
    Tuned for different hidden dimensions on NVIDIA GPUs.
    """
    if c >= 4096:
        return 32, 128, 8, 3  # (block_n, block_c, num_warps, num_stages)
    if c >= 2048:
        return 32, 128, 4, 2
    if c >= 1024:
        return 32, 64, 4, 2
    return 32, 64, 2, 2


def _post_res_meta(
    c: int,
    block_n: Optional[int],
    block_c: Optional[int],
    num_warps: Optional[int],
    num_stages: Optional[int],
) -> Tuple[int, int, int, int]:
    bn, bc, nw, ns = _post_res_default_meta(c)
    return (
        bn if block_n is None else int(block_n),
        bc if block_c is None else int(block_c),
        nw if num_warps is None else int(num_warps),
        ns if num_stages is None else int(num_stages),
    )


# -------------------------------------------------------------------------------------------------
# (1) Coefficients: fused matmul + RMS scalar (Eq. 14–15)
#   mix = (x @ phi) * rsqrt(mean(x^2) + eps)
#
# We provide two paths:
#   - TC path: x BF16/FP16 and phi BF16/FP16 (Tensor Cores)
#   - TF32-ish path: x cast to FP32 and phi FP32 (relies on Triton/arch for TF32)
# -------------------------------------------------------------------------------------------------


@triton.jit
def _mhc_mm_norm_fwd_kernel(
    x_ptr,
    phi_ptr,
    mix_ptr,
    invr_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    M: tl.constexpr,
    stride_xn: tl.constexpr,
    stride_xk: tl.constexpr,
    stride_phik: tl.constexpr,
    stride_phim: tl.constexpr,
    stride_mn: tl.constexpr,
    stride_mm: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    CAST_FP32: tl.constexpr,
):
    pid_n = tl.program_id(0).to(tl.int64)
    pid_m = tl.program_id(1)

    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)

    acc = tl.zeros((BLOCK_N, BLOCK_M), tl.float32)
    sumsq = tl.zeros((BLOCK_N,), tl.float32)

    for k0 in tl.static_range(0, K, BLOCK_K):
        k_offs = k0 + tl.arange(0, BLOCK_K)

        x = tl.load(
            x_ptr + n_offs[:, None] * stride_xn + k_offs[None, :] * stride_xk,
            mask=(n_offs[:, None] < N) & (k_offs[None, :] < K),
            other=0.0,
        )
        if CAST_FP32:
            x = x.to(tl.float32)
            sumsq += tl.sum(x * x, axis=1)
        else:
            x_f = x.to(tl.float32)
            sumsq += tl.sum(x_f * x_f, axis=1)

        phi = tl.load(
            phi_ptr + k_offs[:, None] * stride_phik + m_offs[None, :] * stride_phim,
            mask=(k_offs[:, None] < K) & (m_offs[None, :] < M),
            other=0.0,
        )
        if CAST_FP32:
            phi = phi.to(tl.float32)
        else:
            # VTC accumulates dphi into an FP32 shadow across token tiles.
            phi = phi.to(x.dtype)

        acc += tl.dot(x, phi)

    invr = tl.rsqrt(sumsq / K + eps)
    out = acc * invr[:, None]

    tl.store(
        mix_ptr + n_offs[:, None] * stride_mn + m_offs[None, :] * stride_mm,
        out,
        mask=(n_offs[:, None] < N) & (m_offs[None, :] < M),
    )
    if pid_m == 0:
        tl.store(invr_ptr + n_offs, invr, mask=n_offs < N)


def mhc_mm_norm_fwd(
    x: torch.Tensor,
    phi: torch.Tensor,
    eps: float,
    *,
    out_mix: Optional[torch.Tensor] = None,
    out_invr: Optional[torch.Tensor] = None,
    block_n: int = 32,
    block_k: int = 256,
    block_m: int = 32,
    num_warps: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Fused (x @ phi) + invr = rsqrt(mean(x^2)+eps) and returns mix=(x@phi)*invr.

    Args:
        x: [N, K] contiguous
        phi: [K, M] contiguous
        eps: float
    Returns:
        mix: [N, M] float32
        invr: [N] float32
    """
    assert x.is_contiguous(), "x must be contiguous"
    assert phi.is_contiguous(), "phi must be contiguous"

    N, K = x.shape
    K2, M = phi.shape
    assert K2 == K, f"phi.shape[0] must match K: got {K2} vs {K}"

    if out_mix is None:
        out_mix = torch.empty((N, M), device=x.device, dtype=torch.float32)
    if out_invr is None:
        out_invr = torch.empty((N,), device=x.device, dtype=torch.float32)

    grid = (triton.cdiv(N, block_n), triton.cdiv(M, block_m))

    use_tc = (x.dtype == phi.dtype) and (x.dtype in (torch.float16, torch.bfloat16))

    _mhc_mm_norm_fwd_kernel[grid](
        x,
        phi,
        out_mix,
        out_invr,
        N=N,
        K=K,
        M=M,
        stride_xn=x.stride(0),
        stride_xk=x.stride(1),
        stride_phik=phi.stride(0),
        stride_phim=phi.stride(1),
        stride_mn=out_mix.stride(0),
        stride_mm=out_mix.stride(1),
        eps=eps,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        BLOCK_M=block_m,
        CAST_FP32=not use_tc,
        num_warps=num_warps,
    )
    return out_mix, out_invr


_mhc_mm_norm_vjp = vtc.autodiff(
    _mhc_mm_norm_fwd_kernel, fast_math=True, zeroed_grad_args=("x_ptr", "phi_ptr"), saved_output_args=("invr_ptr",)
)


def mhc_mm_norm_bwd(
    x: torch.Tensor,
    phi: torch.Tensor,
    mix: torch.Tensor,
    invr: torch.Tensor,
    grad_mix: torch.Tensor,
    *,
    eps: float = 1e-6,
    out_grad_x: Optional[torch.Tensor] = None,
    out_grad_phi: Optional[torch.Tensor] = None,
    block_n: int = 32,
    block_k: int = 256,
    block_m: int = 32,
    num_warps: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Triton backward for `mhc_mm_norm_fwd`.

    Returns:
        grad_x: [N, K] same dtype as x
        grad_phi: [K, M] FP32 (safe for atomic adds; cast on return if needed)

    Note:
        grad_phi is accumulated via atomic_add in FP32. For very large N
        (batch * sequence length > 1M), accumulated rounding errors may
        become noticeable. This is typically not an issue for standard
        training configurations.
    """
    assert (
        x.is_contiguous()
        and phi.is_contiguous()
        and mix.is_contiguous()
        and invr.is_contiguous()
        and grad_mix.is_contiguous()
    )

    N, K = x.shape
    K2, M = phi.shape
    assert K2 == K
    assert mix.shape == (N, M)
    assert grad_mix.shape == (N, M)
    assert invr.shape == (N,)

    if out_grad_x is None:
        out_grad_x = torch.zeros_like(x)
    else:
        out_grad_x.zero_()
    if out_grad_phi is None:
        out_grad_phi = torch.zeros_like(phi, dtype=torch.float32)
    else:
        out_grad_phi.zero_()

    use_tc = x.dtype == phi.dtype and x.dtype in (torch.float16, torch.bfloat16)
    grid = (triton.cdiv(N, block_n), triton.cdiv(M, block_m))
    _mhc_mm_norm_vjp[grid](
        vtc.Duplicated(x, out_grad_x),
        vtc.Duplicated(phi.float(), out_grad_phi),
        vtc.DuplicatedNoNeed.from_seed(grad_mix),
        vtc.Const(invr),
        N=N,
        K=K,
        M=M,
        stride_xn=x.stride(0),
        stride_xk=x.stride(1),
        stride_phik=phi.stride(0),
        stride_phim=phi.stride(1),
        stride_mn=grad_mix.stride(0),
        stride_mm=grad_mix.stride(1),
        eps=eps,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        BLOCK_M=block_m,
        CAST_FP32=not use_tc,
        num_warps=num_warps,
    )
    return out_grad_x, out_grad_phi.to(phi.dtype)


# -------------------------------------------------------------------------------------------------
# Sinkhorn-Knopp forward/backward for H_res (Eq. 19)
# -------------------------------------------------------------------------------------------------


@triton.jit
def _mhc_split_sinkhorn_fwd_kernel(
    mix_ptr,
    b_ptr,
    hpre_ptr,
    hpost_ptr,
    hres_ptr,
    hist_ptr,
    N: tl.constexpr,
    HC: tl.constexpr,
    M: tl.constexpr,
    stride_mn: tl.constexpr,
    stride_mm: tl.constexpr,
    stride_hp_n: tl.constexpr,
    stride_hp_h: tl.constexpr,
    stride_hq_n: tl.constexpr,
    stride_hq_h: tl.constexpr,
    stride_hr_n: tl.constexpr,
    stride_hr_i: tl.constexpr,
    stride_hr_j: tl.constexpr,
    stride_hn: tl.constexpr,
    stride_ht: tl.constexpr,
    stride_hi: tl.constexpr,
    stride_hj: tl.constexpr,
    alpha_pre_ptr,
    alpha_post_ptr,
    alpha_res_ptr,
    pre_eps: tl.constexpr,
    sinkhorn_eps: tl.constexpr,
    post_mult: tl.constexpr,
    TMAX: tl.constexpr,
    STORE_HIST: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid >= N:
        return

    # Load scalar alpha parameters from GPU memory (avoids CPU sync)
    alpha_pre = tl.load(alpha_pre_ptr).to(tl.float32)
    alpha_post = tl.load(alpha_post_ptr).to(tl.float32)
    alpha_res = tl.load(alpha_res_ptr).to(tl.float32)

    # --- Pre/post logits
    j = tl.arange(0, HC)
    mix_pre = tl.load(mix_ptr + pid * stride_mn + j * stride_mm).to(tl.float32)
    mix_post = tl.load(mix_ptr + pid * stride_mn + (HC + j) * stride_mm).to(tl.float32)

    b_pre = tl.load(b_ptr + j).to(tl.float32)
    b_post = tl.load(b_ptr + (HC + j)).to(tl.float32)

    pre_logits = mix_pre * alpha_pre + b_pre
    post_logits = mix_post * alpha_post + b_post

    pre = tl.sigmoid(pre_logits) + pre_eps
    post = tl.sigmoid(post_logits) * post_mult

    tl.store(hpre_ptr + pid * stride_hp_n + j * stride_hp_h, pre)
    tl.store(hpost_ptr + pid * stride_hq_n + j * stride_hq_h, post)

    # --- Residual logits matrix [HC, HC]
    rows = tl.arange(0, HC)[:, None]
    cols = tl.arange(0, HC)[None, :]
    flat = rows * HC + cols  # [HC,HC]

    mix_res = tl.load(mix_ptr + pid * stride_mn + (2 * HC + flat) * stride_mm).to(tl.float32)
    b_res = tl.load(b_ptr + (2 * HC + flat)).to(tl.float32)

    logits = mix_res * alpha_res + b_res

    # Sinkhorn: initial row-softmax (stable) then alternating row/col norms.
    row_max = tl.max(logits, axis=1)
    e = tl.exp(logits - row_max[:, None])
    row_sum = tl.sum(e, axis=1)
    mat = e / row_sum[:, None] + sinkhorn_eps

    col_sum = tl.sum(mat, axis=0)
    mat = mat / (col_sum[None, :] + sinkhorn_eps)

    if STORE_HIST:
        tl.store(
            hist_ptr + pid * stride_hn + 0 * stride_ht + rows * stride_hi + cols * stride_hj,
            mat,
        )

    for t in tl.static_range(0, TMAX - 1):
        row_sum = tl.sum(mat, axis=1)
        mat = mat / (row_sum[:, None] + sinkhorn_eps)
        col_sum = tl.sum(mat, axis=0)
        mat = mat / (col_sum[None, :] + sinkhorn_eps)
        if STORE_HIST:
            tl.store(
                hist_ptr + pid * stride_hn + (t + 1) * stride_ht + rows * stride_hi + cols * stride_hj,
                mat,
            )

    # Store h_res [N, HC, HC] (row-major: out, in)
    tl.store(hres_ptr + pid * stride_hr_n + rows * stride_hr_i + cols * stride_hr_j, mat)


_mhc_split_sinkhorn_vjp = vtc.autodiff(
    _mhc_split_sinkhorn_fwd_kernel,
    fast_math=True,
    zeroed_grad_args=("mix_ptr", "b_ptr", "alpha_pre_ptr", "alpha_post_ptr", "alpha_res_ptr"),
)


def mhc_split_sinkhorn_fwd(
    mix: torch.Tensor,
    b: torch.Tensor,
    alpha_pre: torch.Tensor,
    alpha_post: torch.Tensor,
    alpha_res: torch.Tensor,
    *,
    tmax: int,
    pre_eps: float,
    sinkhorn_eps: float,
    post_mult: float,
    out_hpre: Optional[torch.Tensor] = None,
    out_hpost: Optional[torch.Tensor] = None,
    out_hres: Optional[torch.Tensor] = None,
    out_hist: Optional[torch.Tensor] = None,
    return_hist: bool = False,
    num_warps: int = 1,
) -> Union[
    Tuple[torch.Tensor, torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
]:
    """
    Compute h_pre, h_post, h_res from `mix` (already normalized by RMS scalar).

    mix: [N, M] float32 where M = HC*HC + 2*HC
    b: [M] float32
    """
    assert mix.is_contiguous() and b.is_contiguous()

    N, M = mix.shape
    assert M == b.numel()
    # infer HC from M = HC*HC + 2*HC
    # Solve HC^2 + 2HC - M = 0
    HC = int((math.isqrt(4 + 4 * M) - 2) // 2)
    assert HC * HC + 2 * HC == M, f"Invalid M for mHC: M={M}"

    if out_hpre is None:
        out_hpre = torch.empty((N, HC), device=mix.device, dtype=torch.float32)
    if out_hpost is None:
        out_hpost = torch.empty((N, HC), device=mix.device, dtype=torch.float32)
    if out_hres is None:
        out_hres = torch.empty((N, HC, HC), device=mix.device, dtype=torch.float32)
    if return_hist:
        if out_hist is None:
            out_hist = torch.empty((N, tmax, HC, HC), device=mix.device, dtype=torch.float32)
    else:
        if out_hist is None:
            out_hist = torch.empty((1,), device=mix.device, dtype=torch.float32)

    grid = (N,)

    _mhc_split_sinkhorn_fwd_kernel[grid](
        mix,
        b,
        out_hpre,
        out_hpost,
        out_hres,
        out_hist,
        N=N,
        HC=HC,
        M=M,
        stride_mn=mix.stride(0),
        stride_mm=mix.stride(1),
        stride_hp_n=out_hpre.stride(0),
        stride_hp_h=out_hpre.stride(1),
        stride_hq_n=out_hpost.stride(0),
        stride_hq_h=out_hpost.stride(1),
        stride_hr_n=out_hres.stride(0),
        stride_hr_i=out_hres.stride(1),
        stride_hr_j=out_hres.stride(2),
        stride_hn=out_hist.stride(0) if out_hist.ndim > 1 else 0,
        stride_ht=out_hist.stride(1) if out_hist.ndim > 1 else 0,
        stride_hi=out_hist.stride(2) if out_hist.ndim > 1 else 0,
        stride_hj=out_hist.stride(3) if out_hist.ndim > 1 else 0,
        alpha_pre_ptr=alpha_pre.contiguous(),
        alpha_post_ptr=alpha_post.contiguous(),
        alpha_res_ptr=alpha_res.contiguous(),
        pre_eps=pre_eps,
        sinkhorn_eps=sinkhorn_eps,
        post_mult=post_mult,
        TMAX=tmax,
        STORE_HIST=return_hist,
        num_warps=num_warps,
    )
    if return_hist:
        return out_hpre, out_hpost, out_hres, out_hist
    return out_hpre, out_hpost, out_hres


def mhc_split_sinkhorn_bwd(
    mix, b, alpha_pre, alpha_post, alpha_res, gh_pre, gh_post, gh_res, *, pre_eps, sinkhorn_eps, post_mult, tmax
):
    n, m = mix.shape
    # Bias and scale gradients are shared across tokens. Accumulate them
    # in FP32, including when the surrounding projection is low precision.
    inputs = (mix, b, alpha_pre, alpha_post, alpha_res)
    gradients = [torch.zeros_like(x, dtype=torch.float32) for x in inputs]
    active = [vtc.Duplicated(x.float(), g) for x, g in zip(inputs, gradients)]
    seeds = [vtc.DuplicatedNoNeed.from_seed(x) for x in (gh_pre, gh_post, gh_res)]
    _mhc_split_sinkhorn_vjp[(n,)](
        active[0],
        active[1],
        *seeds,
        None,
        N=n,
        HC=gh_pre.shape[1],
        M=m,
        stride_mn=mix.stride(0),
        stride_mm=mix.stride(1),
        stride_hp_n=gh_pre.stride(0),
        stride_hp_h=gh_pre.stride(1),
        stride_hq_n=gh_post.stride(0),
        stride_hq_h=gh_post.stride(1),
        stride_hr_n=gh_res.stride(0),
        stride_hr_i=gh_res.stride(1),
        stride_hr_j=gh_res.stride(2),
        stride_hn=0,
        stride_ht=0,
        stride_hi=0,
        stride_hj=0,
        alpha_pre_ptr=active[2],
        alpha_post_ptr=active[3],
        alpha_res_ptr=active[4],
        pre_eps=pre_eps,
        sinkhorn_eps=sinkhorn_eps,
        post_mult=post_mult,
        TMAX=tmax,
        STORE_HIST=False,
        num_warps=1,
    )
    return tuple(g.to(x.dtype) for g, x in zip(gradients, inputs))


# -------------------------------------------------------------------------------------------------
# Apply kernels: mhc_pre and mhc_post_res (forward + backward)
# -------------------------------------------------------------------------------------------------


@triton.jit
def _mhc_pre_fwd_kernel(
    x_ptr,
    hpre_ptr,
    out_ptr,
    N: tl.constexpr,
    HC: tl.constexpr,
    C: tl.constexpr,
    stride_xn: tl.constexpr,
    stride_xh: tl.constexpr,
    stride_xc: tl.constexpr,
    stride_hn: tl.constexpr,
    stride_hh: tl.constexpr,
    stride_on: tl.constexpr,
    stride_oc: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_n = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1)

    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)

    acc = tl.zeros((BLOCK_N, BLOCK_C), tl.float32)
    for s in tl.static_range(0, HC):
        h_s = tl.load(
            hpre_ptr + n_offs * stride_hn + s * stride_hh,
            mask=(n_offs < N),
            other=0.0,
        ).to(tl.float32)
        xs = tl.load(
            x_ptr + n_offs[:, None] * stride_xn + s * stride_xh + c_offs[None, :] * stride_xc,
            mask=(n_offs[:, None] < N) & (c_offs[None, :] < C),
            other=0.0,
        ).to(tl.float32)
        acc += xs * h_s[:, None]

    tl.store(
        out_ptr + n_offs[:, None] * stride_on + c_offs[None, :] * stride_oc,
        acc,
        mask=(n_offs[:, None] < N) & (c_offs[None, :] < C),
    )


_mhc_pre_vjp = vtc.autodiff(_mhc_pre_fwd_kernel, fast_math=True, zeroed_grad_args=("x_ptr",))


def mhc_pre_fwd(
    x: torch.Tensor,
    h_pre: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    block_n: int = 32,
    block_c: int = 128,
    num_warps: int = 4,
) -> torch.Tensor:
    assert x.is_contiguous() and h_pre.is_contiguous()
    N, HC, C = x.shape
    assert h_pre.shape == (N, HC)

    if out is None:
        out = torch.empty((N, C), device=x.device, dtype=torch.float32)

    grid = (triton.cdiv(N, block_n), triton.cdiv(C, block_c))
    _mhc_pre_fwd_kernel[grid](
        x,
        h_pre,
        out,
        N=N,
        HC=HC,
        C=C,
        stride_xn=x.stride(0),
        stride_xh=x.stride(1),
        stride_xc=x.stride(2),
        stride_hn=h_pre.stride(0),
        stride_hh=h_pre.stride(1),
        stride_on=out.stride(0),
        stride_oc=out.stride(1),
        BLOCK_N=block_n,
        BLOCK_C=block_c,
        num_warps=num_warps,
    )
    return out


def mhc_pre_bwd(
    x: torch.Tensor,
    h_pre: torch.Tensor,
    grad_out: torch.Tensor,
    *,
    out_grad_x: Optional[torch.Tensor] = None,
    out_grad_h: Optional[torch.Tensor] = None,
    block_n: int = 32,
    block_c: int = 128,
    num_warps: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    assert x.is_contiguous() and h_pre.is_contiguous() and grad_out.is_contiguous()
    N, HC, C = x.shape
    assert grad_out.shape == (N, C)

    if out_grad_x is None:
        out_grad_x = torch.zeros_like(x, dtype=torch.float32)
    else:
        out_grad_x.zero_()
    if out_grad_h is None:
        out_grad_h = torch.zeros((N, HC), device=x.device, dtype=torch.float32)

    grid = (triton.cdiv(N, block_n), triton.cdiv(C, block_c))
    # The X gradient was assigned in the original backward.
    # Coefficient buffers accumulate across channel tiles and may be prefilled.
    _mhc_pre_vjp[grid](
        vtc.Duplicated(x.to(out_grad_x.dtype), out_grad_x),
        vtc.Duplicated(h_pre.to(out_grad_h.dtype), out_grad_h),
        vtc.DuplicatedNoNeed.from_seed(grad_out),
        N=N,
        HC=HC,
        C=C,
        stride_xn=x.stride(0),
        stride_xh=x.stride(1),
        stride_xc=x.stride(2),
        stride_hn=h_pre.stride(0),
        stride_hh=h_pre.stride(1),
        stride_on=grad_out.stride(0),
        stride_oc=grad_out.stride(1),
        BLOCK_N=block_n,
        BLOCK_C=block_c,
        num_warps=num_warps,
    )
    return out_grad_x, out_grad_h


@triton.jit
def _mhc_post_res_fwd_kernel(
    x_ptr,
    f_ptr,
    hpost_ptr,
    hres_ptr,
    out_ptr,
    N: tl.constexpr,
    HC: tl.constexpr,
    C: tl.constexpr,
    stride_xn: tl.constexpr,
    stride_xh: tl.constexpr,
    stride_xc: tl.constexpr,
    stride_fn: tl.constexpr,
    stride_fc: tl.constexpr,
    stride_hpn: tl.constexpr,
    stride_hph: tl.constexpr,
    stride_hrn: tl.constexpr,
    stride_hri: tl.constexpr,
    stride_hrj: tl.constexpr,
    stride_on: tl.constexpr,
    stride_oh: tl.constexpr,
    stride_oc: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_n = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1)

    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)

    f = tl.load(
        f_ptr + n_offs[:, None] * stride_fn + c_offs[None, :] * stride_fc,
        mask=(n_offs[:, None] < N) & (c_offs[None, :] < C),
        other=0.0,
    ).to(tl.float32)

    o2 = tl.arange(0, HC)[:, None]  # [HC,1]
    hpost = tl.load(
        hpost_ptr + n_offs[None, :] * stride_hpn + o2 * stride_hph,
        mask=(n_offs[None, :] < N),
        other=0.0,
    ).to(tl.float32)  # [HC, BN]

    acc = f[None, :, :] * hpost[:, :, None]  # [HC, BN, BC]

    # residual mixing: sum_i hres[o,i] * x_i
    for i in tl.static_range(0, HC):
        xs = tl.load(
            x_ptr + n_offs[:, None] * stride_xn + i * stride_xh + c_offs[None, :] * stride_xc,
            mask=(n_offs[:, None] < N) & (c_offs[None, :] < C),
            other=0.0,
        ).to(tl.float32)  # [BN, BC]
        w = tl.load(
            hres_ptr + n_offs[None, :] * stride_hrn + o2 * stride_hri + i * stride_hrj,
            mask=(n_offs[None, :] < N),
            other=0.0,
        ).to(tl.float32)  # [HC, BN]
        acc += xs[None, :, :] * w[:, :, None]

    o3 = tl.arange(0, HC)[:, None, None]
    n3 = n_offs[None, :, None]
    c3 = c_offs[None, None, :]
    tl.store(
        out_ptr + n3 * stride_on + o3 * stride_oh + c3 * stride_oc,
        acc,
        mask=(n3 < N) & (c3 < C),
    )


_mhc_post_res_vjp = vtc.autodiff(_mhc_post_res_fwd_kernel, fast_math=True, zeroed_grad_args=("x_ptr", "f_ptr"))


def mhc_post_res_fwd(
    x: torch.Tensor,
    f_out: torch.Tensor,
    h_post: torch.Tensor,
    h_res: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    block_n: Optional[int] = None,
    block_c: Optional[int] = None,
    num_warps: Optional[int] = None,
    num_stages: Optional[int] = None,
) -> torch.Tensor:
    assert x.is_contiguous() and f_out.is_contiguous() and h_post.is_contiguous() and h_res.is_contiguous()

    N, HC, C = x.shape
    assert f_out.shape == (N, C)
    assert h_post.shape == (N, HC)
    assert h_res.shape == (N, HC, HC)

    if out is None:
        out = torch.empty((N, HC, C), device=x.device, dtype=torch.float32)

    block_n, block_c, num_warps, num_stages = _post_res_meta(C, block_n, block_c, num_warps, num_stages)

    grid = (triton.cdiv(N, block_n), triton.cdiv(C, block_c))
    _mhc_post_res_fwd_kernel[grid](
        x,
        f_out,
        h_post,
        h_res,
        out,
        N=N,
        HC=HC,
        C=C,
        stride_xn=x.stride(0),
        stride_xh=x.stride(1),
        stride_xc=x.stride(2),
        stride_fn=f_out.stride(0),
        stride_fc=f_out.stride(1),
        stride_hpn=h_post.stride(0),
        stride_hph=h_post.stride(1),
        stride_hrn=h_res.stride(0),
        stride_hri=h_res.stride(1),
        stride_hrj=h_res.stride(2),
        stride_on=out.stride(0),
        stride_oh=out.stride(1),
        stride_oc=out.stride(2),
        BLOCK_N=block_n,
        BLOCK_C=block_c,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out


def mhc_post_res_bwd(
    x: torch.Tensor,
    f_out: torch.Tensor,
    h_post: torch.Tensor,
    h_res: torch.Tensor,
    grad_out: torch.Tensor,
    *,
    out_grad_x: Optional[torch.Tensor] = None,
    out_grad_f: Optional[torch.Tensor] = None,
    out_grad_hpost: Optional[torch.Tensor] = None,
    out_grad_hres: Optional[torch.Tensor] = None,
    block_n: Optional[int] = None,
    block_c: Optional[int] = None,
    num_warps: Optional[int] = None,
    num_stages: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    assert (
        x.is_contiguous()
        and f_out.is_contiguous()
        and h_post.is_contiguous()
        and h_res.is_contiguous()
        and grad_out.is_contiguous()
    )

    N, HC, C = x.shape
    assert grad_out.shape == (N, HC, C)

    if out_grad_x is None:
        out_grad_x = torch.zeros_like(x, dtype=torch.float32)
    else:
        out_grad_x.zero_()
    if out_grad_f is None:
        out_grad_f = torch.zeros_like(f_out, dtype=torch.float32)
    else:
        out_grad_f.zero_()
    if out_grad_hpost is None:
        out_grad_hpost = torch.zeros((N, HC), device=x.device, dtype=torch.float32)
    if out_grad_hres is None:
        out_grad_hres = torch.zeros((N, HC, HC), device=x.device, dtype=torch.float32)

    # The VJP keeps a full tile of all HC output seeds live while
    # reducing the residual matrix. Limit the reverse tile to 32 values
    # per thread for four streams, independent of the forward settings.
    if block_n is None and block_c is None and num_warps is None:
        block_c = min(256, triton.next_power_of_2(C))
        num_warps = 4
        block_n = min(32, max(1, 4096 // (HC * block_c)))
    block_n, block_c, num_warps, num_stages = _post_res_meta(C, block_n, block_c, num_warps, num_stages)

    grid = (triton.cdiv(N, block_n), triton.cdiv(C, block_c))
    # X and the branch output were assigned in the original backward.
    # Coefficient buffers accumulate across channel tiles and may be prefilled.
    _mhc_post_res_vjp[grid](
        vtc.Duplicated(x.to(out_grad_x.dtype), out_grad_x),
        vtc.Duplicated(f_out.to(out_grad_f.dtype), out_grad_f),
        vtc.Duplicated(h_post.to(out_grad_hpost.dtype), out_grad_hpost),
        vtc.Duplicated(h_res.to(out_grad_hres.dtype), out_grad_hres),
        vtc.DuplicatedNoNeed.from_seed(grad_out),
        N=N,
        HC=HC,
        C=C,
        stride_xn=x.stride(0),
        stride_xh=x.stride(1),
        stride_xc=x.stride(2),
        stride_fn=f_out.stride(0),
        stride_fc=f_out.stride(1),
        stride_hpn=h_post.stride(0),
        stride_hph=h_post.stride(1),
        stride_hrn=h_res.stride(0),
        stride_hri=h_res.stride(1),
        stride_hrj=h_res.stride(2),
        stride_on=grad_out.stride(0),
        stride_oh=grad_out.stride(1),
        stride_oc=grad_out.stride(2),
        BLOCK_N=block_n,
        BLOCK_C=block_c,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out_grad_x, out_grad_f, out_grad_hpost, out_grad_hres


def _flatten_tokens(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Size]:
    """
    Flattens leading dimensions so x becomes [N, HC, C].
    Returns (x_flat, x_shape) where x_shape is the original shape.
    """
    assert x.dim() >= 3, "x must be [..., HC, C]"
    return x.contiguous().view(-1, x.shape[-2], x.shape[-1]), x.shape


class LigerMHCCoeffsFunction(torch.autograd.Function):
    """
    Autograd function for mHC coefficient computation.

    VTC recomputes the Sinkhorn iterations from the projected logits.
    No per-iteration history is saved in the autograd context.
    """

    @staticmethod
    @ensure_contiguous
    def forward(  # type: ignore[override]
        ctx: Any,
        x: torch.Tensor,  # [..., HC, C] bf16/fp16 (or fp32 if allow_fp32)
        phi: torch.Tensor,  # [HC*C, M]
        b: torch.Tensor,  # [M]
        alpha_pre: torch.Tensor,  # scalar
        alpha_post: torch.Tensor,  # scalar
        alpha_res: torch.Tensor,  # scalar
        allow_fp32: bool,
        tmax: int,
        rms_eps: float,
        pre_eps: float,
        sinkhorn_eps: float,
        post_mult: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if allow_fp32:
            assert x.dtype in (
                torch.bfloat16,
                torch.float16,
                torch.float32,
            ), "x should be BF16/FP16/FP32 when allow_fp32=True"
        else:
            assert x.dtype in (torch.bfloat16, torch.float16), "x should be BF16/FP16 (set allow_fp32=True for FP32)"
        # Store original shape for restoring at the end
        x_shape = x.shape
        x_flat, _ = _flatten_tokens(x)
        N, HC, C = x_flat.shape
        K = HC * C
        x_mat = x_flat.view(-1, K)

        assert phi.dim() == 2 and phi.shape[0] == K, f"phi must be [HC*C, M], got {tuple(phi.shape)}"
        M = int(phi.shape[1])
        assert b.shape == (M,), f"b must be [M], got {tuple(b.shape)}"

        # (1) fused coeff matmul + norm
        mix, invr = mhc_mm_norm_fwd(x_mat, phi, eps=float(rms_eps))

        # (2) split + sigmoid + sinkhorn
        ctx.rms_eps = float(rms_eps)
        h_pre, h_post, h_res = mhc_split_sinkhorn_fwd(
            mix,
            b,
            alpha_pre,
            alpha_post,
            alpha_res,
            tmax=int(tmax),
            pre_eps=float(pre_eps),
            sinkhorn_eps=float(sinkhorn_eps),
            post_mult=float(post_mult),
        )
        ctx.save_for_backward(x_mat, phi, b, mix, invr, alpha_pre, alpha_post, alpha_res)
        ctx.meta = (x_shape, HC, int(tmax), float(pre_eps), float(sinkhorn_eps), float(post_mult))

        # Reshape to original leading dims
        outer = x_shape[:-2]
        return (
            h_pre.view(*outer, HC),
            h_post.view(*outer, HC),
            h_res.view(*outer, HC, HC),
        )

    @staticmethod
    @ensure_contiguous
    def backward(
        ctx: Any,
        grad_h_pre: torch.Tensor | None,
        grad_h_post: torch.Tensor | None,
        grad_h_res: torch.Tensor | None,
    ):
        x_shape, HC, tmax, pre_eps, sinkhorn_eps, post_mult = ctx.meta
        x_mat, phi, b, mix, invr, alpha_pre, alpha_post, alpha_res = ctx.saved_tensors

        N = x_mat.shape[0]
        M = mix.shape[1]
        assert M == HC * HC + 2 * HC

        need_pre = grad_h_pre is not None
        need_post = grad_h_post is not None
        need_res = grad_h_res is not None

        # flatten grads (None -> zeros)
        if need_pre:
            gh_pre = grad_h_pre.view(-1, HC).to(torch.float32)
        else:
            gh_pre = torch.zeros((N, HC), device=mix.device, dtype=torch.float32)
        if need_post:
            gh_post = grad_h_post.view(-1, HC).to(torch.float32)
        else:
            gh_post = torch.zeros((N, HC), device=mix.device, dtype=torch.float32)
        if need_res:
            gh_res = grad_h_res.view(-1, HC, HC).to(torch.float32)
        else:
            gh_res = torch.zeros((N, HC, HC), device=mix.device, dtype=torch.float32)

        grad_mix, grad_b, grad_alpha_pre, grad_alpha_post, grad_alpha_res = mhc_split_sinkhorn_bwd(
            mix,
            b,
            alpha_pre,
            alpha_post,
            alpha_res,
            gh_pre,
            gh_post,
            gh_res,
            pre_eps=pre_eps,
            sinkhorn_eps=sinkhorn_eps,
            post_mult=post_mult,
            tmax=tmax,
        )

        # --- Grad w.r.t x and phi via fused mm+norm backward
        grad_x_mat, grad_phi = mhc_mm_norm_bwd(
            x_mat,
            phi,
            mix,
            invr,
            grad_mix,
            eps=ctx.rms_eps,
        )

        # Reshape to original shape
        grad_x = grad_x_mat.view(x_shape)

        # Return grads for each forward input
        return (
            grad_x,  # x
            grad_phi,  # phi
            grad_b,  # b
            grad_alpha_pre,  # alpha_pre
            grad_alpha_post,  # alpha_post
            grad_alpha_res,  # alpha_res
            None,  # allow_fp32
            None,  # tmax
            None,  # rms_eps
            None,  # pre_eps
            None,  # sinkhorn_eps
            None,  # post_mult
        )


class LigerMHCPreFunction(torch.autograd.Function):
    @staticmethod
    @ensure_contiguous
    def forward(ctx: Any, x: torch.Tensor, h_pre: torch.Tensor) -> torch.Tensor:
        x_shape = x.shape
        x_flat, _ = _flatten_tokens(x)
        h_pre_flat = h_pre.view(-1, x_flat.shape[1]).to(torch.float32)
        out = mhc_pre_fwd(x_flat, h_pre_flat)  # [N,C] fp32
        ctx.save_for_backward(x_flat, h_pre_flat)
        ctx.x_shape = x_shape
        out = out.to(x_flat.dtype)
        return out.view(*x_shape[:-2], out.shape[-1])

    @staticmethod
    @ensure_contiguous
    def backward(ctx: Any, grad_out: torch.Tensor):
        x_flat, h_pre_flat = ctx.saved_tensors
        x_shape = ctx.x_shape
        N, HC, C = x_flat.shape
        go = grad_out.view(-1, C).to(torch.float32)
        grad_x, grad_h = mhc_pre_bwd(x_flat, h_pre_flat, go)
        grad_x = grad_x.to(x_flat.dtype)
        return grad_x.view(*x_shape), grad_h.view(*x_shape[:-1])


class LigerMHCPostResFunction(torch.autograd.Function):
    @staticmethod
    @ensure_contiguous
    def forward(
        ctx: Any, x: torch.Tensor, f_out: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor
    ) -> torch.Tensor:
        x_shape = x.shape
        x_flat, _ = _flatten_tokens(x)
        N, HC, C = x_flat.shape
        f_flat = f_out.view(-1, C)
        h_post_flat = h_post.view(-1, HC).to(torch.float32)
        h_res_flat = h_res.view(-1, HC, HC).to(torch.float32)
        out = mhc_post_res_fwd(x_flat, f_flat, h_post_flat, h_res_flat)  # [N,HC,C] fp32
        ctx.save_for_backward(x_flat, f_flat, h_post_flat, h_res_flat)
        ctx.x_shape = x_shape
        out = out.to(x_flat.dtype)
        return out.view(*x_shape)

    @staticmethod
    @ensure_contiguous
    def backward(ctx: Any, grad_out: torch.Tensor):
        x_flat, f_flat, h_post_flat, h_res_flat = ctx.saved_tensors
        x_shape = ctx.x_shape
        N, HC, C = x_flat.shape
        # Each activation has a single owner. Keep its original storage
        # type while the reductions and coefficient gradients stay FP32.
        grad_x, grad_f, grad_hpost, grad_hres = mhc_post_res_bwd(
            x_flat,
            f_flat,
            h_post_flat,
            h_res_flat,
            grad_out.view(-1, HC, C),
            out_grad_x=torch.empty_like(x_flat),
            out_grad_f=torch.empty_like(f_flat),
        )

        outer = x_shape[:-2]
        return (
            grad_x.view(*x_shape),
            grad_f.view(*outer, C),
            grad_hpost.view(*outer, HC),
            grad_hres.view(*outer, HC, HC),
        )
