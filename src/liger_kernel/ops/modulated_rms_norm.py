"""
This file extends Liger RMSNorm, which incorporates code from Unsloth licensed
under the Apache License, Version 2.0. See src/liger_kernel/ops/rms_norm.py for
the original attribution.
"""

import torch
import triton
import triton.language as tl
import vtc

from triton.language.math import rsqrt

from liger_kernel.ops.utils import calculate_settings
from liger_kernel.ops.utils import ensure_contiguous
from liger_kernel.ops.utils import set_large_grf_mode
from liger_kernel.ops.utils import torch_to_triton_dtype

_CASTING_MODE_NONE: tl.constexpr = tl.constexpr(-1)
_CASTING_MODE_LLAMA: tl.constexpr = tl.constexpr(0)
_CASTING_MODE_GEMMA: tl.constexpr = tl.constexpr(1)


@triton.jit
def _modulated_rms_norm_forward_kernel(
    Y_ptr,
    Y_row_stride,
    X_ptr,
    X_row_stride,
    W_ptr,
    W_row_stride,
    Scale_ptr,
    Scale_row_stride,
    Shift_ptr,
    Shift_row_stride,
    RSTD_ptr,
    RSTD_row_stride,
    n_cols,
    eps,
    offset,
    casting_mode: tl.constexpr,
    elementwise_affine: tl.constexpr,
    has_shift: tl.constexpr,
    rows_per_modulation: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    WEIGHT_DTYPE: tl.constexpr = None,
    SCALE_DTYPE: tl.constexpr = None,
    BLOCK_ROW: tl.constexpr = 1,
):
    start = tl.program_id(0).to(tl.int64) * BLOCK_ROW
    row_idx = start + tl.arange(0, BLOCK_ROW)
    mod_row_idx = start // rows_per_modulation
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols

    y_base = Y_ptr + row_idx * Y_row_stride
    x_base = X_ptr + row_idx * X_row_stride
    scale_base = Scale_ptr + mod_row_idx * Scale_row_stride
    rstd_base = RSTD_ptr + row_idx * RSTD_row_stride

    X_row = tl.load(x_base[:, None] + col_offsets[None, :], mask=mask[None, :], other=0)
    X_row_dtype = X_row.dtype
    Scale_row = tl.load(scale_base + col_offsets, mask=mask, other=0.0)
    if elementwise_affine:
        W_row = tl.load(W_ptr + col_offsets, mask=mask, other=0.0)
    if has_shift:
        shift_base = Shift_ptr + mod_row_idx * Shift_row_stride
        Shift_row = tl.load(shift_base + col_offsets, mask=mask, other=0.0)

    if casting_mode == _CASTING_MODE_LLAMA:
        X_row = X_row.to(tl.float32)

    if casting_mode == _CASTING_MODE_GEMMA:
        if elementwise_affine:
            W_row = W_row.to(tl.float32)
        X_row = X_row.to(tl.float32)

    if casting_mode == _CASTING_MODE_NONE:
        eps = tl.cast(eps, X_row_dtype)
        offset = tl.cast(offset, X_row_dtype)
    else:
        # Force fp32 scalars: Inductor may use fp64 under torch.compile and tank throughput.
        eps = tl.cast(eps, tl.float32)
        offset = tl.cast(offset, tl.float32)

    mean_square = tl.sum(X_row * X_row, axis=1) / n_cols
    rstd = rsqrt(mean_square + eps)
    tl.store(rstd_base, rstd)

    X_row = X_row * rstd[:, None]

    if casting_mode == _CASTING_MODE_LLAMA:
        X_row = X_row.to(X_row_dtype)

    if elementwise_affine:
        weight = offset + W_row
        if WEIGHT_DTYPE is not None and casting_mode == _CASTING_MODE_LLAMA:
            # The FP32 shadow must not promote the Llama multiply in reverse.
            weight = weight.to(WEIGHT_DTYPE)
        Y_row = X_row * weight
    else:
        Y_row = X_row

    if casting_mode == _CASTING_MODE_GEMMA:
        Y_row = Y_row.to(X_row_dtype)

    if SCALE_DTYPE is not None:
        Scale_row = Scale_row.to(SCALE_DTYPE)
    Y_row = Y_row * (1.0 + Scale_row)
    if has_shift:
        Y_row = Y_row + Shift_row

    tl.store(y_base[:, None] + col_offsets[None, :], Y_row, mask=mask[None, :])


_modulated_rms_norm_vjp = vtc.autodiff(
    _modulated_rms_norm_forward_kernel, fast_math=True, zeroed_grad_args=("X_ptr",), saved_output_args=("RSTD_ptr",)
)


_str_to_casting_mode = {
    "llama": _CASTING_MODE_LLAMA.value,
    "gemma": _CASTING_MODE_GEMMA.value,
    "none": _CASTING_MODE_NONE.value,
}


def _check_modulation_shape(X, scale, shift):
    dim = X.shape[-1]
    assert scale.numel() % dim == 0, "Scale element count must be a multiple of the hidden size."
    n_rows = X.numel() // dim
    scale_rows = scale.numel() // dim
    assert scale_rows > 0, "Scale must have at least one row."
    assert n_rows % scale_rows == 0, "Scale rows must divide hidden state rows for broadcasting."

    if shift is not None:
        assert shift.numel() == scale_rows * dim, "Shift must use the same broadcast rows as scale."

    return scale_rows, n_rows // scale_rows


def modulated_rms_norm_forward(X, W, scale, shift, eps, offset, casting_mode):
    if not isinstance(casting_mode, int):
        assert casting_mode in _str_to_casting_mode, f"Invalid casting mode: {casting_mode}"
        casting_mode = _str_to_casting_mode[casting_mode]
    else:
        assert casting_mode in _str_to_casting_mode.values(), f"Invalid casting mode: {casting_mode}"

    shape = X.shape
    dim = shape[-1]
    scale_rows, rows_per_modulation = _check_modulation_shape(X, scale, shift)

    X = X.view(-1, dim)
    scale = scale.view(scale_rows, dim)
    n_rows, n_cols = X.shape
    BLOCK_SIZE, num_warps = calculate_settings(n_cols)

    Y = torch.empty((n_rows, n_cols), dtype=X.dtype, device=X.device)
    rstd_dtype = torch.float32 if casting_mode in (_CASTING_MODE_LLAMA.value, _CASTING_MODE_GEMMA.value) else X.dtype
    RSTD = torch.empty(n_rows, dtype=rstd_dtype, device=X.device)

    if W is not None:
        assert X.shape[1] == W.shape[0], "Incompatible hidden size dimension between X and W."
        elementwise_affine = True
    else:
        elementwise_affine = False

    has_shift = shift is not None
    if has_shift:
        shift = shift.view(scale_rows, dim)
    else:
        shift = scale

    kernel_args = {}
    if X.device.type == "xpu":
        set_large_grf_mode(kernel_args)

    _modulated_rms_norm_forward_kernel[(n_rows,)](
        Y,
        Y.stride(0),
        X,
        X.stride(0),
        W,
        W.stride(0) if elementwise_affine else 0,
        scale,
        scale.stride(0),
        shift,
        shift.stride(0) if has_shift else 0,
        RSTD,
        RSTD.stride(0),
        n_cols,
        eps,
        offset,
        casting_mode,
        elementwise_affine=elementwise_affine,
        has_shift=has_shift,
        rows_per_modulation=rows_per_modulation,
        BLOCK_SIZE=BLOCK_SIZE,
        WEIGHT_DTYPE=None,
        SCALE_DTYPE=None,
        BLOCK_ROW=1,
        num_warps=num_warps,
        **kernel_args,
    )

    return Y.view(*shape), RSTD, BLOCK_SIZE, num_warps, casting_mode, rows_per_modulation


def modulated_rms_norm_backward(
    dY, X, W, scale, shift, RSTD, eps, offset, casting_mode, BLOCK_SIZE, num_warps, rows_per_modulation, in_place
):
    x = X.view(-1, X.shape[-1])
    dy = dY.view_as(x)
    dx = torch.zeros_like(x)
    # Many rows may share a modulation vector. Accumulate those contributions
    # and the shared affine gradient in FP32 before casting back.
    scale_rows = scale.view(-1, x.shape[1]).float()
    shift_rows = shift.view_as(scale_rows).float() if shift is not None else None
    dw = torch.zeros_like(W, dtype=torch.float32) if W is not None else None
    dscale = torch.zeros_like(scale_rows)
    dshift = torch.zeros_like(shift_rows) if shift is not None else None
    # Rows in a tile must share the same scale and shift. Pick a
    # divisor of the modulation period so no tile crosses a boundary.
    rows = min(8, max(1, 16384 // BLOCK_SIZE))
    while rows_per_modulation % rows:
        rows //= 2
    if rows > 1:
        num_warps = 8
    _modulated_rms_norm_vjp[(x.shape[0] // rows,)](
        vtc.DuplicatedNoNeed.from_seed(dy),
        dy.stride(0),
        vtc.Duplicated(x, dx),
        x.stride(0),
        vtc.Duplicated(W.float(), dw) if W is not None else None,
        W.stride(0) if W is not None else 0,
        vtc.Duplicated(scale_rows, dscale),
        scale_rows.stride(0),
        vtc.Duplicated(shift_rows, dshift) if shift is not None else None,
        shift_rows.stride(0) if shift is not None else 0,
        vtc.Const(RSTD),
        RSTD.stride(0),
        x.shape[1],
        eps,
        offset,
        casting_mode,
        elementwise_affine=W is not None,
        has_shift=shift is not None,
        rows_per_modulation=rows_per_modulation,
        WEIGHT_DTYPE=torch_to_triton_dtype[W.dtype] if W is not None else None,
        SCALE_DTYPE=torch_to_triton_dtype[scale.dtype],
        BLOCK_ROW=rows,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=num_warps,
    )
    if in_place:
        dx = dy.copy_(dx)
    return (
        dx.view_as(dY),
        dw.to(W.dtype) if W is not None else None,
        dscale.view_as(scale).to(scale.dtype),
        dshift.view_as(shift).to(shift.dtype) if shift is not None else None,
    )


class LigerModulatedRMSNormFunction(torch.autograd.Function):
    """
    Performs modulated RMSNorm in a single fused kernel: ``y = (1 + scale) * RMSNorm(x) + shift``.

    The base RMSNorm matches ``LigerRMSNormFunction`` semantics (``offset``, ``casting_mode``,
    ``in_place`` behave identically). On top of that, ``scale`` and the optional ``shift`` apply
    an affine modulation commonly used in Diffusion Transformer style architectures (AdaLN).

    Broadcasting of ``scale`` / ``shift`` is determined by the leading shape, given hidden size H
    and a flattened token count N = X.numel() / H:
    - shape ``(H,)`` or ``(1, H)``: shared across every token (N rows reuse one modulation row).
    - shape ``(B, H)`` with 3D X of shape ``(B, T, H)``: shared along the sequence axis.
    - shape ``(N, H)`` (or matching X): per-token modulation, no atomic accumulation needed.
    In general, ``scale.numel() // H`` must divide N. ``shift`` (if provided) must broadcast
    identically to ``scale``.
    """

    @staticmethod
    @ensure_contiguous
    def forward(ctx, X, W, scale, shift, eps, offset=0.0, casting_mode="llama", in_place=True):
        if isinstance(X, torch.distributed.tensor.DTensor):
            # Match LigerRMSNormFunction: gather TP-sharded input to a local tensor.
            X = X.full_tensor()
        Y, RSTD, BLOCK_SIZE, num_warps, casting_mode, rows_per_modulation = modulated_rms_norm_forward(
            X,
            W,
            scale,
            shift,
            eps,
            offset,
            casting_mode,
        )
        ctx.eps = eps
        ctx.offset = offset
        ctx.casting_mode = casting_mode
        ctx.in_place = in_place
        ctx.BLOCK_SIZE = BLOCK_SIZE
        ctx.num_warps = num_warps
        ctx.rows_per_modulation = rows_per_modulation
        ctx.has_weight = W is not None
        ctx.has_shift = shift is not None
        if W is not None and shift is not None:
            ctx.save_for_backward(X, W, scale, shift, RSTD)
        elif W is not None:
            ctx.save_for_backward(X, W, scale, RSTD)
        elif shift is not None:
            ctx.save_for_backward(X, scale, shift, RSTD)
        else:
            ctx.save_for_backward(X, scale, RSTD)
        return Y

    @staticmethod
    @ensure_contiguous
    def backward(ctx, dY):
        if isinstance(dY, torch.distributed.tensor.DTensor):
            dY = dY.full_tensor()
        if ctx.has_weight and ctx.has_shift:
            X, W, scale, shift, RSTD = ctx.saved_tensors
        elif ctx.has_weight:
            X, W, scale, RSTD = ctx.saved_tensors
            shift = None
        elif ctx.has_shift:
            X, scale, shift, RSTD = ctx.saved_tensors
            W = None
        else:
            X, scale, RSTD = ctx.saved_tensors
            W = None
            shift = None

        dX, dW, dScale, dShift = modulated_rms_norm_backward(
            dY,
            X,
            W,
            scale,
            shift,
            RSTD,
            ctx.eps,
            ctx.offset,
            ctx.casting_mode,
            ctx.BLOCK_SIZE,
            ctx.num_warps,
            ctx.rows_per_modulation,
            ctx.in_place,
        )

        return dX, dW, dScale, dShift, None, None, None, None
