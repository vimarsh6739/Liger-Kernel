import torch
import triton
import triton.language as tl
import vtc

from triton.language.math import rsqrt

from liger_kernel.ops.utils import calculate_settings
from liger_kernel.ops.utils import ensure_contiguous
from liger_kernel.ops.utils import set_large_grf_mode

_CASTING_MODE_NONE: tl.constexpr = tl.constexpr(-1)
_CASTING_MODE_LLAMA: tl.constexpr = tl.constexpr(0)
_CASTING_MODE_GEMMA: tl.constexpr = tl.constexpr(1)


@triton.jit
def _fused_add_rms_norm_forward_kernel(
    Y_ptr,
    Y_row_stride,
    S_ptr,  # output residual
    S_row_stride,
    X_ptr,
    X_row_stride,
    R_ptr,  # input residual
    R_row_stride,
    W_ptr,
    W_row_stride,
    RSTD_ptr,
    RSTD_row_stride,
    n_cols,
    eps,
    offset,
    casting_mode: tl.constexpr,  # constexpr so the `if` blocks can be optimized out
    BLOCK_SIZE: tl.constexpr,
    ROWS_PER_PROGRAM: tl.constexpr = 1,
    PARTS: tl.constexpr = 1,
):
    """
    This kernel computes the following:
    1. hidden_states = residual + hidden_states
    2. residual = hidden_states
    3. hidden_states = rmsnorm(hidden_states)

    This is a commonly used pattern in the decoder layers of LLMs.
    Some examples:
    1. https://github.com/huggingface/transformers/blob/0dc2df5ddafe3cb5824ad24e85beba13e0aa6726/src/transformers/models/qwen3/modeling_qwen3.py#L271
    2. https://github.com/huggingface/transformers/blob/0dc2df5ddafe3cb5824ad24e85beba13e0aa6726/src/transformers/models/llama4/modeling_llama4.py#L393

    This kernel is inspired by the rms_norm forward kernel, and is adapted to support the residual addition in the forward pass.
    The backward pass is also adapted to support the residual addition in the backward pass.
    """

    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    # Load the weight once so reverse mode accumulates over rows.
    w = tl.load(W_ptr + (pid % PARTS) * n_cols + cols, mask=mask, other=0)
    if casting_mode == _CASTING_MODE_GEMMA:
        w = w.to(tl.float32)
    if casting_mode != _CASTING_MODE_NONE:
        weight = tl.cast(offset, tl.float32) + w

    for i in range(ROWS_PER_PROGRAM):
        row = pid * ROWS_PER_PROGRAM + i
        s = tl.load(X_ptr + row * X_row_stride + cols, mask=mask, other=0)
        if R_ptr is not None:
            # Reverse already has this residual sum from forward.
            s += tl.load(R_ptr + row * R_row_stride + cols, mask=mask, other=0)
        dtype = s.dtype
        if casting_mode == _CASTING_MODE_NONE:
            # X and the residual can have different input dtypes.
            scale = tl.cast(offset, dtype) + w
        else:
            s = s.to(tl.float32)
            scale = weight
        # Combine the residual and normalization cotangents before rounding.
        tl.store(S_ptr + row * S_row_stride + cols, s, mask=mask)
        rstd = rsqrt(tl.sum(s * s, axis=0) / n_cols + tl.cast(eps, s.dtype))
        rstd_ptr = RSTD_ptr + row * RSTD_row_stride
        if ROWS_PER_PROGRAM > 1:
            rstd = vtc.saved_value(rstd, tl.load(rstd_ptr))
        else:
            tl.store(rstd_ptr, rstd)

        norm = s * rstd
        if casting_mode == _CASTING_MODE_LLAMA:
            norm = norm.to(dtype)
        y = norm * scale
        if casting_mode == _CASTING_MODE_GEMMA:
            y = y.to(dtype)
        tl.store(Y_ptr + row * Y_row_stride + cols, y, mask=mask)


_stream_fused_add_rms_norm_vjp = vtc.autodiff(
    _fused_add_rms_norm_forward_kernel, fast_math=True, zeroed_grad_args=("X_ptr",)
)
_fused_add_rms_norm_vjp = vtc.autodiff(
    _fused_add_rms_norm_forward_kernel, fast_math=True, zeroed_grad_args=("X_ptr",), saved_output_args=("RSTD_ptr",)
)


_str_to_casting_mode = {
    "llama": _CASTING_MODE_LLAMA.value,
    "gemma": _CASTING_MODE_GEMMA.value,
    "none": _CASTING_MODE_NONE.value,
}


def fused_add_rms_norm_forward(X, R, W, eps, offset, casting_mode):
    if not isinstance(casting_mode, int):
        assert casting_mode in _str_to_casting_mode, f"Invalid casting mode: {casting_mode}"
        casting_mode = _str_to_casting_mode[casting_mode]
    else:
        assert casting_mode in _str_to_casting_mode.values(), f"Invalid casting mode: {casting_mode}"

    shape = X.shape
    dim = shape[-1]
    X = X.view(-1, dim)
    R = R.view(-1, dim)
    n_rows, n_cols = X.shape
    BLOCK_SIZE, num_warps = calculate_settings(n_cols)

    num_stages = 2

    Y = torch.empty((n_rows, n_cols), dtype=X.dtype, device=X.device)
    S = torch.empty((n_rows, n_cols), dtype=X.dtype, device=X.device)
    # RSTD is to cache rstd for each row
    # RSTD is always computed/stored in fp32 if we are using Llama or Gemma casting mode
    rstd_dtype = torch.float32 if casting_mode in (_CASTING_MODE_LLAMA.value, _CASTING_MODE_GEMMA.value) else X.dtype
    RSTD = torch.empty(n_rows, dtype=rstd_dtype, device=X.device)

    # Check constraints.
    assert X.shape[1] == W.shape[0], "Incompatible hidden size dimension between tensor1.shape[1] and tensor2.shape[0]"

    # XPU-specific optimization
    kernel_args = {}
    if X.device.type == "xpu":
        set_large_grf_mode(kernel_args)

    # TODO: add _block_fused_add_rms_norm_forward_kernel
    _fused_add_rms_norm_forward_kernel[(n_rows,)](
        Y,
        Y.stride(0),
        S,
        S.stride(0),
        X,
        X.stride(0),
        R,
        R.stride(0),
        W,
        W.stride(0),
        RSTD,
        RSTD.stride(0),
        n_cols,
        eps,
        offset,
        casting_mode,
        BLOCK_SIZE=BLOCK_SIZE,
        ROWS_PER_PROGRAM=1,
        PARTS=1,
        num_warps=num_warps,
        num_stages=num_stages,
        **kernel_args,  # XPU-specific optimization
    )

    return Y.view(*shape), S.view(*shape), RSTD, BLOCK_SIZE, num_warps, num_stages, casting_mode


def fused_add_rms_norm_backward(
    dY, dS_out, S, W, RSTD, eps, offset, casting_mode, BLOCK_SIZE, num_warps, num_stages, in_place, needs_dw
):
    # Differentiate S -> (RMSNorm(S), S) with both incoming cotangents.
    # Since S = X + R, the two input gradients are the same tensor.
    s = S.view(-1, S.shape[-1])
    dy = dY.view_as(s)
    seed = dS_out.view_as(s) if dS_out is not None else torch.zeros_like(s)
    ds = torch.zeros_like(s)
    n_rows, n_cols = s.shape
    stream = (
        needs_dw
        and n_rows >= 1024
        and n_rows % 8 == 0
        and n_cols == BLOCK_SIZE
        and 1024 < BLOCK_SIZE <= 4096
        and casting_mode != _CASTING_MODE_NONE.value
    )
    if stream:
        # Eight rows share one FP32 update, with no replicated weights.
        rows, parts, weights = 8, 1, W
        num_warps, num_stages = 8, 1
        vjp = _stream_fused_add_rms_norm_vjp
    else:
        # Bound the length of each atomic sum on the single-row path.
        rows = 1
        parts = min(128, triton.cdiv(n_rows, 64)) if needs_dw else 1
        weights = W.expand(parts, -1).contiguous() if parts > 1 else W
        vjp = _fused_add_rms_norm_vjp
    dw = torch.zeros_like(weights, dtype=torch.float32) if needs_dw else None
    vjp[(n_rows // rows,)](
        vtc.DuplicatedNoNeed.from_seed(dy),
        dy.stride(0),
        vtc.DuplicatedNoNeed.from_seed(seed),
        seed.stride(0),
        vtc.Duplicated(s, ds),
        s.stride(0),
        None,
        0,
        vtc.Duplicated(weights, dw) if needs_dw else vtc.Const(W),
        W.stride(0),
        vtc.Const(RSTD),
        RSTD.stride(0),
        s.shape[1],
        eps,
        offset,
        casting_mode,
        ROWS_PER_PROGRAM=rows,
        PARTS=parts,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    dx = ds.view_as(dY)
    if in_place:
        dx = dY.copy_(dx)
    if parts > 1:
        dw = dw.sum(0)
    return dx, dx, dw.to(W.dtype) if needs_dw else None


class LigerFusedAddRMSNormFunction(torch.autograd.Function):
    """
    Performs a fused operation that first adds a residual tensor to the hidden_states tensor (`X`), then applies RMSNorm (Root Mean Square Normalization) to the result using the weight tensor `W`, with optional offset and casting mode.

    This class implements the following sequence, commonly used in transformer decoder layers:
        1. hidden_states = residual + hidden_states
        2. residual = hidden_states (after addition)
        3. hidden_states = rmsnorm(hidden_states)

    Both the normalized hidden_states and the updated residual are returned as outputs.

    Some models use an 'offset' to shift the weight tensor `W` by a constant value. For example, Gemma
    uses an offset of 1.0, so the computation becomes `(X / RMS(X)) * (W + 1.0)` instead of the usual
    `(X / RMS(X)) * W`. You can pass the offset value as an argument to the forward function.

    In addition, different models cast their inputs at different places during RMSNorm computation. For
    example, Gemma casts everything to fp32 before starting the computation, while Llama casts only the
    inverse RMS to fp32. You can specify the casting mode using the `casting_mode` argument. We currently
    support the following casting modes (they match HuggingFace Transformers' implementations):
    - 'llama': matches the Llama implementation, where only the inverse RMS is computed on fp32.
    - 'gemma': matches the Gemma implementation, where everything is cast to fp32, then computed, then cast back to the original dtype.
    - 'none': no casting is done. The computation is done in the original dtype. This saves memory and is slightly faster, but has more error w.r.t. the original implementation.

    The `in_place` option determines whether to modify dY in-place to store dX. This defaults to `True` to save memory.
    """

    @staticmethod
    @ensure_contiguous
    def forward(ctx, X, R, W, eps, offset=0.0, casting_mode="llama", in_place=False):
        """
        X: (B, T, H) or (BxT, H)
        W: (H,)
        """
        # TODO: add row_mode
        Y, S, RSTD, BLOCK_SIZE, num_warps, num_stages, casting_mode = fused_add_rms_norm_forward(
            X, R, W, eps, offset, casting_mode
        )
        ctx.eps = eps
        ctx.offset = offset
        ctx.casting_mode = casting_mode
        ctx.in_place = in_place
        ctx.BLOCK_SIZE = BLOCK_SIZE
        ctx.num_warps = num_warps
        ctx.num_stages = num_stages
        ctx.save_for_backward(S, W, RSTD)
        return Y, S

    @staticmethod
    @ensure_contiguous
    def backward(ctx, dY, dS_out):
        """
        Y: (B, T, H) or (BxT, H)
        """
        S, W, RSTD = ctx.saved_tensors
        needs_dw = ctx.needs_input_grad[2]
        dX, dR, dW = fused_add_rms_norm_backward(
            dY,
            dS_out,
            S,
            W,
            RSTD,
            ctx.eps,
            ctx.offset,
            ctx.casting_mode,
            ctx.BLOCK_SIZE,
            ctx.num_warps,
            ctx.num_stages,
            ctx.in_place,
            needs_dw=needs_dw,
        )

        return dX, dR, dW, None, None, None, None
