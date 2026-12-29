import torch
import triton
import triton.language as tl
import vtc

from triton.language.math import rsqrt

from liger_kernel.ops.utils import calculate_settings
from liger_kernel.ops.utils import ensure_contiguous
from liger_kernel.ops.utils import set_large_grf_mode


@triton.jit
def _layer_norm_forward_kernel(
    Y_ptr,  # pointer to output, shape (n_rows, n_cols)
    Y_row_stride,  # stride of each row in output
    X_ptr,  # pointer to input, shape (n_rows, n_cols)
    X_row_stride,  # stride of each row in input
    W_ptr,  # pointer to weights, shape (n_cols,)
    W_row_stride,  # stride of each row in weights
    B_ptr,  # pointer to bias, shape (n_cols,)
    B_row_stride,  # stride of each row in bias
    Mean_ptr,  # pointer to mean, shape (n_rows,)
    Mean_row_stride,  # stride of each row in mean
    RSTD_ptr,  # pointer to rstd, shape (n_rows,)
    RSTD_row_stride,  # stride of each row in rstd
    n_cols,
    eps,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_ROW: tl.constexpr = 1,
    ROWS_PER_PROGRAM: tl.constexpr = 1,
):
    """
    References:
    https://arxiv.org/abs/1607.06450
    https://github.com/karpathy/llm.c/blob/master/doc/layernorm/layernorm.md
    """
    row_idx = tl.program_id(0).to(tl.int64) * BLOCK_ROW + tl.arange(0, BLOCK_ROW)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols

    # Pre-load weights and bias in fp32 to avoid repeated conversions
    W_row = tl.load(W_ptr + col_offsets, mask=mask, other=0.0)
    B_row = tl.load(B_ptr + col_offsets, mask=mask, other=0.0)
    W_f32 = W_row.to(tl.float32)
    B_f32 = B_row.to(tl.float32)

    if ROWS_PER_PROGRAM > 1:
        # Stream complete rows, keeping the affine parameters outside
        # the loop. AD can then sum their contributions in registers.
        first = tl.program_id(0).to(tl.int64) * ROWS_PER_PROGRAM
        for i in range(ROWS_PER_PROGRAM):
            row = first + i
            x = tl.load(X_ptr + row * X_row_stride + col_offsets).to(tl.float32)
            mean = vtc.saved_value(tl.sum(x, 0) / n_cols, tl.load(Mean_ptr + row * Mean_row_stride))
            centered = x - mean
            var = tl.sum(centered * centered, 0) / n_cols
            rstd = vtc.saved_value(rsqrt(var + tl.cast(eps, tl.float32)), tl.load(RSTD_ptr + row * RSTD_row_stride))
            y = centered * rstd * W_f32 + B_f32
            tl.store(Y_ptr + row * Y_row_stride + col_offsets, y)
        return

    # Calculate pointers for this row
    row_X_ptr = X_ptr + row_idx * X_row_stride
    row_Y_ptr = Y_ptr + row_idx * Y_row_stride
    row_Mean_ptr = Mean_ptr + row_idx * Mean_row_stride
    row_RSTD_ptr = RSTD_ptr + row_idx * RSTD_row_stride

    # Load input data and convert to fp32 for numerical stability
    X_row = tl.load(row_X_ptr[:, None] + col_offsets[None, :], mask=mask[None, :], other=0.0)
    X_f32 = X_row.to(tl.float32)

    # Compute statistics in fp32 for numerical stability
    mean = tl.sum(X_f32, axis=1) / n_cols
    X_centered = X_f32 - mean[:, None]
    # Apply mask to variance calculation to exclude contributions from masked elements
    X_centered_masked = tl.where(mask[None, :], X_centered, 0.0)
    var = tl.sum(X_centered_masked * X_centered_masked, axis=1) / n_cols
    rstd = rsqrt(var + tl.cast(eps, tl.float32))

    # Preserve the fp32 statistics used by forward for the backward pass.
    tl.store(row_Mean_ptr, mean)
    tl.store(row_RSTD_ptr, rstd)

    # Fused normalization and affine transformation
    # Y = (X - mean) * rstd * W + B = X_centered * rstd * W + B
    Y_f32 = X_centered * rstd[:, None] * W_f32[None, :] + B_f32[None, :]

    # Store output (single conversion back to original dtype)
    tl.store(row_Y_ptr[:, None] + col_offsets[None, :], Y_f32.to(X_row.dtype), mask=mask[None, :])


_layer_norm_vjp = vtc.autodiff(
    _layer_norm_forward_kernel, fast_math=True, zeroed_grad_args=("X_ptr",), saved_output_args=("Mean_ptr", "RSTD_ptr")
)
_stream_layer_norm_vjp = vtc.autodiff(_layer_norm_forward_kernel, fast_math=True, zeroed_grad_args=("X_ptr",))


def layer_norm_forward(X, W, B, eps):
    """
    Args:
        X: Input tensor of shape (..., hidden_size)
        W: Weight tensor of shape (hidden_size,)
        B: Bias tensor of shape (hidden_size,)
        eps: Small constant for numerical stability

    Returns:
        Tuple of (output, input, mean, rstd, block_size, num_warps)
    """
    shape = X.shape
    dim = shape[-1]
    X = X.view(-1, dim)
    n_rows, n_cols = X.shape

    # Calculate optimal block size and warp configuration
    BLOCK_SIZE, num_warps = calculate_settings(n_cols)

    # Allocate output tensors
    Y = torch.empty((n_rows, n_cols), dtype=X.dtype, device=X.device)
    Mean = torch.empty(n_rows, dtype=torch.float32, device=X.device)
    RSTD = torch.empty(n_rows, dtype=torch.float32, device=X.device)

    # Validate input dimensions
    if X.shape[1] != W.shape[0]:
        raise ValueError(
            f"Incompatible dimensions: input feature size (X.shape[1]={X.shape[1]}) "
            f"must match weight size (W.shape[0]={W.shape[0]})"
        )

    # XPU-specific optimization
    kernel_args = {}
    if X.device.type == "xpu":
        set_large_grf_mode(kernel_args)

    # Launch kernel with one thread block per row for optimal performance
    grid = (n_rows,)
    _layer_norm_forward_kernel[grid](
        Y,
        Y.stride(0),
        X,
        X.stride(0),
        W,
        W.stride(0),
        B,
        B.stride(0),
        Mean,
        Mean.stride(0),
        RSTD,
        RSTD.stride(0),
        n_cols,
        eps,
        BLOCK_SIZE=BLOCK_SIZE,
        BLOCK_ROW=1,
        num_warps=num_warps,
        **kernel_args,
    )

    return Y.view(*shape), X, Mean, RSTD, BLOCK_SIZE, num_warps


def layer_norm_backward(dY, X, W, B, Mean, RSTD, eps, needs_dw=True, needs_db=True):
    n_rows, n_cols = X.shape
    dy = dY.view(n_rows, n_cols)
    block, warps = calculate_settings(n_cols)
    dx = torch.zeros_like(X)
    # The primal computes the affine transform in FP32. Give its shared
    # parameters FP32 shadows so rows accumulate at the same precision.
    dw = torch.zeros_like(W, dtype=torch.float32) if needs_dw else None
    db = torch.zeros_like(B, dtype=torch.float32) if needs_db else None
    # For wide, complete tiles accumulate across a loop of rows.
    # Keep one stage so the compiler does not unroll the row reductions.
    if (needs_dw or needs_db) and n_rows >= 1024 and n_rows % 8 == 0 and n_cols == block and 1024 < block <= 4096:
        vjp, rows = _stream_layer_norm_vjp, 8
        launch = {"ROWS_PER_PROGRAM": rows, "num_warps": 4, "num_stages": 1}
    else:
        elements = 16384 if n_rows >= 512 and 1024 < block <= 4096 else 8192
        rows = min(32, max(1, elements // block))
        while n_rows % rows:
            rows //= 2
        vjp = _layer_norm_vjp
        launch = {"BLOCK_ROW": rows, "num_warps": warps}
    vjp[(n_rows // rows,)](
        vtc.DuplicatedNoNeed.from_seed(dy),
        dy.stride(0),
        vtc.Duplicated(X, dx),
        X.stride(0),
        vtc.Duplicated(W, dw) if needs_dw else vtc.Const(W),
        W.stride(0),
        vtc.Duplicated(B, db) if needs_db else vtc.Const(B),
        B.stride(0),
        vtc.Const(Mean),
        Mean.stride(0),
        vtc.Const(RSTD),
        RSTD.stride(0),
        n_cols,
        eps,
        BLOCK_SIZE=block,
        **launch,
    )
    return dx.view_as(dY), dw.to(W.dtype) if needs_dw else None, db.to(B.dtype) if needs_db else None


class LigerLayerNormFunction(torch.autograd.Function):
    @staticmethod
    @ensure_contiguous
    def forward(ctx, X, W, B, eps):
        Y, X, Mean, RSTD, BLOCK_SIZE, num_warps = layer_norm_forward(X, W, B, eps)
        ctx.save_for_backward(X, W, B, Mean, RSTD)
        ctx.eps = eps
        return Y

    @staticmethod
    @ensure_contiguous
    def backward(ctx, dY):
        X, W, B, Mean, RSTD = ctx.saved_tensors
        needs_dw = ctx.needs_input_grad[1]
        needs_db = ctx.needs_input_grad[2]
        DX, DW, DB = layer_norm_backward(dY, X, W, B, Mean, RSTD, ctx.eps, needs_dw=needs_dw, needs_db=needs_db)
        return DX, DW, DB, None
