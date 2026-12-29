import torch
import triton
import triton.language as tl
import vtc

from triton.language.math import rsqrt

from liger_kernel.ops.utils import ensure_contiguous
from liger_kernel.utils import infer_device

if infer_device() == "npu":
    MAX_FUSED_SIZE = 16384  # 8192
else:
    MAX_FUSED_SIZE = 65536


@triton.jit
def _group_norm_forward_kernel(
    Y_ptr,  # pointer to output, shape (n_rows, n_groups, hidden_size)
    Y_row_stride,  # stride of each row in output
    Y_col_stride,  # stride of each column in output
    X_ptr,  # pointer to input, shape (n_rows, n_groups, hidden_size)
    X_row_stride,  # stride of each row in input
    X_col_stride,  # stride of each column in input
    Mean_ptr,  # pointer to mean, shape (n_rows, n_groups)
    Mean_row_stride,  # stride of each row in mean
    Mean_col_stride,  # stride of each column in mean
    RSTD_ptr,  # pointer to rstd, shape (n_rows, n_groups)
    RSTD_row_stride,  # stride of each row in rstd
    RSTD_col_stride,  # stride of each column in rstd
    W_ptr,  # pointer to W
    B_ptr,  # pointer to B
    hidden_size: tl.constexpr,  # hidden size of X
    channels_per_group: tl.constexpr,  # the number of channels per group
    eps,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_CHANNELS: tl.constexpr,
):
    """
    References:
    https://nn.labml.ai/normalization/group_norm/index.html
    """
    batch_idx = tl.program_id(0)
    group_idx = tl.program_id(1)

    X_ptr += batch_idx * X_row_stride + group_idx * X_col_stride
    Y_ptr += batch_idx * Y_row_stride + group_idx * Y_col_stride

    # Keep channels separate so differentiating the affine transform
    # reduces features within a program before updating shared weights.
    spatial: tl.constexpr = hidden_size // channels_per_group
    channels = tl.arange(0, BLOCK_CHANNELS)
    columns = tl.arange(0, BLOCK_SIZE)
    valid = channels < channels_per_group
    offsets = channels[:, None] * spatial + columns[None, :]
    s = 0.0
    squared_sum = 0.0
    for i in tl.static_range(0, spatial, BLOCK_SIZE):
        mask = valid[:, None] & (i + columns[None, :] < spatial)
        x = tl.load(X_ptr + i + offsets, mask=mask, other=0.0).to(tl.float32)
        s += tl.sum(x)
        squared_sum += tl.sum(x * x)
    m = s / hidden_size
    variance = squared_sum / hidden_size - m * m
    rstd = rsqrt(variance + tl.cast(eps, tl.float32))

    wd = group_idx * channels_per_group + channels
    w = tl.load(W_ptr + wd, mask=valid, other=0.0)
    b = tl.load(B_ptr + wd, mask=valid, other=0.0)
    for i in tl.static_range(0, spatial, BLOCK_SIZE):
        mask = valid[:, None] & (i + columns[None, :] < spatial)
        x = tl.load(X_ptr + i + offsets, mask=mask, other=0.0).to(tl.float32)
        y = (x - m) * rstd * w[:, None] + b[:, None]
        tl.store(Y_ptr + i + offsets, y, mask=mask)

    tl.store(Mean_ptr + batch_idx * Mean_row_stride + group_idx * Mean_col_stride, m)
    tl.store(RSTD_ptr + batch_idx * RSTD_row_stride + group_idx * RSTD_col_stride, rstd)


_group_norm_vjp = vtc.autodiff(
    _group_norm_forward_kernel, fast_math=True, zeroed_grad_args=("X_ptr",), saved_output_args=("Mean_ptr", "RSTD_ptr")
)


def _group_tile(width, channels):
    block_channels = triton.next_power_of_2(channels)
    block = min(max(1, MAX_FUSED_SIZE // block_channels), triton.next_power_of_2(width // channels))
    return block, block_channels


def group_norm_forward(X, num_channels, num_groups, W, B, eps):
    shape = X.shape
    batch_size = shape[0]
    channels_per_group = num_channels // num_groups
    # Reshape X so that the mean and std are computed across the groups
    X = X.view(batch_size, num_groups, -1).contiguous()
    hidden_size = X.shape[-1]
    BLOCK_SIZE, block_channels = _group_tile(hidden_size, channels_per_group)
    Y = torch.empty((batch_size, num_groups, hidden_size), dtype=X.dtype, device=X.device)
    Mean = torch.zeros((batch_size, num_groups), dtype=X.dtype, device=X.device)
    RSTD = torch.zeros((batch_size, num_groups), dtype=X.dtype, device=X.device)

    _group_norm_forward_kernel[(batch_size, num_groups)](
        Y,
        Y.stride(0),
        Y.stride(1),
        X,
        X.stride(0),
        X.stride(1),
        Mean,
        Mean.stride(0),
        Mean.stride(1),
        RSTD,
        RSTD.stride(0),
        RSTD.stride(1),
        W,
        B,
        hidden_size,
        channels_per_group,
        eps,
        BLOCK_SIZE=BLOCK_SIZE,
        BLOCK_CHANNELS=block_channels,
    )
    # Return tensors in the original shape
    return Y.view(*shape), X.view(*shape), Mean, RSTD, BLOCK_SIZE


def group_norm_backward(dY, X, W, B, Mean, RSTD, num_channels, num_groups, eps):
    x = X.view(X.shape[0], num_groups, -1)
    dy = dY.view_as(x)
    dx = torch.zeros_like(x)
    dw = torch.zeros_like(W, dtype=torch.float32)
    db = torch.zeros_like(B, dtype=torch.float32)
    block, block_channels = _group_tile(x.shape[-1], num_channels // num_groups)
    _group_norm_vjp[(X.shape[0], num_groups)](
        vtc.DuplicatedNoNeed.from_seed(dy),
        dy.stride(0),
        dy.stride(1),
        vtc.Duplicated(x, dx),
        x.stride(0),
        x.stride(1),
        vtc.Const(Mean),
        Mean.stride(0),
        Mean.stride(1),
        vtc.Const(RSTD),
        RSTD.stride(0),
        RSTD.stride(1),
        vtc.Duplicated(W.float(), dw),
        vtc.Duplicated(B.float(), db),
        x.shape[-1],
        num_channels // num_groups,
        eps,
        BLOCK_SIZE=block,
        BLOCK_CHANNELS=block_channels,
    )
    return dx.view_as(X), dw.to(W.dtype), db.to(B.dtype)


class LigerGroupNormFunction(torch.autograd.Function):
    @staticmethod
    @ensure_contiguous
    def forward(
        ctx,
        X,
        affine_scaling_weight,
        affine_shifting_bias,
        num_channels,
        num_groups,
        eps,
    ):
        Y, X, Mean, RSTD, BLOCK_SIZE = group_norm_forward(
            X,
            num_channels,
            num_groups,
            affine_scaling_weight,
            affine_shifting_bias,
            eps,
        )
        ctx.eps = eps
        ctx.num_channels = num_channels
        ctx.num_groups = num_groups
        ctx.save_for_backward(X, affine_scaling_weight, affine_shifting_bias, Mean, RSTD)
        return Y

    @staticmethod
    @ensure_contiguous
    def backward(ctx, dY):
        X, W, B, Mean, RSTD = ctx.saved_tensors
        DX, DW, DB = group_norm_backward(dY, X, W, B, Mean, RSTD, ctx.num_channels, ctx.num_groups, ctx.eps)
        return DX, DW, DB, None, None, None
