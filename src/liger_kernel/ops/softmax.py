from typing import Tuple

import torch
import triton
import triton.language as tl
import vtc

from liger_kernel.ops.utils import calculate_settings
from liger_kernel.ops.utils import ensure_contiguous

MAX_FUSED_SIZE = 65536


@triton.jit
def _softmax_single_block_forward_kernel(
    Y_ptr,
    Y_row_stride,
    X_ptr,
    X_row_stride,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
    CENTER: tl.constexpr = False,
):
    row_id = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_cols

    x = tl.load(X_ptr + row_id * X_row_stride + offs, mask=mask, other=-float("inf"), cache_modifier=".ca")
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    d = tl.sum(e, axis=0)
    y = e / d
    if CENTER:
        # In reverse, express one probability as the residual mass. The VJP
        # now subtracts that lane's seed before reduction, preserving the
        # small derivative even when its probability rounds to one.
        pivot = offs == tl.argmax(x, 0)
        others = tl.where(pivot, 0.0, y)
        y = tl.where(pivot, 1.0 - tl.sum(others, 0), y)
    tl.store(Y_ptr + row_id * Y_row_stride + offs, y, mask=mask, cache_modifier=".cs")


@triton.jit
def _softmax_multi_block_forward_kernel(
    Y_ptr,
    Y_row_stride,
    X_ptr,
    X_row_stride,
    n_cols: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    CENTER: tl.constexpr,
):
    row_id = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_SIZE)

    m = float("-inf")
    d = 0.0
    pivot = 0
    for start in tl.range(0, n_cols, BLOCK_SIZE):
        idx = start + offs
        mask = idx < n_cols
        xblk = tl.load(X_ptr + row_id * X_row_stride + idx, mask=mask, other=-float("inf"), cache_modifier=".ca")
        blk_max = tl.max(xblk, axis=0)
        if CENTER:
            index = tl.min(tl.where(xblk == blk_max, idx, n_cols), axis=0)
            pivot = tl.where(blk_max > m, index, pivot)
        new_m = tl.maximum(m, blk_max)
        d = d * tl.exp(m - new_m) + tl.sum(tl.exp(xblk - new_m), axis=0)
        m = new_m

    rest = 0.0
    for start in tl.range(0, n_cols, BLOCK_SIZE):
        idx = start + offs
        mask = idx < n_cols
        xblk = tl.load(X_ptr + row_id * X_row_stride + idx, mask=mask, other=-float("inf"), cache_modifier=".ca")
        yblk = tl.exp(xblk - m) / d
        if CENTER:
            # Write the largest probability as one minus all the others.
            # The VJP then works with seed differences even if y[pivot]
            # rounds to one. The row can span several vocabulary tiles.
            mask = mask & (idx != pivot)
            rest += tl.sum(tl.where(mask, yblk, 0.0), axis=0)
        tl.store(Y_ptr + row_id * Y_row_stride + idx, yblk, mask=mask, cache_modifier=".cs")
    if CENTER:
        tl.store(Y_ptr + row_id * Y_row_stride + pivot, 1.0 - rest)


_softmax_vjp = vtc.autodiff(_softmax_single_block_forward_kernel, fast_math=True, zeroed_grad_args=("X_ptr",))
_softmax_multi_vjp = vtc.autodiff(_softmax_multi_block_forward_kernel, fast_math=True, zeroed_grad_args=("X_ptr",))


def _softmax_forward(x: torch.Tensor) -> Tuple[torch.Tensor, int, int, bool]:
    *batch, n_cols = x.shape
    x2d = x.contiguous().view(-1, n_cols)
    n_rows = x2d.shape[0]

    # Rows wider than the largest block stream through the multi-block kernels.
    BLOCK_SIZE, num_warps = calculate_settings(min(n_cols, MAX_FUSED_SIZE))
    y2d = torch.empty_like(x2d)

    if n_cols <= BLOCK_SIZE:
        _softmax_single_block_forward_kernel[(n_rows,)](
            y2d, y2d.stride(0), x2d, x2d.stride(0), n_cols, BLOCK_SIZE=BLOCK_SIZE, CENTER=False, num_warps=num_warps
        )
        multi_block_launch = False
    else:
        _softmax_multi_block_forward_kernel[(n_rows,)](
            y2d, y2d.stride(0), x2d, x2d.stride(0), n_cols, BLOCK_SIZE=BLOCK_SIZE, CENTER=False, num_warps=num_warps
        )
        multi_block_launch = True

    return y2d.view(*batch, n_cols), BLOCK_SIZE, num_warps, multi_block_launch


def _softmax_backward(dy, saved, BLOCK_SIZE, num_warps, multi_block_launch):
    *batch, n_cols = dy.shape
    dy2d = dy.contiguous().view(-1, n_cols)
    n_rows = dy2d.shape[0]
    x2d = saved.view(-1, n_cols)
    dx2d = torch.zeros_like(x2d)
    vjp = _softmax_multi_vjp if multi_block_launch else _softmax_vjp
    if multi_block_launch:
        BLOCK_SIZE = min(BLOCK_SIZE, 8192)
    vjp[(n_rows,)](
        vtc.DuplicatedNoNeed.from_seed(dy2d),
        dy2d.stride(0),
        vtc.Duplicated(x2d, dx2d),
        x2d.stride(0),
        n_cols,
        CENTER=True,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=num_warps,
    )
    return dx2d.view(*batch, n_cols)


class LigerSoftmaxFunction(torch.autograd.Function):
    @staticmethod
    @ensure_contiguous
    def forward(ctx, input_: torch.Tensor):
        y, BLOCK_SIZE, num_warps, multi_block_launch = _softmax_forward(input_)
        ctx.save_for_backward(input_)
        ctx.BLOCK_SIZE = BLOCK_SIZE
        ctx.num_warps = num_warps
        ctx.multi_block_launch = multi_block_launch
        return y

    @staticmethod
    @ensure_contiguous
    def backward(ctx, grad_output):
        (saved,) = ctx.saved_tensors
        dx = _softmax_backward(
            grad_output,
            saved,
            ctx.BLOCK_SIZE,
            ctx.num_warps,
            ctx.multi_block_launch,
        )
        return dx
