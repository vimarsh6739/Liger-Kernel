from typing import Tuple

import torch
import triton
import triton.language as tl
import vtc

from liger_kernel.ops.utils import calculate_settings
from liger_kernel.ops.utils import ensure_contiguous


@triton.jit
def _sparsemax_forward_kernel(
    x_ptr,
    x_stride_row,
    sorted_x_ptr,
    sorted_x_stride_row,
    o_ptr,
    o_stride_row,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    pid_row = tl.program_id(0).to(tl.int64)
    ptr_x_data_row = x_ptr + pid_row * x_stride_row
    ptr_output_row = o_ptr + pid_row * o_stride_row

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_cols

    x_block = tl.load(
        ptr_x_data_row + offs,
        mask=mask,
        other=0.0,
        cache_modifier=".cg",
    ).to(tl.float32)

    if sorted_x_ptr is None:
        # A simplex projection is idempotent. On the face selected in
        # forward it is affine with a constant Jacobian. Project the saved
        # result on that same face, without differentiating through a sort.
        support = (x_block > 0.0) & mask
        z_sorted_block = x_block
    else:
        ptr_sorted_x_data_row = sorted_x_ptr + pid_row * sorted_x_stride_row
        z_sorted_block = tl.load(
            ptr_sorted_x_data_row + offs,
            mask=mask,
            other=-float("inf"),
            cache_modifier=".cg",
        ).to(tl.float32)

        # sparsemax is shift-invariant: subtract the row max so that a large common offset does not
        # absorb the "- 1" in the threshold (rows whose max is not finite are left unshifted)
        z_max = tl.load(ptr_sorted_x_data_row).to(tl.float32)
        z_max = tl.where(tl.abs(z_max) < float("inf"), z_max, 0.0)
        z_sorted_block = z_sorted_block - z_max

        z_valid = tl.where(mask, z_sorted_block, 0.0)
        cssv = tl.cumsum(z_valid, 0)

        r = (offs + 1).to(tl.float32)
        t_vec = (cssv - 1.0) / r

        support = (z_sorted_block > t_vec) & mask

    k = tl.maximum(tl.sum(tl.where(support, 1.0, 0.0), 0), 1.0)
    s = tl.sum(tl.where(support, z_sorted_block, 0.0), 0)

    tau = (s - 1.0) / k

    if sorted_x_ptr is None:
        y = tl.where(support, x_block - tau, 0.0)
    else:
        y = tl.maximum((x_block - z_max) - tau, 0.0)

    tl.store(
        ptr_output_row + offs,
        y.to(ptr_output_row.dtype.element_ty),
        mask=mask,
        cache_modifier=".cs",
    )


_sparsemax_vjp = vtc.autodiff(_sparsemax_forward_kernel, fast_math=True, zeroed_grad_args=("x_ptr",))


def _sparsemax_forward(x: torch.Tensor, dim: int) -> Tuple[torch.Tensor, torch.Tensor]:
    if dim < 0:
        dim += x.dim()
    x_sw = x.transpose(dim, -1).contiguous()
    n_cols = x_sw.size(-1)
    n_rows = x_sw.numel() // n_cols
    x_flat = x_sw.view(n_rows, n_cols)
    x_sorted_flat = torch.sort(x_flat.float(), dim=-1, descending=True).values

    BLOCK_SIZE, num_warps = calculate_settings(n_cols)
    out_flat = torch.empty_like(x_flat)
    grid = (n_rows,)
    _sparsemax_forward_kernel[grid](
        x_flat,
        x_flat.stride(0),
        x_sorted_flat,
        x_sorted_flat.stride(0),
        out_flat,
        out_flat.stride(0),
        n_cols,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=num_warps,
    )

    y = out_flat.view_as(x_sw).transpose(dim, -1)
    return y, out_flat


def _sparsemax_backward(
    grad_out: torch.Tensor,
    out_flat: torch.Tensor,
    dim: int,
) -> torch.Tensor:
    grad_sw = grad_out.transpose(dim, -1).contiguous()
    n_cols = grad_sw.size(-1)
    n_rows = grad_sw.numel() // n_cols
    go_flat = grad_sw.view(n_rows, n_cols)

    BLOCK_SIZE, num_warps = calculate_settings(n_cols)
    dx_flat = torch.zeros_like(out_flat)
    _sparsemax_vjp[(n_rows,)](
        vtc.Duplicated(out_flat, dx_flat),
        out_flat.stride(0),
        None,
        0,
        vtc.DuplicatedNoNeed.from_seed(go_flat),
        go_flat.stride(0),
        n_cols,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=num_warps,
    )

    dx = dx_flat.view_as(grad_sw).transpose(dim, -1)
    return dx


class LigerSparsemaxFunction(torch.autograd.Function):
    @staticmethod
    @ensure_contiguous
    def forward(ctx, x: torch.Tensor, dim: int):
        y, out_flat = _sparsemax_forward(x, dim)
        ctx.save_for_backward(out_flat)
        ctx.dim = dim
        return y

    @staticmethod
    @ensure_contiguous
    def backward(ctx, grad_out: torch.Tensor):
        (out_flat,) = ctx.saved_tensors
        dx = _sparsemax_backward(grad_out, out_flat, ctx.dim)
        return dx, None
