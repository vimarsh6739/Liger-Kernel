import operator

import torch
import triton
import triton.language as tl
import vtc

from liger_kernel.ops.utils import compare_version
from liger_kernel.ops.utils import ensure_contiguous
from liger_kernel.utils import is_npu_available

if compare_version("triton", operator.ge, "3.0.0") and not is_npu_available():
    try:
        # typical import path with dispatch available
        from triton.language.extra.libdevice import tanh
    except ModuleNotFoundError:
        # for working with NGC containers
        from triton.language.extra.cuda.libdevice import tanh
else:
    from triton.language.math import tanh


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_N": bn}, num_stages=ns, num_warps=nw)
        for bn in [1024, 2048, 4096]
        for ns in [1, 2]
        for nw in [4, 8, 16]
    ],
    key=["N"],
)
@triton.jit
def _dyt_fwd_kernel(X, Y, Alpha, Gamma, Beta, HAVE_BETA: tl.constexpr, N: tl.constexpr, BLOCK_N: tl.constexpr):
    col = tl.cast(tl.program_id(1), tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = col < N
    row_id = tl.cast(tl.program_id(0), tl.int64)

    X += row_id * N
    Y += row_id * N
    alpha = tl.load(Alpha).to(tl.float32)

    gamma = tl.load(Gamma + col, mask=mask, other=0.0).to(tl.float32)

    x = tl.load(X + col, mask=mask, other=0.0).to(tl.float32)

    tanh_x = tanh(alpha * x)
    y = tanh_x * gamma
    if HAVE_BETA:
        beta = tl.load(Beta + col, mask=mask, other=0.0).to(tl.float32)
        y += beta
    tl.store(Y + col, y, mask=mask)


class _DyTReverse:
    """Expose tensor arguments to Triton's tuner and reset hooks before binding activities."""

    fn = triton.jit(_dyt_fwd_kernel.fn.fn)
    arg_names = ["X", "DY", "Alpha", "Gamma", "Beta", "DX", "DA", "DG", "DB", "N", "BLOCK_N"]

    def __init__(self):
        self.vjp = vtc.autodiff(self.fn, fast_math=True, zeroed_grad_args=("X",))

    def run(self, X, DY, Alpha, Gamma, Beta, DX, DA, DG, DB, N, *, grid, **options):
        if callable(grid):
            grid = grid(options)
        return self.vjp.run(
            vtc.Duplicated(X, DX),
            vtc.DuplicatedNoNeed.from_seed(DY),
            vtc.Duplicated(Alpha, DA),
            vtc.Duplicated(Gamma, DG),
            vtc.Duplicated(Beta, DB) if Beta is not None else None,
            Beta is not None,
            N,
            grid=grid,
            **options,
        )

    def warmup(self, *args, **kwargs):
        return self.run(*args, warmup=True, **kwargs)


_dyt_vjp = triton.autotune(
    configs=_dyt_fwd_kernel.configs,
    key=["N"],
    reset_to_zero=["DX", "DA", "DG", "DB"],
)(_DyTReverse())


def liger_dyt_fwd(x, alpha, gamma, beta):
    assert x.is_contiguous()
    HAVE_BETA = True if beta is not None else False
    input_shape = x.shape
    x = x.view(-1, input_shape[-1])
    M, N = x.shape

    y = torch.empty_like(x)

    # CUDA limits grid dimensions 1 and 2 to 65535 programs, so the row count has to go on dimension 0.
    grid = lambda meta: (M, triton.cdiv(N, meta["BLOCK_N"]))
    _dyt_fwd_kernel[grid](
        x,
        y,
        alpha,
        gamma,
        beta,
        HAVE_BETA,
        N,
    )
    return y.view(input_shape)


def liger_dyt_bwd(dy, x, alpha, gamma, beta):
    rows = x.view(-1, x.shape[-1])
    m, n = rows.shape
    dx = torch.zeros_like(rows)
    da = torch.zeros_like(alpha, dtype=torch.float32)
    dg = torch.zeros_like(gamma, dtype=torch.float32)
    db = torch.zeros_like(beta, dtype=torch.float32) if beta is not None else None

    def grid(meta):
        return m, triton.cdiv(n, meta["BLOCK_N"])

    _dyt_vjp[grid](
        rows,
        dy.view_as(rows),
        alpha.float(),
        gamma.float(),
        beta.float() if beta is not None else None,
        dx,
        da,
        dg,
        db,
        n,
    )
    return dx.view_as(x), da.to(alpha.dtype), dg.to(gamma.dtype), db.to(beta.dtype) if beta is not None else None


class LigerDyTFunction(torch.autograd.Function):
    @staticmethod
    @ensure_contiguous
    def forward(ctx, x, alpha, gamma, beta):
        y = liger_dyt_fwd(x, alpha, gamma, beta)
        ctx.save_for_backward(x, alpha, gamma, beta)
        return y

    @staticmethod
    @ensure_contiguous
    def backward(ctx, dy):
        x, alpha, gamma, beta = ctx.saved_tensors
        dx, dalpha, dgamma, dbeta = liger_dyt_bwd(dy, x, alpha, gamma, beta)
        return dx, dalpha, dgamma, dbeta
