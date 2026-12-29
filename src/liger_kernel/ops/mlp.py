"""Fused gate and up projections with a generated VJP.

The down projection is a PyTorch linear layer. Both Triton launches
share the same SwiGLU primal. Forward uses Liger's host descriptors
and autotuner. Reverse builds the descriptors from active pointers.
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
import vtc

# Optional: not all Triton builds ship triton.tools.tensor_descriptor.
try:
    from triton.tools.tensor_descriptor import TensorDescriptor
except ModuleNotFoundError:
    TensorDescriptor = None


@triton.jit
def _l2_swizzle(pid, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, GROUP_SIZE_M: tl.constexpr):
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    base_pid_m = group_id * GROUP_SIZE_M
    effective_group_size_m = tl.minimum(num_pid_m - base_pid_m, GROUP_SIZE_M)
    pid_in_group = pid % num_pid_in_group
    pid_m = pid_in_group % effective_group_size_m + base_pid_m
    pid_n = pid_in_group // effective_group_size_m
    return pid_m, pid_n


def _set_projection_tiles(nargs):
    BLOCK_M = nargs["BLOCK_M"]
    BLOCK_N = nargs["BLOCK_N"]
    BLOCK_K = nargs["BLOCK_K"]

    nargs["desc_input"].block_shape = [1, BLOCK_M, BLOCK_K]
    nargs["desc_Wg"].block_shape = [BLOCK_N, BLOCK_K]
    nargs["desc_Wu"].block_shape = [BLOCK_N, BLOCK_K]
    nargs["desc_A"].block_shape = [1, BLOCK_M, BLOCK_N]


@triton.jit
def _projection(
    # ======= TensorDescriptor =======
    desc_input,
    desc_Wg,
    desc_Wu,
    desc_A,
    # ============ shape ============
    S,
    dim,
    hidden_dim,
    bucket_M,
    # =========== meta data ===========
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    gate_multiplier: tl.constexpr,
):
    pid = tl.program_id(0)
    b = tl.program_id(1)
    # L2 swizzle
    pid_m, pid_n = _l2_swizzle(pid, S, hidden_dim, BLOCK_M, BLOCK_N, GROUP_SIZE_M)

    # Compute the starting positions for input, gate and up
    M_start = pid_m * BLOCK_M
    N_start = pid_n * BLOCK_N

    # Compute input @ gate^T and input @ up^T
    acc_gate = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_up = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, dim, BLOCK_K):
        input_block = desc_input.load([b, M_start, k])  # [1, BLOCK_M, BLOCK_K]
        input_block = tl.reshape(input_block, [BLOCK_M, BLOCK_K])  # [BLOCK_M, BLOCK_K]
        gate_block = desc_Wg.load([N_start, k])  # [BLOCK_N, BLOCK_K]
        acc_gate = tl.dot(input_block, tl.trans(gate_block), acc=acc_gate)
        up_block = desc_Wu.load([N_start, k])  # [BLOCK_N, BLOCK_K]
        acc_up = tl.dot(input_block, tl.trans(up_block), acc=acc_up)

    # Compute A_block
    if gate_multiplier != 1.0:
        acc_gate = acc_gate * gate_multiplier
    A_block = acc_gate * tl.sigmoid(acc_gate) * acc_up

    # Write back
    dtype = desc_A.dtype
    A_block = tl.reshape(A_block, [1, BLOCK_M, BLOCK_N])
    desc_A.store([b, M_start, N_start], A_block.to(dtype))


_launch_projection = triton.autotune(
    configs=[
        triton.Config(
            {"BLOCK_M": BM, "BLOCK_N": BN, "BLOCK_K": BK, "GROUP_SIZE_M": GS},
            num_warps=w,
            num_stages=s,
            pre_hook=_set_projection_tiles,
        )
        for BM in [32, 64]
        for BN in [128]
        for BK in [64, 128]
        for GS in [1, 4]  # GROUP_SIZE_M = 1 equal to no L2 swizzle.
        for w in [4, 8]
        for s in [2, 3]
    ],
    key=["dim", "hidden_dim", "bucket_M"],
)(_projection)


@triton.jit
def _descriptor_projection(
    x,
    gate,
    up,
    a,
    b,
    s,
    dim: tl.constexpr,
    hidden: tl.constexpr,
    scale: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    # The reverse binder can pair raw pointers with their shadows.
    # Build matching tensor descriptors on device for the shared primal.
    rows = tl.cast(s, tl.int64)
    x_desc = tl.make_tensor_descriptor(x, [b, s, dim], [rows * dim, dim, 1], [1, BM, BK])
    g_desc = tl.make_tensor_descriptor(gate, [hidden, dim], [dim, 1], [BN, BK])
    u_desc = tl.make_tensor_descriptor(up, [hidden, dim], [dim, 1], [BN, BK])
    a_desc = tl.make_tensor_descriptor(a, [b, s, hidden], [rows * hidden, hidden, 1], [1, BM, BN])
    _projection(x_desc, g_desc, u_desc, a_desc, s, dim, hidden, 0, BM, BN, BK, 1, scale)


_project_vjp = vtc.autodiff(_descriptor_projection, fast_math=True)


def _project_backward(x, gate, up, da, scale):
    b, s, dim = x.shape
    hidden = gate.shape[0]
    # TMA adds contributions from many programs to each gradient.
    # Keep input tiles in their original precision and accumulate in
    # FP32. Round once when returning the completed gradients.
    dtype = x.dtype
    x, gate, up = (t.contiguous() for t in (x, gate, up))
    dx, dg, du = (torch.zeros_like(t, dtype=torch.float32) for t in (x, gate, up))
    # Larger tiles reduce the number of TMA updates. Keep a smaller
    # working set for FP32 input tiles and short or narrow matrices.
    large = dtype in (torch.float16, torch.bfloat16) and s >= 64 and dim >= 64
    bm, bn, bk = (64, 32, 64) if large else (32, 32, 32)
    grid = (triton.cdiv(s, bm) * triton.cdiv(hidden, bn), b)
    _project_vjp[grid](
        vtc.Duplicated(x, dx),
        vtc.Duplicated(gate, dg),
        vtc.Duplicated(up, du),
        vtc.DuplicatedNoNeed.from_seed(da),
        b,
        s,
        dim,
        hidden,
        scale,
        bm,
        bn,
        bk,
        num_warps=4,
        num_stages=2 if large else 1,
    )
    return dx.to(dtype), dg.to(dtype), du.to(dtype)


def get_bucket_m(M, threshold=4096, bucket_size=128):
    """
    Returns the globally unique bucket index mapped to M = B * S.
    - [0, 256)        : Fine-grained bucketing with a granularity of 32, occupying buckets 0 to 7.
    - [256, threshold): Coarse-grained bucketing with a granularity of 128.
    - >= threshold    : All fall into the last fixed large bucket.
    """
    # The first 256 lengths are bucketed with a granularity of 32, consuming 256 // 32 = 8 buckets.
    offset = 256 // 32

    if M >= threshold:
        # All extra-long sequences are placed into the final bucket: 8 + 4096//128 = 40
        return offset + threshold // bucket_size
    elif M < 256:
        # Fine-grained range.
        return M // 32

    # Coarse-grained range, must add the previous offset to avoid index conflicts with the [0, 256) range.
    return offset + M // bucket_size


DTYPE_SUPPORT_LIST = (torch.float16, torch.bfloat16, torch.float32)


def _ensure_tma_compatible(t: torch.Tensor) -> torch.Tensor:
    """
    Check if tensor meets TMA descriptor requirements.
    If not, make it contiguous.
    1. Last dimension must be contiguous (stride[-1] == 1).
    2. All other dimensions must be 16-byte aligned.
    """
    strides = t.stride()
    elem_bytes = t.element_size()
    for s in strides[:-1]:
        if (s * elem_bytes) % 16 != 0:
            raise ValueError(
                f"Tensor does not meet TMA descriptor requirements:"
                f"last stride must be 1, and all stride*elem_size must be multiple of 16."
                f"Got strides={strides}, elem_size={elem_bytes}"
            )
    if strides[-1] != 1:
        t_contig = t.contiguous()
        # Must check again.
        new_strides = t_contig.stride()
        for s in new_strides[:-1]:
            if (s * elem_bytes) % 16 != 0:
                raise ValueError(
                    "Tensor after .contiguous() still not TMA-compatible: "
                    "last stride must be 1, and all stride*elem_size must be multiple of 16."
                )
        return t_contig
    return t


def _check_inputs(input, gate_weight, up_weight, down_weight):
    if input.dtype not in DTYPE_SUPPORT_LIST:
        raise TypeError(f"flash_swiglu_mlp only supports {DTYPE_SUPPORT_LIST}, got {input.dtype}.")

    dtypes = {t.dtype for t in [input, gate_weight, up_weight, down_weight]}
    if len(dtypes) != 1:
        raise TypeError(f"All tensors must share the same dtype, got {dtypes}.")

    input = _ensure_tma_compatible(input)
    gate_weight = _ensure_tma_compatible(gate_weight)
    up_weight = _ensure_tma_compatible(up_weight)
    down_weight = _ensure_tma_compatible(down_weight)

    return input, gate_weight, up_weight, down_weight


def _project(input, gate_weight, up_weight, gate_multiplier):
    B, S, dim = input.shape
    hidden_dim = gate_weight.shape[0]
    bucket_M = get_bucket_m(B * S)
    A = torch.empty((B, S, hidden_dim), device=input.device, dtype=input.dtype)
    # Dummy block
    dummy_block_3D = [1, 1, 1]
    dummy_block_2D = [1, 1]

    # Create TensorDescriptor
    desc_input = TensorDescriptor.from_tensor(tensor=input, block_shape=dummy_block_3D, padding="zero")
    desc_Wg = TensorDescriptor.from_tensor(tensor=gate_weight, block_shape=dummy_block_2D, padding="zero")
    desc_Wu = TensorDescriptor.from_tensor(tensor=up_weight, block_shape=dummy_block_2D, padding="zero")
    desc_A = TensorDescriptor.from_tensor(tensor=A, block_shape=dummy_block_3D, padding="zero")

    grid = lambda META: (
        triton.cdiv(S, META["BLOCK_M"]) * triton.cdiv(hidden_dim, META["BLOCK_N"]),
        B,
    )

    _launch_projection[grid](
        desc_input,
        desc_Wg,
        desc_Wu,
        desc_A,
        S,
        dim,
        hidden_dim,
        bucket_M,
        gate_multiplier=gate_multiplier,
    )
    return A


class LigerMLPFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        input,
        gate_weight,
        up_weight,
        down_weight,
        gate_multiplier=1.0,
        down_multiplier=1.0,
    ):
        if TensorDescriptor is None:
            raise RuntimeError(
                "LigerMLP requires triton.tools.tensor_descriptor, which is not available in this Triton build."
            )
        assert input.is_cuda and gate_weight.is_cuda and up_weight.is_cuda and down_weight.is_cuda
        input, gate_weight, up_weight, down_weight = _check_inputs(input, gate_weight, up_weight, down_weight)
        activation = _project(input, gate_weight, up_weight, gate_multiplier)
        if any(ctx.needs_input_grad):
            ctx.save_for_backward(input, gate_weight, up_weight, down_weight, activation)
            ctx.gate_multiplier = gate_multiplier
            ctx.down_multiplier = down_multiplier
        out = F.linear(activation, down_weight)
        return out if down_multiplier == 1.0 else out * down_multiplier

    @staticmethod
    def backward(ctx, dO):
        x, gate, up, down, activation = ctx.saved_tensors
        # Differentiate the surrounding PyTorch linear projection and pass
        # its activation cotangent to the generated Triton kernel.
        dO = _ensure_tma_compatible(dO)
        da = dO @ down
        dw = dO.flatten(0, 1).T @ activation.flatten(0, 1)
        if ctx.down_multiplier != 1.0:
            da = da * ctx.down_multiplier
            dw = dw * ctx.down_multiplier
        dx, dg, du = _project_backward(x, gate, up, da, ctx.gate_multiplier)
        return dx, dg, du, dw, None, None
