"""
Fused MoE expert computation via Triton grouped GEMM.

Forward: routing metadata (3 kernels) → fused gather+GEMM+SwiGLU → down-proj → token aggregation
Backward: differentiate aggregation and both grouped projections with fixed routing indices.
"""

import torch
import triton
import vtc

from liger_kernel.ops.fused_moe_kernels import _fused_down_proj_kernel
from liger_kernel.ops.fused_moe_kernels import _fused_up_proj_swiglu_kernel
from liger_kernel.ops.fused_moe_kernels import _moe_router_histogram_kernel
from liger_kernel.ops.fused_moe_kernels import _moe_router_prefix_sum_kernel
from liger_kernel.ops.fused_moe_kernels import _moe_router_scatter_kernel
from liger_kernel.ops.fused_moe_kernels import _token_gather_weighted_sum_kernel
from liger_kernel.ops.utils import ensure_contiguous

# Token-dimension tile size for M.
# Not in the inner-loop autotune because tile_row_start/tile_expert and the
# grid dim-0 (num_m_tiles) must be recomputed for every candidate value.
# To tune: change this constant and re-run benchmarks.
BLOCK_M_TOKEN = 64


# ---------------------------------------------------------------------------
# Routing metadata
# ---------------------------------------------------------------------------


def compute_routing_metadata(topk_indices: torch.Tensor, E: int, block_m_token: int = BLOCK_M_TOKEN):
    """Compute token→expert routing permutation metadata via 3 Triton kernels.

    Also computes GPU tile metadata (tile_row_start, tile_expert) inside
    Kernel 3 — no CPU loop, one .item() sync for num_m_tiles allocation.

    Args:
        topk_indices:  (T, K) int32 — pre-computed top-k expert indices per token
        E:             number of experts
        block_m_token: BLOCK_M for token-dimension tiling (default BLOCK_M_TOKEN)

    Returns:
        expert_token_count:     (E,)            int32
        expert_start_idx:       (E+1,)          int32
        x_gather_idx:           (TK,)           int32
        s_scatter_idx:          (TK,)           int32
        s_reverse_scatter_idx:  (TK,)           int32
        tile_row_start:         (num_m_tiles,)  int32 — absolute row_start per M-tile
        tile_expert:            (num_m_tiles,)  int32 — expert index per M-tile
    """
    T, K = topk_indices.shape
    TK = T * K
    device = topk_indices.device
    E_POW2 = triton.next_power_of_2(E)
    K_POW2 = triton.next_power_of_2(K)
    TOKENS_PER_BLOCK = max(1, 1024 // K_POW2)
    n_tiles = triton.cdiv(T, TOKENS_PER_BLOCK)

    # Kernel 1: tiled histogram → tile_expert_counts (E, n_tiles)
    tile_expert_counts = torch.empty(E, n_tiles, dtype=torch.int32, device=device)
    _moe_router_histogram_kernel[(n_tiles,)](
        topk_indices,
        tile_expert_counts,
        T,
        E=E,
        n_tiles=n_tiles,
        TOKENS_PER_TILE=TOKENS_PER_BLOCK,
        K_POW2=K_POW2,
        K=K,
        E_POW2=E_POW2,
    )

    expert_token_count = tile_expert_counts.sum(dim=1, dtype=torch.int32)  # (E,)

    # Kernel 2: prefix sums + expert offsets + tile offsets (all in one pass)
    expert_start_idx = torch.empty(E + 1, dtype=torch.int32, device=device)
    expert_tile_offset = torch.empty(E + 1, dtype=torch.int32, device=device)
    _moe_router_prefix_sum_kernel[(E + 2,)](
        expert_token_count,
        expert_start_idx,
        expert_tile_offset,
        E=E,
        partial_sum_ptr=tile_expert_counts,
        n_tiles=n_tiles,
        TK=TK,
        BLOCK_M=128,
        BLOCK_N=E_POW2,
        BLOCK_M_TOKEN=block_m_token,
    )

    # One sync to get num_m_tiles for buffer allocation and GEMM grid.
    num_m_tiles = int(expert_tile_offset[-1].item())

    tile_row_start = torch.empty(num_m_tiles, dtype=torch.int32, device=device)
    tile_expert = torch.empty(num_m_tiles, dtype=torch.int32, device=device)

    # Kernel 3: sort by expert + scatter permutation arrays + tile metadata
    s_scatter_idx = torch.empty(TK, dtype=torch.int32, device=device)
    s_reverse_scatter_idx = torch.empty(TK, dtype=torch.int32, device=device)
    x_gather_idx = torch.empty(TK, dtype=torch.int32, device=device)

    if TK > 0:
        _moe_router_scatter_kernel[(n_tiles,)](
            s_scatter_idx,
            s_reverse_scatter_idx,
            x_gather_idx,
            tile_row_start,
            tile_expert,
            topk_indices,
            T,
            tile_expert_counts,  # non-contiguous (E, n_tiles) view
            n_tiles,
            expert_start_idx[:E],  # E entries (without TK sentinel)
            expert_tile_offset[:E],  # E entries of cumulative tile counts
            K_POW2=K_POW2,
            K=K,
            TOKENS_PER_BLOCK=TOKENS_PER_BLOCK,
            BLOCK_M_TOKEN=block_m_token,
        )

    return (
        expert_token_count,
        expert_start_idx,
        x_gather_idx,
        s_scatter_idx,
        s_reverse_scatter_idx,
        tile_row_start,
        tile_expert,
    )


def _token_aggregation(Y, topk_weights_flat, s_reverse_scatter_idx, T, K, H):
    """Weighted gather-sum: out[t] = sum_k w[t,k] * Y[s_rev[t*K+k]]."""
    out = torch.empty(T, H, dtype=Y.dtype, device=Y.device)
    _token_gather_weighted_sum_kernel[(T,)](
        Y,
        topk_weights_flat,
        s_reverse_scatter_idx,
        out,
        H_dim=H,
        K_dim=K,
        stride_Y_TK=Y.stride(0),
        stride_Y_H=Y.stride(1),
        stride_out_T=out.stride(0),
        stride_out_H=out.stride(1),
    )
    return out


# ---------------------------------------------------------------------------
# Autograd Function
# ---------------------------------------------------------------------------


class _ExpertReverse:
    """Let the tuner see raw tensors and reset both gradients between candidates.

    Each forward kernel takes two active inputs, passive routing indices,
    and one output, followed by the dimension and stride parameters.
    """

    def __init__(self, kernel):
        self.fn = triton.jit(kernel.fn.fn)
        self.arg_names = ["dx", "dw", *self.fn.arg_names]
        self.vjp = vtc.autodiff(self.fn, fast_math=True, zeroed_grad_args=tuple(self.fn.arg_names[:2]))

    def run(self, dx, dw, x, w, *routing_and_seed, grid, **options):
        if callable(grid):
            grid = grid(options)
        *routing, seed = routing_and_seed
        return self.vjp.run(
            vtc.Duplicated(x, dx),
            vtc.Duplicated(w, dw),
            *(vtc.Const(index) for index in routing),
            vtc.DuplicatedNoNeed.from_seed(seed),
            grid=grid,
            **options,
        )

    def warmup(self, *args, **kwargs):
        return self.run(*args, warmup=True, **kwargs)


def _tune_reverse(kernel, key):
    configs = kernel.configs
    if "I_dim" in key:
        # Reverse GEMMs also hold both dot pullbacks. The 128x64
        # forward tile can require over 200 KiB of shared memory.
        configs = [
            triton.Config({"BLOCK_N": bn, "BLOCK_K": bk}, num_warps=4, num_stages=stages)
            for bn in (16, 32, 64)
            for bk in (16, 32)
            for stages in (1, 2)
        ]
        if len(kernel.configs) == 1:
            configs = configs[:1]
    return triton.autotune(configs=configs, key=key, reset_to_zero=["dx", "dw"])(_ExpertReverse(kernel))


_up_vjp = _tune_reverse(_fused_up_proj_swiglu_kernel, ["H_dim", "I_dim"])
_down_vjp = _tune_reverse(_fused_down_proj_kernel, ["H_dim", "I_dim"])
_aggregate_vjp = _tune_reverse(_token_gather_weighted_sum_kernel, ["H_dim", "K_dim"])


class LigerFusedMoEFunction(torch.autograd.Function):
    """Grouped MoE with three VTC pullbacks.

    Cache the post-SwiGLU values and expert outputs. The up-projection
    VJP recomputes its gate and up values, so we need no pre-activation
    buffer. Routing decisions remain passive and top-k weights are active.

    Troubleshooting:
        If Triton's autotune ``do_bench`` loop OOMs (each config holds its own
        working set — see issue #1246), set ``LIGER_FUSED_MOE_AUTOTUNE=0`` before
        importing liger_kernel to pin each kernel to a single config and skip the
        benchmark loop. Temporary escape hatch until triton's autotuner handles
        such errors itself.
    """

    @staticmethod
    @ensure_contiguous
    def forward(ctx, x, gate_up_proj, down_proj, top_k_index, top_k_weights):
        """
        Args:
            x:             (T, H)      input tokens
            gate_up_proj:  (E, 2*intermediate_dim, H) gate+up projection weights
            down_proj:     (E, H, intermediate_dim)   down projection weights
            top_k_index:   (T, K) int32 — pre-computed routing indices
            top_k_weights: (T, K) float — pre-computed routing scores
        Returns:
            output: (T, H)
        """
        T, K = top_k_index.shape
        E = gate_up_proj.shape[0]
        H = x.shape[1]
        intermediate_dim = gate_up_proj.shape[1] // 2
        TK = T * K

        with torch.no_grad():
            (
                _,
                expert_start_idx,
                x_gather_idx,
                _,
                s_reverse_scatter_idx,
                tile_row_start,
                tile_expert,
            ) = compute_routing_metadata(top_k_index, E)

        num_m_tiles = tile_row_start.shape[0]

        post_act = torch.empty(TK, intermediate_dim, dtype=x.dtype, device=x.device)

        if num_m_tiles > 0:
            _fused_up_proj_swiglu_kernel[lambda meta: (num_m_tiles, triton.cdiv(intermediate_dim, meta["BLOCK_N"]))](
                x,
                gate_up_proj,
                x_gather_idx,
                expert_start_idx,
                tile_row_start,
                tile_expert,
                post_act,
                H_dim=H,
                I_dim=intermediate_dim,
                stride_x_T=x.stride(0),
                stride_x_H=x.stride(1),
                stride_w_E=gate_up_proj.stride(0),
                stride_w_N=gate_up_proj.stride(1),
                stride_w_K=gate_up_proj.stride(2),
                stride_post_TK=post_act.stride(0),
                stride_post_N=post_act.stride(1),
                BLOCK_M=BLOCK_M_TOKEN,
            )

        Y = torch.empty(TK, H, dtype=x.dtype, device=x.device)

        if num_m_tiles > 0:
            _fused_down_proj_kernel[lambda meta: (num_m_tiles, triton.cdiv(H, meta["BLOCK_N"]))](
                post_act,
                down_proj,
                expert_start_idx,
                tile_row_start,
                tile_expert,
                Y,
                H_dim=H,
                I_dim=intermediate_dim,
                stride_post_TK=post_act.stride(0),
                stride_post_I=post_act.stride(1),
                stride_w_E=down_proj.stride(0),
                stride_w_H=down_proj.stride(1),
                stride_w_I=down_proj.stride(2),
                stride_Y_TK=Y.stride(0),
                stride_Y_H=Y.stride(1),
                BLOCK_M=BLOCK_M_TOKEN,
            )

        topk_weights_flat = top_k_weights.flatten().contiguous()
        out = _token_aggregation(Y, topk_weights_flat, s_reverse_scatter_idx, T, K, H)

        ctx.save_for_backward(
            x,
            gate_up_proj,
            down_proj,
            post_act,
            Y,
            topk_weights_flat,
            expert_start_idx,
            x_gather_idx,
            s_reverse_scatter_idx,
            tile_row_start,
            tile_expert,
        )
        ctx.T = T
        ctx.K = K
        ctx.H = H
        ctx.intermediate_dim = intermediate_dim
        ctx.num_m_tiles = num_m_tiles
        ctx.mark_non_differentiable(top_k_index)
        ctx.set_materialize_grads(False)

        return out

    @staticmethod
    @ensure_contiguous
    def backward(ctx, dO):
        if dO is None:
            return None, None, None, None, None

        (
            x,
            gate_up_proj,
            down_proj,
            post_act,
            Y,
            topk_weights_flat,
            expert_start_idx,
            x_gather_idx,
            s_reverse_scatter_idx,
            tile_row_start,
            tile_expert,
        ) = ctx.saved_tensors

        T, K, H = ctx.T, ctx.K, ctx.H
        intermediate_dim, num_m_tiles = ctx.intermediate_dim, ctx.num_m_tiles
        # The expert and output-column tiles all contribute to each input
        # gradient. Accumulate those contributions in FP32. The kernels cast
        # the activations back to the weight dtype at the two dot products.
        dx = torch.zeros_like(x, dtype=torch.float32)
        dgate = torch.zeros_like(gate_up_proj)
        ddown = torch.zeros_like(down_proj)
        dweights = torch.zeros_like(topk_weights_flat)

        if num_m_tiles > 0:
            dY = torch.zeros_like(Y)
            dpost = torch.zeros_like(post_act, dtype=torch.float32)
            _aggregate_vjp[(T,)](
                dY,
                dweights,
                Y,
                topk_weights_flat,
                s_reverse_scatter_idx,
                dO,
                H_dim=H,
                K_dim=K,
                stride_Y_TK=Y.stride(0),
                stride_Y_H=Y.stride(1),
                stride_out_T=dO.stride(0),
                stride_out_H=dO.stride(1),
            )
            _down_vjp[lambda meta: (num_m_tiles, triton.cdiv(H, meta["BLOCK_N"]))](
                dpost,
                ddown,
                post_act.float(),
                down_proj,
                expert_start_idx,
                tile_row_start,
                tile_expert,
                dY,
                H_dim=H,
                I_dim=intermediate_dim,
                stride_post_TK=post_act.stride(0),
                stride_post_I=post_act.stride(1),
                stride_w_E=down_proj.stride(0),
                stride_w_H=down_proj.stride(1),
                stride_w_I=down_proj.stride(2),
                stride_Y_TK=Y.stride(0),
                stride_Y_H=Y.stride(1),
                BLOCK_M=BLOCK_M_TOKEN,
            )
            _up_vjp[lambda meta: (num_m_tiles, triton.cdiv(intermediate_dim, meta["BLOCK_N"]))](
                dx,
                dgate,
                x.float(),
                gate_up_proj,
                x_gather_idx,
                expert_start_idx,
                tile_row_start,
                tile_expert,
                dpost,
                H_dim=H,
                I_dim=intermediate_dim,
                stride_x_T=x.stride(0),
                stride_x_H=x.stride(1),
                stride_w_E=gate_up_proj.stride(0),
                stride_w_N=gate_up_proj.stride(1),
                stride_w_K=gate_up_proj.stride(2),
                stride_post_TK=post_act.stride(0),
                stride_post_N=post_act.stride(1),
                BLOCK_M=BLOCK_M_TOKEN,
            )

        return dx.to(x.dtype), dgate, ddown, None, dweights.view(T, K)
