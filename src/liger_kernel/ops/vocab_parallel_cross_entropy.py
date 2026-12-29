"""Vocab-parallel cross-entropy Triton kernels for Megatron-style TP>=1.

VTC differentiates the local row statistics. The reductions across vocabulary
shards and the final loss stay in PyTorch. Only per-row statistics and the
original logits are needed to seed the local VJP on each rank.
"""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn.functional as F
import triton
import triton.language as tl
import vtc

from liger_kernel.ops.utils import is_hip
from liger_kernel.utils import infer_device

_FORMULAS = ("pytorch", "megatron")
_MODES = ("global", "partition")

# Same heuristic as the standard CE kernel — 32K BLOCK_SIZE keeps register
# spills low on Hopper / Ampere; XPU / NPU use smaller blocks.
if infer_device() == "xpu":
    MAX_FUSED_SIZE = 4096
elif infer_device() == "npu":
    MAX_FUSED_SIZE = 2048
else:
    MAX_FUSED_SIZE = 65536 // 2


@triton.jit
def liger_vocab_parallel_ce_forward_kernel(
    X_ptr,  # [BT, V_local] raw logits (any dtype) — READ-ONLY, never mutated
    X_stride,
    sum_logits_ptr,  # optional local sum of shifted logits for label smoothing
    logits_max_ptr,  # [BT] fp32 per-token global max (post-AllReduce(MAX))
    Y_ptr,  # [BT] int64 GLOBAL target indices in [0, V_global)
    pred_ptr,  # [BT] OUT: predicted_logit_local (= X[masked_target] - max,
    # 0 if off-rank / ignored)
    sum_exp_ptr,  # [BT] OUT: sum_exp_local
    sum_exp_others_ptr,  # [BT] OUT: sum_exp_local without the target term
    vocab_start,  # int — first global vocab index owned by this rank
    n_cols: tl.constexpr,  # V_local
    ignore_index,  # int — target value that means "skip this position"
    BLOCK_SIZE: tl.constexpr,
    HAS_LABEL_SMOOTHING: tl.constexpr = False,
):
    """Per-token forward stats. One program per row.

    All per-token bookkeeping (off-rank check, ignore-index check, shift by global
    max) happens here so the Python wrapper doesn't have to allocate a target_mask
    tensor or a shifted-logits buffer.
    """
    program_id = tl.program_id(0).to(tl.int64)
    X_ptr += program_id * X_stride

    y_global = tl.load(Y_ptr + program_id)
    if y_global == ignore_index:
        tl.store(pred_ptr + program_id, 0.0)
        tl.store(sum_exp_ptr + program_id, 1.0)
        tl.store(sum_exp_others_ptr + program_id, 0.0)
        if HAS_LABEL_SMOOTHING:
            tl.store(sum_logits_ptr + program_id, 0.0)
        return

    m = tl.load(logits_max_ptr + program_id).cast(tl.float32)

    target_off_rank = (y_global < vocab_start) | (y_global >= vocab_start + n_cols)
    y_local = y_global - vocab_start  # matches no local column when off-rank

    # Predicted logit — shifted by the global max. Off-rank / ignored positions
    # store 0; the AllReduce(SUM) gathers the one nonzero contribution.
    if target_off_rank:
        pred_local = 0.0
    else:
        pred_local = tl.load(X_ptr + y_local).cast(tl.float32) - m

    sum_logits = 0.0
    sum_exp = 0.0
    sum_exp_others = 0.0
    for i in range(0, n_cols, BLOCK_SIZE):
        X_offsets = i + tl.arange(0, BLOCK_SIZE)
        col_mask = X_offsets < n_cols
        X_block = tl.load(X_ptr + X_offsets, mask=col_mask, other=0.0).cast(tl.float32)
        exp_block = tl.exp(X_block - m)
        exp_block = tl.where(col_mask, exp_block, 0.0)
        sum_exp += tl.sum(exp_block)
        sum_exp_others += tl.sum(tl.where(X_offsets == y_local, 0.0, exp_block))
        if HAS_LABEL_SMOOTHING:
            sum_logits += tl.sum(tl.where(col_mask, X_block - m, 0.0))

    if HAS_LABEL_SMOOTHING:
        tl.store(sum_logits_ptr + program_id, sum_logits)

    tl.store(pred_ptr + program_id, pred_local)
    tl.store(sum_exp_ptr + program_id, sum_exp)
    tl.store(sum_exp_others_ptr + program_id, sum_exp_others)


_vocab_parallel_ce_vjp = vtc.autodiff(
    liger_vocab_parallel_ce_forward_kernel, fast_math=True, zeroed_grad_args=("X_ptr",)
)


def _get_num_warps(block_size: int) -> int:
    """Match the standard CE kernel's warp heuristic."""
    return 32 if not is_hip() else 16


def _select_block_size(n_cols: int) -> int:
    return min(MAX_FUSED_SIZE, triton.next_power_of_2(n_cols))


def _is_tp_distributed(tp_group) -> bool:
    """True iff ``tp_group`` is a real multi-rank ProcessGroup."""
    return tp_group is not None and hasattr(tp_group, "size") and tp_group.size() > 1


class LigerVocabParallelCEFunction(torch.autograd.Function):
    """Autograd op for vocab-parallel cross-entropy. Backs both
    :class:`liger_kernel.transformers.LigerVocabParallelCrossEntropy` and
    :class:`liger_kernel.megatron.LigerMegatronCrossEntropy`.

    Forward layout:
      1. Per-token global max (cheap reduction on input dtype, cast result to fp32)
      2. AllReduce(MAX) (no-op at TP=1)
      3. Compute the target and local row sums in Triton
      4. AllReduce(SUM) of the target and the two normalizers
      5. Compute the loss and optional label smoothing

    Backward seeds the row statistics from the globally reduced values
    and reverses the local kernel. No further collectives are needed.

    All AllReduces are skipped when ``tp_group`` is None or has size 1, so the same
    code path serves TP=1 and TP>1.
    """

    @staticmethod
    def forward(
        ctx,
        vocab_parallel_logits: torch.Tensor,
        target: torch.Tensor,
        tp_group,
        ignore_index: int,
        label_smoothing: float,
        label_smoothing_formula: str,
        label_smoothing_mode: str,
    ) -> torch.Tensor:
        # Module wrappers already check this, but the Function is reachable directly
        # via ``liger_kernel.ops`` so guard here too to avoid an unhelpful
        # "not enough values to unpack" error from the shape destructuring below.
        if vocab_parallel_logits.dim() != 3:
            raise ValueError(
                f"vocab_parallel_logits must be 3-D ([seq, batch, vocab]); "
                f"got shape {tuple(vocab_parallel_logits.shape)}."
            )
        s, b, v_local = vocab_parallel_logits.shape
        BT = s * b

        tp_distributed = _is_tp_distributed(tp_group)
        if tp_distributed:
            rank = dist.get_rank(tp_group)
            world = dist.get_world_size(tp_group)
        else:
            rank, world = 0, 1
        vocab_start = rank * v_local

        # --- 1. Per-token global max (cheap; small output) ---
        # amax on the input dtype, cast the [S, B] result to fp32 for the kernel.
        # No full-buffer fp32 conversion.
        x = vocab_parallel_logits.contiguous()
        logits_max = x.amax(dim=-1).float()
        if tp_distributed:
            dist.all_reduce(logits_max, op=dist.ReduceOp.MAX, group=tp_group)

        # --- 2. Flatten target once ---
        flat_target = target.reshape(-1).contiguous().to(torch.int64)

        # --- 3. Kernel 1: shift, exp, sum_exp, predicted_local ---
        sum_logits = torch.empty(BT, device=x.device, dtype=torch.float32) if label_smoothing > 0 else None
        predicted_local = torch.empty(BT, device=x.device, dtype=torch.float32)
        # sum_exp with and without the target term, stacked so TP>1 reduces both in one AllReduce
        sum_exps_local = torch.empty(2, BT, device=x.device, dtype=torch.float32)
        sum_exp_local, sum_exp_others_local = sum_exps_local

        block_size = _select_block_size(v_local)
        num_warps = _get_num_warps(block_size)

        x_2d = x.view(BT, v_local)
        liger_vocab_parallel_ce_forward_kernel[(BT,)](
            X_ptr=x_2d,
            X_stride=x_2d.stride(0),
            sum_logits_ptr=sum_logits,
            logits_max_ptr=logits_max,
            Y_ptr=flat_target,
            pred_ptr=predicted_local,
            sum_exp_ptr=sum_exp_local,
            sum_exp_others_ptr=sum_exp_others_local,
            vocab_start=vocab_start,
            n_cols=v_local,
            ignore_index=ignore_index,
            BLOCK_SIZE=block_size,
            HAS_LABEL_SMOOTHING=label_smoothing > 0,
            num_warps=num_warps,
        )

        # --- 4. AllReduces (no-ops at TP=1) ---
        if tp_distributed:
            dist.all_reduce(predicted_local, op=dist.ReduceOp.SUM, group=tp_group)
            dist.all_reduce(sum_exps_local, op=dist.ReduceOp.SUM, group=tp_group)

        # --- 5. Loss ---
        # log(sum_exp) - predicted rounds to 0 once p_target rounds to 1; softplus over the other classes doesn't
        loss = F.softplus(torch.log(sum_exp_others_local) - predicted_local)

        # --- 6. Label smoothing (Python; chooses K, formula, averaging scope) ---
        if label_smoothing > 0:
            v_for_K = v_local * world if label_smoothing_mode == "global" else v_local
            if label_smoothing_formula == "megatron":
                alpha_eff = label_smoothing * v_for_K / (v_for_K - 1)
            else:  # "pytorch"
                alpha_eff = label_smoothing
            eps_eff = alpha_eff / v_for_K

            # Sum shifted logits directly. Taking the log of rounded
            # exponentials instead would underflow on long tails.
            sum_log_probs = sum_logits - v_local * torch.log(sum_exp_local)
            if label_smoothing_mode == "global" and tp_distributed:
                dist.all_reduce(sum_log_probs, op=dist.ReduceOp.SUM, group=tp_group)
            mean_log_probs = sum_log_probs / v_for_K
            loss = (1.0 - alpha_eff) * loss + alpha_eff * (-mean_log_probs)
        else:
            alpha_eff = 0.0
            eps_eff = 0.0

        # Mask ignored positions after the global reductions and smoothing.
        if ignore_index is not None:
            ignore_mask = flat_target == ignore_index
            loss = torch.where(ignore_mask, torch.zeros_like(loss), loss)

        ctx.save_for_backward(x_2d, logits_max, sum_exp_local, sum_exp_others_local, flat_target)
        ctx.alpha_eff = float(alpha_eff)
        ctx.eps_eff = float(eps_eff)
        ctx.has_smoothing = bool(label_smoothing > 0)
        ctx.vocab_start = vocab_start
        ctx.v_local = v_local
        ctx.ignore_index = ignore_index
        ctx.orig_shape = (s, b)
        ctx.block_size = block_size

        return loss.reshape(s, b)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, row_max, normalizer, others, target = ctx.saved_tensors
        dy = grad_output.contiguous().reshape(-1).float()
        dx = torch.zeros_like(x)

        # Chain rule across the Python loss and SUM collectives. The raw
        # target logit and the sum excluding it are separate outputs, so
        # at a dominant target the small derivative is never formed as p-1.
        seed = vtc.DuplicatedNoNeed.from_seed
        scale = dy / normalizer
        d_others = scale * (1.0 - ctx.alpha_eff)
        _vocab_parallel_ce_vjp[(x.shape[0],)](
            X_ptr=vtc.Duplicated(x, dx),
            X_stride=x.stride(0),
            sum_logits_ptr=seed(-dy * ctx.eps_eff) if ctx.has_smoothing else None,
            logits_max_ptr=vtc.Const(row_max),
            Y_ptr=vtc.Const(target),
            pred_ptr=seed(-others * d_others),
            sum_exp_ptr=seed(scale * ctx.alpha_eff),
            sum_exp_others_ptr=seed(d_others),
            vocab_start=ctx.vocab_start,
            n_cols=ctx.v_local,
            ignore_index=ctx.ignore_index,
            HAS_LABEL_SMOOTHING=ctx.has_smoothing,
            BLOCK_SIZE=ctx.block_size,
            num_warps=_get_num_warps(ctx.block_size),
        )
        grad_input = dx.view(*ctx.orig_shape, ctx.v_local)
        # 7 inputs to forward → 7 returns from backward (only the logits tensor has grad)
        return (grad_input, None, None, None, None, None, None)


def validate_formula_and_mode(label_smoothing_formula: str, label_smoothing_mode: str) -> None:
    """Shared validation used by the Module wrappers in transformers/ and megatron/."""
    if label_smoothing_formula not in _FORMULAS:
        raise ValueError(f"label_smoothing_formula must be one of {_FORMULAS}, got {label_smoothing_formula!r}.")
    if label_smoothing_mode not in _MODES:
        raise ValueError(f"label_smoothing_mode must be one of {_MODES}, got {label_smoothing_mode!r}.")
