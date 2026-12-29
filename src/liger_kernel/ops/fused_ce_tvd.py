"""Fused cross-entropy + total-variation-distance over a vocabulary axis.

Distillation objectives that mix a hard-label term with a distributional
distance term normally pay for two full ``(BT, V)`` float32 softmax temporaries
plus a third buffer for the saved gradient. This op computes both terms in a
single streaming pass over the vocabulary and keeps only ``O(BT)`` state for the
backward pass, recomputing the two distributions from the logits that the caller
already holds.

Both terms are returned *unreduced*, one value per token, so the caller keeps
ownership of masking, per-token weighting, and normalization. That matters when
the denominator is not simply the token count -- for example when it is summed
across a data-parallel group before the division happens.
"""

from typing import Optional
from typing import Tuple

import torch
import triton
import triton.language as tl
import vtc

from liger_kernel.ops.utils import device_context
from liger_kernel.ops.utils import ensure_contiguous
from liger_kernel.ops.utils import target_nll

# Vocabularies are streamed in tiles, so this bounds the tile rather than the
# row. Matching ops/tvd.py keeps register pressure comparable.
MAX_FUSED_SIZE = 65536 // 4


def get_num_warps(BLOCK_SIZE: int) -> int:
    num_warps = 4
    if BLOCK_SIZE >= 32768:
        num_warps = 32
    elif BLOCK_SIZE >= 8192:
        num_warps = 16
    elif BLOCK_SIZE >= 2048:
        num_warps = 8

    return num_warps


@triton.jit
def _fused_ce_tvd_forward_kernel(
    student_ptr,
    student_stride,
    teacher_ptr,
    teacher_stride,
    target_ptr,
    ce_ptr,
    tvd_ptr,
    student_lse_ptr,
    teacher_lse_ptr,
    n_cols: tl.constexpr,
    ignore_index: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    RECENTER: tl.constexpr = False,
):
    """One program per token row.

    Write the losses and the row log-sum-exps for reverse.
    """
    pid = tl.program_id(0).to(tl.int64)
    student_ptr += pid * student_stride
    teacher_ptr += pid * teacher_stride

    target = tl.load(target_ptr + pid)
    if target == ignore_index:
        tl.store(ce_ptr + pid, 0.0)
        tl.store(tvd_ptr + pid, 0.0)
        # Sentinel log-sum-exps are never consumed: backward returns early on
        # the same predicate.
        if not RECENTER:
            tl.store(student_lse_ptr + pid, 0.0)
            tl.store(teacher_lse_ptr + pid, 0.0)
        return

    base_offsets = tl.arange(0, BLOCK_SIZE)

    # For reverse, use the existing LSEs as fixed shifts. The student
    # still needs an active denominator, even though its mass is one
    # in exact arithmetic. The teacher is constant.
    student_shift = tl.load(student_lse_ptr + pid) if RECENTER else -float("inf")
    teacher_shift = tl.load(teacher_lse_ptr + pid) if RECENTER else -float("inf")
    student_sumexp_others = 0.0
    student_sumexp = 0.0
    teacher_sumexp = 0.0
    student_at_target = 0.0
    for i in range(0, n_cols, BLOCK_SIZE):
        offsets = i + base_offsets
        mask = offsets < n_cols
        student = tl.load(student_ptr + offsets, mask=mask, other=-float("inf")).to(tl.float32)
        if RECENTER:
            # Extract the selected value out of this same load so AD
            # can fold its contribution into a full-row gradient store.
            student_at_target += tl.sum(tl.where(offsets == target, student, 0.0), axis=0)
            new_shift = student_shift
            scale = 1.0
        else:
            teacher = tl.load(teacher_ptr + offsets, mask=mask, other=-float("inf")).to(tl.float32)
            new_teacher_shift = tl.maximum(teacher_shift, tl.max(teacher, axis=0))
            teacher_sumexp = teacher_sumexp * tl.exp(teacher_shift - new_teacher_shift) + tl.sum(
                tl.exp(teacher - new_teacher_shift), axis=0
            )
            teacher_shift = new_teacher_shift
            new_shift = tl.maximum(student_shift, tl.max(student, axis=0))
            scale = tl.exp(student_shift - new_shift)
        mass = tl.exp(student - new_shift)
        if not RECENTER:
            student_sumexp = student_sumexp * scale + tl.sum(mass, axis=0)
        # Keep the CE accurate when the target probability rounds to one.
        student_sumexp_others = student_sumexp_others * scale + tl.sum(tl.where(offsets != target, mass, 0.0), axis=0)
        student_shift = new_shift

    if RECENTER:
        student_lse = student_shift
        teacher_lse = teacher_shift
        normalizer = student_sumexp_others + tl.exp(student_at_target - student_shift)
    else:
        student_at_target = tl.load(student_ptr + target).to(tl.float32)
        student_lse = student_shift + tl.log(student_sumexp)
        teacher_lse = teacher_shift + tl.log(teacher_sumexp)
        normalizer = 1.0

    # Pass 2 computes total variation.
    abs_diff_sum = 0.0
    for i in range(0, n_cols, BLOCK_SIZE):
        offsets = i + base_offsets
        mask = offsets < n_cols

        student = tl.load(student_ptr + offsets, mask=mask, other=-float("inf")).to(tl.float32)
        teacher = tl.load(teacher_ptr + offsets, mask=mask, other=-float("inf")).to(tl.float32)

        # Masked lanes carry -inf, so both probabilities vanish and contribute
        # nothing to either accumulator.
        student_mass = tl.exp(student - student_lse)
        q = tl.exp(teacher - teacher_lse)
        diff = student_mass / normalizer - q
        # Compare the actual forward probabilities. Renormalizing may
        # otherwise break exact ties, which use the zero subgradient.
        distance = tl.where(student_mass > q, diff, tl.where(student_mass < q, -diff, 0.0))
        abs_diff_sum += tl.sum(distance, axis=0)

    tl.store(ce_ptr + pid, target_nll(student_at_target, student_shift, student_sumexp_others))
    tl.store(tvd_ptr + pid, 0.5 * abs_diff_sum)
    if not RECENTER:
        tl.store(student_lse_ptr + pid, student_lse)
        tl.store(teacher_lse_ptr + pid, teacher_lse)


_fused_ce_tvd_vjp = vtc.autodiff(
    _fused_ce_tvd_forward_kernel,
    fast_math=True,
    zeroed_grad_args=("student_ptr",),
)


def fused_ce_tvd_forward(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    target: torch.Tensor,
    ignore_index: int,
):
    BT, V = student_logits.shape

    BLOCK_SIZE = min(MAX_FUSED_SIZE, triton.next_power_of_2(V))
    num_warps = get_num_warps(BLOCK_SIZE)

    ce = torch.empty(BT, device=student_logits.device, dtype=torch.float32)
    tvd = torch.empty(BT, device=student_logits.device, dtype=torch.float32)
    student_lse = torch.empty(BT, device=student_logits.device, dtype=torch.float32)
    teacher_lse = torch.empty(BT, device=student_logits.device, dtype=torch.float32)

    with device_context(student_logits.device):
        _fused_ce_tvd_forward_kernel[(BT,)](
            student_logits,
            student_logits.stride(0),
            teacher_logits,
            teacher_logits.stride(0),
            target,
            ce,
            tvd,
            student_lse,
            teacher_lse,
            V,
            ignore_index=ignore_index,
            BLOCK_SIZE=BLOCK_SIZE,
            num_warps=num_warps,
        )

    return ce, tvd, student_lse, teacher_lse


def fused_ce_tvd_backward(
    grad_ce: torch.Tensor,
    grad_tvd: torch.Tensor,
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    target: torch.Tensor,
    student_lse: torch.Tensor,
    teacher_lse: torch.Tensor,
    ignore_index: int,
) -> torch.Tensor:
    BT, V = student_logits.shape

    BLOCK_SIZE = min(MAX_FUSED_SIZE, triton.next_power_of_2(V))
    num_warps = get_num_warps(BLOCK_SIZE)

    grad_student = torch.zeros_like(student_logits)
    with device_context(student_logits.device):
        _fused_ce_tvd_vjp[(BT,)](
            vtc.Duplicated(student_logits, grad_student),
            student_logits.stride(0),
            vtc.Const(teacher_logits),
            teacher_logits.stride(0),
            vtc.Const(target),
            vtc.DuplicatedNoNeed.from_seed(grad_ce),
            vtc.DuplicatedNoNeed.from_seed(grad_tvd),
            vtc.Const(student_lse),
            vtc.Const(teacher_lse),
            V,
            ignore_index=ignore_index,
            BLOCK_SIZE=BLOCK_SIZE,
            num_warps=num_warps,
            RECENTER=True,
        )

    return grad_student


class LigerFusedCETVDFunction(torch.autograd.Function):
    """Per-token cross-entropy and total variation distance in one pass."""

    @staticmethod
    @ensure_contiguous
    def forward(
        ctx,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        target: torch.Tensor,
        ignore_index: int = -100,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            student_logits: ``(BT, V)`` logits of the model being trained.
            teacher_logits: ``(BT, V)`` reference logits. Treated as a constant;
                no gradient flows back through this argument.
            target: ``(BT,)`` hard labels for the cross-entropy term.
            ignore_index: rows whose target equals this value produce zero for
                both terms and a zero gradient.

        Returns:
            ``(ce, tvd)``, both ``(BT,)`` float32 and both unreduced. ``tvd`` is
            ``0.5 * sum_v |p_v - q_v|``, matching :mod:`liger_kernel.ops.tvd`.
        """
        if student_logits.shape != teacher_logits.shape:
            raise ValueError(
                f"student_logits and teacher_logits must have the same shape. "
                f"Got {tuple(student_logits.shape)} and {tuple(teacher_logits.shape)}."
            )
        if student_logits.ndim != 2:
            raise ValueError(f"student_logits must be 2D (BT, V). Got {student_logits.ndim}D.")
        if target.shape != (student_logits.shape[0],):
            raise ValueError(f"target must have shape ({student_logits.shape[0]},). Got {tuple(target.shape)}.")

        ce, tvd, student_lse, teacher_lse = fused_ce_tvd_forward(student_logits, teacher_logits, target, ignore_index)

        # Only O(BT) state is retained; the distributions are rebuilt in the
        # backward pass from logits the caller already keeps alive.
        ctx.save_for_backward(student_logits, teacher_logits, target, student_lse, teacher_lse)
        ctx.ignore_index = ignore_index

        return ce, tvd

    @staticmethod
    @ensure_contiguous
    def backward(
        ctx,
        grad_ce: torch.Tensor,
        grad_tvd: torch.Tensor,
    ) -> Tuple[Optional[torch.Tensor], None, None, None]:
        student_logits, teacher_logits, target, student_lse, teacher_lse = ctx.saved_tensors

        grad_student = fused_ce_tvd_backward(
            grad_ce,
            grad_tvd,
            student_logits,
            teacher_logits,
            target,
            student_lse,
            teacher_lse,
            ctx.ignore_index,
        )

        return grad_student, None, None, None
