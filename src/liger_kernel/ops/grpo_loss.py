import torch
import triton
import triton.language as tl
import vtc

from liger_kernel.ops.utils import exp_excess
from liger_kernel.ops.utils import target_nll

# Loss type constants for Triton constexpr branching
# GRPO/DAPO/BNPO/DR_GRPO all use the same per-token loss computation (standard PPO clipping)
_LOSS_TYPE_GRPO: tl.constexpr = tl.constexpr(0)
_LOSS_TYPE_CISPO: tl.constexpr = tl.constexpr(1)
_LOSS_TYPE_SAPO: tl.constexpr = tl.constexpr(2)
_LOSS_TYPE_VESPO: tl.constexpr = tl.constexpr(3)

_str_to_loss_type = {
    "grpo": _LOSS_TYPE_GRPO.value,
    "dapo": _LOSS_TYPE_GRPO.value,
    "bnpo": _LOSS_TYPE_GRPO.value,
    "dr_grpo": _LOSS_TYPE_GRPO.value,
    "luspo": _LOSS_TYPE_GRPO.value,
    "cispo": _LOSS_TYPE_CISPO.value,
    "sapo": _LOSS_TYPE_SAPO.value,
    "vespo": _LOSS_TYPE_VESPO.value,
}


@triton.jit
def _selected_logp(LOGITS, idx, SHIFT_LOGITS, TEMPERATURE: tl.constexpr, N: tl.constexpr, BLOCK_N: tl.constexpr):
    m_i = float("-inf")
    l_others = 0.0
    for start in range(0, N, BLOCK_N):
        cols = start + tl.arange(0, BLOCK_N)
        logits = tl.load(LOGITS + cols, mask=cols < N, other=float("-inf")).to(tl.float32) / TEMPERATURE
        # The row shift cancels in target_nll. Use a passive alias when
        # generating its VJP so it contributes no rounding error at the max.
        if SHIFT_LOGITS is None:
            shift = logits
        else:
            shift = tl.load(SHIFT_LOGITS + cols, mask=cols < N, other=float("-inf")).to(tl.float32) / TEMPERATURE
        new_m_i = tl.maximum(m_i, tl.max(shift))
        alpha = tl.exp(m_i - new_m_i)
        l_others = l_others * alpha + tl.sum(tl.where(cols != idx, tl.exp(logits - new_m_i), 0.0))
        m_i = new_m_i

    x = tl.load(LOGITS + idx).to(tl.float32) / TEMPERATURE
    return -target_nll(x, m_i, l_others)


@triton.jit
def _selective_log_softmax_kernel(
    LOGITS,
    INPUT_IDS,
    LOG_P,
    MASK,
    TEMPERATURE: tl.constexpr,
    stride_input_ids_b,
    stride_input_ids_l,
    stride_mask_b,
    stride_mask_l,
    L: tl.constexpr,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr = 4096,
    SHIFT_LOGITS=None,
):
    off_b = tl.program_id(0).cast(tl.int64)
    off_l = tl.program_id(1).cast(tl.int64)

    LOGITS += off_b * (L + 1) * N + off_l * N
    INPUT_IDS += off_b * stride_input_ids_b + off_l * stride_input_ids_l
    LOG_P += off_b * L + off_l

    if MASK is not None:
        MASK += off_b * stride_mask_b + off_l * stride_mask_l
        not_skip = tl.load(MASK)
        if not_skip == 0:
            return

    idx = tl.load(INPUT_IDS)
    if SHIFT_LOGITS is not None:
        SHIFT_LOGITS += off_b * (L + 1) * N + off_l * N
    logp = _selected_logp(LOGITS, idx, SHIFT_LOGITS, TEMPERATURE, N, BLOCK_N)
    tl.store(LOG_P, logp)


_selected_vjp = vtc.autodiff(_selective_log_softmax_kernel, fast_math=True, zeroed_grad_args=("LOGITS",))


@torch.no_grad
def fused_selective_log_softmax(logits: torch.Tensor, input_ids: torch.Tensor, temperature: float = 0.9, mask=None):
    assert logits.is_contiguous()
    B, L_ADD_1, N = logits.shape
    L = L_ADD_1 - 1
    input_ids = input_ids[:, -L:]
    if mask is not None:
        mask = mask[:, -L:]
    log_p = torch.zeros(B, L, dtype=torch.float32, device=logits.device)
    kwargs = {"BLOCK_N": 2048, "num_stages": 4, "num_warps": 1}
    _selective_log_softmax_kernel[(B, L)](
        logits,
        input_ids,
        log_p,
        mask,
        temperature,
        input_ids.stride(0),
        input_ids.stride(1),
        mask.stride(0) if mask is not None else 0,
        mask.stride(1) if mask is not None else 0,
        L,
        N,
        SHIFT_LOGITS=None,
        **kwargs,
    )
    return log_p


# @triton.autotune([triton.Config({"BLOCK_N":BLOCK_N}, num_stages=ns, num_warps=nw)
#                   for BLOCK_N in [2048, 4096, 8192]
#                   for ns in [1, 2, 4]
#                   for nw in [1, 2, 4, 8, 16]],
#                   key=['N'])
@triton.jit
def _grpo_loss_fwd_kernel(
    LOGITS,
    OLD_LOGP,
    REF_LOGP,
    INPUT_IDS,
    COMPLETION_MASK,
    ADVANTAGES,
    VLLM_IS_RATIO,
    VLLM_IS_RATIO_STRIDE,
    PHI_SEQ,  # VESPO gamma weight per sequence (B,) or None
    LOSS,
    LOGP,
    KL,
    IS_CLIPPED,
    # constexpr for the fp64 reason in _selective_log_softmax_kernel above.
    TEMPERATURE: tl.constexpr,
    BETA: tl.constexpr,
    EPS_LOW: tl.constexpr,
    EPS_HIGH: tl.constexpr,
    LOSS_TYPE: tl.constexpr,
    SAPO_TEMP_POS: tl.constexpr,
    SAPO_TEMP_NEG: tl.constexpr,
    DELTA: tl.constexpr,
    USE_BIAS_CORRECTION_KL: tl.constexpr,
    L: tl.constexpr,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr = 4096,
    DETACHED_LOGP=None,
    SHIFT_LOGITS=None,
):
    off_b = tl.program_id(0).cast(tl.int64)
    off_l = tl.program_id(1).cast(tl.int64)

    if COMPLETION_MASK is not None:
        COMPLETION_MASK += off_b * L + off_l
        not_skip = tl.load(COMPLETION_MASK)
        if not_skip == 0:
            return

    LOGITS += off_b * (L + 1) * N + off_l * N
    INPUT_IDS += off_b * L + off_l
    ADVANTAGES += off_b
    LOSS += off_b * L + off_l

    idx = tl.load(INPUT_IDS)
    if SHIFT_LOGITS is not None:
        SHIFT_LOGITS += off_b * (L + 1) * N + off_l * N
    logp = _selected_logp(LOGITS, idx, SHIFT_LOGITS, TEMPERATURE, N, BLOCK_N)
    if OLD_LOGP is None:
        old_logp = logp
    else:
        OLD_LOGP += off_b * L + off_l
        old_logp = tl.load(OLD_LOGP).to(tl.float32)
    coef_1 = tl.exp(logp - old_logp)
    advantage = tl.load(ADVANTAGES).to(tl.float32)

    # Branch based on loss type
    if LOSS_TYPE == 0:  # GRPO/DAPO/BNPO/DR_GRPO: standard PPO clipping
        coef_2 = tl.minimum(tl.maximum(coef_1, 1 - EPS_LOW), 1 + EPS_HIGH)
        is_low_clipped = (coef_1 < 1 - EPS_LOW) & (advantage < 0)
        is_high_clipped = (coef_1 > 1 + EPS_HIGH) & (advantage > 0)
        is_clipped = is_low_clipped | is_high_clipped
        # Apply delta (two-sided clipping from INTELLECT-2) to coef_1
        if DELTA != 0.0:
            coef_1 = tl.minimum(coef_1, DELTA)
        per_token_loss1 = coef_1 * advantage
        per_token_loss2 = coef_2 * advantage
        per_token_loss = -tl.minimum(per_token_loss1, per_token_loss2)

    elif LOSS_TYPE == 1:  # CISPO: upper-bound only clipping, detached, multiply by logp
        # Reference: MiniMax-M1 technical report
        # https://github.com/huggingface/trl/blob/035c3ff151b953ca72cdfe0ee966bc1469a26fde/trl/trainer/grpo_trainer.py#L2030
        if DETACHED_LOGP is None:
            ratio = coef_1
        else:
            # CISPO treats the sampling weight as a constant, including
            # when the differentiable KL term uses a live ratio.
            saved = tl.load(DETACHED_LOGP + off_b * L + off_l)
            ratio = tl.exp(saved - old_logp)
        coef_2 = tl.minimum(ratio, EPS_HIGH)
        per_token_loss = -coef_2 * advantage * logp  # includes logp term
        is_clipped = (coef_1 > EPS_HIGH) & (advantage > 0)

    elif LOSS_TYPE == 2:  # SAPO: soft adaptive policy optimization with sigmoid gating
        # Reference: https://huggingface.co/papers/2511.20347
        # Formula: sigmoid(τ * (ρ - 1)) * 4 / τ
        temperature = tl.where(advantage > 0, SAPO_TEMP_POS, SAPO_TEMP_NEG)
        sigmoid_input = temperature * (coef_1 - 1.0)
        sapo_coef = tl.sigmoid(sigmoid_input) * 4.0 / temperature
        per_token_loss = -sapo_coef * advantage
        is_clipped = 0.0  # SAPO has no clipping concept

    elif LOSS_TYPE == 3:  # VESPO: detached gamma weighting phi(w) on per-token logp
        # Reference: TRL grpo_trainer.get_gamma_weights / chunked_loss/grpo_loss.py
        # phi_seq is precomputed per-sequence, vllm correction is folded into phi_seq.
        phi_seq = tl.load(PHI_SEQ + off_b).to(tl.float32)
        per_token_loss = -phi_seq * advantage * logp
        is_clipped = 0.0  # VESPO has no clipping concept

    # Apply vLLM importance sampling correction BEFORE adding KL penalty
    # VESPO folds this into phi_seq (in log space), so we skip it here.
    if VLLM_IS_RATIO is not None and LOSS_TYPE != 3:
        # Use modulo to support both (B, L) per-token and (B, 1) per-sequence shapes
        vllm_is_ratio = tl.load(VLLM_IS_RATIO + off_b * VLLM_IS_RATIO_STRIDE + off_l % VLLM_IS_RATIO_STRIDE).to(
            tl.float32
        )
        per_token_loss = per_token_loss * vllm_is_ratio

    if BETA != 0.0:
        REF_LOGP += off_b * L + off_l
        ref_logp = tl.load(REF_LOGP).to(tl.float32)
        kl = exp_excess(ref_logp - logp)
        if USE_BIAS_CORRECTION_KL:
            # Importance-sampling-corrected KL (DeepSeek-V3.2): kl *= coef_1
            kl = kl * tl.exp(logp - old_logp)
        per_token_loss += BETA * kl
        if KL is not None:
            tl.store(KL + off_b * L + off_l, kl)

    tl.store(LOSS, per_token_loss)
    if LOGP is not None:
        tl.store(LOGP + off_b * L + off_l, logp)
        tl.store(IS_CLIPPED + off_b * L + off_l, is_clipped)


_grpo_vjp = vtc.autodiff(_grpo_loss_fwd_kernel, fast_math=True, zeroed_grad_args=("LOGITS",))


@triton.jit
def _grpo_loss_fwd_kernel_seq(
    LOGP,
    OLD_LOGP,
    REF_LOGP,
    COMPLETION_MASK,
    ADVANTAGES,
    VLLM_IS_RATIO,
    VLLM_IS_RATIO_STRIDE,
    LOSS,
    KL,
    IS_CLIPPED,
    BETA: tl.constexpr,
    USE_BIAS_CORRECTION_KL: tl.constexpr,
    EPS_LOW: tl.constexpr,
    EPS_HIGH: tl.constexpr,
    DELTA: tl.constexpr,
    L: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    # Keep the sequence reduction in the primal so its VJP propagates
    # the effects of clipping and KL correction across all valid tokens.
    b = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_L)
    offs = b * L + cols
    valid = cols < L
    if COMPLETION_MASK is not None:
        valid = valid & (tl.load(COMPLETION_MASK + offs, mask=valid, other=0) != 0)
    logp = tl.load(LOGP + offs, mask=valid, other=0.0).to(tl.float32)
    old = tl.load(OLD_LOGP + offs, mask=valid, other=0.0).to(tl.float32)
    length = tl.maximum(tl.sum(valid.to(tl.float32), axis=0), 1.0)
    ratio = tl.exp(tl.sum(logp - old, axis=0) / length)
    advantage = tl.load(ADVANTAGES + b).to(tl.float32)
    clipped = tl.minimum(tl.maximum(ratio, 1.0 - EPS_LOW), 1.0 + EPS_HIGH)
    raw = ratio
    if DELTA != 0.0:
        raw = tl.minimum(raw, DELTA)
    loss = -tl.minimum(raw * advantage, clipped * advantage)
    if VLLM_IS_RATIO is not None:
        idx = b * VLLM_IS_RATIO_STRIDE + cols % VLLM_IS_RATIO_STRIDE
        loss = loss * tl.load(VLLM_IS_RATIO + idx, mask=valid, other=0.0).to(tl.float32)
    if BETA != 0.0:
        ref = tl.load(REF_LOGP + offs, mask=valid, other=0.0).to(tl.float32)
        kl = exp_excess(ref - logp)
        if USE_BIAS_CORRECTION_KL:
            kl *= ratio
        loss = loss + BETA * kl
        if KL is not None:
            tl.store(KL + offs, kl, mask=valid)
    tl.store(LOSS + offs, loss, mask=valid)
    if IS_CLIPPED is not None:
        flag = ((ratio < 1.0 - EPS_LOW) & (advantage < 0)) | ((ratio > 1.0 + EPS_HIGH) & (advantage > 0))
        tl.store(IS_CLIPPED + offs, flag, mask=valid)


_sequence_vjp = vtc.autodiff(_grpo_loss_fwd_kernel_seq, fast_math=True, zeroed_grad_args=("LOGP",))


def _compute_dapo_normalizer(completion_mask, num_items_in_batch=None):
    """Per-process normalizer for DAPO/CISPO.

    When ``num_items_in_batch`` is provided it is used directly, matching TRL's
    ``num_items_in_batch / num_processes`` (total active tokens across the entire
    generation batch including all gradient-accumulation micro-batches × all
    processes). Falling back to the current micro-batch's mask biases per-token
    weights by micro-batch size when grad-accum micro-batches have unequal
    completion lengths.
    """
    world_size = 1
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        world_size = torch.distributed.get_world_size()

    if num_items_in_batch is not None:
        if isinstance(num_items_in_batch, torch.Tensor):
            normalizer = num_items_in_batch.to(device=completion_mask.device, dtype=torch.float32)
        else:
            normalizer = torch.as_tensor(float(num_items_in_batch), device=completion_mask.device, dtype=torch.float32)
        normalizer = normalizer / world_size
        return torch.clamp(normalizer, min=1.0)

    normalizer = completion_mask.to(torch.float32).sum()
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        normalizer = normalizer.clone()
        torch.distributed.all_reduce(normalizer, op=torch.distributed.ReduceOp.SUM)
    normalizer = normalizer / world_size
    return torch.clamp(normalizer, min=1.0)


def _reduce_loss(per_token_loss, mask, loss_type, max_completion_length, B, L, num_items_in_batch=None):
    """Apply loss reduction based on loss_type."""
    if loss_type == "grpo" or loss_type == "sapo":
        return ((per_token_loss * mask).sum(-1) / mask.sum(-1).clamp(min=1.0)).mean()
    elif loss_type == "bnpo":
        return (per_token_loss * mask).sum() / mask.sum().clamp(min=1.0)
    elif loss_type == "dr_grpo":
        max_len = max_completion_length if max_completion_length is not None else L
        return (per_token_loss * mask).sum() / (B * max_len)
    elif loss_type == "dapo" or loss_type == "cispo" or loss_type == "vespo":
        return (per_token_loss * mask).sum() / _compute_dapo_normalizer(mask, num_items_in_batch=num_items_in_batch)
    elif loss_type == "luspo":
        return (per_token_loss * mask.sum(-1, keepdim=True)).mean()
    raise ValueError(
        f"Unknown loss_type: {loss_type}. Expected one of: grpo, bnpo, dr_grpo, dapo, cispo, sapo, luspo, vespo"
    )


class GrpoLossFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        logits,
        old_logp,
        ref_logp,
        completion_ids,
        advantages,
        completion_mask,
        temperature,
        beta,
        eps_low,
        eps_high,
        inplace,
        loss_type="grpo",
        max_completion_length=None,
        reduce=True,
        importance_sampling_level="token",
        sapo_temperature_pos=1.0,
        sapo_temperature_neg=1.05,
        vllm_is_ratio=None,
        delta=None,
        use_bias_correction_kl=False,
        num_items_in_batch=None,
        phi_seq=None,
    ):
        assert logits.is_contiguous() and completion_ids.is_contiguous()
        assert old_logp is None or old_logp.is_contiguous()
        assert (ref_logp is not None and ref_logp.is_contiguous()) if beta != 0.0 else True
        assert importance_sampling_level in ("token", "sequence"), (
            f"importance_sampling_level must be 'token' or 'sequence', got {importance_sampling_level}"
        )

        # Validate loss_type
        if loss_type not in _str_to_loss_type:
            raise ValueError(f"Unknown loss_type '{loss_type}'. Supported types: {list(_str_to_loss_type.keys())}")

        # Validate delta + loss_type combinations
        if delta is not None and loss_type in ("cispo", "sapo", "vespo"):
            raise ValueError(f"delta (two-sided clipping) is not supported for loss_type='{loss_type}'.")

        # Map delta to float for Triton (Triton can't handle None)
        delta_val = 0.0 if delta is None else float(delta)

        # Validate sequence-level + loss_type combinations
        if importance_sampling_level == "sequence" and loss_type in ("cispo", "sapo", "vespo"):
            raise ValueError(
                f"Sequence-level importance sampling is not supported for loss_type='{loss_type}'. "
                f"Use importance_sampling_level='token' instead."
            )

        # Validate SAPO temperatures to prevent division by zero or numerical instability
        if loss_type == "sapo":
            if sapo_temperature_pos <= 0:
                raise ValueError(f"sapo_temperature_pos must be positive, got {sapo_temperature_pos}")
            if sapo_temperature_neg <= 0:
                raise ValueError(f"sapo_temperature_neg must be positive, got {sapo_temperature_neg}")

        # Convert loss_type string to integer for Triton constexpr
        loss_type_int = _str_to_loss_type[loss_type]

        B, L_ADD_1, N = logits.shape
        L = L_ADD_1 - 1

        if advantages.ndim != 1 or advantages.shape[0] != B:
            raise ValueError("advantages must have shape (B,)")
        # Forward and backward kernels read one contiguous advantage per sequence.
        advantages = advantages.contiguous()

        # VESPO requires phi_seq pre-computed by the caller (uses get_gamma_weights).
        if loss_type == "vespo":
            if phi_seq is None:
                raise ValueError("loss_type='vespo' requires phi_seq pre-computed (use the triton_grpo_loss wrapper).")
            assert phi_seq.shape in ((B,), (B, 1)), f"phi_seq must be (B,) or (B, 1), got {tuple(phi_seq.shape)}"
            phi_seq = phi_seq.reshape(-1).contiguous()
        else:
            phi_seq = None

        if completion_mask is not None:
            assert completion_mask.is_contiguous()

        mask = completion_mask.float() if completion_mask is not None else torch.ones(B, L, device=logits.device)

        # Handle vLLM IS ratio
        vllm_is_ratio_ptr = None
        vllm_is_ratio_stride = L  # default to per-token (unused when ptr is None)
        if vllm_is_ratio is not None:
            assert vllm_is_ratio.dim() in (1, 2), (
                f"vllm_is_ratio must be 1D (B,) or 2D (B, L) / (B, 1), got {vllm_is_ratio.dim()}D"
            )
            if vllm_is_ratio.dim() == 2:
                assert vllm_is_ratio.shape[0] == B and vllm_is_ratio.shape[1] in (1, L), (
                    f"vllm_is_ratio shape must be ({B}, 1) or ({B}, {L}), got {tuple(vllm_is_ratio.shape)}"
                )
            else:
                assert vllm_is_ratio.shape[0] == B, (
                    f"vllm_is_ratio shape must be ({B},), got {tuple(vllm_is_ratio.shape)}"
                )
            vllm_is_ratio = vllm_is_ratio.contiguous()
            vllm_is_ratio_ptr = vllm_is_ratio
            vllm_is_ratio_stride = vllm_is_ratio.shape[1] if vllm_is_ratio.dim() > 1 else 1

        # Allocate outputs
        loss = torch.zeros(B, L, device=logits.device, dtype=torch.float32)
        is_clipped = torch.zeros_like(loss)
        kl = torch.zeros_like(loss) if beta != 0.0 else None

        if importance_sampling_level == "sequence":
            completion_ids = completion_ids[:, -L:]
            logp = fused_selective_log_softmax(logits, completion_ids, temperature, completion_mask)
            _grpo_loss_fwd_kernel_seq[(B,)](
                logp,
                logp if old_logp is None else old_logp,
                ref_logp,
                completion_mask,
                advantages,
                vllm_is_ratio_ptr,
                vllm_is_ratio_stride,
                loss,
                kl,
                is_clipped,
                beta,
                use_bias_correction_kl,
                eps_low,
                eps_high,
                delta_val,
                L,
                triton.next_power_of_2(L),
            )
        else:
            # Token-level: use optimized Triton kernel with LOSS_TYPE branching
            kwargs = {"BLOCK_N": 2048, "num_stages": 2, "num_warps": 1}
            logp = torch.zeros_like(loss)
            _grpo_loss_fwd_kernel[(B, L)](
                logits,
                old_logp,
                ref_logp,
                completion_ids,
                completion_mask,
                advantages,
                vllm_is_ratio_ptr,
                vllm_is_ratio_stride,
                phi_seq,  # PHI_SEQ (B,) for VESPO, None otherwise
                loss,
                logp,
                kl,
                is_clipped,
                temperature,
                beta,
                eps_low,
                eps_high,
                loss_type_int,
                sapo_temperature_pos,
                sapo_temperature_neg,
                delta_val,
                use_bias_correction_kl,
                L,
                N,
                DETACHED_LOGP=None,
                SHIFT_LOGITS=None,
                **kwargs,
            )
        ctx.save_for_backward(
            logits,
            old_logp,
            ref_logp,
            completion_ids,
            advantages,
            completion_mask,
            logp,
            mask,
            vllm_is_ratio_ptr,
            phi_seq,
        )

        ctx.infos = (
            temperature,
            beta,
            eps_low,
            eps_high,
            inplace,
            loss_type,
            loss_type_int,
            sapo_temperature_pos,
            sapo_temperature_neg,
            max_completion_length,
            B,
            L,
            importance_sampling_level,
            vllm_is_ratio_stride,
            reduce,
            delta_val,
            use_bias_correction_kl,
            num_items_in_batch,
        )

        # Compute metrics before reduction
        mask_sum = mask.sum().clamp(min=1.0)
        kl_mean = (kl * mask).sum() / mask_sum if kl is not None else None
        clip_ratio = (is_clipped.float() * mask).sum() / mask_sum

        if not reduce:
            loss_out = loss * mask
            kl_out = kl * mask if kl is not None else None
            is_clipped_out = is_clipped * mask
            return loss_out, kl_out, is_clipped_out

        reduced_loss = _reduce_loss(
            loss, mask, loss_type, max_completion_length, B, L, num_items_in_batch=num_items_in_batch
        )
        return reduced_loss, kl_mean, clip_ratio

    @staticmethod
    def backward(ctx, *args):
        dloss_input = args[0]
        saved_tensors = ctx.saved_tensors
        (
            temperature,
            beta,
            eps_low,
            eps_high,
            inplace,
            loss_type,
            loss_type_int,
            sapo_temperature_pos,
            sapo_temperature_neg,
            max_completion_length,
            B,
            L,
            importance_sampling_level,
            vllm_is_ratio_stride,
            reduce,
            delta_val,
            use_bias_correction_kl,
            num_items_in_batch,
        ) = ctx.infos

        (
            logits,
            old_logp,
            ref_logp,
            completion_ids,
            advantages,
            completion_mask,
            logp,
            mask,
            vllm_is_ratio,
            phi_seq,
        ) = saved_tensors

        N = logits.shape[-1]

        # Compute per-token gradient scaling based on loss_type
        if not reduce:
            dloss = dloss_input
        elif loss_type == "grpo" or loss_type == "sapo":
            seq_lens_bwd = mask.sum(-1, keepdim=True).clamp(min=1.0)
            dloss = dloss_input * mask / (seq_lens_bwd * B)
        elif loss_type == "bnpo":
            dloss = dloss_input * mask / mask.sum().clamp(min=1.0)
        elif loss_type == "dr_grpo":
            max_len = max_completion_length if max_completion_length is not None else L
            dloss = dloss_input * mask / (B * max_len)
        elif loss_type == "dapo" or loss_type == "cispo" or loss_type == "vespo":
            dloss = dloss_input * mask / _compute_dapo_normalizer(mask, num_items_in_batch=num_items_in_batch)
        elif loss_type == "luspo":
            # loss = mean(per_token_loss * seq_lens), mean divides by B*L
            seq_lens_bwd = mask.sum(-1, keepdim=True).clamp(min=1.0)
            # The VJP takes one seed per token. The
            # per-sequence (B, 1) scale must be materialized as a (B, L) tensor like the other loss types.
            dloss = (dloss_input * seq_lens_bwd / (B * L)).expand(B, L).contiguous()
        else:
            raise ValueError(f"Unknown loss_type: {loss_type}")

        # Let a program consume typical vocabulary rows in one or two tiles.
        block_n = min(16384, triton.next_power_of_2(N))
        kwargs = {"BLOCK_N": block_n, "num_stages": 1, "num_warps": 8 if block_n >= 8192 else 4}

        def passive(tensor):
            return vtc.Const(tensor) if tensor is not None else None

        # A missing old policy means a detached copy of the current
        # log probability. Keep it passive even though the ratio is one.
        dlogits = torch.zeros_like(logits)
        if importance_sampling_level == "sequence":
            dlogp = torch.zeros_like(logp)
            _sequence_vjp[(B,)](
                vtc.Duplicated(logp, dlogp),
                passive(logp if old_logp is None else old_logp),
                passive(ref_logp),
                passive(completion_mask),
                passive(advantages),
                passive(vllm_is_ratio),
                vllm_is_ratio_stride,
                vtc.DuplicatedNoNeed.from_seed(dloss.contiguous()),
                None,
                None,
                beta,
                use_bias_correction_kl,
                eps_low,
                eps_high,
                delta_val,
                L,
                triton.next_power_of_2(L),
            )
            _selected_vjp[(B, L)](
                vtc.Duplicated(logits, dlogits),
                passive(completion_ids),
                vtc.DuplicatedNoNeed.from_seed(dlogp),
                passive(completion_mask),
                temperature,
                *completion_ids.stride(),
                *(completion_mask.stride() if completion_mask is not None else (0, 0)),
                L,
                N,
                SHIFT_LOGITS=passive(logits),
                **kwargs,
            )
        else:
            _grpo_vjp[(B, L)](
                vtc.Duplicated(logits, dlogits),
                passive(logp if old_logp is None else old_logp),
                passive(ref_logp),
                passive(completion_ids),
                passive(completion_mask),
                passive(advantages),
                passive(vllm_is_ratio),
                vllm_is_ratio_stride,
                passive(phi_seq),
                vtc.DuplicatedNoNeed.from_seed(dloss.contiguous()),
                None,  # omit the diagnostic outputs
                None,
                None,
                temperature,
                beta,
                eps_low,
                eps_high,
                loss_type_int,
                sapo_temperature_pos,
                sapo_temperature_neg,
                delta_val,
                use_bias_correction_kl,
                L,
                N,
                DETACHED_LOGP=passive(logp) if loss_type == "cispo" else None,
                SHIFT_LOGITS=passive(logits),
                **kwargs,
            )
        if inplace:
            dlogits = logits.detach().copy_(dlogits)
        # Return gradients for all forward inputs: dlogits + 21 None for non-differentiable params
        return (
            dlogits,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,  # num_items_in_batch
            None,  # phi_seq
        )
