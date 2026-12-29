import torch
import triton
import triton.language as tl
import vtc


def _cast_and_contiguous(q, k, freqs_complex):
    # Align dtype: fp32 only when q is fp32; otherwise keep q dtype for perf
    compute_dtype = torch.float32 if q.dtype == torch.float32 else q.dtype

    if k.dtype != q.dtype:
        k = k.to(q.dtype)

    q = q.to(compute_dtype).contiguous()
    k = k.to(compute_dtype).contiguous()
    freqs_complex = freqs_complex.contiguous()
    return q, k, freqs_complex


@triton.jit
def _rotate_heads(src, dst, row, heads, dim, cos, sin, n_heads: tl.constexpr, head_dim: tl.constexpr):
    offsets = (row * n_heads + heads[:, None]) * head_dim + dim[None, :] * 2
    mask = (heads[:, None] < n_heads) & (dim[None, :] < head_dim // 2)
    pair = offsets[:, :, None] + tl.arange(0, 2)[None, None, :]
    real, imag = tl.split(tl.load(src + pair, mask[:, :, None], 0.0))
    out_real = tl.math.fma(real, cos[None, :], -(imag * sin[None, :]))
    out_imag = tl.math.fma(real, sin[None, :], imag * cos[None, :])
    tl.store(dst + pair, tl.join(out_real, out_imag), mask[:, :, None])


@triton.jit
def _llama4_rope_kernel(
    q_ptr,
    k_ptr,
    freqs_complex_ptr,
    freqs_row_stride,
    seq_len,
    head_dim: tl.constexpr,
    n_q_heads: tl.constexpr,
    n_k_heads: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HEADS: tl.constexpr = 1,
    q_dst=None,
    k_dst=None,
):
    # Q and K are contiguous. A token's heads share one phase table.
    row = tl.program_id(0).to(tl.int64)
    heads = tl.program_id(1) * HEADS + tl.arange(0, HEADS)
    freq_base = (row % seq_len) * freqs_row_stride
    q_out = q_ptr if q_dst is None else q_dst
    k_out = k_ptr if k_dst is None else k_dst
    for start in tl.static_range(0, head_dim // 2, BLOCK_SIZE):
        dim = start + tl.arange(0, BLOCK_SIZE)
        freq = freq_base + dim[:, None] * 2 + tl.arange(0, 2)[None, :]
        cos, sin = tl.split(tl.load(freqs_complex_ptr + freq, mask=dim[:, None] < head_dim // 2, other=0.0))
        _rotate_heads(q_ptr, q_out, row, heads, dim, cos, sin, n_q_heads, head_dim)
        _rotate_heads(k_ptr, k_out, row, heads, dim, cos, sin, n_k_heads, head_dim)


_llama4_rope_vjp = vtc.autodiff(_llama4_rope_kernel, fast_math=True, zeroed_grad_args=("q_ptr", "k_ptr"))


def _select_kernel_meta(head_dim_half: int):
    # Heuristic tuning for block size and num_warps
    if head_dim_half >= 256:
        return 128, 8
    if head_dim_half >= 96:
        return 128, 4
    if head_dim_half >= 48:
        return 64, 4
    if head_dim_half >= 24:
        return 32, 2
    return 16, 2


def llama4_rope_forward(q, k, freqs_cis, BLOCK_SIZE: int = None, *, backward=False):
    # Save original dtype for casting back
    original_dtype = q.dtype

    batch_size, seq_len, n_q_heads, head_dim = q.shape
    _, _, n_k_heads, _ = k.shape
    head_dim_half = head_dim // 2
    if freqs_cis.is_complex():
        freqs_cis = freqs_cis.reshape(-1, freqs_cis.shape[-1])
        if freqs_cis.shape[0] > seq_len:
            freqs_cis = freqs_cis[:seq_len]
        freqs_cis = torch.view_as_real(freqs_cis)

    # Cast to appropriate dtype and make contiguous only when needed
    q, k, freqs_cis = _cast_and_contiguous(q, k, freqs_cis)

    # H100-optimized meta-params
    if BLOCK_SIZE is None:
        BLOCK_SIZE, num_warps = _select_kernel_meta(head_dim_half)
    else:
        # Provide a default num_warps if caller pins BLOCK_SIZE
        _, num_warps = _select_kernel_meta(head_dim_half)

    n_heads_max = max(n_q_heads, n_k_heads)
    heads = min(16, triton.next_power_of_2(n_heads_max))
    grid = (batch_size * seq_len, triton.cdiv(n_heads_max, heads))
    if backward:
        # Separate the outputs to eliminate the primal rotation. For
        # fixed frequencies the VJP is independent of the Q and K data.
        grad_q, grad_k = torch.zeros_like(q), torch.zeros_like(k)
        launch = _llama4_rope_vjp
        args = (vtc.Duplicated(q, grad_q), vtc.Duplicated(k, grad_k), vtc.Const(freqs_cis))
        outputs = dict(q_dst=vtc.DuplicatedNoNeed.from_seed(q), k_dst=vtc.DuplicatedNoNeed.from_seed(k))
    else:
        launch = _llama4_rope_kernel
        args = (q, k, freqs_cis)
        outputs = {}
    launch[grid](
        *args,
        freqs_cis.stride(0),
        seq_len,
        head_dim,
        n_q_heads,
        n_k_heads,
        BLOCK_SIZE,
        HEADS=heads,
        num_warps=num_warps,
        num_stages=2,
        **outputs,
    )
    if backward:
        q, k = grad_q, grad_k

    # Cast back to original dtype only if it differs from compute dtype
    if q.dtype != original_dtype:
        q = q.to(original_dtype)
    if k.dtype != original_dtype:
        k = k.to(original_dtype)

    return q, k


class LigerLlama4RopeFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, freqs_cis, BLOCK_SIZE: int = None):
        q_out, k_out = llama4_rope_forward(q, k, freqs_cis, BLOCK_SIZE)
        ctx.save_for_backward(freqs_cis.detach() if isinstance(freqs_cis, torch.Tensor) else freqs_cis)
        ctx.BLOCK_SIZE = BLOCK_SIZE
        return q_out, k_out

    @staticmethod
    def backward(ctx, dq, dk):
        (freqs_cis,) = ctx.saved_tensors
        BLOCK_SIZE = getattr(ctx, "BLOCK_SIZE", None)
        dq_out, dk_out = llama4_rope_forward(dq, dk, freqs_cis, BLOCK_SIZE, backward=True)
        return dq_out, dk_out, None, None
