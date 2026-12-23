"""FlashDecoding: attention for one or a few new tokens against the KV cache (forward only, no gradients).

With so few query tokens there's almost nothing to parallelize over on the query side, so the cached tokens are cut
into splits instead. forward_kernel attends to every split in parallel, and merge_kernel combines the results.
https://crfm.stanford.edu/2023/10/12/flashdecoding.html
"""
import torch
import triton
import triton.language as tl
from torch import Tensor
from .flash_attention import AUTOTUNE_CACHE


# Cached tokens per split. Fixed, so a longer cache means more splits, not bigger ones. It sets the shapes of
# the partial results, which are allocated before the kernel runs, so the autotuner can't pick it. Timed by hand:
# 128 was much faster than 256-1024 on short fp32 caches and within ~10% of the best on a full 32k one.
SPLIT = 128

# The most new tokens this takes: enough for a speculative verify. Every query for a K/V head has to fit in one program
# next to its K/V blocks, so longer inputs (chat turns) go to flash_attention_cached instead.
MAX_QUERIES = 8

AUTOTUNE_CONFIGS = [
    triton.Config({'BLOCK_SIZE_KV': bkv}, num_warps=w, num_stages=s)
    for bkv in (32, 64, 128)  # rows of K/V per loop step (each must divide SPLIT)
    for w in (2, 4, 8)        # warps per program
    for s in (2, 3)           # K/V blocks loaded ahead
]

@triton.autotune(configs=AUTOTUNE_CONFIGS, key=['DK', 'GROUP', 'SPLIT', 'ROWS'], **AUTOTUNE_CACHE)
@triton.jit
def forward_kernel(q_ptr,k_ptr,v_ptr,o_ptr,l_ptr,pos_ptr,pos_strides_b,q_strides_b,q_strides_c,q_strides_h,
                    k_strides_b,k_strides_c,k_strides_h,
                    v_strides_b,v_strides_c,v_strides_h,
                    o_strides_b,o_strides_h,o_strides_c,o_strides_s,
                    l_strides_b,l_strides_h,l_strides_c,l_strides_s,CONTEXT,
                    BLOCK_SIZE_KV:tl.constexpr,DK: tl.constexpr,GROUP: tl.constexpr, SPLIT: tl.constexpr,ROWS: tl.constexpr):
    batch_idx = tl.program_id(0)
    kv_head_idx = tl.program_id(1)
    split_idx = tl.program_id(2)

    # The first new token's position; the CONTEXT new tokens are consecutive. It's read from GPU memory because CUDA
    # graphs replay the arguments they were recorded with: a plain number would stay at its first value.
    # pos_strides_b is 0 when the whole batch is at the same position, and steps to the row's own one otherwise.
    start = tl.load(pos_ptr + batch_idx*pos_strides_b).to(tl.int32)

    # GQA: each K/V head is shared by GROUP consecutive Q heads (GROUP = 1 is ordinary multi-head attention).
    # One block holds every query that needs this K/V head, a row for each (head, new token) pair:
    # head 0's CONTEXT tokens, then head 1's, ... The rest of the ROWS (a power of 2) are padding.
    qo_offs = tl.arange(0,ROWS)
    qo_heads = kv_head_idx*GROUP + qo_offs // CONTEXT
    qo_offs_c = qo_offs % CONTEXT
    offs_d = tl.arange(0,DK)

    q_2d_ptr = (batch_idx*q_strides_b + qo_heads[:,None]*q_strides_h + qo_offs_c[:,None]*q_strides_c + offs_d[None,:])
    qo_mask = (qo_offs[:,None] < GROUP*CONTEXT) & (offs_d[None,:] < DK)

    Q = tl.load(q_ptr + q_2d_ptr,mask=qo_mask,other=0.0)

    # Initialize O, l, and m
    O_old = tl.zeros((ROWS,DK),dtype=tl.float32)
    l_old = tl.zeros((ROWS,),dtype=tl.float32)
    m_old = tl.full((ROWS,),-float('inf'),dtype=tl.float32)

    # Splits past the last new token do no iterations, so the cost follows the tokens in the cache, not its length
    split_start = split_idx * SPLIT
    kv_end = start + CONTEXT
    high = tl.minimum(SPLIT,kv_end-split_start)
    for kv_start in range(0,high,BLOCK_SIZE_KV):

        # Stream and load K and V
        kv_offs_c = split_start + kv_start + tl.arange(0, BLOCK_SIZE_KV)
        k_2d_ptr = (batch_idx*k_strides_b + kv_head_idx*k_strides_h + kv_offs_c[:,None]*k_strides_c + offs_d[None,:])
        v_2d_ptr = (batch_idx*v_strides_b + kv_head_idx*v_strides_h + kv_offs_c[:,None]*v_strides_c + offs_d[None,:])
        kv_mask = (kv_offs_c[:,None] < kv_end) & (offs_d[None,:] < DK)

        K = tl.load(k_ptr + k_2d_ptr,mask=kv_mask,other=0.0)
        V = tl.load(v_ptr + v_2d_ptr,mask=kv_mask,other=0.0)

        # Multiply Q and K^T, implement online softmax, and multiply by V. TF32 (Triton's default for fp32) rounds
        # the inputs to ~3 digits: faster on fp32 caches, but it moved sft_v1's logits by up to 0.3.
        S = tl.dot(Q,tl.trans(K),allow_tf32=False)* (1.0 / tl.sqrt(DK * 1.0))
        # Causal: each query sees the cache up to its own position (which also covers kv_end)
        S = tl.where(start + qo_offs_c[:, None] >= kv_offs_c[None, :], S, -float('inf'))
        m_new = tl.maximum(m_old,tl.max(S,axis=1))
        P = tl.exp(S-m_new[:, None])
        correction = tl.exp(m_old-m_new)
        l_new = correction*l_old + tl.sum(P,axis=1)
        O_new = correction[:,None]*O_old + tl.dot(P.to(V.dtype),V,allow_tf32=False)

        O_old = O_new
        l_old = l_new
        m_old = m_new

    # Final output. A query that comes before this whole split has nothing to attend to here, so m is still -inf.
    # Its O and L would be NaN: make them 0 and -inf (no weight in the merge).
    inv_l = 1/l_old
    O = inv_l[:, None]*O_old
    L = m_old + tl.log(l_old)
    O = tl.where(m_old[:, None] == -float('inf'), 0.0, O)
    L = tl.where(m_old == -float('inf'), -float('inf'), L)

    # Write this split's O and L to memory
    o_2d_ptr = (batch_idx*o_strides_b + qo_heads[:,None]*o_strides_h + qo_offs_c[:,None]*o_strides_c + split_idx*o_strides_s + offs_d[None,:])
    tl.store(o_ptr + o_2d_ptr,O,mask=qo_mask)
    l_offs = (batch_idx*l_strides_b + qo_heads*l_strides_h + qo_offs_c*l_strides_c + split_idx*l_strides_s)
    l_mask = qo_offs < GROUP*CONTEXT
    tl.store(l_ptr + l_offs, L, mask=l_mask)

# Each split's O is a softmax average over its own tokens only, and its L is the log of its sum of exp(score).
# The answer over the whole cache is the average of the O's weighted by softmax(L): the same online softmax as
# above, with splits in place of tokens. One program per Q head and new token. It's too small to be worth autotuning.
@triton.jit
def merge_kernel(o_ptr,l_ptr,out_ptr,pos_ptr,pos_strides_b,
                 o_strides_b,o_strides_h,o_strides_c,o_strides_s,
                 l_strides_b,l_strides_h,l_strides_c,l_strides_s,
                 out_strides_b,out_strides_c,out_strides_h,
                 BLOCK_SIZE_S: tl.constexpr,DK: tl.constexpr,SPLIT: tl.constexpr):
    batch_idx = tl.program_id(0)
    head_idx = tl.program_id(1)
    q_idx = tl.program_id(2)
    offs_d = tl.arange(0,DK)

    # Only the splits this token can see
    pos = tl.load(pos_ptr + batch_idx*pos_strides_b).to(tl.int32) + q_idx
    n_splits = pos // SPLIT + 1

    O_old = tl.zeros((DK,),dtype=tl.float32)
    l_old = tl.zeros((1,),dtype=tl.float32)
    m_old = tl.full((1,),-float('inf'),dtype=tl.float32)

    for s_start in range(0,n_splits,BLOCK_SIZE_S):
        offs_s = s_start + tl.arange(0,BLOCK_SIZE_S)
        s_mask = offs_s < n_splits
        l_offs = (batch_idx*l_strides_b + head_idx*l_strides_h + q_idx*l_strides_c + offs_s*l_strides_s)
        o_2d_ptr = (batch_idx*o_strides_b + head_idx*o_strides_h + q_idx*o_strides_c + offs_s[:,None]*o_strides_s + offs_d[None,:])

        L = tl.load(l_ptr + l_offs,mask=s_mask,other=-float('inf'))
        O = tl.load(o_ptr + o_2d_ptr,mask=s_mask[:,None],other=0.0)

        m_new = tl.maximum(m_old,tl.max(L,axis=0))
        P = tl.exp(L-m_new)
        correction = tl.exp(m_old-m_new)
        l_new = correction*l_old + tl.sum(P,axis=0)
        O_new = correction*O_old + tl.sum(P[:,None]*O,axis=0)

        O_old = O_new
        l_old = l_new
        m_old = m_new

    out_offs = batch_idx*out_strides_b + q_idx*out_strides_c + head_idx*out_strides_h + offs_d
    tl.store(out_ptr + out_offs,O_old/l_old)


_tuned = set()

def forward(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, pos: torch.Tensor):
    B, C, H, D = Q.shape
    Hkv, T = K.shape[1], K.shape[2]
    group = H // Hkv  # Q heads per K/V head
    n_splits = triton.cdiv(T, SPLIT)
    rows = max(16, triton.next_power_of_2(group * C))
    # Partial results, in fp32 whatever the inputs are
    O = torch.empty((B, H, C, n_splits, D), device=Q.device, dtype=torch.float32)
    L = torch.empty((B, H, C, n_splits), device=Q.device, dtype=torch.float32)
    out = torch.empty_like(Q)

    # Q is (batch, new tokens, heads, dk), but the cache is (batch, kv_heads, tokens, dk)
    q_strides_b,q_strides_c,q_strides_h,_ = Q.stride()
    k_strides_b,k_strides_h,k_strides_c,_ = K.stride()
    v_strides_b,v_strides_h,v_strides_c,_ = V.stride()
    o_strides_b,o_strides_h,o_strides_c,o_strides_s,_ = O.stride()
    l_strides_b,l_strides_h,l_strides_c,l_strides_s = L.stride()
    out_strides_b,out_strides_c,out_strides_h,_ = out.stride()
    pos_strides_b = pos.stride(0) if pos.dim() == 2 else 0  # one position per row, or one for the whole batch

    def run_splits(pos):
        forward_kernel[(B, Hkv, n_splits)](Q,K,V,O,L,pos,pos_strides_b,q_strides_b,q_strides_c,q_strides_h,
                                           k_strides_b,k_strides_c,k_strides_h,
                                           v_strides_b,v_strides_c,v_strides_h,
                                           o_strides_b,o_strides_h,o_strides_c,o_strides_s,
                                           l_strides_b,l_strides_h,l_strides_c,l_strides_s,C,
                                           DK=D,GROUP=group,SPLIT=SPLIT,ROWS=rows)

    # Autotune on a full cache: at the real pos there may be too few tokens to tell the configs apart. This only
    # writes O and L, which the real launch overwrites. Under torch.compile it happens in the first call, which
    # runs normally; the CUDA graph is recorded after it.
    key = (D, group, rows, Q.dtype)
    if key not in _tuned:
        run_splits(torch.full_like(pos, T - C))
        _tuned.add(key)

    run_splits(pos)
    merge_kernel[(B, H, C)](O,L,out,pos,pos_strides_b,o_strides_b,o_strides_h,o_strides_c,o_strides_s,
                         l_strides_b,l_strides_h,l_strides_c,l_strides_s,
                         out_strides_b,out_strides_c,out_strides_h,BLOCK_SIZE_S=16,DK=D,SPLIT=SPLIT)
    return out

# ---------------------------------------------------------------------------
# PyTorch integration: torch.compile
# ---------------------------------------------------------------------------
# A custom op, like flash::attn_fwd in flash_attention.py, so torch.compile calls it without tracing inside.


@torch.library.custom_op("flash::decode", mutates_args=())
def _decode(q: Tensor, k: Tensor, v: Tensor, pos: Tensor) -> Tensor:
    return forward(q, k, v, pos)


@_decode.register_fake
def _(q, k, v, pos):
    return torch.empty_like(q)


def flash_decode(q: Tensor, k: Tensor, v: Tensor, pos: Tensor) -> Tensor:
    """Causal attention from a few new tokens to the KV cache: token i attends to cached positions 0..pos[i] (the new
    tokens' own K and V must already be in the cache). At most MAX_QUERIES tokens; use flash_attention_cached
    for more.

    q: (batch, new_tokens, heads, head_dim). k, v: the whole cache, (batch, kv_heads, cache_len, head_dim), where heads is
    a multiple of kv_heads. pos: the new tokens' positions, an integer tensor on the GPU: (new_tokens,) if every row of
    the batch is at the same position, or (batch, new_tokens) for one per row. Each row's must be consecutive and
    less than cache_len (not checked, since that would make the CPU wait for the GPU). Returns the same shape as q.
    Works with torch.compile, including mode="reduce-overhead". No autograd.
    """
    if q.shape[1] > MAX_QUERIES:
        raise ValueError(f"flash_decode takes at most {MAX_QUERIES} new tokens, got {q.shape[1]}: use flash_attention_cached")
    if k.shape != v.shape or q.shape[0] != k.shape[0] or q.shape[3] != k.shape[3]:
        raise ValueError(f"q must be (batch, new_tokens, heads, head_dim) and k, v (batch, kv_heads, cache_len, head_dim), got {tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}")
    if q.shape[2] % k.shape[1] != 0:
        raise ValueError(f"q's heads must be a multiple of k and v's heads, got {q.shape[2]} and {k.shape[1]}")
    if not (q.dtype == k.dtype == v.dtype):
        raise ValueError(f"q, k, v must have the same dtype, got {q.dtype}, {k.dtype}, {v.dtype}")
    if pos.shape not in ((q.shape[1],), (q.shape[0], q.shape[1])) or pos.is_floating_point():
        raise ValueError(f"pos must be an integer tensor of shape ({q.shape[1]},) or ({q.shape[0]}, {q.shape[1]}), got {pos.dtype} {tuple(pos.shape)}")
    if not q.stride(dim=-1) == 1 or not k.stride(dim=-1) == 1 or not v.stride(dim=-1) == 1:
        raise ValueError(f"q, k, v must be contiguous in the last dimension (head_dim), got strides {q.stride()}, {k.stride()}, {v.stride()}")
    head_dim = q.shape[-1]
    if head_dim < 16 or head_dim & (head_dim - 1):
        raise ValueError(f"head_dim must be a power of 2 and at least 16, got {head_dim}")
    return _decode(q, k, v, pos)
