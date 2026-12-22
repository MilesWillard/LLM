import inspect
import torch
import triton
import triton.language as tl
from torch import Tensor


DEVICE = 'cuda'

# Candidate settings. The first call for each (DK, GROUP) times all of them and keeps the fastest.
# Configs that don't fit in a GPU's on-chip memory are skipped automatically, so this one list
# works on both the T4 (64 KB shared memory per SM) and the RTX 5070 (~100 KB per block).
AUTOTUNE_CONFIGS = [
    triton.Config({'BLOCK_SIZE_QO': bq, 'BLOCK_SIZE_KV': bkv}, num_warps=w, num_stages=s)
    for bq in (64, 128)      # rows of Q per program
    for bkv in (32, 64)      # rows of K/V per loop step
    for w in (4, 8)          # warps per program
    for s in (2, 3, 4)       # K/V blocks loaded ahead (helps a lot on newer GPUs like the 5070)
]

# Save each autotune result in Triton's cache folder (TRITON_CACHE_DIR, default ~/.triton/cache), so a
# new process reuses it instead of re-benchmarking all 24 configs (~7 s per new length bucket).
# modal_sample.py points TRITON_CACHE_DIR at a folder on a Modal volume so it survives between runs.
# Older Triton versions don't have the option; there autotuning just happens every process, as before.
AUTOTUNE_CACHE = {'cache_results': True} if 'cache_results' in inspect.signature(triton.autotune).parameters else {}

@triton.autotune(configs=AUTOTUNE_CONFIGS, key=['DK', 'GROUP'], **AUTOTUNE_CACHE)
@triton.jit
def forward_kernel(q_ptr,k_ptr,v_ptr,o_ptr,l_ptr,q_strides_b,q_strides_c,q_strides_h,
                   k_strides_b,k_strides_c,k_strides_h,
                   v_strides_b,v_strides_c,v_strides_h,
                   l_strides_b,l_strides_c,l_strides_h,CONTEXT,start_ptr,
                    BLOCK_SIZE_QO: tl.constexpr,BLOCK_SIZE_KV:tl.constexpr,DK: tl.constexpr,GROUP: tl.constexpr):
    # Query row 0 is at position `start` of K and V, and the rows are consecutive. Training and the prefill pass None,
    # which is 0 at compile time. With a KV cache it's read from GPU memory, not passed as a number, because CUDA
    # graphs replay the arguments they were recorded with.
    if start_ptr is None:
        start = 0
    else:
        start = tl.load(start_ptr).to(tl.int32)

    # Load the BLOCK_CONTEXT x DIMk block of Q into memory. 
    batch_idx = tl.program_id(0)
    head_idx = tl.program_id(1)
    q_block_idx = tl.program_id(2)
    # GQA: each K/V head is shared by GROUP consecutive Q heads (GROUP = 1 is ordinary multi-head attention)
    kv_head_idx = head_idx // GROUP

    qo_start = q_block_idx*BLOCK_SIZE_QO
    qo_offs_c = (qo_start + tl.arange(0,BLOCK_SIZE_QO))
    offs_d = tl.arange(0,DK)

    qo_2d_ptr = (batch_idx*q_strides_b + head_idx*q_strides_h + qo_offs_c[:,None]*q_strides_c + offs_d[None,:])
    qo_mask = (qo_offs_c[:,None] < CONTEXT) & (offs_d[None,:] < DK)

    Q = tl.load(q_ptr + qo_2d_ptr,mask=qo_mask,other=0.0)

    # Initialize O, l, and m
    O_old = tl.zeros((BLOCK_SIZE_QO,DK),dtype=tl.float32)
    l_old = tl.zeros((BLOCK_SIZE_QO,),dtype=tl.float32)
    m_old = tl.full((BLOCK_SIZE_QO,),-float('inf'),dtype=tl.float32)

    # Breaks if columns of K^T are greater than rows of Q for causal mask
    kv_end = start + CONTEXT  # nothing after the last query's position is read
    high = tl.minimum(kv_end, start + qo_start + BLOCK_SIZE_QO)
    for kv_start in range(0, high, BLOCK_SIZE_KV):

        # Stream and load K and V
        kv_offs_c = (kv_start + tl.arange(0,BLOCK_SIZE_KV))
        k_2d_ptr = (batch_idx*k_strides_b + kv_head_idx*k_strides_h + kv_offs_c[:,None]*k_strides_c + offs_d[None,:])
        v_2d_ptr = (batch_idx*v_strides_b + kv_head_idx*v_strides_h + kv_offs_c[:,None]*v_strides_c + offs_d[None,:])
        kv_mask = (kv_offs_c[:,None] < kv_end) & (offs_d[None,:] < DK)

        K = tl.load(k_ptr + k_2d_ptr,mask=kv_mask,other=0.0)
        V = tl.load(v_ptr + v_2d_ptr,mask=kv_mask,other=0.0)

        # Multiply Q and K^T, implement online softmax, and multiply by V. TF32 is off, as in flash_decode.py: it
        # only affects fp32 inputs (sampling), never bf16 training.
        S = tl.dot(Q,tl.trans(K),allow_tf32=False)* (1.0 / tl.sqrt(DK * 1.0))
        S = tl.where(kv_offs_c[None, :] < kv_end, S, -float('inf'))
        S = tl.where(start + qo_offs_c[:, None] >= kv_offs_c[None, :],S,-float('inf'))
        m_new = tl.maximum(m_old,tl.max(S,axis=1))
        P = tl.exp(S-m_new[:, None])
        correction = tl.exp(m_old-m_new)
        l_new = correction*l_old + tl.sum(P,axis=1)
        O_new = correction[:,None]*O_old + tl.dot(P.to(V.dtype),V,allow_tf32=False)

        O_old = O_new
        l_old = l_new
        m_old = m_new

    # Final output
    inv_l = 1/l_old
    O = inv_l[:, None]*O_old
    L = m_old + tl.log(l_old)

    # Write O and L to memory
    tl.store(o_ptr+qo_2d_ptr,O,mask=qo_mask)
    l_offs = (batch_idx*l_strides_b + head_idx*l_strides_h + qo_offs_c*l_strides_c)
    l_mask = qo_offs_c < CONTEXT
    tl.store(l_ptr + l_offs, L, mask=l_mask)

@triton.autotune(configs=AUTOTUNE_CONFIGS, key=['DK', 'GROUP'], **AUTOTUNE_CACHE)
@triton.jit
def backward_kernel(q_ptr,k_ptr,v_ptr,grad_ptr,l_ptr,d_ptr,dk_ptr,dv_ptr,q_strides_b,q_strides_c,q_strides_h,
                    k_strides_b,k_strides_c,k_strides_h,
                    v_strides_b,v_strides_c,v_strides_h,
                    dk_strides_b,dk_strides_c,dk_strides_h,
                    dv_strides_b,dv_strides_c,dv_strides_h,
                    l_strides_b,l_strides_c,l_strides_h,CONTEXT,
                    BLOCK_SIZE_QO: tl.constexpr,BLOCK_SIZE_KV:tl.constexpr,DK: tl.constexpr,GROUP: tl.constexpr):
    # Load the BLOCK_CONTEXT x DIMk blocks of K, V into memory. 
    batch_idx = tl.program_id(0)
    kv_head_idx = tl.program_id(1)
    kv_block_idx = tl.program_id(2)
    
    kv_start = kv_block_idx*BLOCK_SIZE_KV
    kv_offs_c = (kv_start + tl.arange(0,BLOCK_SIZE_KV))
    offs_d = tl.arange(0,DK)
    
    k_2d_ptr = (batch_idx*k_strides_b + kv_head_idx*k_strides_h + kv_offs_c[:,None]*k_strides_c + offs_d[None,:])
    v_2d_ptr = (batch_idx*v_strides_b + kv_head_idx*v_strides_h + kv_offs_c[:,None]*v_strides_c + offs_d[None,:])

    kv_mask = (kv_offs_c[:,None] < CONTEXT) & (offs_d[None,:] < DK)

    K = tl.load(k_ptr + k_2d_ptr,mask=kv_mask,other=0.0)
    V = tl.load(v_ptr + v_2d_ptr,mask=kv_mask,other=0.0)

    # Initialize dK, and dV
    dK = tl.zeros((BLOCK_SIZE_KV,DK),dtype=tl.float32)
    dV = tl.zeros((BLOCK_SIZE_KV,DK),dtype=tl.float32)

    # GQA: this K/V head is shared by GROUP Q heads, and its gradient is the sum over all of them. One program
    # handles the whole group and stores once, so no two programs write the same dK/dV block (no atomics).
    for g in range(GROUP):
        q_head_idx = kv_head_idx*GROUP + g
        # Breaks if columns of K^T are greater than rows of Q for causal mask
        for qo_start in range(kv_start, CONTEXT, BLOCK_SIZE_QO):
            # Stream and load Q, dO, D, L
            qo_offs_c = (qo_start + tl.arange(0,BLOCK_SIZE_QO))
            qo_2d_ptr = (batch_idx*q_strides_b + q_head_idx*q_strides_h + qo_offs_c[:,None]*q_strides_c + offs_d[None,:])
            qo_mask = (qo_offs_c[:,None] < CONTEXT) & (offs_d[None,:] < DK)

            l_offs = (batch_idx*l_strides_b + q_head_idx*l_strides_h + qo_offs_c*l_strides_c)
            l_mask = qo_offs_c < CONTEXT

            Q = tl.load(q_ptr + qo_2d_ptr,mask=qo_mask,other=0.0)
            dO = tl.load(grad_ptr + qo_2d_ptr,mask=qo_mask,other=0.0)
            D = tl.load(d_ptr + l_offs,mask=l_mask,other=0.0)
            L = tl.load(l_ptr + l_offs,mask=l_mask,other=float('inf'))

            # Recompute S and P
            S = tl.dot(Q,tl.trans(K))* (1.0 / tl.sqrt(DK * 1.0))
            S = tl.where(kv_offs_c[None, :] < CONTEXT, S, -float('inf'))
            S = tl.where(qo_offs_c[:, None] >= kv_offs_c[None, :],S,-float('inf'))
            P = tl.exp(S-L[:, None])

            # Update gradients
            dV = dV + tl.dot(tl.trans(P.to(dO.dtype)), dO)
            dP = tl.dot(dO,tl.trans(V))
            dS = P * (dP - D[:, None]) * (1.0 / tl.sqrt(DK * 1.0))
            dK = dK + tl.dot(tl.trans(dS.to(Q.dtype)), Q)
    # Write dK and dV to memory. They are new packed tensors, so they have their own strides: V can be a
    # view with gaps between its tokens, and its strides would write past the end of dV.
    dk_2d_ptr = (batch_idx*dk_strides_b + kv_head_idx*dk_strides_h + kv_offs_c[:,None]*dk_strides_c + offs_d[None,:])
    dv_2d_ptr = (batch_idx*dv_strides_b + kv_head_idx*dv_strides_h + kv_offs_c[:,None]*dv_strides_c + offs_d[None,:])
    tl.store(dk_ptr + dk_2d_ptr,dK,mask=kv_mask)
    tl.store(dv_ptr + dv_2d_ptr,dV,mask=kv_mask)

# dQ gets its own kernel (FlashAttention-2 style) instead of atomic adds from every K/V block:
# one program per Q block loops over the K/V blocks it can see, keeps dQ on-chip, and stores once.
@triton.autotune(configs=AUTOTUNE_CONFIGS, key=['DK', 'GROUP'], **AUTOTUNE_CACHE)
@triton.jit
def backward_dq_kernel(q_ptr, k_ptr, v_ptr, grad_ptr, l_ptr, d_ptr, dq_ptr,
                        q_strides_b, q_strides_c, q_strides_h, 
                        k_strides_b, k_strides_c, k_strides_h,
                        v_strides_b, v_strides_c, v_strides_h,
                        l_strides_b, l_strides_c, l_strides_h, CONTEXT,
                        BLOCK_SIZE_QO: tl.constexpr, BLOCK_SIZE_KV: tl.constexpr, DK: tl.constexpr, GROUP: tl.constexpr):
    batch_idx = tl.program_id(0)
    head_idx = tl.program_id(1)
    q_block_idx = tl.program_id(2)
    kv_head_idx = head_idx // GROUP  # the K/V head this Q head shares, as in the forward kernel

    qo_start = q_block_idx * BLOCK_SIZE_QO
    qo_offs_c = qo_start + tl.arange(0, BLOCK_SIZE_QO)
    offs_d = tl.arange(0, DK)
    q_base = batch_idx * q_strides_b + head_idx * q_strides_h
    k_base = batch_idx * k_strides_b + kv_head_idx * k_strides_h
    v_base = batch_idx * v_strides_b + kv_head_idx * v_strides_h
    qo_2d_ptr = q_base + qo_offs_c[:, None] * q_strides_c + offs_d[None, :]
    qo_mask = (qo_offs_c[:, None] < CONTEXT) & (offs_d[None, :] < DK)
    l_offs = batch_idx * l_strides_b + head_idx * l_strides_h + qo_offs_c*l_strides_c
    l_mask = qo_offs_c < CONTEXT

    # Everything about this Q block is loaded once and stays on-chip
    Q = tl.load(q_ptr + qo_2d_ptr, mask=qo_mask, other=0.0)
    dO = tl.load(grad_ptr + qo_2d_ptr, mask=qo_mask, other=0.0)
    L = tl.load(l_ptr + l_offs, mask=l_mask, other=float('inf'))
    D = tl.load(d_ptr + l_offs, mask=l_mask, other=0.0)
    scale = 1.0 / tl.sqrt(DK * 1.0)
    dQ = tl.zeros((BLOCK_SIZE_QO, DK), dtype=tl.float32)

    # Same causal bound as the forward pass: only K/V blocks this Q block can see
    high = tl.minimum(CONTEXT, qo_start + BLOCK_SIZE_QO)
    for kv_start in range(0, high, BLOCK_SIZE_KV):
        kv_offs_c = kv_start + tl.arange(0, BLOCK_SIZE_KV)
        k_2d_ptr = k_base + kv_offs_c[:, None] * k_strides_c + offs_d[None, :]
        v_2d_ptr = v_base + kv_offs_c[:, None] * v_strides_c + offs_d[None, :]
        kv_mask = (kv_offs_c[:, None] < CONTEXT) & (offs_d[None, :] < DK)
        K = tl.load(k_ptr + k_2d_ptr, mask=kv_mask, other=0.0)
        V = tl.load(v_ptr + v_2d_ptr, mask=kv_mask, other=0.0)

        # Recompute P and dS for this tile, exactly as in the dK/dV kernel
        S = tl.dot(Q, tl.trans(K)) * scale
        S = tl.where(kv_offs_c[None, :] < CONTEXT, S, -float('inf'))
        S = tl.where(qo_offs_c[:, None] >= kv_offs_c[None, :], S, -float('inf'))
        P = tl.exp(S - L[:, None])
        dP = tl.dot(dO, tl.trans(V))
        dS = P * (dP - D[:, None]) * scale
        dQ += tl.dot(dS.to(K.dtype), K)

    # One plain store per Q block: no atomics, no zero-initialized buffer
    tl.store(dq_ptr + qo_2d_ptr, dQ, mask=qo_mask)

# The autotuner re-benchmarks every config for each new key

def forward(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, start: torch.Tensor | None = None):
    B, C, H, D = Q.shape
    group = H // K.shape[2]  # Q heads per K/V head
    out = torch.empty_like(Q)
    L = torch.empty((B, C, H), device=Q.device, dtype=torch.float32)
    q_strides_b,q_strides_c,q_strides_h,_ = Q.stride()
    k_strides_b,k_strides_c,k_strides_h,_ = K.stride()
    v_strides_b,v_strides_c,v_strides_h,_ = V.stride()
    l_strides_b,l_strides_c,l_strides_h = L.stride()
    # The number of Q blocks depends on BLOCK_SIZE_QO, which the autotuner picks,
    # so the grid is a function Triton calls with the chosen config (meta).
    grid = lambda meta: (B, H, triton.cdiv(C, meta['BLOCK_SIZE_QO']))
    # Block sizes are no longer passed in. CONTEXT and DK go by keyword because the
    # block sizes come before them in the kernel signature.
    forward_kernel[grid](Q,K,V,out,L,q_strides_b,q_strides_c,q_strides_h,
                         k_strides_b,k_strides_c,k_strides_h,
                         v_strides_b,v_strides_c,v_strides_h,
                         l_strides_b,l_strides_c,l_strides_h,C,start,DK=D,GROUP=group)
    return out,L

_tuned = set()

def forward_cached(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, start: torch.Tensor):
    # The kernel takes separate strides for K and V, so the cache's (batch, kv_heads, tokens, dk) needs no copy
    K, V = K.transpose(1, 2), V.transpose(1, 2)
    # Autotune once on 512 queries (or as many as fit) at the end of a full cache, not on whatever comes first: that
    # can be a handful of tokens near position 0. The output is thrown away.
    key = (Q.shape[3], Q.shape[2] // K.shape[2], Q.dtype)
    if key not in _tuned:
        T = K.shape[1]
        n = min(512, T)
        forward(Q.new_zeros((1, n, *Q.shape[2:])), K[:1], V[:1], torch.full_like(start, T - n))
        _tuned.add(key)
    return forward(Q, K, V, start)[0]

def backward(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, O:torch.Tensor, L:torch.Tensor, dO: torch.Tensor):
    B, C, H, D = Q.shape
    Hkv = K.shape[2]
    group = H // Hkv  # Q heads per K/V head
    dQ = torch.empty_like(Q)
    dK = torch.empty_like(K)
    dV = torch.empty_like(V)
    q_strides_b,q_strides_c,q_strides_h,_ = Q.stride()
    k_strides_b,k_strides_c,k_strides_h,_ = K.stride()
    v_strides_b,v_strides_c,v_strides_h,_ = V.stride()
    dk_strides_b,dk_strides_c,dk_strides_h,_ = dK.stride()
    dv_strides_b,dv_strides_c,dv_strides_h,_ = dV.stride()
    l_strides_b,l_strides_c,l_strides_h = L.stride()
    Delta = (O.float() * dO.float()).sum(dim=-1)   # shape (B, C, H), fp32
    # dK and dV: one program per K/V block of each K/V head. The number of blocks depends on BLOCK_SIZE_KV,
    # which the autotuner picks, so the grid is a function Triton calls with the chosen config (meta).
    grid = lambda meta: (B, Hkv, triton.cdiv(C, meta['BLOCK_SIZE_KV']))
    # Block sizes are no longer passed in. CONTEXT and DK go by keyword because the
    # block sizes come before them in the kernel signature.
    backward_kernel[grid](Q,K,V,dO,L,Delta,dK,dV,q_strides_b,q_strides_c,q_strides_h,
                          k_strides_b,k_strides_c,k_strides_h,
                          v_strides_b,v_strides_c,v_strides_h,
                          dk_strides_b,dk_strides_c,dk_strides_h,
                          dv_strides_b,dv_strides_c,dv_strides_h,
                          l_strides_b,l_strides_c,l_strides_h,C,DK=D,GROUP=group)
    # dQ: one program per Q block
    grid_dq = lambda meta: (B, H, triton.cdiv(C, meta['BLOCK_SIZE_QO']))
    backward_dq_kernel[grid_dq](Q,K,V,dO,L,Delta,dQ,q_strides_b,q_strides_c,q_strides_h,
                                k_strides_b,k_strides_c,k_strides_h,
                                v_strides_b,v_strides_c,v_strides_h,
                                l_strides_b,l_strides_c,l_strides_h,C,DK=D,GROUP=group)
    return dQ, dK, dV

# ---------------------------------------------------------------------------
# PyTorch integration: autograd + torch.compile + autocast
# ---------------------------------------------------------------------------
# Registering the kernels as custom ops tells torch.compile what they are: it calls them as a
# single opaque operation instead of trying to trace through the Triton launch, and uses the
# "fake" versions below to learn the output shapes and dtypes without running anything.


@torch.library.custom_op("flash::attn_fwd", mutates_args=())
def _attn_fwd(q: Tensor, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
    return forward(q, k, v)


@_attn_fwd.register_fake
def _(q, k, v):
    B, C, H, _ = q.shape
    return torch.empty_like(q), q.new_empty((B, C, H), dtype=torch.float32)


@torch.library.custom_op("flash::attn_bwd", mutates_args=())
def _attn_bwd(q: Tensor, k: Tensor, v: Tensor, o: Tensor, L: Tensor, dO: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    # The kernel reads dO with Q's strides, but autograd can hand us a non-contiguous dO
    dq, dk, dv = backward(q, k, v, o, L, dO.contiguous())
    return dq, dk, dv


@_attn_bwd.register_fake
def _(q, k, v, o, L, dO):
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)


def _setup_context(ctx, inputs, output):
    q, k, v = inputs
    o, L = output
    ctx.save_for_backward(q, k, v, o, L)


def _backward(ctx, dO, dL):
    q, k, v, o, L = ctx.saved_tensors
    return _attn_bwd(q, k, v, o, L, dO)


_attn_fwd.register_autograd(_backward, setup_context=_setup_context)


@torch.library.custom_op("flash::attn_cached", mutates_args=())
def _attn_cached(q: Tensor, k: Tensor, v: Tensor, start: Tensor) -> Tensor:
    return forward_cached(q, k, v, start)


@_attn_cached.register_fake
def _(q, k, v, start):
    return torch.empty_like(q)


def flash_attention(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    """Causal attention, a drop-in for F.scaled_dot_product_attention(q, k, v).

    q: (batch, seq_len, heads, head_dim). k, v: (batch, seq_len, kv_heads, head_dim), where heads is a multiple
    of kv_heads: query head h uses K/V head h // (heads // kv_heads) (grouped-query attention).
    Works with autograd, torch.compile, and torch.autocast (e.g. bfloat16).
    """

    # Autocast doesn't know about custom ops, so do what it does for SDPA: cast the inputs
    # to the autocast dtype. The output then comes back in that dtype, same as SDPA.
    device_type = q.device.type
    if torch.is_autocast_enabled(device_type):
        dtype = torch.get_autocast_dtype(device_type)
        q, k, v = q.to(dtype), k.to(dtype), v.to(dtype)

    if k.shape != v.shape or q.shape[:2] != k.shape[:2] or q.shape[3] != k.shape[3]:
        raise ValueError(f"q, k, v must have the same shape apart from q's number of heads, got {tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}")
    if q.shape[2] % k.shape[2] != 0:
        raise ValueError(f"q's heads must be a multiple of k and v's heads, got {q.shape[2]} and {k.shape[2]}")
    if not (q.dtype == k.dtype == v.dtype):
        raise ValueError(f"q, k, v must have the same dtype, got {q.dtype}, {k.dtype}, {v.dtype}")
    if not q.stride(dim=-1) == 1 or not k.stride(dim=-1) == 1 or not v.stride(dim=-1) == 1:
        raise ValueError(f"q, k, v must be contiguous in the last dimension (head_dim), got strides {q.stride()}, {k.stride()}, {v.stride()}")
    head_dim = q.shape[-1]
    if head_dim < 16 or head_dim & (head_dim - 1):
        raise ValueError(f"head_dim must be a power of 2 and at least 16, got {head_dim}")

    # q, k and v each have their own strides in the kernels, so k and v can be views with gaps and need no
    # copy. q must be packed (it is after RoPE), because the output, dO and dQ are accessed with q's strides.
    out, _ = _attn_fwd(q, k, v)
    return out


def flash_attention_cached(q: Tensor, k: Tensor, v: Tensor, pos: Tensor) -> Tensor:
    """Causal attention from several new tokens to a KV cache: query i attends to cached positions
    0..pos[i] (the new tokens' own K and V must already be in the cache). For one token, use
    flash_decode: with few queries there's little to run in parallel here, so this is slow on long contexts.

    q: (batch, new_tokens, heads, head_dim). k, v: the whole cache, (batch, kv_heads, cache_len, head_dim), where
    heads is a multiple of kv_heads. pos: the new tokens' positions, an integer tensor on the GPU. They must be consecutive
    and less than cache_len (not checked, since that would make the CPU wait for the GPU). Returns the same shape as q.
    Works with torch.compile, including mode="reduce-overhead". No autograd.
    """
    if k.shape != v.shape or q.shape[0] != k.shape[0] or q.shape[3] != k.shape[3]:
        raise ValueError(f"q must be (batch, new_tokens, heads, head_dim) and k, v (batch, kv_heads, cache_len, head_dim), got {tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}")
    if q.shape[1] > k.shape[2]:
        raise ValueError(f"more new tokens ({q.shape[1]}) than the cache holds ({k.shape[2]})")
    if q.shape[2] % k.shape[1] != 0:
        raise ValueError(f"q's heads must be a multiple of k and v's heads, got {q.shape[2]} and {k.shape[1]}")
    if not (q.dtype == k.dtype == v.dtype):
        raise ValueError(f"q, k, v must have the same dtype, got {q.dtype}, {k.dtype}, {v.dtype}")
    if pos.shape != (q.shape[1],) or pos.is_floating_point():
        raise ValueError(f"pos must be an integer tensor with one position per new token ({q.shape[1]}), got {pos.dtype} {tuple(pos.shape)}")
    if not q.stride(dim=-1) == 1 or not k.stride(dim=-1) == 1 or not v.stride(dim=-1) == 1:
        raise ValueError(f"q, k, v must be contiguous in the last dimension (head_dim), got strides {q.stride()}, {k.stride()}, {v.stride()}")
    head_dim = q.shape[-1]
    if head_dim < 16 or head_dim & (head_dim - 1):
        raise ValueError(f"head_dim must be a power of 2 and at least 16, got {head_dim}")
    return _attn_cached(q, k, v, pos[:1])  # the kernel only needs the first position
