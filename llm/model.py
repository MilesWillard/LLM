import math
import torch
from torch import nn
from .flash_attention import flash_attention, flash_attention_cached
from .flash_decode import flash_decode, MAX_QUERIES
from .config import ModelConfig

class RMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x, gamma, eps=1e-6):
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
        ctx.save_for_backward(x,gamma,rms)
        return x / rms * gamma

    @staticmethod
    def backward(ctx, g):
        x, gamma, rms = ctx.saved_tensors
        d = x.size(-1)
        gg = g * gamma
        grad_x = gg / rms - x * (gg * x).sum(-1, keepdim=True) / (d * rms**3)
        grad_gamma = (g * x / rms).reshape(-1, d).sum(0).reshape(gamma.shape)
        return grad_x, grad_gamma, None
    
class SmoothReLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x):
        ctx.save_for_backward(x)
        return torch.clamp_min(x,0)+torch.log1p(torch.exp(-torch.abs(x)))
        
    @staticmethod
    def backward(ctx,grad_out):
        x, = ctx.saved_tensors
        return grad_out * 1/(1+torch.exp(-x))
    
class Embed(torch.autograd.Function):
    @staticmethod
    def forward(ctx,embedding,indx):
        ctx.save_for_backward(embedding,indx)
        return embedding[indx]
        
    @staticmethod
    def backward(ctx,grad_out):
        embedding,indx = ctx.saved_tensors
        dim = grad_out.size()[-1]
        grad_in = torch.zeros_like(embedding)
        return grad_in.index_add_(0,indx.reshape(-1),grad_out.reshape(-1,dim)), None
    
class Embedding(nn.Module):
    def __init__(self,vocab,dim):
        super().__init__()
        self.weights = nn.Parameter(torch.empty((vocab,dim)))
        nn.init.normal_(self.weights,mean=0,std=.02)
    
    def forward(self,x):
        return Embed.apply(self.weights,x)
    
class RMSNormed(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones((dim)))
        
    def forward(self,x):
        y = RMSNorm.apply(x,self.gamma)
        return y

class Linear(nn.Module):
    def __init__(self, in_dim, out_dim,bias=True):
        super().__init__()
        self.enable_bias = bias
        self.weights = nn.Parameter(torch.empty((in_dim, out_dim)))
        nn.init.normal_(self.weights, mean=0.0, std=0.02)  # GPT-2 initialization
        if self.enable_bias:
            self.bias = nn.Parameter(torch.zeros((out_dim)))

    def forward(self, x):
        y = x @ self.weights
        if self.enable_bias:
            return y + self.bias
        else:
            return y
        
class Rotary(nn.Module):
    """Rotary position embedding (RoPE): the cos/sin tables for one head size, built once up to max_context.

    Pair i of a head is (x[i], x[i + d/2]) (the split-half layout), rotated by the angle pos * inv_freq[i],
    where inv_freq[i] = theta^(-2i/d). The tables are fp32, (max_context, d/2): only the d/2 distinct angles,
    not duplicated to the full head size. Non-persistent buffers: they follow model.to(device) (and
    model.to(dtype), like any float buffer) and aren't saved in checkpoints.

    YaRN context extension (Peng et al. 2023), when scale > 1: the model was trained on original_context
    positions and should now handle scale times as many. Pair i turns r_i = original_context * inv_freq[i] / 2pi
    times over the original context. Pairs with r_i > beta (many turns: local, high-frequency) are left alone,
    pairs with r_i < alpha (less than a turn: never saw a whole period) are interpolated, inv_freq / scale, and
    the ones between blend linearly. Then the logits are sharpened by a temperature: cos and sin are both
    multiplied by 0.1 ln(scale) + 1, so q.k grows by its square. alpha = 1 and beta = 32 are the paper's
    values for LLaMA. scale = 1 is plain RoPE, exactly."""
    def __init__(self, head_size: int, max_context: int, theta: float = 10000.0,
                 scale: float = 1.0, original_context: int = 1024, alpha: float = 1.0, beta: float = 32.0):
        super().__init__()
        assert head_size % 2 == 0
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_size, 2, dtype=torch.float32) / head_size))
        mscale = 1.0
        if scale > 1:
            turns = original_context * inv_freq / (2 * math.pi)
            keep = ((turns - alpha) / (beta - alpha)).clamp(0, 1)  # 1: extrapolate (unchanged), 0: interpolate
            inv_freq = keep * inv_freq + (1 - keep) * inv_freq / scale
            mscale = 0.1 * math.log(scale) + 1
        angles = torch.outer(torch.arange(max_context, dtype=torch.float32), inv_freq)  # (max_context, d/2)
        self.register_buffer("cos", angles.cos() * mscale, persistent=False)
        self.register_buffer("sin", angles.sin() * mscale, persistent=False)

    def forward(self, context: int, pos=None):
        """cos, sin for these positions, shaped to broadcast against (batch, context, heads, d/2).
        pos None means 0..context-1: (context, 1, d/2). A long tensor of length context, or (batch, context)
        for one position per row, gathers those rows: (context, 1, d/2) or (batch, context, 1, d/2)."""
        if pos is None:
            return self.cos[:context, None], self.sin[:context, None]
        return self.cos[pos].unsqueeze(-2), self.sin[pos].unsqueeze(-2)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate each pair (x1, x2) = (x[..., i], x[..., i + d/2]) of x (batch, context, heads, d) by its angle.
    Computed in fp32 and rounded to x's dtype once at the end. Compiled, Inductor fuses all of it into one
    pass over x that keeps the fp32 values in registers, so it costs the same as a bf16 rotation, and
    bf16 Q and K stay bf16 for the attention kernel."""
    x1, x2 = x.float().chunk(2, dim=-1)
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1).to(x.dtype)


class MaskedAttention(nn.Module):
    def __init__(self,heads,dim,dk,dv,kv_heads=None):
        super().__init__()
        self.dk = dk
        self.dv = dv
        self.heads = heads
        # Grouped-query attention: kv_heads K/V heads, each shared by heads // kv_heads query heads
        # (kv_heads == heads is ordinary multi-head attention).
        self.kv_heads = heads if kv_heads is None else kv_heads
        assert heads % self.kv_heads == 0
        # Q, K and V for every head in one matrix, already in the layout the matmul needs:
        # columns [Q head 0 .. H-1 | K head 0 .. Hkv-1 | V head 0 .. Hkv-1], each head dk (or dv) wide.
        self.w_qkv = nn.Parameter(torch.empty((dim, heads * dk + self.kv_heads * (dk + dv))))
        self.w_o = nn.Parameter(torch.empty((heads*dv,dim)))
        # GPT-2 initialization: normal with std 0.02. (Transformer.__init__ then shrinks w_o further,
        # since it writes into the residual stream.)
        nn.init.normal_(self.w_qkv, mean=0.0, std=0.02)
        nn.init.normal_(self.w_o, mean=0.0, std=0.02)
        # KV cache for generation (off by default; Transformer.setup_cache turns it on).
        # cache_k / cache_v hold the un-expanded Hkv heads, already rotated. With the cache on, forward()
        # without `pos` is the prefill (positions 0..C-1); with `pos`, its tokens attend to the cache.
        self.use_cache = False
        self.cache_k = None
        self.cache_v = None

    def setup_cache(self, batch_size, max_len, device, dtype):
        """Allocate an empty cache for max_len positions and turn caching on. If a cache of the same
        shape exists it's reused (not reallocated), so a captured CUDA graph keeps pointing at it;
        old entries don't need clearing because the prefill overwrites them and decode masks the rest."""
        shape = (batch_size, self.kv_heads, max_len, self.dk)
        if not (self.cache_k is not None and self.cache_k.shape == shape
                and self.cache_k.device == torch.device(device) and self.cache_k.dtype == dtype):
            self.cache_k = torch.zeros(shape, device=device, dtype=dtype)
            self.cache_v = torch.zeros((batch_size, self.kv_heads, max_len, self.dv), device=device, dtype=dtype)
        self.use_cache = True

    def reset_cache(self, free=True):
        """Turn caching off. free=False keeps the buffers, so the next setup_cache reuses the same tensors
        (a compiled, CUDA-graphed decode step is tied to them)."""
        self.use_cache = False
        if free:
            self.cache_k = self.cache_v = None

    def forward(self,x,cos,sin,pos=None):
        # pos: with the KV cache on, the positions of these C tokens (consecutive, a long tensor of length C, or
        # (B, C) when each row is at its own position).
        # None means positions 0..C-1: training, or the prefill when the cache is on.
        B, C, _ = x.shape
        H, Hkv, dk, dv = self.heads, self.kv_heads, self.dk, self.dv
        # One matmul computes every head of Q, K and V
        Q, K, V = (x @ self.w_qkv).split([H * dk, Hkv * dk, Hkv * dv], dim=-1)
        # (B, C, H*d) -> (B, C, H, d), the layout flash_attention expects
        Q = Q.view(B, C, H, dk)
        K = K.view(B, C, Hkv, dk)
        V = V.view(B, C, Hkv, dv)
        # cos, sin: from Transformer.rope, built once per forward for these positions and shared by every layer
        Q, K = apply_rope(Q, cos, sin), apply_rope(K, cos, sin)
        if self.use_cache:
            # Attention with the cache runs in the cache's dtype (bf16 by default), whatever the weights are
            Q, K, V = (t.to(self.cache_k.dtype) for t in (Q, K, V))
        if self.use_cache and pos is None:
            # Prefill: store K and V, then run causal attention over them below, which is the same as
            # attending to the cache. The cache is (B, Hkv, T, d), the layout the cached kernels read.
            self.cache_k[:, :, :C].copy_(K.transpose(1, 2))
            self.cache_v[:, :, :C].copy_(V.transpose(1, 2))
        elif self.use_cache:
            # Decode (C = 1), a chat turn or a speculative verify (C > 1): each token attends to the whole cache, with
            # positions after its own masked out. That's causal among the C new tokens too, and it hides
            # rejected tokens left over from an earlier verify until they're overwritten, so rolling back
            # is just passing a smaller pos. Fixed shapes (no [:pos+1] slice) and pos as a tensor, so the
            # step can be captured in a CUDA graph.
            if pos.dim() == 2:
                rows = torch.arange(B, device=x.device)[:, None]
                self.cache_k[rows, :, pos] = K
                self.cache_v[rows, :, pos] = V
            else:
                self.cache_k.index_copy_(2, pos, K.transpose(1, 2))
                self.cache_v.index_copy_(2, pos, V.transpose(1, 2))
            if C <= MAX_QUERIES:
                QKV = flash_decode(Q,self.cache_k,self.cache_v,pos)  # parallel over the cached tokens
            else:
                assert pos.dim() == 1, f"one position per row works for at most {MAX_QUERIES} new tokens"
                QKV = flash_attention_cached(Q,self.cache_k,self.cache_v,pos)  # parallel over the new tokens
            QKV = QKV.view(B, C, H * dv)
            return QKV.to(x.dtype) @ self.w_o
        # GQA: K and V keep their Hkv heads; the kernels read K/V head h // (H // Hkv) for query head h
        QKV = flash_attention(Q,K,V)
        # (batch, context, heads, dv) -> (batch, context, heads*dv) before the output projection
        QKV = QKV.view(B, C, H * dv)
        if self.use_cache:
            QKV = QKV.to(x.dtype)
        return QKV @ self.w_o
    
class FeedForward(nn.Module):
    def __init__(self,dim,hidden):
        super().__init__()
        self.start = Linear(dim,hidden)
        self.middle = Linear(dim,hidden)
        self.end = Linear(hidden,dim,bias=False)
        self.gelu = torch.nn.GELU()
    
    def forward(self,x):
        x1 = self.start(x)
        x1 = SmoothReLU.apply(x1)
        x2 = self.middle(x)
        y = x1*x2
        y = self.end(y)
        return y

class TransformerBlock(nn.Module):
    def __init__(self,dim,heads,dk,dv,hidden,kv_heads=None):
        super().__init__()
        self.RMS1 = RMSNormed(dim)
        self.RMS2 = RMSNormed(dim)
        self.attention = MaskedAttention(heads,dim,dk,dv,kv_heads)
        self.feed_forward = FeedForward(dim,hidden)
        
    def forward(self,x,cos,sin,pos=None):
        x = self.attention(self.RMS1(x),cos,sin,pos) + x
        x = self.feed_forward(self.RMS2(x)) + x
        return x
    
class Transformer(nn.Module):
    def __init__(self,cfg: ModelConfig, max_context: int = None):
        super().__init__()
        self.cfg = cfg
        dim = self.cfg.dim
        heads = self.cfg.heads
        dk = dv = self.cfg.head_size
        hidden = self.cfg.hidden
        layers = self.cfg.layers
        vocab = self.cfg.vocab
        self.blocks = nn.ModuleList([TransformerBlock(dim,heads,dk,dv,hidden,self.cfg.n_kv_heads) for i in range(layers)])
        self.RMS = RMSNormed(dim)
        self.embed = Embedding(vocab,dim)
        self.decode = Linear(dim,vocab,bias=False)
        # GPT-2: the two projections that add into the residual stream (attention output and the MLP's
        # second layer) start with std 0.02 / sqrt(2 * layers), so the stream doesn't grow with depth
        for block in self.blocks:
            nn.init.normal_(block.attention.w_o, mean=0.0, std=0.02 / math.sqrt(2 * layers))
            nn.init.normal_(block.feed_forward.end.weights, mean=0.0, std=0.02 / math.sqrt(2 * layers))
        # RoPE tables depend only on position and head size: built once, up to max_context, which defaults
        # to the context the RoPE setup is meant for (rope_context, times rope_scale after a YaRN extension)
        self.max_context = max_context or round(cfg.rope_context * cfg.rope_scale)
        self.rope = Rotary(dk, self.max_context, cfg.rope_theta, cfg.rope_scale, cfg.rope_context)

    def setup_cache(self, batch_size, max_len=None, device=None, dtype=None):
        """Turn on the KV cache in every layer for generation. The prefill is model(prompt); after it,
        model(tokens, pos=positions) runs one or more new tokens at those positions against the cache.
        The cache is bf16 by default, even with fp32 weights: half the memory, and faster attention."""
        p = self.decode.weights
        max_len = max_len or self.max_context
        assert max_len <= self.max_context
        for block in self.blocks:
            block.attention.setup_cache(batch_size, max_len, device or p.device, dtype or torch.bfloat16)

    def reset_cache(self, free=True):
        for block in self.blocks:
            block.attention.reset_cache(free)

    def forward(self,x,targets=None,pos=None):
        x = self.embed(x)
        context = x.shape[1]
        assert context <= self.max_context, f"context {context} > max_context {self.max_context}"
        # pos (long tensor, length context, or (batch, context) for one position per row): positions of these
        # tokens, to attend to the KV cache.
        # None means 0..context-1: training, or the prefill when the cache is on.
        attn = self.blocks[0].attention
        if attn.use_cache:
            assert context <= attn.cache_k.shape[2], "more tokens than the KV cache holds"
        else:
            assert pos is None, "pos needs the KV cache: call setup_cache first"
        cos, sin = self.rope(context, pos)  # fp32, for every layer
        for block in self.blocks:
            x = block(x,cos,sin,pos)
        x = self.RMS(x)
        logits = self.decode(x)
        if targets is None:
            return logits  # generation / anything that needs the logits: unchanged
        # Mean cross-entropy computed here so it's part of the compiled graph: torch.compile then fuses
        # the fp32 conversion, softmax and loss instead of making a full fp32 copy of the logits.
        return torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)).float(), targets.reshape(-1))
