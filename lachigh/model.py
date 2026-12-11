"""
LacHighLM: Zero-KV-Cache Language Model
Combines Micro Sliding-Window (W=32, strict O(1)) + Multi-Timescale Sparse Weight Highlighting (strict O(1)).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .kernels import synaptic_highlight


def topk_sparse_norm(z: torch.Tensor, k: int = 8) -> torch.Tensor:
    z = F.relu(z)
    vals, idx = torch.topk(z, k, dim=-1)
    out = torch.zeros_like(z).scatter_(-1, idx, vals)
    return out / (out.norm(dim=-1, keepdim=True) + 1e-6)


def apply_rope(q: torch.Tensor, k: torch.Tensor):
    B, H, T, Dh = q.shape
    pos = torch.arange(T, device=q.device, dtype=torch.float32)
    freqs = 1.0 / (10000.0 ** (torch.arange(0, Dh, 2, device=q.device, dtype=torch.float32) / Dh))
    ang = torch.outer(pos, freqs)[None, None, :, :]
    cos, sin = ang.cos().to(q.dtype), ang.sin().to(q.dtype)

    def rot(t):
        t1, t2 = t[..., ::2], t[..., 1::2]
        return torch.stack([t1 * cos - t2 * sin, t1 * sin + t2 * cos], dim=-1).flatten(-2)

    return rot(q), rot(k)


class SwiGLU(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        h = int(d * 8 / 3)
        self.w12 = nn.Linear(d, h * 2, bias=False)
        self.w3 = nn.Linear(h, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class LacHighBlock(nn.Module):
    def __init__(self, d: int = 384, heads: int = 12, d_k: int = 64, topk: int = 8, win: int = 32):
        super().__init__()
        assert heads % 2 == 0 and d % heads == 0
        self.d, self.heads, self.d_h, self.d_k, self.topk, self.win = d, heads, d // heads, d_k, topk, win
        self.ln1, self.ln2 = nn.RMSNorm(d), nn.RMSNorm(d)

        # Half heads: Micro Local Window (W=32, strict O(1) memory)
        self.loc_heads = heads // 2
        self.loc_qkv = nn.Linear(d, (d // 2) * 3, bias=False)

        # Half heads: Multi-Timescale Sparse Weight Highlighting (strict O(1) memory)
        self.syn_heads = heads // 2
        self.conv = nn.Conv1d(d, d, kernel_size=2, padding=1, groups=d)
        self.W_base = nn.Parameter(torch.randn(self.syn_heads, self.d_h, d_k) * 0.04)
        self.wk = nn.Linear(d, self.syn_heads * d_k, bias=False)
        self.wq = nn.Linear(d, self.syn_heads * d_k, bias=False)
        self.wv = nn.Linear(d, d // 2, bias=False)
        self.gate_x = nn.Linear(d, self.syn_heads)
        self.gate_s = nn.Parameter(torch.ones(self.syn_heads) * 0.2)
        nn.init.constant_(self.gate_x.bias, -2.0)

        # Multi-timescale decay: half rolling prose heads, half permanent memory heads
        half = self.syn_heads // 2
        rolling = torch.linspace(0.992, 0.999, half) if half > 0 else torch.tensor([])
        permanent = torch.ones(self.syn_heads - half)
        self.register_buffer("alpha", torch.cat([rolling, permanent]))

        self.proj = nn.Linear(d, d, bias=False)
        self.ffn = SwiGLU(d)

    def forward(self, x: torch.Tensor):
        B, T, D = x.shape
        h = self.ln1(x)

        # 1. Local Micro-Window (W=32)
        lq, lk, lv = self.loc_qkv(h).chunk(3, dim=-1)
        lq = lq.view(B, T, self.loc_heads, self.d_h).transpose(1, 2)
        lk = lk.view(B, T, self.loc_heads, self.d_h).transpose(1, 2)
        lv = lv.view(B, T, self.loc_heads, self.d_h).transpose(1, 2)
        lq, lk = apply_rope(lq, lk)
        idx = torch.arange(T, device=x.device)
        swa_mask = (idx[:, None] >= idx[None, :]) & ((idx[:, None] - idx[None, :]) < self.win)
        y_loc = F.scaled_dot_product_attention(lq, lk, lv, attn_mask=swa_mask)
        y_loc = y_loc.transpose(1, 2).contiguous().view(B, T, D // 2)

        # 2. Global Multi-Timescale Sparse Weight Highlighting (Reversible Triton)
        hc = F.silu(self.conv(h.transpose(1, 2))[:, :, :T].transpose(1, 2))
        K = topk_sparse_norm(self.wk(hc).view(B, T, self.syn_heads, self.d_k), self.topk).transpose(1, 2)
        Q = topk_sparse_norm(self.wq(hc).view(B, T, self.syn_heads, self.d_k), self.topk).transpose(1, 2)
        V = self.wv(hc).view(B, T, self.syn_heads, self.d_h).transpose(1, 2)
        GB = self.gate_x(hc).transpose(1, 2)
        y_syn, G = synaptic_highlight(K, Q, V, GB, self.W_base, self.gate_s, self.alpha)
        y_syn = y_syn.transpose(1, 2).contiguous().view(B, T, D // 2)

        x = x + self.proj(torch.cat([y_loc, y_syn], dim=-1))
        return x + self.ffn(self.ln2(x)), G.mean()


class LacHighLM(nn.Module):
    def __init__(self, vocab_size: int = 50257, n_layers: int = 6, d: int = 384, heads: int = 12, d_k: int = 64, topk: int = 8, win: int = 32):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.layers = nn.ModuleList([LacHighBlock(d=d, heads=heads, d_k=d_k, topk=topk, win=win) for _ in range(n_layers)])
        self.ln_f = nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab_size, bias=False)
        self.head.weight = self.emb.weight

    def forward(self, x: torch.Tensor):
        h = self.emb(x)
        g_sum = 0.0
        for layer in self.layers:
            h, g = layer(h)
            g_sum = g_sum + g
        return self.head(self.ln_f(h)), g_sum / len(self.layers)