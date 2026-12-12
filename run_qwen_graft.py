"""
Load and run LacHigh-Qwen-0.5B (Zero-KV-Cache Graft of Qwen2.5-0.5B-Instruct).

Usage:
    pip install -e . transformers accelerate huggingface_hub
    python run_qwen_graft.py
"""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from huggingface_hub import hf_hub_download
from lachigh.kernels import synaptic_highlight

HF_REPO_ID = "nebhanval/LacHigh-Qwen-0.5B"
CKPT_NAME = "lachigh_qwen05b_polished.pt"
BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def topk_sparse_norm(z: torch.Tensor, k: int = 16) -> torch.Tensor:
    z = F.relu(z)
    vals, idx = torch.topk(z, k, dim=-1)
    out = torch.zeros_like(z).scatter_(-1, idx, vals)
    return out / (out.norm(dim=-1, keepdim=True) + 1e-6)


def apply_rope_qwen(q: torch.Tensor, k: torch.Tensor, theta: float = 1000000.0):
    B, H, T, Dh = q.shape
    pos = torch.arange(T, device=q.device, dtype=torch.float32)
    freqs = 1.0 / (theta ** (torch.arange(0, Dh, 2, device=q.device, dtype=torch.float32) / Dh))
    ang = torch.outer(pos, freqs)
    emb = torch.cat([ang, ang], dim=-1)[None, None, :, :]
    cos, sin = emb.cos().to(q.dtype), emb.sin().to(q.dtype)

    def rot_half(x):
        return torch.cat([-x[..., Dh // 2 :], x[..., : Dh // 2]], dim=-1)

    return (q * cos + rot_half(q) * sin), (k * cos + rot_half(k) * sin)


class LacHighQwenAttn(nn.Module):
    def __init__(self, d: int = 896, heads: int = 14, win: int = 64, topk: int = 16, rope_theta: float = 1000000.0):
        super().__init__()
        self.d, self.heads, self.dh, self.win, self.topk, self.theta = d, heads, d // heads, win, topk, rope_theta
        self.loc_h = self.syn_h = heads // 2
        half_d = self.loc_h * self.dh

        self.loc_q = nn.Linear(d, half_d, bias=True)
        self.loc_k = nn.Linear(d, self.dh, bias=True)
        self.loc_v = nn.Linear(d, self.dh, bias=True)

        self.conv = nn.Conv1d(d, d, kernel_size=2, padding=1, groups=d)
        self.W_base = nn.Parameter(torch.zeros(self.syn_h, self.dh, self.dh))
        self.wk = nn.Linear(d, half_d, bias=False)
        self.wq = nn.Linear(d, half_d, bias=False)
        self.wv = nn.Linear(d, half_d, bias=False)
        self.gate_x = nn.Linear(d, self.syn_h)
        self.gate_s = nn.Parameter(torch.ones(self.syn_h) * 0.2)
        self.register_buffer("alpha", torch.tensor([0.992, 0.995, 0.998, 0.999, 1.0, 1.0, 1.0]))
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, h: torch.Tensor):
        B, T, D = h.shape
        lq = self.loc_q(h).view(B, T, self.loc_h, self.dh).transpose(1, 2)
        lk = self.loc_k(h).view(B, T, 1, self.dh).transpose(1, 2)
        lv = self.loc_v(h).view(B, T, 1, self.dh).transpose(1, 2)
        lq, lk = apply_rope_qwen(lq, lk, self.theta)

        idx = torch.arange(T, device=h.device)
        mask = (idx[:, None] >= idx[None, :]) & ((idx[:, None] - idx[None, :]) < self.win)
        y_loc = F.scaled_dot_product_attention(
            lq, lk.expand(-1, self.loc_h, -1, -1), lv.expand(-1, self.loc_h, -1, -1), attn_mask=mask
        ).transpose(1, 2).contiguous().view(B, T, D // 2)

        hc = F.silu(self.conv(h.transpose(1, 2))[:, :, :T].transpose(1, 2))
        K = topk_sparse_norm(self.wk(hc).view(B, T, self.syn_h, self.dh), self.topk).transpose(1, 2)
        Q = topk_sparse_norm(self.wq(hc).view(B, T, self.syn_h, self.dh), self.topk).transpose(1, 2)
        V = self.wv(hc).view(B, T, self.syn_h, self.dh).transpose(1, 2)
        GB = self.gate_x(hc).transpose(1, 2)
        y_syn, _ = synaptic_highlight(K, Q, V, GB, self.W_base, self.gate_s, self.alpha)
        y_syn = y_syn.transpose(1, 2).contiguous().view(B, T, D // 2)

        return self.o_proj(torch.cat([y_loc, y_syn], dim=-1))


class LacHighQwenModel(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.base = base_model
        cfg = base_model.config
        theta = getattr(cfg, "rope_theta", 1000000.0)
        self.lachigh_attns = nn.ModuleList([
            LacHighQwenAttn(d=cfg.hidden_size, heads=cfg.num_attention_heads, win=64, topk=16, rope_theta=theta)
            for _ in range(cfg.num_hidden_layers)
        ])

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.base.model.embed_tokens(input_ids)
        for i, layer in enumerate(self.base.model.layers):
            x = x + self.lachigh_attns[i](layer.input_layernorm(x))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        return self.base.lm_head(self.base.model.norm(x))


@torch.no_grad()
def generate_reply(model, tok, prompt: str, max_new: int = 160, temp: float = 0.45, top_p: float = 0.9) -> str:
    device = next(model.parameters()).device
    msgs = [{"role": "user", "content": prompt}]
    ids = tok.encode(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), return_tensors="pt").to(device)
    cur = ids.clone()
    for _ in range(max_new):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = model(cur)
        logits = lg[:, -1, :].float() / max(temp, 1e-4)
        for prev_t in set(cur[0, ids.shape[1] :].tolist()):
            logits[0, prev_t] = logits[0, prev_t] / 1.1 if logits[0, prev_t] > 0 else logits[0, prev_t] * 1.1
        sl, si = torch.sort(logits, descending=True)
        cum = torch.cumsum(F.softmax(sl, dim=-1), dim=-1)
        m = cum > top_p
        m[..., 1:] = m[..., :-1].clone()
        m[..., 0] = False
        sl[m] = -float("inf")
        nxt = si.gather(-1, torch.multinomial(F.softmax(sl, dim=-1), 1))
        cur = torch.cat([cur, nxt], dim=1)
        if nxt.item() == tok.eos_token_id:
            break
    return tok.decode(cur[0, ids.shape[1] :], skip_special_tokens=True).strip()


def main():
    device = "cuda"
    print(f"Loading frozen base model: {BASE_MODEL} ...")
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16).to(device).eval()

    model = LacHighQwenModel(base).to(device).eval()
    ckpt_path = CKPT_NAME if os.path.exists(CKPT_NAME) else hf_hub_download(repo_id=HF_REPO_ID, filename=CKPT_NAME)
    state = torch.load(ckpt_path, map_location=device)
    model.lachigh_attns.load_state_dict({k: v.to(torch.bfloat16) for k, v in state.items()})
    model.lachigh_attns.to(torch.bfloat16)
    print(f"Loaded LacHigh graft weights from: {ckpt_path}")

    for p in [
        "Explain what a black hole is in two simple sentences.",
        "Write a short Python function to check if a number is prime.",
    ]:
        print(f"\n[USER]: {p}\n[LacHigh-Qwen-0.5B]: {generate_reply(model, tok, p)}")

    print("\n--- Interactive Chat (type 'quit' to exit) ---")
    while True:
        q = input("\nYou: ").strip()
        if q.lower() in ("quit", "exit", ""):
            break
        print(f"LacHigh-Qwen-0.5B: {generate_reply(model, tok, q)}")


if __name__ == "__main__":
    main()
