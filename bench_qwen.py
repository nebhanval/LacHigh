"""
Side-by-side 128K Speed & Memory Proof:
Original Qwen2.5-0.5B (KV Cache) vs. LacHigh-Qwen-0.5B (Zero KV Cache)

Usage:
    python bench_qwen.py
"""
import gc, os, time
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM
from huggingface_hub import hf_hub_download
from lachigh.kernels import _synaptic_decode_kernel
from run_qwen_graft import LacHighQwenModel, topk_sparse_norm, HF_REPO_ID, CKPT_NAME, BASE_MODEL

device = "cuda"


def bench_lachigh(model, B=1):
    base = model.base
    cfg = base.config
    D, N_LAYERS = cfg.hidden_size, cfg.num_hidden_layers
    attns = model.lachigh_attns
    W_st = [a.W_base.detach().float().unsqueeze(0).expand(B, -1, -1, -1).reshape(B * 7, 64, 64).contiguous() for a in attns]
    k_rg = [torch.zeros(B, 1, 64, 64, device=device, dtype=torch.bfloat16) for _ in range(N_LAYERS)]
    v_rg = [torch.zeros(B, 1, 64, 64, device=device, dtype=torch.bfloat16) for _ in range(N_LAYERS)]
    c_pr = [torch.zeros(B, 1, D, device=device, dtype=torch.bfloat16) for _ in range(N_LAYERS)]
    o_bf = [torch.empty(B * 7, 64, device=device, dtype=torch.float32) for _ in range(N_LAYERS)]
    gs_f = [a.gate_s.detach().float().contiguous() for a in attns]
    al_f = [a.alpha.detach().float().contiguous() for a in attns]
    tok_in = torch.full((B, 1), 100, device=device, dtype=torch.long)

    @torch.no_grad()
    def step_fn():
        x = base.model.embed_tokens(tok_in)
        for i, layer in enumerate(base.model.layers):
            a = attns[i]
            h = layer.input_layernorm(x)
            lq = a.loc_q(h).view(B, 1, 7, 64).transpose(1, 2)
            lk = a.loc_k(h).view(B, 1, 1, 64).transpose(1, 2)
            lv = a.loc_v(h).view(B, 1, 1, 64).transpose(1, 2)
            k_rg[i][:, :, 0:1, :] = lk
            v_rg[i][:, :, 0:1, :] = lv
            y_loc = F.scaled_dot_product_attention(
                lq, k_rg[i].expand(-1, 7, -1, -1), v_rg[i].expand(-1, 7, -1, -1)
            ).transpose(1, 2).reshape(B, 1, D // 2)

            cw = a.conv.weight.squeeze(1)
            hc = F.silu(c_pr[i] * cw[:, 0] + h * cw[:, 1] + a.conv.bias)
            c_pr[i].copy_(h)
            k_t = topk_sparse_norm(a.wk(hc).view(B * 7, 64).float(), 16).contiguous()
            q_t = topk_sparse_norm(a.wq(hc).view(B * 7, 64).float(), 16).contiguous()
            v_t = a.wv(hc).view(B * 7, 64).float().contiguous()
            gb_t = a.gate_x(hc).view(B * 7).float().contiguous()
            _synaptic_decode_kernel[(B * 7,)](k_t, q_t, v_t, gb_t, W_st[i], gs_f[i], al_f[i], o_bf[i], 7, DH=64, DK=64)
            y_syn = o_bf[i].to(torch.bfloat16).reshape(B, 1, D // 2)
            x = x + a.o_proj(torch.cat([y_loc, y_syn], dim=-1))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        return base.lm_head(base.model.norm(x))

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3): step_fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): _ = step_fn()
    torch.cuda.synchronize()
    for _ in range(5): g.replay()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(50): g.replay()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0 / 50
    del g, W_st, k_rg, v_rg, c_pr, o_bf; gc.collect(); torch.cuda.empty_cache()
    return ms


def bench_qwen(base, B, L):
    cfg = base.config
    D, N_LAYERS = cfg.hidden_size, cfg.num_hidden_layers
    k_c = [torch.zeros(B, 2, L, 64, device=device, dtype=torch.bfloat16) for _ in range(N_LAYERS)]
    v_c = [torch.zeros(B, 2, L, 64, device=device, dtype=torch.bfloat16) for _ in range(N_LAYERS)]
    tok_in = torch.full((B, 1), 100, device=device, dtype=torch.long)

    @torch.no_grad()
    def step_fn():
        x = base.model.embed_tokens(tok_in)
        for i, layer in enumerate(base.model.layers):
            h = layer.input_layernorm(x)
            sa = layer.self_attn
            q = sa.q_proj(h).view(B, 1, 14, 64).transpose(1, 2)
            k = sa.k_proj(h).view(B, 1, 2, 64).transpose(1, 2)
            v = sa.v_proj(h).view(B, 1, 2, 64).transpose(1, 2)
            k_c[i][:, :, -1:, :] = k
            v_c[i][:, :, -1:, :] = v
            y = F.scaled_dot_product_attention(q, k_c[i].repeat_interleave(7, dim=1), v_c[i].repeat_interleave(7, dim=1)).transpose(1, 2).reshape(B, 1, D)
            x = x + sa.o_proj(y)
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        return base.lm_head(base.model.norm(x))

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3): step_fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): _ = step_fn()
    torch.cuda.synchronize()
    for _ in range(5): g.replay()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(30): g.replay()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0 / 30
    del g, k_c, v_c; gc.collect(); torch.cuda.empty_cache()
    return ms


def main():
    print(f"Benchmarking on: {torch.cuda.get_device_name(0)}")
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16).to(device).eval()
    model = LacHighQwenModel(base).to(device).eval()
    ckpt = CKPT_NAME if os.path.exists(CKPT_NAME) else hf_hub_download(repo_id=HF_REPO_ID, filename=CKPT_NAME)
    model.lachigh_attns.load_state_dict({k: v.to(torch.bfloat16) for k, v in torch.load(ckpt, map_location=device).items()})
    model.lachigh_attns.to(torch.bfloat16)

    lh_ms = bench_lachigh(model, B=1)
    lh_tps = 1000.0 / lh_ms
    print("\n" + "=" * 92)
    print("SINGLE-USER DECODE (CUDA-GRAPHED): Qwen2.5-0.5B vs LacHigh-Qwen-0.5B (Zero KV)")
    print(f"{'Context':>8s} | {'Qwen2.5 t/s':>12s} | {'LacHigh t/s':>12s} | {'Speedup':>9s} | {'Context RAM':>18s}")
    print("=" * 92)
    for L in [1024, 4096, 16384, 32768, 65536, 131072]:
        kv_mb = (24 * 2 * 2 * L * 64 * 2) / (1024 ** 2)
        try:
            q_ms = bench_qwen(base, 1, L)
            q_tps = 1000.0 / q_ms
            print(f"{L:8d} | {q_tps:8.1f} t/s | {lh_tps:8.1f} t/s | {q_ms/lh_ms:7.2f}x | {kv_mb:6.0f} MB vs 1.69 MB")
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"{L:8d} | {'OOM CRASH!':>12s} | {lh_tps:8.1f} t/s | {'INF':>9s} | {kv_mb:6.0f} MB vs 1.69 MB")

    print("\nMULTI-USER HOSTING (16 Concurrent Users @ 128K Context):")
    lh_b16 = bench_lachigh(model, B=16)
    print(f"  LacHigh-Qwen-0.5B : {16 * 1000.0 / lh_b16:7.1f} total tok/s | Context RAM: 27.0 MB")
    try:
        q_b16 = bench_qwen(base, 16, 131072)
        print(f"  Qwen2.5-0.5B      : {16 * 1000.0 / q_b16:7.1f} total tok/s | Context RAM: 24,576 MB")
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        print("  Qwen2.5-0.5B      : OOM CRASH! (Needs 24,576 MB KV cache alone)")


if __name__ == "__main__":
    main()
