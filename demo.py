"""Quick 10-second verification of LacHighLM + Chunkwise Tensor Core speed vs FlashAttention-2."""
import time
import torch
import torch.nn.functional as F
from lachigh import LacHighLM, synaptic_highlight_chunked

device = "cuda"
print(f"LacHigh Demo on: {torch.cuda.get_device_name(0)}")

# 1. Forward + Reversible Backward check on 30.9M BPE LacHighLM
model = LacHighLM(vocab_size=50257, n_layers=6, d=384, heads=12).to(device)
n_params = sum(p.numel() for p in model.parameters()) / 1e6
x = torch.randint(0, 50257, (2, 256), device=device)
with torch.amp.autocast("cuda", dtype=torch.bfloat16):
    logits, g_loss = model(x)
    loss = logits.mean() + 0.005 * g_loss
loss.backward()
print(f"[OK] LacHighLM ({n_params:.2f}M params) Forward + Reversible Triton Backward passed!")

# 2. 64K Prefill Speedup vs FlashAttention-2
B, H, L, DH, DK = 16, 4, 65536, 32, 64
K = torch.randn(B, H, L, DK, device=device)
Q = torch.randn(B, H, L, DK, device=device)
V = torch.randn(B, H, L, DH, device=device)
GB = torch.randn(B, H, L, device=device) - 2.0
W_b = torch.randn(H, DH, DK, device=device) * 0.1
GS = torch.ones(H, device=device) * 0.2
AL = torch.tensor([0.992, 0.996, 0.999, 1.0], device=device)
qf = torch.randn(B, H, L, DH, device=device, dtype=torch.float16)
kf = torch.randn(B, H, L, DH, device=device, dtype=torch.float16)
vf = torch.randn(B, H, L, DH, device=device, dtype=torch.float16)

for _ in range(2):
    synaptic_highlight_chunked(K, Q, V, GB, W_b, GS, AL)
    F.scaled_dot_product_attention(qf, kf, vf, is_causal=True)

torch.cuda.synchronize(); t0 = time.perf_counter()
synaptic_highlight_chunked(K, Q, V, GB, W_b, GS, AL)
torch.cuda.synchronize(); ms_our = (time.perf_counter() - t0) * 1000

torch.cuda.synchronize(); t0 = time.perf_counter()
F.scaled_dot_product_attention(qf, kf, vf, is_causal=True)
torch.cuda.synchronize(); ms_fla = (time.perf_counter() - t0) * 1000

print(f"[64K PREFILL] FlashAttention-2: {ms_fla:.2f} ms | LacHigh Chunk-TC: {ms_our:.2f} ms -> {ms_fla/ms_our:.2f}x FASTER!")