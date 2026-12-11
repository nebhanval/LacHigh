# LacHigh

**Zero-KV-Cache LLMs via Sparse Surprise-Gated Multiplicative Weight Highlighting**

> *Instead of taping an ever-growing KV cache onto frozen weights, LacHigh dynamically **highlights** its own internal weights in O(1) constant memory — using Top-K sparse addressing, unsupervised surprise gating, multi-timescale decay, and a custom Reversible Triton GPU kernel.*

---

## Key Verified Results (NVIDIA L4 GPU)

| Benchmark | Standard Transformer / FlashAttn-2 | **LacHigh (Ours)** | Gain |
|---|---|---|---|
| **64K Prefill Latency (B=16)** | `367.06 ms` (FlashAttn-2 FP16) | **`48.87 ms`** (Chunkwise TC) | **`7.51x` Faster** |
| **128K 1-Token Decode Latency** | `4.091 ms/tok` (`1,024 MB` VRAM) | **`0.021 ms/tok`** (`0.25 MB` VRAM) | **`191.1x` Faster / `4,096x` Less RAM** |
| **MQAR Extrapolation (`128 -> 8,192`)** | Collapses past training horizon | **`100.0%`** exact recall (`32 KB` flat) | **64x Length Extrapolation** |
| **Dynamic Overwriting (`L=2048`)** | — | **`100.0%`** clean 1-shot update | **Zero Ghost Blending** |
| **Unsupervised Surprise Gate** | N/A | **`0.9593`** facts vs **`0.0023`** noise | **`417x` Separation (Zero Labels)** |
| **30.9M Real BPE WikiText-103 (`L=2048`)** | `PPL 266.98` (Far: `315.30`) | **`PPL 157.68`** (Far: **`156.51`**) | **Beats GPT-2, `4,114x` Less RAM** |
| **512 Simultaneous Facts (Episodic Vault)** | Needs full KV cache in VRAM | **`97.1%`** in `247 us` (`32 KB` GPU) | **Breaks Shannon Capacity Wall** |
| **Reversible Triton Gradients** | — | **`7.45e-08`** max diff vs PyTorch | **Exact FP32, O(1) State Backprop** |

---

## How LacHigh Works

Standard Transformers have amnesia: their weights $W$ are frozen during inference, forcing an external KV cache that grows $O(L)$ in VRAM and $O(L^2)$ in compute.

**LacHigh** replaces the external KV cache with **Activity-Silent Synaptic Highlighting** directly over the model's weights:

$$W_{\text{eff}}^{(t)} = \alpha \, W_{\text{eff}}^{(t-1)} + g_t \, \big(v_t - \alpha W_{\text{eff}}^{(t-1)} k_t\big) \otimes k_t$$

1. **Laser Top-K Sparse Keys ($k_t, q_t$):** Only 8 of 64 channels fire per head (87.5% sparse), preventing memory collisions.
2. **Unsupervised Surprise Gate ($g_t = \sigma(gb_t + \gamma \|v_t - \hat{v}_t\|_2)$):** Automatically slams shut on boring filler (`0.0023`) and flashes open on novel facts (`0.9593`).
3. **Multi-Timescale Heads ($\alpha_h$):** Half the heads decay gently ($\alpha \in [0.992, 0.999]$) for rolling prose; half stay permanent ($\alpha = 1.0$) for long-range facts.
4. **Reversible Triton Backward Pass:** Runs time backwards in GPU registers ($W_{t-1} = (W_t - g_t e_t k_t^\top)/\alpha$) — **zero state activation memory** during training.
5. **Chunkwise Tensor Core Prefill (`C=32`):** Uses 6 fused `tl.dot` Tensor Core ops per chunk, beating FlashAttention-2 by up to **7.51x** at 64K context.

---

## 4-Way Scientific Ablation (Real English — TinyShakespeare)

| 4-Layer Model (Exact Same Val Set) | Val `L=256` | Val `L=1024` | Far Pos `256..1023` | Far PPL |
|---|---|---|---|---|
| `1. 4L GPT (Full RoPE + KV)` | `1.4872` | `2.5886` | `2.9520` | `19.14` |
| `2. 4L Local Window ONLY (W=32)` | `1.4778` | `1.4956` | `1.4897` | `4.44` |
| `3. 4L Pure Highlight ONLY (W=0, Zero Attn)` | `1.4751` | `1.5223` | `1.5267` | `4.60` |
| **`4. LacHigh (W=32 + Highlight)`** | **`1.4683`** | **`1.4906`** | **`1.4888`** | **`4.43`** |

*Even with **0% self-attention** (`W=0`), Pure Highlight beats full 4-Layer RoPE GPT at `L=256`.*

---

## Real BPE Language Modeling (30.9M Params — WikiText-103)

| 30M Real BPE Model (50,257 Vocab) | Train Speed (L4) | PPL @ 512 | PPL @ 2048 | Far PPL (512..2K) | 128K RAM / Seq |
|---|---|---|---|---|---|
| `1. 6L GPT-2 (RoPE + KV Cache)` | `69.9K tok/s` | `159.94` | `266.98` | `315.30` | `1,152.00 MB` |
| `2. 6L Local Window ONLY (W=32)` | `65.6K tok/s` | `158.57` | `158.22` | `157.34` | `0.28 MB` |
| **`3. LacHigh v3 (Ours)`** | **`50.6K tok/s`** | `159.76` | **`157.68`** | **`156.51`** | **`0.28 MB`** |

*LacHigh actually **improves** perplexity as context extends 4x beyond training length (`159.76 -> 157.68 -> 156.51`) while using **4,114x less memory** at 128K.*

---

## Quick Start

```bash
git clone https://github.com/nebhanval/LacHigh.git
cd LacHigh
pip install -e .
python demo.py
```

```python
import torch
from lachigh import LacHighLM

model = LacHighLM(vocab_size=50257, n_layers=6, d=384, heads=12).cuda()
x = torch.randint(0, 50257, (2, 512), device="cuda")
logits, gate_loss = model(x)
```

---


## About & Support

I'm not a formal AI engineer — just someone genuinely curious about computers and AI (also creator of **LacLog**). **LacHigh** started from a simple first-principles idea (*"what if a model highlighted its own internal weights instead of keeping an external KV cache?"*), which I prototyped, coded, and stress-tested side-by-side with AI on a single Google Colab GPU.

Every benchmark, Triton kernel check, and language model run in this repo was actually executed and verified on real GPU hardware. If **LacHigh** sparked an idea, saved you VRAM, or you just want to encourage more independent experiments like this, you can support my work here:

- **Get the `LacHigh` Research & Benchmark Pack (Pay What You Want on Polar):** Includes the reproducible Colab benchmark suite, pre-trained 30.9M WikiText-103 checkpoint, high-res charts, and the technical note -> **[Support on Polar](https://buy.polar.sh/polar_cl_Rjz68XcEA1CtX4MeCvCsHmH1OFPiMaVjiOSOG2Ip3um)**

---

## License

MIT License — free for research and commercial use.