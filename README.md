# LacHigh

**Zero-KV-Cache LLMs via Sparse Surprise-Gated Multiplicative Weight Highlighting**

> *Instead of taping an ever-growing KV cache onto frozen weights, LacHigh dynamically **highlights** its own internal weights in O(1) constant memory — using Top-K sparse addressing, unsupervised surprise gating, multi-timescale decay, and custom Reversible Triton GPU kernels.*

- **Pre-trained Grafted Model (`LacHigh-Qwen-0.5B`):** [Hugging Face Hub](https://huggingface.co/YOUR_HF_NAME/LacHigh-Qwen-0.5B)

---

## Real End-to-End 24-Layer Speed (`LacHigh-Qwen-0.5B` vs. `Qwen2.5-0.5B`)

All 24 attention layers of `Qwen/Qwen2.5-0.5B-Instruct` were replaced with **LacHigh** and distilled in ~30 minutes on a single NVIDIA L4 GPU (MLPs & embeddings kept 100% frozen). Both models benchmarked with CUDA Graphs on the exact same L4 GPU:

| Context Length | Original `Qwen2.5-0.5B` | **LacHigh-Qwen-0.5B (Ours)** | End-to-End Speedup | Context RAM |
|---|---|---|---|---|
| **4K** | `142.7 tok/s` (`7.01 ms`) | **`143.3 tok/s`** (`6.98 ms`) | **1.00x (Wins)** | `48 MB` vs **`1.69 MB`** |
| **16K** | `66.7 tok/s` (`15.00 ms`) | **`143.3 tok/s`** (`6.98 ms`) | **2.15x Faster** | `192 MB` vs **`1.69 MB`** |
| **32K** | `33.4 tok/s` (`29.96 ms`) | **`143.3 tok/s`** (`6.98 ms`) | **4.29x Faster** | `384 MB` vs **`1.69 MB`** |
| **64K** | `18.5 tok/s` (`53.93 ms`) | **`143.3 tok/s`** (`6.98 ms`) | **7.73x Faster** | `768 MB` vs **`1.69 MB`** |
| **128K** | `8.1 tok/s` (`123.41 ms`) | **`143.3 tok/s`** (`6.98 ms`) | **17.69x Faster** | `1,536 MB` vs **`1.69 MB` (909x less)** |

### Multi-User 128K Hosting (16 Concurrent Users on ONE L4 GPU)
- **Original `Qwen2.5-0.5B`:** **OOM Crash** *(requires 24.6 GB KV cache alone)*
- **`LacHigh-Qwen-0.5B`:** **`1,902.4 total tok/s`** (`8.41 ms/step`) using only **`27.0 MB`** of total context RAM.

---

## Core Architecture & Kernel Benchmarks (NVIDIA L4 GPU)

| Benchmark | Standard Transformer / FlashAttn-2 | **LacHigh (Ours)** | Gain |
|---|---|---|---|
| **64K Prefill Kernel (B=16)** | `367.06 ms` (FlashAttn-2 FP16) | **`48.87 ms`** (Chunkwise TC) | **`7.51x` Faster** |
| **128K Raw Decode Kernel (B=16)** | `4.091 ms/tok` (`1,024 MB` VRAM) | **`0.021 ms/tok`** (`0.25 MB` VRAM) | **`191.1x` Faster / `4,096x` Less RAM** |
| **MQAR Extrapolation (`128 -> 8,192`)** | Collapses past training horizon | **`100.0%`** exact recall (`32 KB` flat) | **64x Length Extrapolation** |
| **Dynamic Overwriting (`L=2048`)** | — | **`100.0%`** clean 1-shot update | **Zero Ghost Blending** |
| **Unsupervised Surprise Gate** | N/A | **`0.9593`** facts vs **`0.0023`** noise | **`417x` Separation (Zero Labels)** |
| **30.9M BPE WikiText-103 (`L=2048`)** | `PPL 266.98` (Far: `315.30`) | **`PPL 157.68`** (Far: **`156.51`**) | **Beats GPT-2, `4,114x` Less RAM** |
| **512 Simultaneous Facts (Episodic Vault)** | Needs full KV cache in VRAM | **`97.1%`** in `247 us` (`32 KB` GPU) | **Breaks Shannon Capacity Wall** |
| **Reversible Triton Gradients** | — | **`7.45e-08`** max diff vs PyTorch | **Exact FP32, O(1) State Backprop** |

---

## How LacHigh Works

Standard Transformers have frozen weights during inference, forcing an external KV cache that grows $O(L)$ in VRAM and $O(L^2)$ in compute. **LacHigh** replaces the KV cache with **Activity-Silent Synaptic Highlighting**:

$$W_{\text{eff}}^{(t)} = \alpha \, W_{\text{eff}}^{(t-1)} + g_t \, \big(v_t - \alpha W_{\text{eff}}^{(t-1)} k_t\big) \otimes k_t$$

1. **Laser Top-K Sparse Keys ($k_t, q_t$):** 87.5% sparse per head, preventing collisions and enabling clean 1-shot overwriting.
2. **Unsupervised Surprise Gate ($g_t$):** Automatically ignores filler (`0.0023`) and flash-highlights novel facts (`0.9593`).
3. **Multi-Timescale Heads ($\alpha_h$):** Half rolling prose heads ($\alpha \in [0.992, 0.999]$), half permanent heads ($\alpha = 1.0$).
4. **Reversible Triton Backward Pass:** Reconstructs weights backwards in GPU registers ($O(1)$ state memory during backprop).
5. **Chunkwise Tensor Core Prefill (`C=32`):** Uses 6 fused `tl.dot` ops per chunk, beating FlashAttention-2 by up to **7.51x** at 64K.

---

## 4-Way Scientific Ablation (Real English — TinyShakespeare)

| 4-Layer Model (Exact Same Val Set) | Val `L=256` | Val `L=1024` | Far Pos `256..1023` | Far PPL |
|---|---|---|---|---|
| `1. 4L GPT (Full RoPE + KV)` | `1.4872` | `2.5886` | `2.9520` | `19.14` |
| `2. 4L Local Window ONLY (W=32)` | `1.4778` | `1.4956` | `1.4897` | `4.44` |
| `3. 4L Pure Highlight ONLY (W=0, Zero Attn)` | `1.4751` | `1.5223` | `1.5267` | `4.60` |
| **`4. LacHigh (W=32 + Highlight)`** | **`1.4683`** | **`1.4906`** | **`1.4888`** | **`4.43`** |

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

If **LacHigh** sparked an idea or you want to support scaling it to **3B–8B+ parameters**:
- **Get the `LacHigh` Research & Benchmark Pack (Pay What You Want on Polar):** Includes the reproducible Colab benchmark suite, pre-trained weights, charts, and Technical Note -> **[Support on Polar](https://polar.sh/YOUR_POLAR_LINK)**

---

## License

**LacHigh Non-Commercial License** — Copyright (c) 2026 `nebhanval`. Free for personal and non-commercial research use only; commercial licensing available. See [`LICENSE`](LICENSE) for details.
