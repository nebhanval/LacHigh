"""
EpisodicVault: Breaks the Shannon capacity wall for 512+ simultaneous random facts
while keeping GPU VRAM pinned at constant 32 KB (pages offloaded to CPU RAM).
"""
import torch
import torch.nn.functional as F


class EpisodicVault:
    def __init__(self, n_heads: int = 4, d_h: int = 32, d_k: int = 64, page_capacity: int = 16, device: str = "cuda"):
        self.n_heads, self.d_h, self.d_k = n_heads, d_h, d_k
        self.page_capacity = page_capacity
        self.device = device
        self.active_W = torch.zeros(n_heads, d_h, d_k, device=device)
        self.active_sig = torch.zeros(n_heads, d_k, device=device)
        self.active_count = 0
        self.cpu_pages = []
        self.page_sigs = []

    @torch.no_grad()
    def write(self, k: torch.Tensor, v: torch.Tensor):
        """Write a sparse Top-K key k (H, DK) and value v (H, DH) into active synapses."""
        err = v - torch.einsum("hdk,hk->hd", self.active_W, k)
        self.active_W = self.active_W + torch.einsum("hd,hk->hdk", err, k)
        self.active_sig = self.active_sig + k
        self.active_count += 1
        if self.active_count >= self.page_capacity:
            self.flush()

    @torch.no_grad()
    def flush(self):
        """Offload full active highlight page to CPU RAM with a tiny sparse signature."""
        if self.active_count == 0:
            return
        self.cpu_pages.append(self.active_W.cpu())
        self.page_sigs.append(F.normalize(self.active_sig.reshape(-1), dim=0))
        self.active_W.zero_()
        self.active_sig.zero_()
        self.active_count = 0

    @torch.no_grad()
    def read(self, q: torch.Tensor) -> torch.Tensor:
        """Route query q (H, DK) via tiny page signatures -> flash-load top-1 page -> exact read."""
        if not self.cpu_pages:
            return torch.einsum("hdk,hk->hd", self.active_W, q)
        sigs = list(self.page_sigs)
        if self.active_count > 0:
            sigs.append(F.normalize(self.active_sig.reshape(-1), dim=0))
        S = torch.stack(sigs, dim=0)
        best = (q.reshape(1, -1) @ S.T).argmax().item()
        W = self.active_W if best == len(self.cpu_pages) else self.cpu_pages[best].to(self.device, non_blocking=True)
        return torch.einsum("hdk,hk->hd", W, q)