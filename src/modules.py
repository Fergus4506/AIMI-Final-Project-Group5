"""USCG 門控、HDC 損失、MixStyle 對照組。

特徵形狀同時支援 CNN (B,C,H,W) 與 ViT (B,N,C)。
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def channel_stats(f: torch.Tensor) -> torch.Tensor:
    """ξ(F) = [Mean(F), Std(F)]，回傳 (B, 2C)。"""
    if f.dim() == 4:                                 # CNN: (B,C,H,W)
        flat = f.flatten(2)
        mean, std = flat.mean(-1), flat.std(-1, unbiased=False)
    elif f.dim() == 3:                               # ViT: (B,N,C)
        mean, std = f.mean(1), f.std(1, unbiased=False)
    else:
        raise ValueError(f"不支援的特徵形狀 {tuple(f.shape)}")
    return torch.cat([mean, std], dim=1)


def broadcast_gate(g: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
    return g[:, :, None, None] if f.dim() == 4 else g[:, None, :]


class USCGGate(nn.Module):
    """Uncertainty-aware Symmetric Channel Gating（論文 §2.2，官方類別 UncertaintyAwareSymmetricChannelGate）。

    Δ = |ξ(F_init) − ξ(F_freq)|：通道對頻域擾動越敏感，Δ 越大。
    g_raw = Sigmoid(MLP(Δ))；g = 1 − Sigmoid(θ)·(1 − g_raw)。
    θ 初值使 Sigmoid(θ)≈0.001 → 一開始 g≈1，不破壞預訓練特徵（warm start），之後才逐漸學會壓低敏感通道。
    同一個 g 同時乘在兩個分支上（symmetric）。官方程式只在訓練時使用，推論時跳過。
    """

    def __init__(self, channels: int, reduction: int = 4, min_hidden: int = 16, init_strength: float = 1e-3):
        super().__init__()
        hidden = max(channels // reduction, min_hidden)
        self.down = nn.Linear(2 * channels, hidden)
        self.up = nn.Linear(hidden, channels)
        self.theta = nn.Parameter(torch.tensor(math.log(init_strength / (1 - init_strength))))

    def forward(self, f_init: torch.Tensor, f_freq: torch.Tensor):
        delta = (channel_stats(f_init.float()) - channel_stats(f_freq.float())).abs()
        g_raw = torch.sigmoid(self.up(F.relu(self.down(delta))))
        g = 1.0 - torch.sigmoid(self.theta) * (1.0 - g_raw)
        g = g.to(f_init.dtype)
        return f_init * broadcast_gate(g, f_init), f_freq * broadcast_gate(g, f_freq), g


def hdc_loss(feats_init, feats_freq, emb_init, emb_freq):
    """Hierarchical Decoupled Consistency（論文 §2.3）：各層特徵與最終 embedding 的對稱 L1。

    用平均（而非總和）的 L1，讓不同層、不同 backbone 的尺度可比。
    """
    l_emb = (emb_init - emb_freq).abs().mean()
    if feats_init:
        l_feat = torch.stack([(a - b).abs().mean() for a, b in zip(feats_init, feats_freq)]).mean()
    else:
        l_feat = emb_init.new_zeros(())
    return l_emb, l_feat


def symmetric_kl(logits_a, logits_b):
    """分類延伸：兩個分支預測分布的對稱 KL。"""
    pa, pb = F.log_softmax(logits_a, 1), F.log_softmax(logits_b, 1)
    return 0.5 * (F.kl_div(pa, pb, log_target=True, reduction="batchmean")
                  + F.kl_div(pb, pa, log_target=True, reduction="batchmean"))


class MixStyle(nn.Module):
    """MixStyle（Zhou et al., 2021）：訓練時隨機混合兩張圖的特徵 mean/std，模擬新風格。"""

    def __init__(self, p: float = 0.5, alpha: float = 0.1, eps: float = 1e-6):
        super().__init__()
        self.p, self.eps = p, eps
        self.beta = torch.distributions.Beta(alpha, alpha)

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        if not self.training or torch.rand(1).item() > self.p or f.size(0) < 2:
            return f
        dims = (2, 3) if f.dim() == 4 else (1,)
        mu = f.mean(dims, keepdim=True)
        sig = (f.var(dims, keepdim=True) + self.eps).sqrt()
        mu, sig = mu.detach(), sig.detach()
        f_norm = (f - mu) / sig
        lam = self.beta.sample((f.size(0),) + (1,) * (f.dim() - 1)).to(f.device, f.dtype)
        perm = torch.randperm(f.size(0), device=f.device)
        mu_mix = lam * mu + (1 - lam) * mu[perm]
        sig_mix = lam * sig + (1 - lam) * sig[perm]
        return f_norm * sig_mix + mu_mix
