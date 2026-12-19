"""SME 官方訓練版（HiLab-git/SSUG：train_SSUG.py 呼叫的 SimpleLogRadialExtrapCHW + LogRadialEMASTATS）。

與論文文字（只替換 ρ∈[0.25,0.45] 的環狀頻帶）不同，官方程式是低通替換：
  從 DC 到隨機截止半徑 β~U(0.22,0.45) 全部換成模板（外緣以餘弦漸變，寬度 ±25%），半徑 1 = 頻譜角落。
其他細節照官方：256 個半徑分箱；σ 是「批次平均」的 EMA 標準差；z 以視窗 5 平滑後不拉回單位變異數；
γ~U(0.8,1.5)，每張影像各抽一次；輸出不截斷。
官方先把每張影像的各通道標準化（減平均、除標準差）才做 SME；這裡在內部做，輸出再換回原本的 [0,1] 尺度。
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class OfficialSME(nn.Module):
    def __init__(self, img_size, channels=3, n_bins=256, momentum=0.99, beta=(0.22, 0.45), smooth_band=0.25,
                 gamma=(0.8, 1.5)):
        super().__init__()
        self.R, self.momentum, self.beta, self.smooth_band, self.gamma = n_bins, momentum, beta, smooth_band, gamma
        a = torch.arange(img_size) - (img_size - 1) / 2                  # 官方中心為 (H-1)/2，與 DC 差半個像素
        r = torch.sqrt(a[:, None] ** 2 + a[None] ** 2)
        r = r / r.max()
        idx = (r * (n_bins - 1)).clamp(0, n_bins - 1)
        onehot = F.one_hot(idx.long().flatten(), n_bins).float()
        self.register_buffer("bin_avg", onehot / onehot.sum(0).clamp(min=1e-6), persistent=False)
        self.register_buffer("r", r, persistent=False)
        self.register_buffer("i0", idx.long(), persistent=False)
        self.register_buffer("i1", (idx.long() + 1).clamp(max=n_bins - 1), persistent=False)
        self.register_buffer("t", idx - idx.floor(), persistent=False)
        self.register_buffer("mu1", torch.zeros(channels, n_bins))
        self.register_buffer("mu2", torch.zeros(channels, n_bins))
        self.register_buffer("initialized", torch.tensor(False))

    @staticmethod
    def spectrum(x):
        s = torch.fft.fftshift(torch.fft.fft2(x.float()), dim=(-2, -1))
        return s.abs().clamp_min(1e-8), s.angle()

    @torch.no_grad()
    def update_stats(self, m):
        """m：(C,R)，一個批次的平均 log 振幅。"""
        if not bool(self.initialized):
            self.mu1.copy_(m); self.mu2.copy_(m ** 2); self.initialized.fill_(True)
        else:
            self.mu1.mul_(self.momentum).add_(m, alpha=1 - self.momentum)
            self.mu2.mul_(self.momentum).add_(m ** 2, alpha=1 - self.momentum)

    @torch.autocast("cuda", enabled=False)
    @torch.no_grad()
    def forward(self, x, mask=None):
        """mask 只為了介面一致；官方沒有使用。順序照官方：先用現有統計量增強，再更新統計量。"""
        b, c = x.shape[:2]
        x = x.float()
        mean, std = x.mean((2, 3), keepdim=True), x.std((2, 3), keepdim=True, unbiased=False).clamp_min(1e-6)
        amp, pha = self.spectrum((x - mean) / std)
        out = x
        if bool(self.initialized):
            sigma = (self.mu2 - self.mu1 ** 2).clamp_min(1e-8).sqrt()
            z = F.avg_pool1d(F.pad(torch.randn(b, c, self.R, device=x.device), (2, 2), mode="replicate"), 5, stride=1)
            g = torch.empty(b, 1, 1, device=x.device).uniform_(*self.gamma)
            tgt = self.mu1 + g * z * sigma
            tmpl = torch.exp((1 - self.t) * tgt[..., self.i0] + self.t * tgt[..., self.i1]).clamp_min(1e-8)
            beta = torch.empty(b, 1, 1, 1, device=x.device).uniform_(*self.beta)
            r0, r1 = beta * (1 - self.smooth_band), beta * (1 + self.smooth_band)
            m = 0.5 * (1 + torch.cos(math.pi * ((self.r - r0) / (r1 - r0 + 1e-6)).clamp(0, 1)))
            new = torch.fft.ifftshift(torch.polar(amp * (1 - m) + tmpl * m, pha), dim=(-2, -1))
            out = torch.fft.ifft2(new).real * std + mean
        if self.training:
            self.update_stats((torch.log(amp).flatten(2) @ self.bin_avg).mean(0))
        return out
