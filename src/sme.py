"""Spectral Manifold Extrapolation（SME）——頻域風格外推。

對應論文 §2.1 與官方程式 dataloader/fourier_augmentation.py：
  1. 對每張影像做 2D FFT，拆成振幅 A 與相位 P。
  2. 以「通道 × 半徑分箱」統計 log A 的一階、二階動差，用 EMA 累積整個來源域的分布。
  3. 生成外推振幅 log A_ext(c, r) = μ(c, r) + γ · z(c, r) · σ(c, r)，z ~ N(0, 1) 並沿半徑平滑。
  4. 只在頻帶 ρ ∈ band 內替換振幅，保留相位（結構資訊主要在相位），IFFT 回影像。

相位保留 → 血管、病灶的位置不變；振幅改變 → 模擬不同相機、光照、色調。
EMA 統計量只由訓練影像更新，不會用到驗證或測試資料。
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SME(nn.Module):
    def __init__(self, img_size: int, channels: int = 3, n_bins: int = 64, band=(0.25, 0.45),
                 momentum: float = 0.99, gamma=(1.0, 1.0), smooth: int = 5,
                 mode: str = "replace", channel_shared: bool = False, eps: float = 1e-6, dc: str = "none"):
        super().__init__()
        assert mode in ("replace", "shift", "relative", "external")
        assert dc in ("none", "raw", "fundus") and (dc == "none" or mode == "external")
        self.dc = dc                 # 頻率 0（整張圖的平均顏色）是否與其他頻率分開處理，見 set_external_stats
        self.frozen = False          # True：統計量固定（external 模式由外部影像事先算好），訓練時不更新
        self.n_bins, self.momentum, self.eps = n_bins, momentum, eps
        self.gamma, self.smooth, self.mode, self.channel_shared = tuple(gamma), smooth, mode, channel_shared

        # 正規化半徑 ρ：1 = 軸向 Nyquist（0.5 cycles/pixel），角落為 √2
        fy = torch.fft.fftfreq(img_size)
        fx = torch.fft.fftfreq(img_size)
        rho = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2) / 0.5
        bin_idx = torch.clamp((rho / math.sqrt(2) * n_bins).long(), max=n_bins - 1)
        onehot = F.one_hot(bin_idx.flatten(), n_bins).float()            # (HW, R)
        self.register_buffer("bin_idx", bin_idx, persistent=False)
        self.register_buffer("bin_avg", onehot / onehot.sum(0).clamp(min=1), persistent=False)
        dc_w = onehot.clone()
        dc_w[0] = 0                  # 頻率 0 不算進第 0 個半徑分箱
        self.register_buffer("bin_avg_nodc", dc_w / dc_w.sum(0).clamp(min=1), persistent=False)
        self.register_buffer("band_mask", ((rho >= band[0]) & (rho <= band[1])).float(), persistent=False)
        # 平滑時邊界用 replicate 補值，邊界分箱的 z 變異較大（k=5 時最低頻 std 為 1.48）；
        # 記下相對中段的倍數並除掉，讓每個半徑的 z 都約為 N(0,1)。中段倍數恰為 1，不受影響。
        edge = torch.ones(n_bins)
        if smooth > 1:
            w = self._smooth(torch.eye(n_bins))                           # (輸入分箱, 輸出分箱)
            edge = w.norm(dim=0) * math.sqrt(smooth)
            edge[(edge - 1).abs() < 1e-4] = 1.0
        self.register_buffer("edge_std", edge, persistent=False)
        # 來源域統計量（會存進 checkpoint）
        self.register_buffer("mu1", torch.zeros(channels, n_bins))
        self.register_buffer("mu2", torch.zeros(channels, n_bins))
        self.register_buffer("initialized", torch.tensor(False))
        self.register_buffer("dc_mu", torch.zeros(channels))
        self.register_buffer("dc_sd", torch.zeros(channels))

    def _smooth(self, z: torch.Tensor) -> torch.Tensor:
        """沿半徑方向做移動平均。z: (N, R)。"""
        k = self.smooth
        return F.avg_pool1d(F.pad(z[:, None], (k // 2, k - 1 - k // 2), mode="replicate"), k, stride=1)[:, 0]

    def radial_mean(self, log_amp: torch.Tensor) -> torch.Tensor:
        """(B,C,H,W) → (B,C,R)：每個半徑分箱內的平均值（dc 不是 none 時，頻率 0 不算在內）。"""
        return log_amp.flatten(2) @ (self.bin_avg if self.dc == "none" else self.bin_avg_nodc)

    def dc_value(self, x: torch.Tensor, spec: torch.Tensor) -> torch.Tensor:
        """(B,C)：頻率 0 的 log 值。raw：整張圖（含黑邊）的平均；fundus：只算眼底區域內的平均顏色。"""
        if self.dc == "raw":
            return torch.log(spec[..., 0, 0].abs() + self.eps)
        m = (x.mean(1, keepdim=True) > 10 / 255).float()
        return torch.log((x * m).sum((2, 3)) / m.sum((2, 3)).clamp(min=1) + self.eps)

    @torch.no_grad()
    def update_stats(self, log_amp_radial: torch.Tensor):
        m1 = log_amp_radial.mean(0)
        m2 = (log_amp_radial ** 2).mean(0)
        if not bool(self.initialized):
            self.mu1.copy_(m1)
            self.mu2.copy_(m2)
            self.initialized.fill_(True)
        else:
            self.mu1.mul_(self.momentum).add_(m1, alpha=1 - self.momentum)
            self.mu2.mul_(self.momentum).add_(m2, alpha=1 - self.momentum)

    def sample_target(self, b: int, c: int, device) -> torch.Tensor:
        """產生外推的 log 振幅模板 (B,C,R)。"""
        sigma = (self.mu2 - self.mu1 ** 2).clamp(min=0).sqrt()
        z = torch.randn(b, 1 if self.channel_shared else c, self.n_bins, device=device)
        if self.smooth > 1:  # 沿半徑方向做移動平均，讓相鄰頻率的擾動連續
            z = self._smooth(z.reshape(-1, self.n_bins)).reshape(b, -1, self.n_bins)
            z = z / z.std(dim=-1, keepdim=True).clamp(min=1e-3)  # 平滑後把變異數拉回 1
            z = z / self.edge_std                                 # 修正邊界分箱
        z = z.expand(b, c, self.n_bins)
        g = torch.empty(b, 1, 1, device=device).uniform_(*self.gamma)
        return self.mu1 + g * z * sigma

    @torch.no_grad()
    def set_external_stats(self, images: torch.Tensor):
        """external 模式：用外部資料集的影像（不用標籤）算每個通道、每個半徑的 log 振幅平均與二階動差，之後固定不動。

        images: (N,C,H,W)，[0,1]，與訓練時送進 SME 的影像相同前處理。
        增強時每張 APTOS 影像的半徑平均會被移到「外部平均 + γ·z·外部 std」（與 shift 相同公式）。
        """
        radial, dcv = [], []
        for x in images.float().split(16):
            spec = torch.fft.fft2(x, norm="ortho")
            radial.append(self.radial_mean(torch.log(spec.abs() + self.eps)))
            dcv.append(self.dc_value(x, spec))
        radial, dcv = torch.cat(radial), torch.cat(dcv)
        self.mu1.copy_(radial.mean(0))
        self.mu2.copy_((radial ** 2).mean(0))
        self.dc_mu.copy_(dcv.mean(0))
        self.dc_sd.copy_(dcv.std(0))
        self.initialized.fill_(True)
        self.frozen = True

    @torch.autocast("cuda", enabled=False)
    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """x: (B,C,H,W)，範圍 [0,1]；mask: (B,1,H,W) 眼底區域。回傳增強後影像。"""
        x = x.float()
        b, c = x.shape[:2]
        spec = torch.fft.fft2(x, norm="ortho")
        amp, pha = spec.abs(), spec.angle()
        log_amp = torch.log(amp + self.eps)
        radial = self.radial_mean(log_amp)
        if self.training and not self.frozen:
            self.update_stats(radial)

        target = self.sample_target(b, c, x.device)                       # (B,C,R)
        if self.mode == "replace":   # 官方作法：頻帶內振幅直接換成依半徑的模板
            new_log = target[..., self.bin_idx]
        elif self.mode == "relative":  # 以每張圖自己的頻譜為中心加上 γzσ（γ=0 時等於原圖，論文沒有）
            new_log = log_amp + (target - self.mu1)[..., self.bin_idx]
        else:                        # shift / external：只把每個半徑的平均值移到目標，保留角向細節
            new_log = log_amp + (target - radial)[..., self.bin_idx]
        m = self.band_mask
        new_amp = amp * (1 - m) + torch.exp(new_log) * m
        if self.dc != "none":        # 頻率 0 另外處理：移到「外部平均 + γ·z·外部 std」，z 每個通道獨立
            g = torch.empty(b, 1, device=x.device).uniform_(*self.gamma)
            dc_target = self.dc_mu + g * torch.randn(b, c, device=x.device) * self.dc_sd
            if self.dc == "raw":
                new_amp[..., 0, 0] = torch.exp(dc_target)
        out = torch.fft.ifft2(torch.polar(new_amp, pha), norm="ortho").real
        if self.dc == "fundus":      # 眼底內平均顏色移到目標（等同只在眼底範圍內改頻率 0）
            fm = mask if mask is not None else (x.mean(1, keepdim=True) > 10 / 255).float()
            cur = (out * fm).sum((2, 3)) / fm.sum((2, 3)).clamp(min=1)
            out = out + (torch.exp(dc_target) - cur)[..., None, None] * fm
        out = out.clamp(0, 1)
        if mask is not None:
            out = out * mask         # 黑邊維持黑色，避免 FFT 把能量灑到眼底外
        return out
