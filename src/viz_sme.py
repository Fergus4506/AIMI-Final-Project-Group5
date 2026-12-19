"""SME 增強效果檢查：原圖 vs 增強圖，以及 SME 擾動的頻帶與實際跨域差異的比較。

用法：python -m src.viz_sme [--img_size 224]
只讀取影像，不訓練；在 CPU 執行。外部測試集只用來畫診斷圖，不影響 SME 統計量。
"""
import argparse
import math
import os

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data import FundusDataset
from src.sme import SME
from src.utils import load_yaml

NAMES = ["No DR", "Mild", "Moderate", "Severe", "PDR"]
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def batches(ds, n, bs=32, seed=0):
    idx = np.random.default_rng(seed).permutation(len(ds))[:n]
    for i in range(0, len(idx), bs):
        it = [ds[int(j)] for j in idx[i:i + bs]]
        yield torch.stack([a for a, _, _ in it]), torch.stack([m for _, m, _ in it])


def radial(sme, x):
    return sme.radial_mean(torch.log(torch.fft.fft2(x, norm="ortho").abs() + sme.eps))


def compare_gamma(sme, val, pick, img_size, out):
    """只改外推強度 γ。每個設定使用相同的隨機 z，差異只來自 γ。"""
    sets = [("γ=1（目前）", (1.0, 1.0)), ("γ=1.2–2（官方）", (1.2, 2.0)), ("γ=3", (3.0, 3.0)), ("γ=5", (5.0, 5.0))]
    z = img_size // 3
    for kind in ("full", "zoom"):
        fig, ax = plt.subplots(5, 5, figsize=(12.5, 12.8))
        for r, i in enumerate(pick):
            x, m, y = val[i]
            ims = [("原圖", x)]
            for lab, g in sets:
                sme.gamma = g
                torch.manual_seed(100 + r)
                ims.append((lab, sme(x[None], m[None])[0]))
            for c, (lab, im) in enumerate(ims):
                if kind == "zoom":
                    im = im[:, z:2 * z, z:2 * z]
                ax[r, c].imshow(im.permute(1, 2, 0).numpy(), interpolation="nearest")
                ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
                if r == 0:
                    ax[r, c].set_title(lab, fontsize=13)
            ax[r, 0].set_ylabel(NAMES[y], fontsize=13)
        fig.tight_layout()
        fig.savefig(f"{out}/sme_gamma_{kind}_{img_size}.png", dpi=110)
    data = list(batches(val, 200))
    for lab, g in sets:
        sme.gamma = g
        torch.manual_seed(0)
        pix, tone, psnr, div = [], [], [], []
        for x, m in data:
            o, o2 = sme(x, m), sme(x, m)
            n = m.sum((2, 3)).clamp(min=1)
            pix.append(((o - x).abs() * m).sum((2, 3)).div(n).mean(1))
            tone.append((((o - x) * m).sum((2, 3)) / n).abs().mean(1))
            div.append(((o - o2).abs() * m).sum((2, 3)).div(n).mean(1))
            psnr.append(-10 * torch.log10(((o - x) ** 2).mean((1, 2, 3))))
        a = torch.cat(pix) * 255
        print(f"{lab}: 像素變化 平均 {a.mean():.2f} 中位數 {a.median():.2f} P95 {a.quantile(.95):.2f}；"
              f"色調 {torch.cat(tone).mean() * 255:.2f}；兩次增強互差 {torch.cat(div).mean() * 255:.2f}；"
              f"PSNR 平均 {torch.cat(psnr).mean():.1f} 最低 {torch.cat(psnr).min():.1f}")


def compare_band(sme, val, pick, img_size, out):
    """把頻帶擴大到低頻（γ=1）。SME 統計量涵蓋所有頻率，所以只需更換頻帶 mask 與模式。"""
    f = torch.fft.fftfreq(img_size)
    rho = torch.sqrt(f[:, None] ** 2 + f[None, :] ** 2) / 0.5
    sets = [("目前\n0.25–0.45 replace", 0.25, "replace", False), ("0–0.45 replace", 0.0, "replace", False),
            ("0–0.45 shift\n三通道分別", 0.0, "shift", False), ("0–0.45 shift\n三通道共用", 0.0, "shift", True)]

    def use(lo, mode, shared):
        sme.band_mask = ((rho >= lo) & (rho <= 0.45)).float()
        sme.mode, sme.channel_shared = mode, shared

    def grid(rows, heads, path, zoom=False):
        fig, ax = plt.subplots(len(rows), len(heads), figsize=(2.45 * len(heads), 2.6 * len(rows)))
        z = img_size // 3
        for r, (lab, ims) in enumerate(rows):
            for c, im in enumerate(ims):
                im = im[:, z:2 * z, z:2 * z] if zoom else im
                ax[r, c].imshow(im.permute(1, 2, 0).numpy(), interpolation="nearest")
                ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
                if r == 0:
                    ax[r, c].set_title(heads[c], fontsize=11)
            ax[r, 0].set_ylabel(lab, fontsize=12)
        fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)

    rows, rnd = [], []
    for r, i in enumerate(pick):
        x, m, y = val[i]
        ims = [x]
        for _, lo, mode, sh in sets:
            use(lo, mode, sh); torch.manual_seed(100 + r)
            ims.append(sme(x[None], m[None])[0])
        rows.append((NAMES[y], ims))
        use(0.0, "shift", False); torch.manual_seed(200 + r)
        rnd.append((NAMES[y], [x] + [sme(x[None], m[None])[0] for _ in range(5)]))
    heads = ["原圖"] + [s[0] for s in sets]
    grid(rows, heads, f"{out}/sme_band_full_{img_size}.png")
    grid(rows, heads, f"{out}/sme_band_zoom_{img_size}.png", zoom=True)
    grid(rnd, ["原圖"] + [f"隨機第 {k} 次" for k in range(1, 6)], f"{out}/sme_band_shift_random_{img_size}.png")

    # 量化；涵蓋率 = 外部影像的平均 RGB 三個通道都落在增強後 APTOS 的 5~95 百分位內的比例
    tone = lambda x, m: (x * m).sum((2, 3)) / m.sum((2, 3)).clamp(min=1) * 255
    data = list(batches(val, 400))
    ext = {n: torch.cat([tone(x, m) for x, m in batches(FundusDataset(f"data/splits/{k}_test.csv", img_size, False), 400)])
           for n, k in (("IDRiD", "idrid"), ("DDR", "ddr"))}

    def cover(t):
        lo, hi = t.quantile(.05, 0), t.quantile(.95, 0)
        return " ".join(f"{n} {((e >= lo) & (e <= hi)).all(1).float().mean() * 100:.0f}%" for n, e in ext.items())

    t0 = torch.cat([tone(x, m) for x, m in data])
    print("原圖 APTOS: 平均RGB", t0.mean(0).round().tolist(), "std", t0.std(0).round().tolist(), "涵蓋", cover(t0))
    for n, e in ext.items():
        print(n, "平均RGB", e.mean(0).round().tolist(), "std", e.std(0).round().tolist())
    pts = {"APTOS 原圖": t0}
    for lab, lo, mode, sh in sets:
        use(lo, mode, sh); torch.manual_seed(0)
        pix, dt, div, clip, ts = [], [], [], [], []
        for x, m in data:
            o, o2 = sme(x, m), sme(x, m)
            n = m.sum((2, 3)).clamp(min=1)
            pix.append(((o - x).abs() * m).sum((2, 3)).div(n).mean(1) * 255)
            div.append(((o - o2).abs() * m).sum((2, 3)).div(n).mean(1) * 255)
            clip.append((((o >= 1) & (x < 1)).float() * m).sum((2, 3)).div(n).max(1).values * 100)
            ts.append(tone(o, m)); dt.append((ts[-1] - tone(x, m)).abs().mean(1))
        ts = torch.cat(ts)
        print(f"{lab!r}: 像素 {torch.cat(pix).mean():.1f} 色調 {torch.cat(dt).mean():.1f} 互差 {torch.cat(div).mean():.1f} "
              f"過曝像素 {torch.cat(clip).mean():.1f}% 平均RGB {ts.mean(0).round().tolist()} std {ts.std(0).round().tolist()} 涵蓋 {cover(ts)}")
        if lo == 0 and mode == "shift" and not sh:
            pts["APTOS + SME 低頻 shift"] = ts
    pts.update(ext)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.8))
    cols = ["#777777", "#2a9d6f", "#2a78d6", "#d9622b"]
    for (lab, v), col in zip(pts.items(), cols):
        for a_, (i, j) in zip(ax, ((0, 1), (1, 2))):
            a_.scatter(v[:, i], v[:, j], s=9, alpha=.45, color=col, label=lab, linewidths=0)
    for a_, (i, j) in zip(ax, (("R", "G"), ("G", "B"))):
        a_.set_xlabel(f"平均 {i}"); a_.set_ylabel(f"平均 {j}")
        for k in ("top", "right"):
            a_.spines[k].set_visible(False)
    ax[0].legend(frameon=False, markerscale=2)
    fig.suptitle("每張影像的平均顏色：增強後的 APTOS 是否涵蓋外部資料集")
    fig.tight_layout(); fig.savefig(f"{out}/sme_band_tone_{img_size}.png", dpi=120)


def compare_shift_gamma(sme, val, pick, img_size, out):
    """固定 0–0.45 shift，降低 γ。

    shift 是把每張圖移到 μ + γzσ，所以 γ=0 並非原圖，而是把所有影像拉到 APTOS 的平均頻譜。
    relative：以每張圖自己的頻譜為中心，加上 γzσ；γ=0 時等於原圖。
    """
    f = torch.fft.fftfreq(img_size)
    rho = torch.sqrt(f[:, None] ** 2 + f[None, :] ** 2) / 0.5
    sme.band_mask, sme.mode = (rho <= 0.45).float(), "shift"

    def aug(x, m, g, shared, relative=False):
        sme.gamma, sme.channel_shared, sme.mode = (g, g), shared, "relative" if relative else "shift"
        return sme(x, m)

    gs = [0.0, 0.25, 0.5, 0.75, 1.0]
    for rel, shared, tag in ((False, True, "shift"), (True, True, "relative"), (True, False, "relative_sep")):
        fig, ax = plt.subplots(5, 6, figsize=(14.6, 12.8))
        for r, i in enumerate(pick):
            x, m, y = val[i]
            ims = [x]
            for g in gs:
                torch.manual_seed(100 + r)
                ims.append(aug(x[None], m[None], g, shared, rel)[0])
            for c, im in enumerate(ims):
                ax[r, c].imshow(im.permute(1, 2, 0).numpy(), interpolation="nearest")
                ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
                if r == 0:
                    ax[r, c].set_title("原圖" if c == 0 else f"γ={gs[c - 1]:g}", fontsize=13)
            ax[r, 0].set_ylabel(NAMES[y], fontsize=13)
        fig.tight_layout()
        fig.savefig(f"{out}/sme_lowfreq_gamma_{tag}_{img_size}.png", dpi=105); plt.close(fig)

    # 訓練測試採用的設定（relative、三通道分別、γ=0.5）：每張圖隨機 5 次，並放大局部檢查有無類似病灶的假影
    z = img_size // 3
    for zoom in (False, True):
        fig, ax = plt.subplots(5, 6, figsize=(14.6, 12.8))
        for r, i in enumerate(pick):
            x, m, y = val[i]
            torch.manual_seed(300 + r)
            for c, im in enumerate([x] + [aug(x[None], m[None], 0.5, False, True)[0] for _ in range(5)]):
                im = im[:, z:2 * z, z:2 * z] if zoom else im
                ax[r, c].imshow(im.permute(1, 2, 0).numpy(), interpolation="nearest")
                ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
                if r == 0:
                    ax[r, c].set_title("原圖" if c == 0 else f"隨機第 {c} 次", fontsize=13)
            ax[r, 0].set_ylabel(NAMES[y], fontsize=13)
        fig.tight_layout()
        fig.savefig(f"{out}/sme_lf_random_{'zoom' if zoom else 'full'}_{img_size}.png", dpi=105); plt.close(fig)

    tone = lambda x, m: (x * m).sum((2, 3)) / m.sum((2, 3)).clamp(min=1) * 255
    data = list(batches(val, 400))
    for rel, shared in ((False, True), (False, False), (True, True), (True, False)):
        for g in gs:
            torch.manual_seed(0)
            pix, div, clip, ts = [], [], [], []
            for x, m in data:
                o, o2 = aug(x, m, g, shared, rel), aug(x, m, g, shared, rel)
                n = m.sum((2, 3)).clamp(min=1)
                pix.append(((o - x).abs() * m).sum((2, 3)).div(n).mean(1) * 255)
                div.append(((o - o2).abs() * m).sum((2, 3)).div(n).mean(1) * 255)
                clip.append((((o >= 1) & (x < 1)).float() * m).sum((2, 3)).div(n).max(1).values * 100)
                ts.append(tone(o, m))
            ts = torch.cat(ts)
            print(f"{'relative' if rel else 'shift'} {'共用' if shared else '分別'} γ={g:g}: 像素 {torch.cat(pix).mean():.1f} "
                  f"互差 {torch.cat(div).mean():.1f} 過曝 {torch.cat(clip).mean():.1f}% "
                  f"平均RGB {ts.mean(0).round().tolist()} std {ts.std(0).round().tolist()}")


def compare_mid(sme, val, pick, img_size, out, mix=False, split=False, low=False, sigma=False):
    """relative、三通道分別，頻帶 0.25–0.45；與論文版、低頻版對照。每列使用相同的隨機 z。"""
    f = torch.fft.fftfreq(img_size)
    rho = torch.sqrt(f[:, None] ** 2 + f[None, :] ** 2) / 0.5
    sets = [("論文版 replace\n0.25–0.45 γ=1", 0.25, "replace", 1.0), ("relative\n0.25–0.45 γ=0.5", 0.25, "relative", 0.5),
            ("relative\n0.25–0.45 γ=1", 0.25, "relative", 1.0), ("relative\n0.25–0.45 γ=2", 0.25, "relative", 2.0),
            ("低頻版 relative\n0–0.45 γ=0.5", 0.0, "relative", 0.5)]
    if mix:  # 折衷：低頻版與 0.25–0.45 之間的起點，以及強度減半的低頻版
        sets = [("0–0.45\nγ=0.5", 0.0, "relative", 0.5), ("0–0.45\nγ=0.25", 0.0, "relative", 0.25),
                ("0.02–0.45\nγ=0.5", 0.02, "relative", 0.5), ("0.05–0.45\nγ=0.5", 0.05, "relative", 0.5),
                ("0.10–0.45\nγ=0.5", 0.10, "relative", 0.5)]
    if split:  # 頻帶折衷：γ 為 (低頻 0–0.25, 中頻 0.25–0.45) 時分段給不同強度
        sets = [("0–0.45\nγ=0.5", 0.0, "relative", 0.5), ("去掉 DC\n0.005–0.45 γ=0.5", 0.005, "relative", 0.5),
                ("0.01–0.45\nγ=0.5", 0.01, "relative", 0.5),
                ("分段\n低 γ=0.25、中 γ=1", 0.0, "relative", (0.25, 1.0)),
                ("分段\n低 γ=0.35、中 γ=1", 0.0, "relative", (0.35, 1.0))]
    if low:  # 只擾動低頻 0–0.25，逐步降低 γ
        sets = [(f"0–0.25\nγ={g:g}", (0.0, 0.25), "relative", g) for g in (0.1, 0.15, 0.25, 0.35, 0.5)]
    if sigma:  # z 修正後，0–0.45 使用 EMA σ 的不同倍數
        sets = [(f"0–0.45\n{g:g} × σ", 0.0, "relative", g) for g in (0.25, 0.35, 0.5, 0.75, 1.0)]
    tag = "sigma" if sigma else "low" if low else "split" if split else "mix" if mix else "mid"
    base_target = sme.sample_target
    bin_rho = (torch.arange(sme.n_bins) + 0.5) / sme.n_bins * math.sqrt(2)

    def aug(x, m, s):
        if isinstance(s[3], tuple):
            w = torch.where(bin_rho < 0.25, s[3][0], s[3][1])
            sme.sample_target = lambda b, c, d: sme.mu1 + (base_target(b, c, d) - sme.mu1) * w
            s = (*s[:3], 1.0)
        else:
            sme.sample_target = base_target
        lo, hi = s[1] if isinstance(s[1], tuple) else (s[1], 0.45)
        sme.band_mask = ((rho >= lo) & (rho <= hi)).float()
        sme.mode, sme.gamma, sme.channel_shared = s[2], (s[3], s[3]), False
        return sme(x, m)

    z = img_size // 3
    for kind in ("full", "zoom", "diff"):
        fig, ax = plt.subplots(5, 6, figsize=(14.6, 13.2))
        for r, i in enumerate(pick):
            x, m, y = val[i]
            ims = [x]
            for s in sets:
                torch.manual_seed(100 + r)
                o = aug(x[None], m[None], s)[0]
                ims.append(((o - x).abs() * 10).clamp(0, 1) if kind == "diff" else o)
            for c, im in enumerate(ims):
                im = im[:, z:2 * z, z:2 * z] if kind == "zoom" else im
                ax[r, c].imshow(im.permute(1, 2, 0).numpy(), interpolation="nearest")
                ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
                if r == 0:
                    ax[r, c].set_title("原圖" if c == 0 else sets[c - 1][0] + ("\n差異 ×10" if kind == "diff" else ""), fontsize=11)
            ax[r, 0].set_ylabel(NAMES[y], fontsize=13)
        fig.tight_layout()
        fig.savefig(f"{out}/sme_{tag}_relative_{kind}_{img_size}.png", dpi=105); plt.close(fig)
    if sigma:  # 每張圖隨機 5 次，檢查不自然顏色的出現頻率
        for s in sets[:3]:
            fig, ax = plt.subplots(5, 6, figsize=(14.6, 12.8))
            for r, i in enumerate(pick):
                x, m, y = val[i]
                torch.manual_seed(300 + r)
                for c, im in enumerate([x] + [aug(x[None], m[None], s)[0] for _ in range(5)]):
                    ax[r, c].imshow(im.permute(1, 2, 0).numpy(), interpolation="nearest")
                    ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
                    if r == 0:
                        ax[r, c].set_title("原圖" if c == 0 else f"{s[3]:g} × σ 第 {c} 次", fontsize=12)
                ax[r, 0].set_ylabel(NAMES[y], fontsize=13)
            fig.tight_layout()
            fig.savefig(f"{out}/sme_sigma_random_{round(s[3] * 100):03d}_{img_size}.png", dpi=105); plt.close(fig)
    data = list(batches(val, 400))
    if sigma:  # 眼底正常為 R > G > B；增強後順序改變代表偏綠或偏紫
        rgb = lambda t, m: (t * m).sum((2, 3)) / m.sum((2, 3)).clamp(min=1)
        bad = lambda v: ((v[:, 1] > v[:, 0]) | (v[:, 2] > v[:, 1])).float()
        print(f"原圖顏色順序異常 {torch.cat([bad(rgb(x, m)) for x, m in data]).mean() * 100:.1f}%")
        for s in sets:
            torch.manual_seed(1)
            v = torch.cat([bad(rgb(aug(x, m, s), m)) for x, m in data for _ in range(5)])
            print(f"{s[3]:g} × σ 顏色順序異常 {v.mean() * 100:.1f}%")
    for s in sets:
        torch.manual_seed(0)
        pix, div, dt, clip, psnr = [], [], [], [], []
        for x, m in data:
            o, o2 = aug(x, m, s), aug(x, m, s)
            n = m.sum((2, 3)).clamp(min=1)
            pix.append(((o - x).abs() * m).sum((2, 3)).div(n).mean(1) * 255)
            div.append(((o - o2).abs() * m).sum((2, 3)).div(n).mean(1) * 255)
            dt.append((((o - x) * m).sum((2, 3)) / n).abs().mean(1) * 255)
            clip.append((((o >= 1) & (x < 1)).float() * m).sum((2, 3)).div(n).max(1).values * 100)
            psnr.append(-10 * torch.log10(((o - x) ** 2).mean((1, 2, 3))))
        print(f"{s[0]!r}: 像素 {torch.cat(pix).mean():.2f} 互差 {torch.cat(div).mean():.2f} 色調 {torch.cat(dt).mean():.2f} "
              f"過曝 {torch.cat(clip).mean():.1f}% PSNR {torch.cat(psnr).mean():.1f} "
              f"像素P95 {torch.cat(pix).quantile(.95):.1f} 過曝>5%的影像 {(torch.cat(clip) > 5).float().mean() * 100:.0f}%")


def compare_ema(sme, val, pick, img_size, out):
    """0–0.45 relative、三通道分別，強度直接用 EMA 的 σ（不再乘縮小倍數）：log A' = log A + z·σ，z ~ N(0,1)。

    各半徑 σ：σ(通道, 半徑)，z 沿半徑平滑（sme.py 的作法，等於 γ=1）。
    （2026-12-12 之後 sme.py 已修正邊界 z，"bin" 與 "fix" 分布相同；紀錄中的「sme.py 現況」是修正前的結果。）
    單一 σ：每個通道只有一個 σ（頻帶內各半徑 σ 的 RMS）與一個 z，整個頻帶一起放大或縮小。
    """
    f = torch.fft.fftfreq(img_size)
    rho = torch.sqrt(f[:, None] ** 2 + f[None, :] ** 2) / 0.5
    sme.band_mask, sme.mode, sme.channel_shared = (rho <= 0.45).float(), "relative", False
    sigma = (sme.mu2 - sme.mu1 ** 2).clamp(min=0).sqrt()
    used = ((torch.arange(sme.n_bins) + 0.5) / sme.n_bins * math.sqrt(2)) <= 0.45
    sig1 = (sigma[:, used] ** 2).mean(1).sqrt()
    for c, n in enumerate("RGB"):
        print(f"{n}: σ 最低頻 {sigma[c, 0]:.3f}，頻帶內 {sigma[c, used].min():.3f}–{sigma[c, used].max():.3f}，單一 σ {sig1[c]:.3f}")
    base = sme.sample_target

    def smooth_z(b, c):
        """平滑後除以「理論」標準差，讓每個半徑的 z 都是 N(0,1)。"""
        k = torch.nn.functional.pad(torch.eye(sme.n_bins)[:, None], (2, 2), mode="replicate")
        w = torch.nn.functional.avg_pool1d(k, 5, stride=1)[:, 0].T          # (R, R)：每列為一個半徑的平滑權重
        return torch.randn(b, c, sme.n_bins) @ (w / w.norm(dim=1, keepdim=True)).T

    # sme.py 的 z 在邊界用 replicate 補值，最低頻的標準差會大於 1
    zb = (base(4000, 3, "cpu") - sme.mu1) / sigma
    print("實際 z 的 std（半徑 0–4、中段）sme.py:", zb.std((0, 1))[[0, 1, 2, 3, 4, 15]].numpy().round(2),
          "修正後:", smooth_z(4000, 3).std((0, 1))[[0, 1, 2, 3, 4, 15]].numpy().round(2))

    def aug(x, m, kind, g=1.0):
        sme.gamma = (g, g)
        sme.sample_target = {
            "bin": base,
            "fix": lambda b, c, d: sme.mu1 + g * smooth_z(b, c) * sigma,
            "one": lambda b, c, d: sme.mu1 + (torch.randn(b, c, 1) * sig1[None, :, None] * g).expand(b, c, sme.n_bins),
        }[kind]
        return sme(x, m)

    def grid(rows, heads, path, zoom=False):
        z = img_size // 3
        fig, ax = plt.subplots(5, len(heads), figsize=(2.45 * len(heads), 13))
        for r, (lab, ims) in enumerate(rows):
            for c, im in enumerate(ims):
                im = im[:, z:2 * z, z:2 * z] if zoom else im
                ax[r, c].imshow(im.permute(1, 2, 0).numpy(), interpolation="nearest")
                ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
                if r == 0:
                    ax[r, c].set_title(heads[c], fontsize=12)
            ax[r, 0].set_ylabel(lab, fontsize=13)
        fig.tight_layout(); fig.savefig(path, dpi=105); plt.close(fig)

    for kind, tag in (("bin", "bin"), ("fix", "fix"), ("one", "single")):
        rows = []
        for r, i in enumerate(pick):
            x, m, y = val[i]
            torch.manual_seed(300 + r)
            rows.append((NAMES[y], [x] + [aug(x[None], m[None], kind)[0] for _ in range(5)]))
        heads = ["原圖"] + [f"隨機第 {k} 次" for k in range(1, 6)]
        grid(rows, heads, f"{out}/sme_ema_{tag}_full_{img_size}.png")
        grid(rows, heads, f"{out}/sme_ema_{tag}_zoom_{img_size}.png", zoom=True)
    data = list(batches(val, 400))
    x, m = data[0]
    print("檢查 倍數=0 與原圖最大誤差", float((aug(x, m, "bin", 0.0) - x * m).abs().max()))
    for lab, kind, g in (("各半徑 σ（sme.py 現況）", "bin", 1.0), ("各半徑 σ（z 修正為 N(0,1)）", "fix", 1.0), ("單一 σ（倍數 1）", "one", 1.0),
                         ("對照 γ=0.5", "bin", 0.5), ("對照 γ=0.25", "bin", 0.25)):
        torch.manual_seed(0)
        pix, div, dt, clip, psnr = [], [], [], [], []
        for x, m in data:
            o, o2 = aug(x, m, kind, g), aug(x, m, kind, g)
            n = m.sum((2, 3)).clamp(min=1)
            pix.append(((o - x).abs() * m).sum((2, 3)).div(n).mean(1) * 255)
            div.append(((o - o2).abs() * m).sum((2, 3)).div(n).mean(1) * 255)
            dt.append((((o - x) * m).sum((2, 3)) / n).abs().mean(1) * 255)
            clip.append((((o >= 1) & (x < 1)).float() * m).sum((2, 3)).div(n).max(1).values * 100)
            psnr.append(-10 * torch.log10(((o - x) ** 2).mean((1, 2, 3))))
        pix, div, dt, clip, psnr = map(torch.cat, (pix, div, dt, clip, psnr))
        print(f"{lab}: 像素 {pix.mean():.2f} P95 {pix.quantile(.95):.1f} 互差 {div.mean():.2f} 色調 {dt.mean():.2f} "
              f"過曝 {clip.mean():.1f}% 過曝>5%的影像 {(clip > 5).float().mean() * 100:.0f}% PSNR {psnr.mean():.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--out", default="results/figures")
    ap.add_argument("--compare_gamma", action="store_true", help="只比較不同外推強度")
    ap.add_argument("--compare_band", action="store_true", help="比較頻帶擴大到低頻的效果")
    ap.add_argument("--compare_shift_gamma", action="store_true", help="0–0.45 shift 下比較較低的 γ")
    ap.add_argument("--compare_mid", action="store_true", help="relative 模式用在 0.25–0.45 頻帶")
    ap.add_argument("--compare_mix", action="store_true", help="頻帶起點介於 0 與 0.25 之間的折衷設定")
    ap.add_argument("--compare_split", action="store_true", help="頻帶折衷：極低起點與低/中頻分段強度")
    ap.add_argument("--compare_low", action="store_true", help="只擾動低頻 0–0.25，比較較低的 γ")
    ap.add_argument("--compare_ema", action="store_true", help="0–0.45 relative，強度直接用 EMA 的 σ")
    ap.add_argument("--compare_sigma", action="store_true", help="z 修正後，0–0.45 比較 EMA σ 的不同倍數")
    a = ap.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(0)
    os.makedirs(a.out, exist_ok=True)
    s = load_yaml("configs/base.yaml")["sme"]
    sme = SME(a.img_size, 3, s["n_bins"], s["band"], s["momentum"], s["gamma"], s["smooth"], s["mode"],
              s["channel_shared"])

    # 1. 與訓練相同：用 APTOS 訓練影像累積 EMA 統計
    sme.train()
    for x, m in batches(FundusDataset("data/splits/aptos_train_f1_s0.csv", a.img_size, True), 1600):
        sme(x, m)
    sme.eval()

    # 2. 影像對照：每個類別一張（取自 APTOS val）
    val = FundusDataset("data/splits/aptos_val.csv", a.img_size, False)
    rng = np.random.default_rng(1)
    pick = [int(rng.choice(np.where(val.labels == c)[0])) for c in range(5)]
    if a.compare_sigma:
        return compare_mid(sme, val, pick, a.img_size, a.out, sigma=True)
    if a.compare_ema:
        return compare_ema(sme, val, pick, a.img_size, a.out)
    if a.compare_low:
        return compare_mid(sme, val, pick, a.img_size, a.out, low=True)
    if a.compare_split:
        return compare_mid(sme, val, pick, a.img_size, a.out, split=True)
    if a.compare_mix:
        return compare_mid(sme, val, pick, a.img_size, a.out, mix=True)
    if a.compare_mid:
        return compare_mid(sme, val, pick, a.img_size, a.out)
    if a.compare_shift_gamma:
        return compare_shift_gamma(sme, val, pick, a.img_size, a.out)
    if a.compare_band:
        return compare_band(sme, val, pick, a.img_size, a.out)
    if a.compare_gamma:
        return compare_gamma(sme, val, pick, a.img_size, a.out)
    fig, ax = plt.subplots(5, 7, figsize=(15.4, 11.4))
    heads = ["原圖", "SME 第 1 次", "SME 第 2 次", "SME 第 3 次", "差異 ×5（第 1 次）", "局部放大：原圖", "局部放大：SME"]
    z = a.img_size // 3
    for r, i in enumerate(pick):
        x, m, y = val[i]
        o = [sme(x[None], m[None])[0] for _ in range(3)]
        c0 = a.img_size // 3
        crop = (slice(None), slice(c0, c0 + z), slice(c0, c0 + z))
        for c, im in enumerate([x, *o, ((o[0] - x).abs() * 5).clamp(0, 1), x[crop], o[0][crop]]):
            ax[r, c].imshow(im.permute(1, 2, 0).numpy(), interpolation="nearest")
            ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
            if r == 0:
                ax[r, c].set_title(heads[c], fontsize=12)
        ax[r, 0].set_ylabel(NAMES[y], fontsize=12)
    fig.tight_layout()
    fig.savefig(f"{a.out}/sme_examples_{a.img_size}.png", dpi=110)

    # 3. 量化：像素變化、整體色調變化、頻帶能量占比
    d_pix, d_tone, e_band, psnr = [], [], [], []
    for x, m in batches(val, 200):
        o = sme(x, m)
        n = m.sum((2, 3)).clamp(min=1)
        d_pix.append(((o - x).abs() * m).sum((2, 3)).div(n).mean(1))
        d_tone.append(((o * m).sum((2, 3)) / n - (x * m).sum((2, 3)) / n).abs().mean(1))
        psnr.append(-10 * torch.log10(((o - x) ** 2).mean((1, 2, 3))))
        p = torch.fft.fft2(x, norm="ortho").abs() ** 2
        p[..., 0, 0] = 0
        e_band.append((p * sme.band_mask).sum((1, 2, 3)) / p.sum((1, 2, 3)))
    f = lambda v: torch.cat(v)
    print(f"像素平均絕對變化 {f(d_pix).mean() * 255:.2f}/255；整體色調變化 {f(d_tone).mean() * 255:.3f}/255；"
          f"PSNR {f(psnr).mean():.1f} dB；頻帶佔非直流能量 {f(e_band).mean() * 100:.2f}%")

    # 4. 跨域差異落在哪些頻率
    sigma = (sme.mu2 - sme.mu1 ** 2).clamp(min=0).sqrt()
    rho = (torch.arange(s["n_bins"]) + 0.5) / s["n_bins"] * math.sqrt(2)
    tone = lambda x, m: (x * m).sum((2, 3)) / m.sum((2, 3)).clamp(min=1)
    res, tones = {}, {}
    for name in ["aptos_val", "idrid_test", "ddr_test"]:
        rr, tt = [], []
        for x, m in batches(FundusDataset(f"data/splits/{name}.csv", a.img_size, False), 400):
            rr.append(radial(sme, x)); tt.append(tone(x, m))
        res[name], tones[name] = torch.cat(rr), torch.cat(tt)
        print(name, "平均 RGB", (tones[name].mean(0) * 255).round().tolist())
    src = res["aptos_val"]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.axvspan(*s["band"], color="#d9d9d9", label="SME 擾動的頻帶")
    low, band = rho < s["band"][0], (rho >= s["band"][0]) & (rho <= s["band"][1])
    high = rho > s["band"][1]
    for name, lab, col in [("idrid_test", "IDRiD", "#2a78d6"), ("ddr_test", "DDR", "#d9622b")]:
        gap = ((res[name].mean(0) - src.mean(0)) / src.std(0)).abs().mean(0)
        ax.plot(rho, gap, color=col, lw=2, label=f"{lab} 與 APTOS 的差距")
        print(lab, "差距(σ) 低頻/頻帶/高頻", *[round(float(gap[k].mean()), 2) for k in (low, band, high & (rho <= 1))])
    ax.set_xlim(0, 1); ax.set_ylim(0)
    ax.set_xlabel("頻率（1 = Nyquist）"); ax.set_ylabel("平均差距（APTOS 標準差的倍數）")
    ax.set_title("跨資料集的頻譜差異與 SME 頻帶"); ax.legend(frameon=False)
    for k in ("top", "right"):
        ax.spines[k].set_visible(False)
    fig.tight_layout()
    fig.savefig(f"{a.out}/sme_band_vs_domain_gap_{a.img_size}.png", dpi=130)


if __name__ == "__main__":
    main()
