"""論文設定的 SME 增強效果（392 輸入，組員切分）：目前設定 vs 論文文字版 vs 官方程式版。只看圖，不訓練。

用法：python -m src.viz_sme_paper
"""
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data import FundusDataset
from src.sme import SME
from src.sme_official import OfficialSME

plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "DejaVu Sans"]
NAMES, OUT, S = ["第 0 級", "第 1 級", "第 2 級", "第 3 級", "第 4 級"], "results/figures", 392
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)

cur = SME(S, band=(0.0, 0.45), gamma=(0.35, 0.35), mode="relative").to(dev)
txt = SME(S, band=(0.25, 0.45), gamma=(1.0, 1.0), mode="replace").to(dev)
off = OfficialSME(S).to(dev)


def load(ds, idx):
    it = [ds[int(i)] for i in idx]
    return torch.stack([a for a, _, _ in it]).to(dev), torch.stack([m for _, m, _ in it]).to(dev)


# 統計量只用訓練集。先算每張影像的 log 振幅，再模擬 600 個訓練批次的 EMA（batch 32，與訓練相同）
tr = FundusDataset("data/splits_member/aptos_train_f1_s42.csv", S, False)
ra, rb = [], []
for i in range(0, len(tr), 32):
    x, _ = load(tr, range(i, min(i + 32, len(tr))))
    ra.append(cur.radial_mean(torch.log(torch.fft.fft2(x, norm="ortho").abs() + cur.eps)))
    z = (x - x.mean((2, 3), keepdim=True)) / x.std((2, 3), keepdim=True, unbiased=False).clamp_min(1e-6)
    rb.append(torch.log(off.spectrum(z)[0]).flatten(2) @ off.bin_avg)
ra, rb = torch.cat(ra), torch.cat(rb)
for k in range(600):
    i = torch.randperm(len(tr), device=dev)[:32]
    cur.update_stats(ra[i]); txt.update_stats(ra[i]); off.update_stats(rb[i].mean(0))
for s in (cur, txt, off):
    s.eval()
sg = lambda s: (s.mu2 - s.mu1 ** 2).clamp(min=0).sqrt()
print("σ 平均：論文文字版頻帶內 %.3f；官方版（批次平均的 σ）低於 0.45 %.3f" % (
    sg(txt)[:, [i for i in range(64) if .25 <= (i + .5) / 64 * 2 ** .5 <= .45]].mean(), sg(off)[:, :115].mean()))

val = FundusDataset("data/splits_member/aptos_val.csv", S, False)
rng = np.random.default_rng(1)
pick = [int(rng.choice(np.where(val.labels == c)[0])) for c in range(5)]
cols = [("原圖", None)] + [("目前設定", cur)] + [(f"論文文字版 {i}", txt) for i in (1, 2)] + [(f"官方程式版 {i}", off) for i in (1, 2, 3)]
rows = []
for i in pick:
    x, m = load(val, [i])
    rows.append([(x if f is None else f(x, m))[0].clamp(0, 1).cpu() for _, f in cols])
for tag, sl in (("full", slice(None)), ("zoom", slice(S // 3, 2 * S // 3))):
    fig, ax = plt.subplots(5, len(cols), figsize=(2.6 * len(cols), 13.4))
    for r in range(5):
        for c, (h, _) in enumerate(cols):
            ax[r, c].imshow(rows[r][c][:, sl, sl].permute(1, 2, 0).numpy(), interpolation="nearest")
            ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
            if r == 0:
                ax[r, c].set_title(h, fontsize=14)
        ax[r, 0].set_ylabel(NAMES[r], fontsize=14)
    fig.tight_layout(); fig.savefig(f"{OUT}/sme_paper_{tag}_{S}.png", dpi=100); plt.close(fig)

idx = np.random.default_rng(0).permutation(len(val))[:200]
for lab, f in (("目前設定", cur), ("論文文字版", txt), ("官方程式版", off)):
    torch.manual_seed(0)
    px, tone, psnr, sat, corr = [], [], [], [], []
    for i in range(0, 200, 25):
        x, m = load(val, idx[i:i + 25])
        raw = f(x, m); o = raw.clamp(0, 1); n = m.sum((2, 3)).clamp(min=1)
        px.append(((o - x).abs() * m).sum((2, 3)).div(n).mean(1) * 255)
        tone.append((((o - x) * m).sum((2, 3)) / n).abs().mean(1) * 255)
        psnr.append(-10 * torch.log10(((o - x) ** 2).mean((1, 2, 3))))
        sat.append((((raw < 0) | (raw > 1)).float() * m).sum((2, 3)).div(n).mean(1) * 100)
        a, b = x[:, 1][:, None], o[:, 1][:, None]                       # 綠色通道與原圖的相關（眼底內）
        a, b = (a - (a * m).sum((2, 3), True) / n[..., None, None]) * m, (b - (b * m).sum((2, 3), True) / n[..., None, None]) * m
        corr.append((a * b).sum((1, 2, 3)) / (a.norm(dim=(2, 3)) * b.norm(dim=(2, 3))).squeeze(1))
    px, tone, psnr, sat, corr = map(torch.cat, (px, tone, psnr, sat, corr))
    print(f"{lab}：像素變化 {px.mean():.2f}/255（P95 {px.quantile(.95):.1f}） 色調 {tone.mean():.2f}/255 PSNR {psnr.mean():.1f} dB "
          f"超出範圍像素 {sat.mean():.1f}% 綠色通道相關 {corr.mean():.3f}（P5 {corr.quantile(.05):.3f}）")
