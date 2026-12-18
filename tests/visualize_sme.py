"""把 SME 套在幾張真實眼底影像上，比較不同頻帶 / 模式的效果。

DR 的微血管瘤、出血點只有幾個像素，若外推頻帶剛好落在它們的頻率，病灶對比可能被改掉。
正式跑實驗前先目視確認。
用法：python tests/visualize_sme.py data/splits/aptos_pool.csv --n 4 --img_size 224 --out results/figures/sme_check.png
"""
import argparse
import os
import sys

import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import FundusDataset  # noqa: E402
from src.sme import SME  # noqa: E402

SETTINGS = [
    ("paper band [0.25,0.45] replace", dict(band=(0.25, 0.45), mode="replace")),
    ("paper band, shift", dict(band=(0.25, 0.45), mode="shift")),
    ("low band [0.02,0.15] replace", dict(band=(0.02, 0.15), mode="replace")),
    ("low band, luminance only", dict(band=(0.02, 0.15), mode="replace", channel_shared=True)),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--gamma", type=float, nargs=2, default=[1.0, 1.0])
    ap.add_argument("--out", default="results/figures/sme_check.png")
    args = ap.parse_args()
    import matplotlib.pyplot as plt

    torch.manual_seed(0)
    ds = FundusDataset(args.csv, args.img_size, train=False)
    df = pd.read_csv(args.csv)
    # 優先挑有病灶的影像（等級高的排前面）
    idx = df.sort_values("label", ascending=False).index[: args.n].tolist()
    xs, ms = zip(*[ds[i][:2] for i in idx])
    x, m = torch.stack(xs), torch.stack(ms)

    # 先用整個 CSV 的前 256 張累積 EMA 統計量
    warm = torch.stack([ds[i][0] for i in range(min(256, len(ds)))])
    cols = [("original", x)]
    for name, kw in SETTINGS:
        sme = SME(args.img_size, gamma=args.gamma, **kw).train()
        for chunk in warm.split(32):
            sme(chunk)
        sme.eval()
        cols.append((name, sme(x, m)))

    fig, axes = plt.subplots(len(idx), len(cols), figsize=(3 * len(cols), 3 * len(idx)), squeeze=False)
    for r in range(len(idx)):
        for c, (name, imgs) in enumerate(cols):
            axes[r][c].imshow(imgs[r].permute(1, 2, 0).numpy())
            axes[r][c].axis("off")
            if r == 0:
                axes[r][c].set_title(name, fontsize=9)
        axes[r][0].text(2, 12, f"DR{df.loc[idx[r], 'label']}", color="white", fontsize=10)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print("已存到", args.out)


if __name__ == "__main__":
    main()
