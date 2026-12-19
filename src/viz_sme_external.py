"""外部頻譜 SME 的效果：頻率 0 不分開 / 分開處理（整張圖 raw、只算眼底 fundus）。python -m src.viz_sme_external"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from .data import FundusDataset
from .sme import SME

N_REF = 100   # 外部影像張數（實驗用 50 / 100 / 200）


def fundus_color(x):
    m = (x.mean(1, keepdim=True) > 10 / 255).float()
    return (x * m).sum((2, 3)) / m.sum((2, 3))


def make(dc, imgs):
    s = SME(392, 3, 64, (0, 0.45), 0.99, (0.35, 0.35), 5, "external", False, dc=dc).train()
    s.set_external_stats(imgs)
    return s


def main():
    ap = FundusDataset("data/splits_member/aptos_val.csv", 392, train=False)
    show = torch.stack([ap[i][0] for i in (3, 40, 120)])
    many = torch.stack([ap[i][0] for i in range(0, 400, 2)])
    refs = {n: torch.stack([d[i][0] for i in range(len(d))]) for n, d in
            (("IDRiD", FundusDataset(f"data/splits_member/idrid_add{N_REF}.csv", 392, train=False)),
             ("DDR", FundusDataset(f"data/splits_member/ddr_add{N_REF}.csv", 392, train=False)))}
    hold = {n: torch.stack([d[i][0] for i in range(0, len(d), max(1, len(d) // 200))]) for n, d in
            (("IDRiD", FundusDataset("data/splits_member/idrid_hold_test.csv", 392, train=False)),
             ("DDR", FundusDataset("data/splits_member/ddr_hold_test.csv", 392, train=False)))}
    names = {"none": "頻率 0 不分開", "raw": "頻率 0 分開（整張圖）", "fundus": "頻率 0 分開（只算眼底）"}
    rgb = lambda c: " ".join(f"{v * 255:.0f}" for v in c)
    print(f"眼底內平均顏色 R G B（/255）；APTOS 原圖 {rgb(fundus_color(many).mean(0))}")
    cols = [("APTOS 原圖", show)]
    for tgt, imgs in refs.items():
        print(f"== {tgt}：真實保留測試影像 {rgb(fundus_color(hold[tgt]).mean(0))}")
        for dc in ("none", "raw", "fundus"):
            torch.manual_seed(0)
            s = make(dc, imgs)
            mm = (many.mean(1, keepdim=True) > 10 / 255).float()
            y = torch.cat([s(x, m) for x, m in zip(many.split(32), mm.split(32))])
            d = (y - many).abs().mean() * 255
            psnr = (10 * torch.log10(1 / ((y - many) ** 2).mean((1, 2, 3)))).mean()
            print(f"  {names[dc]:12s} 增強後 {rgb(fundus_color(y).mean(0))}  像素變化 {d:.1f}/255  PSNR {psnr:.1f}")
            torch.manual_seed(1)
            cols.append((f"{tgt}：{names[dc]}", s(show, (show.mean(1, keepdim=True) > 10 / 255).float())))
    plt.rcParams["font.family"] = ["Microsoft JhengHei", "sans-serif"]
    fig, ax = plt.subplots(3, 9, figsize=(24, 8.6))
    for r in range(3):
        for c, (t, im) in enumerate(cols):
            ax[r, c].imshow(im[r].permute(1, 2, 0).numpy())
            if r == 0:
                ax[r, c].set_title(t.replace("：", "\n"), fontsize=11)
        for k, n in enumerate(("IDRiD", "DDR")):
            ax[r, 7 + k].imshow(hold[n][r * 5].permute(1, 2, 0).numpy())
            if r == 0:
                ax[r, 7 + k].set_title(f"真實 {n}\n（保留測試影像）", fontsize=11)
    for a in ax.flat:
        a.axis("off")
    fig.tight_layout()
    fig.savefig("results/figures/sme_external_dc_392.png", dpi=100)


if __name__ == "__main__":
    main()
