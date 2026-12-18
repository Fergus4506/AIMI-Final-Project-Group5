"""標註量曲線：pt3 對組員方法（APTOS test / IDRiD / DDR）。python -m src.plot_label_curve"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEEDS, FRACS = (17, 42, 2026), (0.05, 0.1, 0.2, 0.4, 1)
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE = "#257de0", "#f47230"


def main():
    with open("results/member_linear_lbfgs.json", encoding="utf-8") as f:
        ref = json.load(f)

    def pt3(fr, s, d):
        p = f"runs/2026-12-12_member/retfound_green_pt3_f{fr:g}_s{s}/metrics.json"
        with open(p, encoding="utf-8") as f:
            return json.load(f)["results"][d]["macro_f1"]

    def base(fr, s, d):
        return ref["100_s42" if fr == 1 else f"{round(fr * 100)}_s{s}"][d]["macro_f1"]

    plt.rcParams["font.family"] = ["Microsoft JhengHei", "sans-serif"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), facecolor="#fcfcfb")
    x = np.arange(len(FRACS))
    for ax, (d, name) in zip(axes, (("aptos_test", "APTOS test"), ("idrid", "IDRiD（外部）"), ("ddr", "DDR（外部）"))):
        for fn, c, mk, lab, off in ((pt3, BLUE, "o", "pt3（解凍最後 3 個 block）", 11),
                                    (base, ORANGE, "s", "組員方法（凍結 + 線性分類頭）", -18)):
            v = np.array([[fn(fr, s, d) for s in SEEDS] for fr in FRACS])
            ax.plot(np.repeat(x, 3), v.ravel(), ls="", marker=mk, ms=4, color=c, alpha=0.35, mew=0)
            ax.plot(x, v.mean(1), color=c, lw=2, marker=mk, ms=8, mec="#fcfcfb", mew=1.5, label=lab)
            ax.annotate(f"{v.mean(1)[-1]:.3f}", (x[-1], v.mean(1)[-1]), xytext=(0, off),
                        textcoords="offset points", ha="center", color=INK, fontsize=10)
        ax.set_title(name, loc="left", color=INK, fontsize=12)
        ax.set_xticks(x, [f"{f * 100:g}%\n({n})" for f, n in zip(FRACS, (119, 238, 476, 953, 2383))])
        ax.set_xlabel("標註比例（訓練張數）", color=MUTED)
        ax.set_ylim(0.2, 0.8)
        ax.set_xlim(-0.3, 4.4)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_facecolor("#fcfcfb")
        ax.tick_params(colors=MUTED, length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("Macro-F1", color=MUTED)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper left", ncol=2, frameon=False, bbox_to_anchor=(0.04, 1.0), labelcolor=INK)
    fig.text(0.99, 0.015, "線＝3 個 seed 平均，淡色點＝各 seed；組員方法 100% 無隨機性", ha="right", color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.92))
    fig.savefig("results/figures/label_curve_pt3.png", dpi=160, facecolor=fig.get_facecolor())


if __name__ == "__main__":
    main()
