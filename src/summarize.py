"""彙整 runs/<run_group>/*/metrics.json → results/summary.csv、summary_agg.csv 與圖表。

  summary.csv     ：每組實驗一列
  summary_agg.csv ：同 backbone × variant × label_frac 跨 seed 的 mean ± std
  figures/        ：各測試集的標註效率曲線、消融長條圖
用法：python -m src.summarize --run_dir runs/2026-12-10_ssug
"""
import argparse
import glob
import json
import os

import pandas as pd

from .utils import load_yaml


def collect(run_dir: str) -> pd.DataFrame:
    rows = []
    for mpath in sorted(glob.glob(os.path.join(run_dir, "*", "metrics.json"))):
        exp_dir = os.path.dirname(mpath)
        cfg = load_yaml(os.path.join(exp_dir, "config.yaml"))
        with open(mpath, encoding="utf-8") as f:
            m = json.load(f)
        row = {"exp_id": os.path.basename(exp_dir), "backbone": cfg["model"]["backbone"],
               "variant": cfg.get("variant", "manual"), "label_frac": cfg["data"]["label_frac"],
               "seed": cfg["seed"], "best_step": m["best_step"], "stopped_step": m.get("stopped_step"),
               "train_min": m["train_seconds"] / 60}
        gs = m.get("gate_strength_final")
        if gs:
            row["gate_strength"] = sum(gs) / len(gs)
        for ds, r in m["results"].items():
            row[f"{ds}_f1"] = r["macro_f1"]
            row[f"{ds}_qwk"] = r["qwk"]
            for cls, rec in r["per_class_recall"].items():
                row[f"{ds}_recall_{cls}"] = rec
        for k, v in m.items():
            if k.startswith("gap_"):
                row[k] = v
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    keys = ["backbone", "variant", "label_frac"]
    num = [c for c in df.columns if c not in keys + ["exp_id", "seed"] and pd.api.types.is_numeric_dtype(df[c])]
    agg = df.groupby(keys)[num].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg["n_seeds"] = df.groupby(keys).size()
    return agg.reset_index()


def plot(agg: pd.DataFrame, fig_dir: str):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("未安裝 matplotlib，略過畫圖")
        return
    os.makedirs(fig_dir, exist_ok=True)
    datasets = [c[:-len("_f1_mean")] for c in agg.columns if c.endswith("_f1_mean") and c != "aptos_val_f1_mean"]
    for bb, sub in agg.groupby("backbone"):
        fig, axes = plt.subplots(1, len(datasets), figsize=(5 * len(datasets), 4), squeeze=False)
        for ax, ds in zip(axes[0], datasets):
            for v, s in sub.groupby("variant"):
                s = s.sort_values("label_frac")
                ax.errorbar(s["label_frac"] * 100, s[f"{ds}_f1_mean"], yerr=s[f"{ds}_f1_std"].fillna(0),
                            marker="o", capsize=3, label=v)
            ax.set_xscale("log")
            ax.set_xticks([5, 10, 25, 100], labels=["5", "10", "25", "100"])
            ax.set_xlabel("APTOS label fraction (%)")
            ax.set_ylabel("Macro-F1")
            ax.set_title(f"{bb} → {ds}")
            ax.grid(alpha=0.3)
        axes[0][-1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, f"label_efficiency_{bb}.png"), dpi=150)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    df = collect(args.run_dir)
    if df.empty:
        print("沒有找到 metrics.json")
        return
    os.makedirs(args.out, exist_ok=True)
    df.to_csv(os.path.join(args.out, "summary.csv"), index=False)
    agg = aggregate(df)
    agg.to_csv(os.path.join(args.out, "summary_agg.csv"), index=False)
    plot(agg, os.path.join(args.out, "figures"))

    cols = [c for c in agg.columns if c.endswith("_f1_mean") or c.startswith("gap_") and c.endswith("_mean")]
    pd.set_option("display.width", 200)
    print(agg[["backbone", "variant", "label_frac", "n_seeds"] + cols].round(4).to_string(index=False))
    print("\n注意：RETFound-Green 預訓練時看過 DDR，其 DDR 結果需分開解讀。")


if __name__ == "__main__":
    main()
