"""產生實驗結果紀錄文件 reports/experiment_results.md（每次都由 metrics.json 重新產生）。

run_all.py 每跑完一組就會自動呼叫；也可以手動執行：
  python -m src.report
人工撰寫的觀察與決策放在 reports/observations.md，會原樣附在文件最後，不會被覆蓋。
"""
import argparse
import datetime as dt
import glob
import json
import os

import pandas as pd

from .summarize import aggregate, collect
from .utils import load_yaml

DATASETS = [("aptos_test", "APTOS test"), ("idrid", "IDRiD"), ("ddr", "DDR")]
CLASSES = ["No DR", "Mild", "Moderate", "Severe", "PDR"]


def fmt(mean, std, n):
    if pd.isna(mean):
        return "–"
    if n <= 1 or pd.isna(std):
        return f"{mean:.3f}"
    return f"{mean:.3f} ± {std:.3f}"


def progress_table(df: pd.DataFrame, grid: dict) -> str:
    per_bb = len(grid["label_fracs"]) * len(grid["seeds"]) * len(grid["variants"])
    lines = ["| Backbone | 完成 | 總數 |", "|---|---|---|"]
    total_done = 0
    for bb in grid["backbones"]:
        done = int(((df["backbone"] == bb) & df["variant"].isin(list(grid["variants"]))).sum()) if not df.empty else 0
        total_done += done
        lines.append(f"| {bb} | {done} | {per_bb} |")
    lines.append(f"| **合計** | **{total_done}** | **{per_bb * len(grid['backbones'])}** |")
    extra = list(grid.get("extra_variants") or {})
    if extra and not df.empty:
        n_extra = int(df["variant"].isin(extra).sum())
        if n_extra:
            lines.append(f"\n額外 ablation（{', '.join(extra)}）另完成 {n_extra} 組，不計入上表。")
    return "\n".join(lines)


def main_table(agg: pd.DataFrame, bb: str, variant_order, n_expected: int, n_main: int) -> str:
    sub = agg[agg["backbone"] == bb]
    head = ("| 標註比例 | 設定 | n | " + " | ".join(f"{n} F1" for _, n in DATASETS)
            + " | Δ IDRiD | Δ DDR | 停止步數 |")
    lines = [head, "|" + "---|" * (head.count("|") - 1)]
    for frac in sorted(sub["label_frac"].unique()):
        s = sub[sub["label_frac"] == frac]
        # 只有該比例下所有設定都跑滿 seed 時才標粗體，避免拿 n=1 的結果比較
        complete = len(s) >= n_main and (s["n_seeds"] >= n_expected).all()
        best = {k: s[f"{k}_f1_mean"].max() for k, _ in DATASETS if f"{k}_f1_mean" in s}
        for v in [v for v in variant_order if v in set(s["variant"])]:
            r = s[s["variant"] == v].iloc[0]
            n = int(r["n_seeds"])
            cells = []
            for k, _ in DATASETS:
                c = fmt(r.get(f"{k}_f1_mean"), r.get(f"{k}_f1_std"), n)
                if complete and r.get(f"{k}_f1_mean") == best.get(k):
                    c = f"**{c}**"
                cells.append(c)
            gaps = [fmt(r.get(f"gap_{k}_mean"), r.get(f"gap_{k}_std"), n) for k in ("idrid", "ddr")]
            stop = r.get("stopped_step_mean", float("nan"))
            stop = "–" if pd.isna(stop) else f"{stop:.0f}"
            lines.append(f"| {frac * 100:g}% | {v} | {n} | " + " | ".join(cells + gaps) + f" | {stop} |")
    return "\n".join(lines)


def recall_table(agg: pd.DataFrame, bb: str, ds: str, variant_order) -> str:
    sub = agg[agg["backbone"] == bb]
    head = "| 標註比例 | 設定 | " + " | ".join(CLASSES) + " |"
    lines = [head, "|" + "---|" * (len(CLASSES) + 2)]
    for frac in sorted(sub["label_frac"].unique()):
        s = sub[sub["label_frac"] == frac]
        for v in [v for v in variant_order if v in set(s["variant"])]:
            r = s[s["variant"] == v].iloc[0]
            cells = [f"{r.get(f'{ds}_recall_{c}_mean', float('nan')):.2f}" for c in CLASSES]
            lines.append(f"| {frac * 100:g}% | {v} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def runs_table(df: pd.DataFrame) -> str:
    head = "| 實驗 | 最佳步 | 停止步 | 分鐘 | APTOS | IDRiD | DDR | 門控強度 |"
    lines = [head, "|---|---|---|---|---|---|---|---|"]
    for _, r in df.sort_values(["backbone", "label_frac", "variant", "seed"]).iterrows():
        gs = r.get("gate_strength")
        gs = "–" if gs is None or pd.isna(gs) else f"{gs:.3f}"
        stop = r.get("stopped_step")
        stop = "–" if stop is None or pd.isna(stop) else f"{int(stop)}"
        lines.append(f"| {r['exp_id']} | {int(r['best_step'])} | {stop} | {r['train_min']:.1f} | "
                     f"{r.get('aptos_test_f1', float('nan')):.3f} | {r.get('idrid_f1', float('nan')):.3f} | "
                     f"{r.get('ddr_f1', float('nan')):.3f} | {gs} |")
    return "\n".join(lines)


def member_section(base: dict, grid_path: str = "configs/member.yaml",
                   title: str = "組員協定：凍結 RETFound-Green + 線性分類頭", with_ref: bool = True) -> list:
    """組員協定（去重切分、凍結 backbone、無增強）的結果，獨立一節，不與主網格混合。"""
    if not os.path.exists(grid_path):
        return []
    grid = load_yaml(grid_path)
    rows = []
    for p in glob.glob(os.path.join(base["output_root"], grid["run_group"], "*", "metrics.json")):
        cfg = load_yaml(os.path.join(os.path.dirname(p), "config.yaml"))
        with open(p, encoding="utf-8") as f:
            m = json.load(f)
        row = {"variant": cfg["variant"], "frac": cfg["data"]["label_frac"]}
        for ds, r in m["results"].items():
            row[f"{ds}_acc"], row[f"{ds}_f1"] = r["accuracy"], r["macro_f1"]
        rows.append(row)
        # uscg.infer=both：另列「推論保留門控」（以保留門控的 val F1 挑 checkpoint）
        if "infer_compare" in m:
            row = {"variant": cfg["variant"] + "（推論保留門控）", "frac": cfg["data"]["label_frac"]}
            for ds, r in m["infer_compare"]["ckpt_gate"]["gate"].items():
                row[f"{ds}_acc"], row[f"{ds}_f1"] = r["accuracy"], r["macro_f1"]
            rows.append(row)
    ref = "results/member_linear_lbfgs.json"
    if with_ref and os.path.exists(ref):
        with open(ref, encoding="utf-8") as f:
            for k, r in json.load(f).items():
                row = {"variant": "lp_lbfgs（組員原方法重現）", "frac": int(k.split("_")[0]) / 100}
                for ds in ("aptos_val", "aptos_test", "idrid", "ddr"):
                    row[f"{ds}_acc"], row[f"{ds}_f1"] = r[ds]["accuracy"], r[ds]["macro_f1"]
                rows.append(row)
    if not rows:
        return []
    df = pd.DataFrame(rows)
    out = [f"## {title}", "",
           "使用組員的去重切分（訓練 2,383 / 驗證 421 / 測試 700）、不裁黑邊、無幾何增強、不加類別權重。與上面的主網格切分不同，分數不可直接比較。", "",
           "| 標註比例 | 設定 | n | APTOS val 準確率 | APTOS val F1 | APTOS test F1 | IDRiD F1 | DDR F1 |",
           "|---|---|---|---|---|---|---|---|"]
    for (frac, v), g in df.groupby(["frac", "variant"]):
        cells = [fmt(g[c].mean(), g[c].std(), len(g)) for c in
                 ("aptos_val_acc", "aptos_val_f1", "aptos_test_f1", "idrid_f1", "ddr_f1")]
        out.append(f"| {frac * 100:g}% | {v} | {len(g)} | " + " | ".join(cells) + " |")
    return out + [""]


def build(run_dir: str, grid_path: str, base_path: str, out_path: str, notes_path: str):
    grid = load_yaml(grid_path)
    base = load_yaml(base_path)
    df = collect(run_dir)
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    variant_order = list(grid["variants"]) + list(grid.get("extra_variants") or {})
    t = base["train"]
    parts = [
        "# 實驗結果紀錄（方案 B：SSUG-Cls）",
        "",
        f"> 本文件由 `python -m src.report` 從 `{run_dir.replace(os.sep, '/')}/*/metrics.json` 自動產生，每跑完一組實驗就會更新。"
        "請不要直接修改本文件；人工觀察請寫在 `reports/observations.md`。",
        f"> 最後更新：{now}",
        "",
        "## 進度",
        "",
        progress_table(df, grid),
        "",
        "## 固定設定",
        "",
        "- 訓練：只用 APTOS（標註比例取自 pool 的巢狀分層子集，5% ⊂ 10% ⊂ 25% ⊂ 100%）；以 APTOS val Macro-F1 挑 checkpoint。",
        "- 測試：APTOS test 733 張（內部）、IDRiD 455 張（Kaggle 版，外部）、DDR 3,757 張（Kaggle 版固定切出 30%，外部）。",
        f"- 最佳化：AdamW，backbone lr {t['lr']:g}、分類頭 lr {t['head_lr']:g}、USCG 門控 lr {base['uscg'].get('lr', t['lr']):g}（無 weight decay），"
        f"batch {t['batch_size']}，最多 {t['max_steps']} 步，early stopping {t.get('patience_steps', 0)} 步，類別加權 CE。",
        f"- 凍結方式：{base['model']['train_mode']}（解凍最後 {base['model']['unfreeze_last']} 個 stage）。",
        f"- SME 頻帶 {base['sme']['band']}、mode={base['sme']['mode']}；HDC λ={base['hdc']['lambda']}。",
        "- Δ = APTOS test Macro-F1 − 外部資料集 Macro-F1（越小代表跨資料集落差越小）。",
        "- 表格為跨 seed 的 mean ± std；n < 3 的列尚未跑完，僅供參考。粗體為該標註比例下（各設定都跑滿 seed 時）的最高分。",
        "- RETFound-Green 預訓練時看過 DDR，其 DDR 結果需分開解讀。",
        "",
    ]
    if df.empty:
        parts += ["（尚無完成的實驗）", ""]
    else:
        agg = aggregate(df)
        parts += ["## 主要結果：Macro-F1（mean ± std）", ""]
        for bb in [b for b in grid["backbones"] if b in set(agg["backbone"])]:
            parts += [f"### {bb}", "", main_table(agg, bb, variant_order, len(grid["seeds"]), len(grid["variants"])), ""]
        parts += ["## 各類別 recall（mean）", ""]
        for bb in [b for b in grid["backbones"] if b in set(agg["backbone"])]:
            for ds, name in DATASETS:
                parts += [f"<details><summary>{bb} → {name}</summary>", "", recall_table(agg, bb, ds, variant_order),
                          "", "</details>", ""]
        figs = sorted(glob.glob(os.path.join(os.path.dirname(out_path), "..", "results", "figures",
                                             "label_efficiency_*.png")))
        if figs:
            parts += ["## 標註效率曲線", ""]
            parts += [f"![{os.path.basename(f)}](../results/figures/{os.path.basename(f)})" for f in figs] + [""]
        parts += ["## 每一組實驗", "", runs_table(df), ""]
    parts += member_section(base)
    parts += member_section(base, "configs/member_confirm.yaml", "CORN 驗證實驗（全新 5 個 seed）", with_ref=False)
    if os.path.exists(notes_path):
        with open(notes_path, encoding="utf-8") as f:
            parts += ["---", "", f.read().strip(), ""]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp = out_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    os.replace(tmp, out_path)  # 先寫暫存檔再取代，避免開著文件時讀到寫一半的內容
    return len(df)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", default=None)
    ap.add_argument("--grid", default="configs/ablation.yaml")
    ap.add_argument("--base", default="configs/base.yaml")
    ap.add_argument("--out", default="reports/experiment_results.md")
    ap.add_argument("--notes", default="reports/observations.md")
    args = ap.parse_args()
    run_dir = args.run_dir or os.path.join(load_yaml(args.base)["output_root"], load_yaml(args.grid)["run_group"])
    n = build(run_dir, args.grid, args.base, args.out, args.notes)
    print(f"已更新 {args.out}（{n} 組實驗）")


if __name__ == "__main__":
    main()
