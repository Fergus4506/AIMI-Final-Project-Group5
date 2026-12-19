"""用組員的 stratified_orders 為驗證實驗產生新 seed 的標註子集；先確認能重現舊 seed，且不覆寫既有檔案。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "member_scripts"))
import prepare_aptos_lp_stage1 as s1

from src.utils import load_yaml

OUT = Path("data/splits_member")
full = pd.read_csv(OUT / "aptos_train_f1_s42.csv")
rows = [{"image_id": Path(p).stem, "grade": int(g)} for p, g in zip(full["path"], full["label"])]


def subset(seed, b):
    ids = {i for o in s1.stratified_orders(rows, seed).values() for i in o[:max(1, (len(o) * b + 50) // 100)]}
    return full[[r["image_id"] in ids for r in rows]].reset_index(drop=True)


for s in (17, 42, 2026):
    for b in (5, 10, 20, 40):
        assert subset(s, b).equals(pd.read_csv(OUT / f"aptos_train_f{b / 100:g}_s{s}.csv")), (s, b)
print("舊 seed 的 12 個子集完全重現")
held = {p for n in ("aptos_val", "aptos_test") for p in pd.read_csv(OUT / f"{n}.csv")["path"]}
for s in load_yaml("configs/member_confirm.yaml")["seeds"]:
    for frac, df in (("0.1", subset(s, 10)), ("1", full)):
        assert not held & set(df["path"])
        dst = OUT / f"aptos_train_f{frac}_s{s}.csv"
        if dst.exists():
            assert pd.read_csv(dst).equals(df), dst
        else:
            df.to_csv(dst, index=False)
        print(dst.name, len(df), np.bincount(df["label"], minlength=5).tolist())
