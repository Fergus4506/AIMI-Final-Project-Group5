"""從外部測試集（IDRiD、DDR）各切出 200 張候選，給「少量目標資料」實驗用。

- 依類別分層的固定順序（seed 0）：前 50 / 100 / 200 張彼此包含（50 ⊂ 100 ⊂ 200）。
- 剩下的影像（IDRiD 255、DDR 3,557）是固定的保留測試集，所有設定（含對照組）都在這批上評估。
- 輸出到 data/splits_member：{name}_add{N}.csv、{name}_hold_test.csv
用法：python -m scripts.make_target_splits
"""
import numpy as np
import pandas as pd

SD, POOL, SEED = "data/splits_member", 200, 0


def stratified_order(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """每個類別內隨機排序，再依「類別內名次 / 類別張數」交錯，任何前 N 張都接近原本的類別比例。"""
    rng = np.random.default_rng(seed)
    key = np.empty(len(df))
    for _, idx in df.groupby("label").indices.items():
        n = len(idx)
        key[rng.permutation(idx)] = (np.arange(n) + rng.uniform(size=n)) / n
    return df.iloc[np.argsort(key, kind="stable")].reset_index(drop=True)


def main():
    for name in ("idrid", "ddr"):
        df = pd.read_csv(f"{SD}/{name}_test.csv")
        order = stratified_order(df, SEED)
        pool, hold = order.iloc[:POOL], order.iloc[POOL:]
        for n in (50, 100, POOL):
            order.iloc[:n].to_csv(f"{SD}/{name}_add{n}.csv", index=False)
        hold.sort_values("path").to_csv(f"{SD}/{name}_hold_test.csv", index=False)
        cnt = lambda x: np.bincount(x["label"], minlength=5).tolist()
        print(f"{name}: 全部 {len(df)} {cnt(df)} → 候選 {len(pool)} {cnt(pool)}，保留測試 {len(hold)} {cnt(hold)}")
        for n in (50, 100):
            print(f"  add{n}: {cnt(order.iloc[:n])}")


if __name__ == "__main__":
    main()
