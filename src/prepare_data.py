"""把三個資料集整理成統一的 CSV（path,label），並產生 APTOS 的巢狀標註子集。

切分策略：
  - APTOS 先用固定 seed 切出 test（20%）與 val（10%），所有實驗共用，
    讓不同標註比例、不同 seed 都在同一個測試集上比較。
  - 其餘為 pool；每個 seed 在 pool 內做分層抽樣，產生巢狀子集 5% ⊂ 10% ⊂ 25% ⊂ 100%。
  - IDRiD（訓練+測試全部）與 DDR test 只做外部測試。DDR 若沒有官方切分（Kaggle 版只有一個 CSV），
    固定切出 30% 當測試，其餘存成 ddr_rest.csv，留給「合併資料集訓練」用，兩者不重疊。

本專案目前資料（Kaggle 版，皆為 id_code,diagnosis 格式），在 ssug_cls/ 下執行：
python -m src.prepare_data \
  --aptos_csv ../aptos2019/train.csv --aptos_dir ../aptos2019/train_images \
  --idrid_csv ../IDRiD/idrid_labels.csv --idrid_dir ../IDRiD/Imagenes/Imagenes \
  --ddr_csv ../DDR/DR_grading.csv --ddr_dir ../DDR/DR_grading/DR_grading

範例：
python -m src.prepare_data \
  --aptos_csv D:/data/aptos/train.csv --aptos_dir D:/data/aptos/train_images \
  --idrid_csvs "D:/data/idrid/a. IDRiD_Disease Grading_Training Labels.csv" "D:/data/idrid/b. IDRiD_Disease Grading_Testing Labels.csv" \
  --idrid_dirs D:/data/idrid/train_images D:/data/idrid/test_images \
  --ddr_dir D:/data/DDR-dataset/DR_grading --cache_size 512
"""
import argparse
import math
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image

from .data import crop_fundus


def find_image(directory: str, name: str) -> str:
    name = str(name).strip()
    p = os.path.join(directory, name)
    if os.path.splitext(name)[1] and os.path.exists(p):
        return p
    for ext in (".png", ".jpg", ".jpeg", ".tif", ".JPG", ".PNG"):
        if os.path.exists(p + ext):
            return p + ext
    raise FileNotFoundError(f"找不到影像：{p}")


def load_idcode(csv_path, img_dir) -> pd.DataFrame:
    """APTOS 格式（id_code,diagnosis）。Kaggle 上整理過的 IDRiD、DDR 也是這個格式。"""
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    df = df.dropna(subset=["id_code", "diagnosis"])
    df = df[df["diagnosis"].astype(int) <= 4]  # 排除 DDR 的 5（無法判讀）
    return pd.DataFrame({
        "path": [find_image(img_dir, n) for n in df["id_code"]],
        "label": df["diagnosis"].astype(int).to_numpy(),
    })


load_aptos = load_idcode


def load_idrid(csv_paths, img_dirs) -> pd.DataFrame:
    parts = []
    for csv_path, img_dir in zip(csv_paths, img_dirs):
        df = pd.read_csv(csv_path)
        df.columns = [c.strip() for c in df.columns]
        df = df[["Image name", "Retinopathy grade"]].dropna()
        parts.append(pd.DataFrame({
            "path": [find_image(img_dir, n) for n in df["Image name"]],
            "label": df["Retinopathy grade"].astype(int),
        }))
    return pd.concat(parts, ignore_index=True)


def load_ddr(ddr_dir, split: str) -> pd.DataFrame:
    rows = []
    with open(os.path.join(ddr_dir, f"{split}.txt"), encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            name, label = line.split()
            label = int(label)
            if label == 5:  # DDR 的 5 = 無法判讀，排除
                continue
            rows.append((os.path.join(ddr_dir, split, name), label))
    return pd.DataFrame(rows, columns=["path", "label"])


def stratified_split(df: pd.DataFrame, ratio: float, rng: np.random.Generator):
    """依類別分層，切出 ratio 比例，回傳 (切出的部分, 剩下的部分)。"""
    take = []
    for _, idx in df.groupby("label").groups.items():
        idx = rng.permutation(np.asarray(idx))
        take.extend(idx[: max(1, round(len(idx) * ratio))])
    taken = df.loc[take]
    return taken.reset_index(drop=True), df.drop(index=take).reset_index(drop=True)


def nested_subsets(pool: pd.DataFrame, fracs, seed: int) -> dict:
    """同一個 seed 下，每個類別先洗牌一次，再取前 ceil(frac*n) 張 → 自然形成巢狀子集。"""
    rng = np.random.default_rng(seed)
    order = {c: rng.permutation(np.asarray(idx)) for c, idx in pool.groupby("label").groups.items()}
    out = {}
    for frac in sorted(fracs):
        idx = np.concatenate([o[: max(1, math.ceil(len(o) * frac))] for o in order.values()])
        out[frac] = pool.loc[np.sort(idx)].reset_index(drop=True)
    return out


def cache_images(df: pd.DataFrame, out_dir: str, size: int, workers: int = 8) -> pd.DataFrame:
    """先裁黑邊並縮到 size，存成 JPEG（品質 95），大幅加快訓練時的讀圖速度。"""
    os.makedirs(out_dir, exist_ok=True)

    def work(item):
        # 加上序號前綴：IDRiD 的訓練/測試集檔名會重複（IDRiD_001 兩邊都有）
        i, path = item
        stem = os.path.splitext(os.path.basename(path))[0]
        dst = os.path.join(out_dir, f"{i:06d}_{stem}.jpg")
        if not os.path.exists(dst):
            img = crop_fundus(Image.open(path)).resize((size, size), Image.BICUBIC)
            img.save(dst, quality=95)
        return dst

    with ThreadPoolExecutor(workers) as ex:
        new_paths = list(ex.map(work, enumerate(df["path"])))
    return df.assign(path=new_paths)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aptos_csv", required=True)
    ap.add_argument("--aptos_dir", required=True)
    # IDRiD：官方格式用 --idrid_csvs/--idrid_dirs；id_code 格式用 --idrid_csv/--idrid_dir
    ap.add_argument("--idrid_csvs", nargs="*", default=[])
    ap.add_argument("--idrid_dirs", nargs="*", default=[])
    ap.add_argument("--idrid_csv", default=None)
    ap.add_argument("--idrid_dir", default=None)
    # DDR：官方格式用 --ddr_dir（含 train/valid/test.txt）；id_code 格式用 --ddr_csv + --ddr_dir
    ap.add_argument("--ddr_dir", default=None)
    ap.add_argument("--ddr_split", default="test")
    ap.add_argument("--ddr_csv", default=None)
    ap.add_argument("--ddr_test_ratio", type=float, default=0.3,
                    help="無官方切分時，固定切出多少比例當外部測試，其餘存成 ddr_rest.csv 供合併訓練用")
    ap.add_argument("--out", default="data/splits")
    ap.add_argument("--cache_dir", default="data/cache")
    ap.add_argument("--cache_size", type=int, default=512, help="0 = 不快取")
    ap.add_argument("--test_ratio", type=float, default=0.2)
    ap.add_argument("--val_ratio", type=float, default=0.1)
    ap.add_argument("--fracs", type=float, nargs="+", default=[0.05, 0.10, 0.25, 1.0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    datasets = {"aptos": load_aptos(args.aptos_csv, args.aptos_dir)}
    if args.idrid_csv:
        datasets["idrid"] = load_idcode(args.idrid_csv, args.idrid_dir)
    elif args.idrid_csvs:
        datasets["idrid"] = load_idrid(args.idrid_csvs, args.idrid_dirs)
    ddr_rest = None
    if args.ddr_csv:
        ddr_all = load_idcode(args.ddr_csv, args.ddr_dir)
        datasets["ddr"], ddr_rest = stratified_split(ddr_all, args.ddr_test_ratio, np.random.default_rng(54321))
    elif args.ddr_dir:
        datasets["ddr"] = load_ddr(args.ddr_dir, args.ddr_split)

    if args.cache_size > 0:
        for name in datasets:
            print(f"快取 {name}（{len(datasets[name])} 張）...")
            datasets[name] = cache_images(datasets[name], os.path.join(args.cache_dir, name), args.cache_size)

    # APTOS 固定切分（seed=12345，與實驗 seed 無關）
    rng = np.random.default_rng(12345)
    test, rest = stratified_split(datasets["aptos"], args.test_ratio, rng)
    val, pool = stratified_split(rest, args.val_ratio / (1 - args.test_ratio), rng)
    test.to_csv(os.path.join(args.out, "aptos_test.csv"), index=False)
    val.to_csv(os.path.join(args.out, "aptos_val.csv"), index=False)
    pool.to_csv(os.path.join(args.out, "aptos_pool.csv"), index=False)

    for seed in args.seeds:
        for frac, sub in nested_subsets(pool, args.fracs, seed).items():
            sub.to_csv(os.path.join(args.out, f"aptos_train_f{frac:g}_s{seed}.csv"), index=False)

    for name in ("idrid", "ddr"):
        if name in datasets:
            datasets[name].to_csv(os.path.join(args.out, f"{name}_test.csv"), index=False)
    if ddr_rest is not None:  # 不快取（目前用不到），之後做合併訓練時再處理
        ddr_rest.to_csv(os.path.join(args.out, "ddr_rest.csv"), index=False)

    print("類別分布：")
    for name, df in [("aptos_pool", pool), ("aptos_val", val), ("aptos_test", test)] + \
            [(f"{n}_test", datasets[n]) for n in ("idrid", "ddr") if n in datasets]:
        print(f"  {name:12s} n={len(df):5d}  {np.bincount(df['label'], minlength=5).tolist()}")


if __name__ == "__main__":
    main()
