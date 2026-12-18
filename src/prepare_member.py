"""重建組員（../member_scripts）的資料切分、前處理與線性分類頭，輸出成本專案的 CSV 格式。

切分直接呼叫組員的函式，規則與 seed 完全相同：
  去除重複／標籤矛盾影像 → test 20%（seed 42）→ validation 421 張（seed 42）→ 5/10/20/40/100% 巢狀子集（seed 17/42/2026）
前處理與組員相同：不裁黑邊，EXIF 轉正後直接縮成 392×392（bilinear + antialias），存成無失真 PNG。
外部測試沿用本專案的 IDRiD 455 張與 DDR 3,757 張，但改用組員的前處理。

用法（CPU）：
  python -m src.prepare_member --stage data       # 切分 + 快取
  python -m src.prepare_member --stage features   # 抽取凍結特徵
  python -m src.prepare_member --stage linear     # 以組員的 L-BFGS 分類頭重現，並加測 APTOS test / IDRiD / DDR
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torchvision.transforms import v2

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "member_scripts"))
OUT, CACHE, FEAT = Path("data/splits_member"), Path("data/cache_member"), Path("data/features_member")
SEEDS, BUDGETS = (17, 42, 2026), (5, 10, 20, 40)


def cache(items, name):
    """items: [(檔名, 原圖路徑)] → 392×392 PNG 路徑。"""
    d = CACHE / name
    d.mkdir(parents=True, exist_ok=True)
    resize = v2.Resize((392, 392), antialias=True)

    def work(it):
        dst = d / f"{it[0]}.png"
        if not dst.exists():
            with Image.open(it[1]) as raw:
                t = resize(v2.functional.pil_to_tensor(ImageOps.exif_transpose(raw).convert("RGB")))
            tmp = dst.with_suffix(".tmp")
            Image.fromarray(t.permute(1, 2, 0).numpy()).save(tmp, format="PNG")
            os.replace(tmp, dst)
        return dst.as_posix()

    with ThreadPoolExecutor(4) as ex:
        return list(ex.map(work, items))


def stage_data():
    import prepare_stage3 as s3
    import prepare_aptos_lp_stage1 as s1
    OUT.mkdir(parents=True, exist_ok=True)
    excluded = []
    rec = s3.audit("APTOS", ROOT / "aptos2019/train.csv", ROOT / "aptos2019/train_images", "id_code", "diagnosis", excluded)
    reference, test = s3.split_aptos(rec)
    reference.sort(key=lambda r: r["image_id"])
    test.sort(key=lambda r: r["image_id"])
    print(f"有效 {len(rec)} 張（排除 {len(excluded)}），reference {len(reference)}，test {len(test)}")
    assert (len(reference), len(test)) == (2804, 700), "與組員的張數不同"
    val = s1.validation_ids(reference)
    train = [r for r in reference if r["image_id"] not in val]
    paths = dict(zip([r["image_id"] for r in rec],
                     cache([(r["image_id"], ROOT / r["relative_path"]) for r in rec], "aptos")))

    def save(name, rows):
        pd.DataFrame({"path": [paths[r["image_id"]] for r in rows], "label": [r["grade"] for r in rows]}).to_csv(
            OUT / f"{name}.csv", index=False)
        print(f"  {name}: {len(rows)} {np.bincount([r['grade'] for r in rows], minlength=5).tolist()}")

    save("aptos_val", [r for r in reference if r["image_id"] in val])
    save("aptos_test", test)
    for seed in SEEDS:
        orders = s1.stratified_orders(train, seed)
        for b in BUDGETS:
            ids = {i for o in orders.values() for i in o[:max(1, (len(o) * b + 50) // 100)]}
            save(f"aptos_train_f{b / 100:g}_s{seed}", [r for r in train if r["image_id"] in ids])
        save(f"aptos_train_f1_s{seed}", train)

    for name, folder in (("idrid", "IDRiD/Imagenes/Imagenes"), ("ddr", "DDR/DR_grading/DR_grading")):
        df = pd.read_csv(f"data/splits/{name}_test.csv")
        files = {p.stem: p for p in (ROOT / folder).iterdir()}
        stems = [Path(p.replace("\\", "/")).stem.split("_", 1)[1] for p in df["path"]]
        df["path"] = cache([(s, files[s]) for s in stems], name)
        df.to_csv(OUT / f"{name}_test.csv", index=False)
        print(f"  {name}_test: {len(df)}")


def stage_features():
    """與組員 extract_stage4.py 相同的模型與正規化；已抽過的資料集會跳過。"""
    import timm
    torch.set_num_threads(4)
    FEAT.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if os.environ.get("MEMBER_DEVICE") == "cuda" else "cpu"
    m = timm.create_model("vit_small_patch14_reg4_dinov2", img_size=(392, 392), num_classes=0)
    m.load_state_dict(torch.load("weights/retfoundgreen_statedict.pth", map_location="cpu", weights_only=True), strict=True)
    m.global_pool = "avg"
    m.requires_grad_(False).eval().to(dev)
    for split in ("aptos_train_f1_s42", "aptos_val", "aptos_test", "idrid_test", "ddr_test"):
        dst = FEAT / f"{split}.npz"
        if dst.exists():
            continue
        df = pd.read_csv(OUT / f"{split}.csv")
        out = []
        for i in range(0, len(df), 8):
            x = torch.stack([v2.functional.pil_to_tensor(Image.open(p).convert("RGB")) for p in df["path"][i:i + 8]])
            with torch.inference_mode():
                out.append(m(((x.float() / 255 - 0.5) / 0.5).to(dev)).float().cpu().numpy())
        np.savez(dst, path=df["path"].to_numpy(str), label=df["label"].to_numpy(), features=np.concatenate(out))
        print(f"{split}: {len(df)} 張完成", flush=True)


def stage_linear():
    import run_aptos_lp_stage2 as s2

    def load(split):
        z = np.load(FEAT / f"{split}.npz")
        x = z["features"].astype(np.float64)
        return z["path"], np.column_stack((x, np.ones(len(x)))), z["label"]

    full, val = load("aptos_train_f1_s42"), load("aptos_val")
    tests = {n: load(f"{n}_test") for n in ("aptos", "idrid", "ddr")}
    pos = {p: i for i, p in enumerate(full[0])}
    res = {}
    for b in (*BUDGETS, 100):
        for seed in SEEDS if b < 100 else (42,):
            idx = [pos[p] for p in pd.read_csv(OUT / f"aptos_train_f{b / 100:g}_s{seed}.csv")["path"]]
            sub = tuple(a[idx] for a in full)
            best, w, _ = s2.tune(sub, val, [0.01, 0.1, 1, 10])
            r = {"aptos_val": s2.score(val[2], (val[1] @ w).argmax(1)),
                 **{("aptos_test" if n == "aptos" else n): s2.score(t[2], (t[1] @ w).argmax(1)) for n, t in tests.items()}}
            res[f"{b}_s{seed}"] = {"n": len(idx), "C": best["C"], **r}
            print(f"{b}% s{seed} n={len(idx)} C={best['C']} " +
                  " ".join(f"{k}: acc {v['accuracy'] * 100:.2f} F1 {v['macro_f1']:.3f}" for k, v in r.items()), flush=True)
    Path("results").mkdir(exist_ok=True)
    Path("results/member_linear_lbfgs.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    for b in (*BUDGETS, 100):
        rs = [v for k, v in res.items() if k.startswith(f"{b}_")]
        print(f"平均 {b}%: " + " ".join(f"{d}: acc {np.mean([r[d]['accuracy'] for r in rs]) * 100:.2f} "
                                         f"F1 {np.mean([r[d]['macro_f1'] for r in rs]):.3f}"
                                         for d in ("aptos_val", "aptos_test", "idrid", "ddr")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("data", "features", "linear"), required=True)
    {"data": stage_data, "features": stage_features, "linear": stage_linear}[ap.parse_args().stage]()
