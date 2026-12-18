"""冒煙測試：用合成的假眼底影像跑通「整理資料 → 訓練所有 variant × 三種 backbone → 彙整」。

不需要真實資料或預訓練權重；只確認程式流程與張量形狀沒有問題，數字沒有意義。
用法（在 ssug_cls/ 下）：python tests/smoke_test.py [輸出暫存資料夾]
"""
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "_smoke"))


def fake_fundus(path, label, rng, size=160):
    """橘色圓盤＋黑邊＋隨等級增加的黃色亮點，並隨機改變色調模擬不同相機。"""
    img = Image.new("RGB", (size + 40, size), (0, 0, 0))
    d = ImageDraw.Draw(img)
    tint = rng.uniform(0.7, 1.2, 3)
    base = tuple(int(c * t) for c, t in zip((200, 90, 30), tint))
    d.ellipse([20, 0, 20 + size, size], fill=base)
    for _ in range(label * 6):
        x, y = rng.integers(50, size - 10), rng.integers(30, size - 30)
        d.ellipse([x, y, x + 3, y + 3], fill=(240, 220, 90))
    img.save(path)


def make_dataset():
    rng = np.random.default_rng(0)
    counts = [40, 10, 25, 6, 8]  # 模仿 APTOS 的不平衡
    # APTOS 格式
    os.makedirs(f"{TMP}/raw/aptos/train_images", exist_ok=True)
    with open(f"{TMP}/raw/aptos/train.csv", "w") as f:
        f.write("id_code,diagnosis\n")
        for c, n in enumerate(counts):
            for i in range(n):
                name = f"a{c}_{i}"
                fake_fundus(f"{TMP}/raw/aptos/train_images/{name}.png", c, rng)
                f.write(f"{name},{c}\n")
    # IDRiD 格式（訓練、測試兩個 CSV，檔名重複，欄位名稱帶空白與多餘欄位）
    for split in ("train", "test"):
        os.makedirs(f"{TMP}/raw/idrid/{split}", exist_ok=True)
        with open(f"{TMP}/raw/idrid/{split}.csv", "w") as f:
            f.write("Image name,Retinopathy grade,Risk of macular edema ,,\n")
            for i in range(10):
                c = i % 5
                fake_fundus(f"{TMP}/raw/idrid/{split}/IDRiD_{i:03d}.jpg", c, rng)
                f.write(f"IDRiD_{i:03d},{c},0,,\n")
    # DDR 格式（含 label 5 = 無法判讀）
    os.makedirs(f"{TMP}/raw/ddr/test", exist_ok=True)
    with open(f"{TMP}/raw/ddr/test.txt", "w") as f:
        for i in range(12):
            c = i % 6
            fake_fundus(f"{TMP}/raw/ddr/test/d{i}.jpg", min(c, 4), rng)
            f.write(f"d{i}.jpg {c}\n")


def sh(args):
    print(">>", " ".join(args), flush=True)
    subprocess.run([sys.executable] + args, cwd=ROOT, check=True)


def main():
    make_dataset()
    sh(["-m", "src.prepare_data",
        "--aptos_csv", f"{TMP}/raw/aptos/train.csv", "--aptos_dir", f"{TMP}/raw/aptos/train_images",
        "--idrid_csvs", f"{TMP}/raw/idrid/train.csv", f"{TMP}/raw/idrid/test.csv",
        "--idrid_dirs", f"{TMP}/raw/idrid/train", f"{TMP}/raw/idrid/test",
        "--ddr_dir", f"{TMP}/raw/ddr", "--out", f"{TMP}/splits", "--cache_dir", f"{TMP}/cache",
        "--cache_size", "96", "--seeds", "0"])
    # 不下載權重、縮小輸入，讓 CPU 也能幾分鐘跑完；RETFound-Green 用同架構（ViT-S/14 reg4）隨機初始化
    overrides = [
        f"output_root={TMP}/runs", f"data.splits_dir={TMP}/splits", "data.num_workers=0",
        "train.batch_size=8", "train.amp=false",
        "backbones.resnet18.pretrained=false", "backbones.resnet18.img_size=64",
        "backbones.convnext_tiny.pretrained=false", "backbones.convnext_tiny.img_size=64",
        "backbones.retfound_green.checkpoint=null", "backbones.retfound_green.img_size=56",
    ]
    variants = ["baseline", "mixstyle", "sme", "sme_uscg", "sme_hdc", "ssug"]
    sh(["-m", "src.run_all", "--smoke", "--seeds", "0", "--fracs", "0.25", "1.0",
        "--variants", *variants, "--set", *overrides])
    # 額外測：shift 模式、通道共用、logit 一致性、lp / full 凍結模式
    for extra in (["sme.mode=shift", "sme.channel_shared=true", "hdc.lambda_logit=0.1"],
                  ["model.train_mode=lp"], ["model.train_mode=full"]):
        sh(["-m", "src.run_all", "--smoke", "--seeds", "0", "--fracs", "1.0", "--backbones", "retfound_green",
            "resnet18", "--variants", "ssug", "--set", *overrides, *extra,
            f"output_root={TMP}/runs_extra_{extra[0].split('=')[0].replace('.', '_')}"])
    sh(["-m", "src.summarize", "--run_dir", f"{TMP}/runs/2026-12-10_ssug_smoke", "--out", f"{TMP}/results"])
    n = len([d for d in os.listdir(f"{TMP}/runs/2026-12-10_ssug_smoke")])
    assert n == 3 * 2 * len(variants), n
    print(f"\n✅ 冒煙測試通過：{n} 組主實驗 + 6 組額外設定")


if __name__ == "__main__":
    main()
