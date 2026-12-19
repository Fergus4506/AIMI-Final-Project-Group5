"""第 1 階段 CLIP 實驗：凍結特徵 + 線性分類頭（組員協定），不使用 SSUG。

模型（特徵存在 data/features_clip/<model>/<split>.npz，含 pre = 投影前、proj = CLIP 共同空間）：
  clip_b16   OpenAI CLIP ViT-B/16（224px）
  clip_l14   OpenAI CLIP ViT-L/14@336（336px）
  flair      FLAIR（眼底 CLIP，ResNet-50，512px）。注意：預訓練資料含 APTOS、IDRiD、OIA-DDR，三個測試集都可能洩漏
  retclip    RET-CLIP（眼底 CLIP，ViT-B/16 + 中文 RoBERTa，224px，私有中文報告資料預訓練）
  retfound   RETFound-Green（沿用 data/features_member，只有 pre）

切分：data/splits_member；所有影像都是組員前處理後的 392×392 PNG，再依各模型的輸入大小縮放。
線性分類頭：組員的 L-BFGS 多類別 logistic regression（member_scripts/run_aptos_lp_stage2.py）。
為了讓不同模型可比較，每個特徵先用 APTOS 100% 訓練集的平均 / 標準差做 z-score，C 從較寬的格點中以 APTOS val Macro-F1 挑選。
事先決定的選擇規則：每個模型的 pre / proj 也用 APTOS val Macro-F1（10% 三個 seed 與 100% 的平均）挑，不看測試集。

用法：
  python -m src.clip_probe --stage features [--models clip_b16 clip_l14 flair]
  python -m src.clip_probe --stage linear
  python -m src.clip_probe --stage zeroshot
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "member_scripts"))
SPLITS, FEAT, MEMBER_FEAT = Path("data/splits_member"), Path("data/features_clip"), Path("data/features_member")
EVAL_SPLITS = ("aptos_train_f1_s42", "aptos_val", "aptos_test", "idrid_test", "ddr_test")
TESTS = {"aptos_test": "aptos_test", "idrid": "idrid_test", "ddr": "ddr_test"}
SEEDS, BUDGETS = (17, 42, 2026), (5, 10, 20, 40, 100)
C_GRID = [1e-3, 1e-2, 0.1, 1, 10, 100]
GRADES = ["no", "mild", "moderate", "severe", "proliferative"]
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------- 模型
class OpenClip:
    def __init__(self, arch, size):
        import open_clip
        self.m, _, _ = open_clip.create_model_and_transforms(arch, pretrained="openai")
        self.m.eval().to(DEV)
        self.tok = open_clip.get_tokenizer(arch)
        self.size = size
        self.mean = torch.tensor(CLIP_MEAN, device=DEV).view(1, 3, 1, 1)
        self.std = torch.tensor(CLIP_STD, device=DEV).view(1, 3, 1, 1)

    @torch.inference_mode()
    def image(self, x):  # x: uint8 [B,3,H,W]
        x = F.interpolate(x.float().to(DEV) / 255, size=(self.size, self.size), mode="bicubic",
                          antialias=True, align_corners=False).clamp(0, 1)
        v = self.m.visual
        proj, v.proj = v.proj, None          # 投影前的 CLS 特徵
        pre = v((x - self.mean) / self.std)
        v.proj = proj
        return pre.float(), (pre @ proj).float()

    @torch.inference_mode()
    def text(self, prompts):
        return self.m.encode_text(self.tok(prompts).to(DEV)).float()


class Flair:
    def __init__(self):
        from flair import FLAIRModel
        self.m = FLAIRModel.from_pretrained("jusiro2/FLAIR")
        self.m.eval().to(DEV)
        # 確認權重真的載入了（不是只有 ImageNet 初始化）
        import torchvision
        ref = torchvision.models.resnet50(weights="IMAGENET1K_V1").conv1.weight
        assert not torch.allclose(self.m.vision_model.model.conv1.weight.cpu(), ref), "FLAIR 權重沒有載入"
        self.size = self.m.image_size

    @torch.inference_mode()
    def image(self, x):  # 官方前處理：/255、不做 mean/std 正規化；影像為正方形，直接縮到 512
        x = F.interpolate(x.float().to(DEV) / 255, size=(self.size, self.size), mode="bilinear",
                          antialias=True, align_corners=False)
        vm = self.m.vision_model
        pre = vm.model(x)
        return pre.float(), vm.projection_head_vision(pre).float()

    @torch.inference_mode()
    def text(self, prompts):
        t = self.m.text_model.tokenizer(prompts, truncation=True, padding=True, return_tensors="pt")
        return self.m.text_model(t["input_ids"].to(DEV), t["attention_mask"].to(DEV)).float()


class RetClip:
    """RET-CLIP（ViT-B/16 + 中文 RoBERTa，github.com/sStonemason/RET-CLIP，程式放在 third_party/RET-CLIP）。
    模型以「雙眼 + 診斷報告」訓練；單張影像的特徵就是 visual 輸出（與官方 eval_RFMiD.py 的 model(img, None, None) 相同）。
    zero-shot 用單眼層級：影像 → left/right_feature_mapping，文字 → text_projection_left/right，左右兩條路徑的相似度取平均（不知道是哪一眼）。"""

    def __init__(self):
        sys.path.insert(0, str(Path("third_party/RET-CLIP").resolve()))
        from RET_CLIP.clip.utils import create_model
        from RET_CLIP.clip import tokenize
        sd = torch.load("weights/retclip/ret-clip.pt", map_location="cpu", weights_only=True)
        self.m = create_model("ViT-B-16@RoBERTa-wwm-ext-base-chinese", {"state_dict": sd}).float().eval().to(DEV)
        self.tok = tokenize
        self.size = 224
        self.mean = torch.tensor(CLIP_MEAN, device=DEV).view(1, 3, 1, 1)
        self.std = torch.tensor(CLIP_STD, device=DEV).view(1, 3, 1, 1)

    @torch.inference_mode()
    def image(self, x):  # 官方 transforms_valid：Resize((224,224)) + CLIP mean/std
        x = F.interpolate(x.float().to(DEV) / 255, size=(self.size, self.size), mode="bicubic",
                          antialias=True, align_corners=False).clamp(0, 1)
        v = self.m.visual
        proj, v.proj = v.proj, None
        pre = v((x - self.mean) / self.std)
        v.proj = proj
        return pre.float(), (pre @ proj).float()

    @torch.inference_mode()
    def text(self, prompts):  # 回傳 (左眼, 右眼) 兩個文字投影
        _, tl, tr = self.m.encode_text(self.tok(prompts).to(DEV))
        return tl.float(), tr.float()

    @torch.inference_mode()
    def mono(self, proj):  # 影像 visual 輸出 → (左眼, 右眼) 單眼特徵
        p = torch.from_numpy(proj).to(DEV)
        return self.m.left_feature_mapping(p).float(), self.m.right_feature_mapping(p).float()


MODELS = {"clip_b16": lambda: OpenClip("ViT-B-16", 224), "clip_l14": lambda: OpenClip("ViT-L-14-336", 336),
          "flair": Flair, "retclip": RetClip}


def stage_features(names):
    for name in names:
        out_dir = FEAT / name
        out_dir.mkdir(parents=True, exist_ok=True)
        todo = [s for s in EVAL_SPLITS if not (out_dir / f"{s}.npz").exists()]
        if not todo:
            continue
        model = MODELS[name]()
        for split in todo:
            df = pd.read_csv(SPLITS / f"{split}.csv")
            pre, proj = [], []
            for i in range(0, len(df), 32):
                x = torch.stack([torch.from_numpy(np.array(Image.open(p).convert("RGB"))).permute(2, 0, 1)
                                 for p in df["path"][i:i + 32]])
                a, b = model.image(x)
                pre.append(a.cpu().numpy())
                proj.append(b.cpu().numpy())
            np.savez(out_dir / f"{split}.npz", path=df["path"].to_numpy(str), label=df["label"].to_numpy(),
                     pre=np.concatenate(pre), proj=np.concatenate(proj))
            print(f"{name} {split}: {len(df)} 張完成", flush=True)
        del model
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- 線性分類頭
def load_feats(spec, split):
    """spec: 'retfound' 或 'clip_b16:pre'，用 '+' 串接多個模型。回傳 (paths, X, y)。"""
    blocks, paths, labels = [], None, None
    for part in spec.split("+"):
        if part == "retfound":
            z = np.load(MEMBER_FEAT / f"{split}.npz")
            x = z["features"]
        else:
            model, kind = part.split(":")
            z = np.load(FEAT / model / f"{split}.npz")
            x = z[kind]
        if paths is None:
            paths, labels = z["path"], z["label"]
        else:
            assert (z["path"] == paths).all(), f"{part} {split} 順序不一致"
        blocks.append(x.astype(np.float64))
    return paths, blocks, labels


def standardize(spec):
    """z-score 統計量只用 APTOS 100% 訓練集的影像。"""
    _, train_blocks, _ = load_feats(spec, "aptos_train_f1_s42")
    stats = [(b.mean(0), b.std(0) + 1e-6) for b in train_blocks]

    def get(split):
        p, bs, y = load_feats(spec, split)
        x = np.concatenate([(b - m) / s for b, (m, s) in zip(bs, stats)], axis=1)
        return p, np.column_stack((x, np.ones(len(x)))), y
    return get


def tune(s2, train, val):
    """同組員的 s2.tune（val Macro-F1 最高、同分取較小 C），但 L-BFGS 沒收斂的 C 直接跳過並記錄。"""
    results, skipped = [], []
    for c in C_GRID:
        try:
            w, _ = s2.fit(train[1], train[2], c)
        except RuntimeError:
            skipped.append(c)
            continue
        results.append((s2.score(val[2], (val[1] @ w).argmax(1))["macro_f1"], -c, c, w))
    f1, _, c, w = max(results, key=lambda t: (t[0], t[1]))
    return {"C": c, "macro_f1": f1}, w, skipped


def run_linear(spec, budgets=BUDGETS):
    import run_aptos_lp_stage2 as s2
    get = standardize(spec)
    full, val = get("aptos_train_f1_s42"), get("aptos_val")
    tests = {k: get(v) for k, v in TESTS.items()}
    pos = {p: i for i, p in enumerate(full[0])}
    res = {}
    for b in budgets:
        for seed in SEEDS if b < 100 else (42,):     # 100% 三個 seed 是同一份資料，L-BFGS 結果相同
            idx = [pos[p] for p in pd.read_csv(SPLITS / f"aptos_train_f{b / 100:g}_s{seed}.csv")["path"]]
            sub = tuple(a[idx] for a in full)
            best, w, skipped = tune(s2, sub, val)
            r = {"aptos_val": s2.score(val[2], (val[1] @ w).argmax(1)),
                 **{k: s2.score(t[2], (t[1] @ w).argmax(1)) for k, t in tests.items()}}
            res[f"{b}_s{seed}"] = {"n": len(idx), "C": best["C"], "C_skipped": skipped, **r}
        print(f"  {spec:28s} {b:3d}%: " + " ".join(
            f"{d} {np.mean([v[d]['macro_f1'] for k, v in res.items() if k.startswith(f'{b}_')]):.3f}"
            for d in ("aptos_val", "aptos_test", "idrid", "ddr")), flush=True)
    return res


def val_score(res):
    """選擇規則：10%（3 seed 平均）與 100% 的 APTOS val Macro-F1 平均。"""
    ten = np.mean([v["aptos_val"]["macro_f1"] for k, v in res.items() if k.startswith("10_")])
    return (ten + res["100_s42"]["aptos_val"]["macro_f1"]) / 2


def stage_linear():
    out = Path("results/clip_linear.json")
    allres = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}

    def run(spec):
        if spec not in allres:
            allres[spec] = run_linear(spec)
            out.write_text(json.dumps(allres, indent=1), encoding="utf-8")
        return allres[spec]

    run("retfound")
    chosen = {}
    for m in ("clip_b16", "clip_l14", "flair", "retclip"):
        scores = {k: val_score(run(f"{m}:{k}")) for k in ("pre", "proj")}
        chosen[m] = max(scores, key=scores.get)
        print(f"{m}: val pre {scores['pre']:.3f} / proj {scores['proj']:.3f} → 選 {chosen[m]}", flush=True)
    # 合併：RETFound-Green + 各 CLIP（用上面依 val 選出的特徵種類）
    for m in ("clip_b16", "clip_l14", "flair", "retclip"):
        run(f"retfound+{m}:{chosen[m]}")
    Path("results/clip_linear_chosen.json").write_text(json.dumps(chosen, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- zero-shot
RETCLIP_NAMES = ["无糖尿病视网膜病变", "轻度非增殖性糖尿病视网膜病变", "中度非增殖性糖尿病视网膜病变",
                 "重度非增殖性糖尿病视网膜病变", "增殖性糖尿病视网膜病变"]
RETCLIP_TEMPLATES = ["{}", "眼底彩照示{}", "诊断：{}", "{}眼底改变"]


def prompts_for(model_name):
    """每一級多個描述取平均 text embedding。CLIP 用通用描述；FLAIR 用它官方 dictionary 的專家描述；
    RET-CLIP 以中文診斷報告訓練，用簡體中文的國際分級名稱。"""
    if model_name == "retclip":
        return [[t.format(n) for t in RETCLIP_TEMPLATES] for n in RETCLIP_NAMES]
    base = [f"{g} diabetic retinopathy" for g in GRADES]
    if model_name == "flair":
        from flair.modeling.dictionary import definitions
        caption = "A fundus photograph of [CLS]"
        out = []
        for c in base:
            ds = list(dict.fromkeys(definitions.get(c, []) + [c]))
            out.append([caption.replace("[CLS]", d) for d in ds])
        return out
    templates = ["a fundus photograph of {}.", "a retinal image with {}.", "a fundus image showing {}.",
                 "a photo of a retina with {}."]
    names = ["no diabetic retinopathy", "mild diabetic retinopathy", "moderate diabetic retinopathy",
             "severe diabetic retinopathy", "proliferative diabetic retinopathy"]
    return [[t.format(n) for t in templates] for n in names]


def class_text(model, prompts):
    """每一級的多個描述各自 L2 正規化後平均，再正規化。"""
    txt = []
    for ps in prompts:
        e = F.normalize(model.text(ps), dim=-1).mean(0)
        txt.append(F.normalize(e, dim=0))
    return torch.stack(txt).cpu().numpy()


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def stage_zeroshot(names):
    import run_aptos_lp_stage2 as s2
    out = Path("results/clip_zeroshot.json")
    res = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    for name in names:
        model = MODELS[name]()
        if name == "retclip":   # 左右眼兩條文字投影
            ps = prompts_for(name)
            tl = np.stack([unit(model.text(p)[0].cpu().numpy()).mean(0) for p in ps])
            tr = np.stack([unit(model.text(p)[1].cpu().numpy()).mean(0) for p in ps])
            tl, tr = unit(tl), unit(tr)
        else:
            txt = class_text(model, prompts_for(name))
        res[name] = {}
        for d, split in {"aptos_val": "aptos_val", **TESTS}.items():
            z = np.load(FEAT / name / f"{split}.npz")
            if name == "retclip":
                il, ir = (unit(t.cpu().numpy()) for t in model.mono(z["proj"]))
                pred = ((il @ tl.T + ir @ tr.T) / 2).argmax(1)
            else:
                pred = (unit(z["proj"]) @ txt.T).argmax(1)
            sc = s2.score(z["label"], pred)
            sc["pred_dist"] = np.bincount(pred, minlength=5).tolist()
            res[name][d] = sc
        print(f"{name}: " + " ".join(f"{d} F1 {v['macro_f1']:.3f} acc {v['accuracy']:.3f}"
                                     for d, v in res[name].items()), flush=True)
        print(f"  預測分布（APTOS test）: {res[name]['aptos_test']['pred_dist']}")
        del model
        torch.cuda.empty_cache()
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("features", "linear", "zeroshot"), required=True)
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    a = ap.parse_args()
    {"features": lambda: stage_features(a.models), "linear": stage_linear, "zeroshot": lambda: stage_zeroshot(a.models)}[a.stage]()
