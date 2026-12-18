"""資料集差異來源分析：RETFound-Green（pt3）換到 IDRiD、DDR 後分數下降，主要原因是哪一種？

前置：python -m src.run_all --grid configs/member_shift.yaml（重跑 pt3 並保留 best.pt）
用法：python -m src.shift_probe [--run_dir runs/2026-12-17_shift] [--out results/shift_probe]

三個分析都不重訓 backbone，只用存好的 pt3 權重（與 RETFound-Green 原始預訓練權重）：

A. 門檻校正：模型全部凍結，用 N 張目標影像（idrid_add{N} / ddr_add{N} 的標籤）學 5 個 logit 偏移量，
   在保留測試集評估。另做「凍結 pt3 特徵、重學整個線性頭（APTOS 訓練集 + N 張目標影像）」。
   這兩個若能拿到實驗 1（加影像重訓）大部分的提升 → 特徵沒問題，是決策門檻 / 類別比例跑掉。
B. 目標資料集上限：凍結特徵，直接用目標資料集自己的標籤做分層 5-fold 線性分類（C 由內層 3-fold 依 Macro-F1 選）。
   同樣做在 APTOS test 上當參照；另外把每個資料集抽成相同張數（455，IDRiD 測試集大小）比較，排除樣本數差異。
   特徵用 pt3 微調後的與 RETFound-Green 原始的兩種。
C. 風格互換（測試時）：用 SME external 模式、γ=0，把影像每個半徑的 log 振幅平均與眼底平均顏色
   移到另一個資料集的平均值（相位不動）。APTOS test → IDRiD / DDR 風格，目標保留集 → APTOS 風格；
   並做「移到自己資料集的平均」當對照（扣掉變換本身的影響）。另外用特徵上的資料集分類器確認變換真的讓影像更像目標。
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from .data import FundusDataset
from .evaluate import compute_metrics
from .model import SSUGClassifier
from .sme import SME
from .utils import deep_update, get_device, load_yaml, save_json

SD = "data/splits_member"
TARGETS = ("idrid", "ddr")
NS = (50, 100, 200)
CS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]


def loader(csv, size, bs=64):
    return DataLoader(FundusDataset(csv, size, train=False), batch_size=bs, shuffle=False, num_workers=4,
                      pin_memory=True)


@torch.no_grad()
def extract(model, csv, size, device, sme=None):
    """回傳 (labels, logits, emb)。sme 不是 None 時，先把影像做風格變換。"""
    model.eval()
    ys, lg, em = [], [], []
    for x, mask, y in loader(csv, size):
        x, mask = x.to(device), mask.to(device)
        if sme is not None:
            x = sme(x, mask)
        with torch.autocast("cuda", enabled=device.type == "cuda"):
            out, emb = model(x)
        lg.append(out.float().cpu())
        em.append(emb.float().cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(lg).numpy(), torch.cat(em).numpy()


@torch.no_grad()
def style_sme(csv, size, device, max_n=None, seed=0):
    """用 csv 裡的影像（不用標籤）算頻譜統計量，回傳 γ=0 的 SME：把影像移到該資料集的平均風格。"""
    sme = SME(size, 3, 64, (0.0, 0.45), 0.99, (0.0, 0.0), 5, "external", False, dc="fundus").to(device)
    df = pd.read_csv(csv)
    if max_n and len(df) > max_n:
        df = df.sample(max_n, random_state=seed)
    radial, dcv = [], []
    for x, _, _ in loader(df, size):
        x = x.to(device).float()
        spec = torch.fft.fft2(x, norm="ortho")
        radial.append(sme.radial_mean(torch.log(spec.abs() + sme.eps)))
        dcv.append(sme.dc_value(x, spec))
    radial, dcv = torch.cat(radial), torch.cat(dcv)
    sme.mu1.copy_(radial.mean(0))
    sme.mu2.copy_((radial ** 2).mean(0))
    sme.dc_mu.copy_(dcv.mean(0))
    sme.dc_sd.copy_(dcv.std(0))
    sme.initialized.fill_(True)
    sme.frozen = True
    return sme.eval()


def fit_bias(logits, y, l2=1e-3):
    """只學 5 個 logit 偏移量（L-BFGS，CE + 小 L2）。"""
    L, Y = torch.tensor(logits), torch.tensor(y)
    b = torch.zeros(L.shape[1], requires_grad=True)
    opt = torch.optim.LBFGS([b], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(L + b, Y) + l2 * (b ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return b.detach().numpy()


def lr_fit(X, y, C):
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(C=C, max_iter=3000).fit(sc.transform(X), y)
    return lambda Z: clf.decision_function(sc.transform(Z))


def head_refit(Xtr, ytr, Xval, yval):
    """凍結特徵重學線性頭，C 依 APTOS val Macro-F1 選（同組員方法的規則）。"""
    best = max(CS, key=lambda C: compute_metrics(yval, lr_fit(Xtr, ytr, C)(Xval))["macro_f1"])
    return lr_fit(Xtr, ytr, best), best


def cv_ceiling(X, y, seed=0, k=5):
    """分層 k-fold；每個外層 fold 內再用 3-fold 依 Macro-F1 選 C。回傳外層合併預測的指標。"""
    pred = np.zeros((len(y), 5))
    for tr, te in StratifiedKFold(k, shuffle=True, random_state=seed).split(X, y):
        inner = StratifiedKFold(3, shuffle=True, random_state=seed)
        def score(C):
            p = np.zeros((len(tr), 5))
            for a, b in inner.split(X[tr], y[tr]):
                p[b] = lr_fit(X[tr][a], y[tr][a], C)(X[tr][b])
            return compute_metrics(y[tr], p)["macro_f1"]
        C = max(CS, key=score)
        pred[te] = lr_fit(X[tr], y[tr], C)(X[te])
    return compute_metrics(y, pred)


def strat_sub(y, n, seed):
    """依類別比例抽 n 張（每類至少 5 張，讓 5-fold 能分）。"""
    rng = np.random.default_rng(seed)
    idx = []
    for c in range(5):
        ci = np.where(y == c)[0]
        m = max(5, round(n * len(ci) / len(y)))
        idx += list(rng.choice(ci, min(m, len(ci)), replace=False))
    return np.array(sorted(idx))


def short(m):
    return {"macro_f1": m["macro_f1"], "qwk": m["qwk"], "accuracy": m["accuracy"],
            "recall": list(m["per_class_recall"].values()), "cm": m["confusion_matrix"]}


def probe_run(run, size, device, styles, out):
    cfg = load_yaml(os.path.join(run, "config.yaml"))
    model = SSUGClassifier(cfg).to(device)
    model.load_state_dict(torch.load(os.path.join(run, "best.pt"), map_location=device, weights_only=True))
    f, s = cfg["data"]["label_frac"], cfg["seed"]
    sets = {"aptos_train": f"{SD}/aptos_train_f{f:g}_s{s}.csv", "aptos_val": f"{SD}/aptos_val.csv",
            "aptos_test": f"{SD}/aptos_test.csv"}
    for t in TARGETS:
        sets[f"{t}_add200"] = f"{SD}/{t}_add200.csv"
        sets[f"{t}_hold"] = f"{SD}/{t}_hold_test.csv"
    D = {k: extract(model, v, size, device) for k, v in sets.items()}
    res = {"run": os.path.basename(run), "label_frac": f, "seed": s}

    # ---------- A. 門檻校正 / 重學線性頭 ----------
    A = {"pt3": {t: short(compute_metrics(D[f"{t}_hold"][0], D[f"{t}_hold"][1])) for t in TARGETS}}
    Xtr, ytr = D["aptos_train"][2], D["aptos_train"][0]
    head0, C0 = head_refit(Xtr, ytr, D["aptos_val"][2], D["aptos_val"][0])
    A["head_aptos"] = {t: short(compute_metrics(D[f"{t}_hold"][0], head0(D[f"{t}_hold"][2]))) for t in TARGETS}
    A["head_aptos"]["C"] = C0
    for t in TARGETS:
        ya, la, ea = D[f"{t}_add200"]
        yh, lh, eh = D[f"{t}_hold"]
        for n in NS:
            b = fit_bias(la[:n], ya[:n])
            A.setdefault(f"bias{n}", {})[t] = {**short(compute_metrics(yh, lh + b)), "bias": b.tolist()}
            h, C = head_refit(np.concatenate([Xtr, ea[:n]]), np.concatenate([ytr, ya[:n]]),
                              D["aptos_val"][2], D["aptos_val"][0])
            A.setdefault(f"head{n}", {})[t] = {**short(compute_metrics(yh, h(eh))), "C": C}
    res["A"] = A

    # ---------- B. 目標資料集上限（pt3 特徵） ----------
    full = {"aptos_test": (D["aptos_test"][2], D["aptos_test"][0])}
    for t in TARGETS:
        full[t] = (np.concatenate([D[f"{t}_add200"][2], D[f"{t}_hold"][2]]),
                   np.concatenate([D[f"{t}_add200"][0], D[f"{t}_hold"][0]]))
    res["B"] = ceiling(full)

    # ---------- C. 風格互換 ----------
    C = {}
    plan = [("aptos_test", "aptos"), ("aptos_test", "idrid"), ("aptos_test", "ddr"),
            ("idrid_hold", "idrid"), ("idrid_hold", "aptos"), ("ddr_hold", "ddr"), ("ddr_hold", "aptos")]
    # 資料集分類器（特徵上，APTOS val vs 目標 add200）：看變換後的影像有多少比例被判成目標資料集
    dom = {}
    for t in TARGETS:
        X = np.concatenate([D["aptos_val"][2], D[f"{t}_add200"][2]])
        y = np.r_[np.zeros(len(D["aptos_val"][2])), np.ones(len(D[f"{t}_add200"][2]))]
        sc = StandardScaler().fit(X)
        dom[t] = (sc, LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced").fit(sc.transform(X), y))
    for src, sty in plan:
        y, lg, em = extract(model, sets[src], size, device, styles[sty])
        y0, lg0, em0 = D[src]
        t = src.split("_")[0] if src != "aptos_test" else (sty if sty != "aptos" else None)
        entry = {"orig": short(compute_metrics(y0, lg0)), "styled": short(compute_metrics(y, lg)),
                 "pred_change": float((lg.argmax(1) != lg0.argmax(1)).mean())}
        if t:
            sc, clf = dom[t]
            entry["p_target_orig"] = float(clf.predict(sc.transform(em0)).mean())
            entry["p_target_styled"] = float(clf.predict(sc.transform(em)).mean())
        C[f"{src}->{sty}"] = entry
    res["C"] = C
    save_json(res, os.path.join(out, f"{res['run']}.json"))
    return res


def ceiling(full, n_sub=455, reps=3):
    """每個資料集：全部張數一次 + 抽成 n_sub 張重複 reps 次。"""
    out = {}
    for k, (X, y) in full.items():
        out[k] = {"n": int(len(y)), "full": short(cv_ceiling(X, y))}
        if len(y) > n_sub:
            subs = [cv_ceiling(X[i], y[i], seed=r) for r in range(reps) for i in [strat_sub(y, n_sub, r)]]
            out[k]["sub"] = {m: float(np.mean([d[m] for d in subs])) for m in ("macro_f1", "qwk", "accuracy")}
        else:
            out[k]["sub"] = {m: out[k]["full"][m] for m in ("macro_f1", "qwk", "accuracy")}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", default="runs/2026-12-17_shift")
    ap.add_argument("--out", default="results/shift_probe")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = get_device()
    runs = sorted(d for d in glob.glob(os.path.join(args.run_dir, "*")) if os.path.exists(os.path.join(d, "best.pt")))
    print(f"{len(runs)} 個 run")
    cfg0 = load_yaml(os.path.join(runs[0], "config.yaml"))
    size = cfg0["data"]["img_size"]

    # 風格統計量：APTOS 用完整訓練集抽 600 張；IDRiD、DDR 用 add200（和實驗 2 相同的 200 張）
    styles = {"aptos": style_sme(f"{SD}/aptos_train_f1_s17.csv", size, device, max_n=600),
              "idrid": style_sme(f"{SD}/idrid_add200.csv", size, device),
              "ddr": style_sme(f"{SD}/ddr_add200.csv", size, device)}

    # B 的參照：RETFound-Green 原始預訓練特徵（不微調，與 seed 無關，只算一次）
    pre_path = os.path.join(args.out, "pretrained_ceiling.json")
    if not os.path.exists(pre_path):
        pcfg = deep_update(cfg0, {"model": {"train_mode": "lp"}})
        pm = SSUGClassifier(pcfg).to(device)
        full = {"aptos_test": extract(pm, f"{SD}/aptos_test.csv", size, device)}
        for t in TARGETS:
            full[t] = extract(pm, f"{SD}/{t}_test.csv", size, device)
        save_json(ceiling({k: (v[2], v[0]) for k, v in full.items()}), pre_path)
        del pm
        torch.cuda.empty_cache()
        print("[B] 預訓練特徵上限完成")

    for r in runs:
        p = os.path.join(args.out, f"{os.path.basename(r)}.json")
        if os.path.exists(p):
            print("跳過（已完成）", r)
            continue
        print("==>", r, flush=True)
        probe_run(r, size, device, styles, args.out)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
