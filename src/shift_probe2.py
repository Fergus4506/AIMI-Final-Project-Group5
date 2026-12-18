"""資料集差異的第二輪分析（接續 src/shift_probe.py），只用存好的 pt3 權重，不重訓。

用法：python -m src.shift_probe2 [--run_dir runs/2026-12-17_shift] [--out results/shift_probe2]

D. 不用標籤的先驗校正：只用目標影像（add200 的 200 張，不看標籤）估計目標資料集的類別比例 π_t，
   再把輸出改成 logit + log(π_t / π_s)。π_s = 該 run 的 APTOS 訓練集比例。
   先用 APTOS val 做 temperature scaling（模型過度自信時 EM 會失真）。
   估計方法：EM（Saerens 2002）、BBSE（Lipton 2018，用 APTOS val 的混淆矩陣）；
   另做 oracle（直接用 add200 的真實比例）當「純類別比例校正」的上限。
E. 分級界線：
   - 每個切點（≥1、≥2、≥3、≥4）的 AUC，分數為期望等級 Σ k·p_k。AUC 不受門檻影響：
     若目標資料集 AUC 與 APTOS 相近、Macro-F1 卻低很多 → 是門檻位置跑掉；AUC 也低 → 特徵分不開。
   - 二分類「需轉診」（≥2）：F1、balanced accuracy，與 5 類差距比較。
   - 錯誤裡有多少是相鄰等級（|預測−真實|=1）。
   - 目標資料集內 5-fold 的各切點 AUC 上限（pt3 特徵，抽成 455 張）。
F. 標籤數：從 add200 抽 n = 10 / 20 / 50 / 100 / 200 張有標籤影像，比較「只調 5 個偏移量」與
   「凍結特徵重學線性頭（APTOS 訓練集 + n 張）」，n 小時抽多次取平均。n=0 用 D 的 EM 結果。
"""
import argparse
import glob
import os

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from .evaluate import compute_metrics
from .model import SSUGClassifier
from .shift_probe import SD, TARGETS, CS, extract, fit_bias, head_refit, short, strat_sub
from .utils import get_device, load_yaml, save_json

NS = (10, 20, 50, 100, 200)
DRAWS = {10: 5, 20: 5, 50: 5, 100: 3, 200: 1}
CUTS = (1, 2, 3, 4)


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_temp(logits, y):
    L, Y = torch.tensor(logits), torch.tensor(y)
    lt = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([lt], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(L / lt.exp(), Y)
        loss.backward()
        return loss
    opt.step(closure)
    return float(lt.exp())


def fit_bcts(logits, y):
    """Bias-corrected temperature scaling（Alexandari 2020）：logit / T + b，EM 前的建議校正。"""
    L, Y = torch.tensor(logits), torch.tensor(y)
    lt = torch.zeros(1, requires_grad=True)
    b = torch.zeros(L.shape[1], requires_grad=True)
    opt = torch.optim.LBFGS([lt, b], max_iter=500, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(L / lt.exp() + b, Y)
        loss.backward()
        return loss
    opt.step(closure)
    return float(lt.exp()), b.detach().numpy()


def em_prior(p, pi_s, iters=200, tol=1e-6):
    """Saerens EM：p 為來源模型的機率（已校正），回傳目標類別比例估計。"""
    pi = pi_s.copy()
    for _ in range(iters):
        q = p * (pi / pi_s)
        q /= q.sum(1, keepdims=True)
        new = q.mean(0)
        if np.abs(new - pi).max() < tol:
            pi = new
            break
        pi = new
    return pi


def bbse_prior(pred_val, y_val, pred_tgt, pi_s):
    """BBSE：C[i,j] = P(pred=i, y=j)（APTOS val），q = 目標的預測分布；w = C^-1 q。"""
    C = np.zeros((5, 5))
    for a, b in zip(pred_val, y_val):
        C[a, b] += 1
    C /= len(y_val)
    q = np.bincount(pred_tgt, minlength=5) / len(pred_tgt)
    w = np.linalg.lstsq(C, q, rcond=None)[0]
    w = np.clip(w, 0, None)
    pi = w * pi_s
    return pi / pi.sum() if pi.sum() > 0 else pi_s.copy()


def adjust(logits, T, pi_t, pi_s, b=0.0):
    return logits / T + b + np.log(np.clip(pi_t, 1e-6, None) / pi_s)


def boundary(y, logits, T):
    """各切點 AUC（分數 = 期望等級）、需轉診二分類、相鄰錯誤比例。"""
    p = softmax(logits / T)
    score = p @ np.arange(5)
    pred = logits.argmax(1)
    out = {"auc": {}}
    for c in CUTS:
        yy = (y >= c).astype(int)
        out["auc"][c] = float(roc_auc_score(yy, score)) if 0 < yy.sum() < len(yy) else None
    yb, pb = (y >= 2).astype(int), (pred >= 2).astype(int)
    out["ref_f1"] = float(f1_score(yb, pb))
    out["ref_bacc"] = float(balanced_accuracy_score(yb, pb))
    err = pred != y
    out["err_rate"] = float(err.mean())
    out["adjacent_frac"] = float((np.abs(pred - y)[err] == 1).mean()) if err.any() else None
    out["mean_pred_grade_minus_true"] = float((pred - y).mean())
    return out


def cv_cut_auc(X, y, seed=0, k=5):
    """目標資料集內各切點的二分類 AUC 上限（每個外層 fold 內用 3-fold 依 AUC 選 C）。"""
    res = {}
    for c in CUTS:
        yy = (y >= c).astype(int)
        if yy.sum() < k * 2 or (1 - yy).sum() < k * 2:
            res[c] = None
            continue
        s = np.zeros(len(y))
        for tr, te in StratifiedKFold(k, shuffle=True, random_state=seed).split(X, yy):
            def score(C):
                ps = np.zeros(len(tr))
                for a, b in StratifiedKFold(3, shuffle=True, random_state=seed).split(X[tr], yy[tr]):
                    sc = StandardScaler().fit(X[tr][a])
                    clf = LogisticRegression(C=C, max_iter=3000).fit(sc.transform(X[tr][a]), yy[tr][a])
                    ps[b] = clf.decision_function(sc.transform(X[tr][b]))
                return roc_auc_score(yy[tr], ps)
            C = max(CS, key=score)
            sc = StandardScaler().fit(X[tr])
            s[te] = LogisticRegression(C=C, max_iter=3000).fit(sc.transform(X[tr]), yy[tr]).decision_function(
                sc.transform(X[te]))
        res[c] = float(roc_auc_score(yy, s))
    return res


def probe_run(run, size, device, out):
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

    ytr = D["aptos_train"][0]
    pi_s = np.bincount(ytr, minlength=5) / len(ytr)
    yv, lv, ev = D["aptos_val"]
    T = fit_temp(lv, yv)
    T2, b2 = fit_bcts(lv, yv)
    res["T"] = T
    res["bcts"] = {"T": T2, "b": b2.tolist()}
    res["pi_s"] = pi_s.tolist()

    # ---------- D. 不用標籤的先驗校正 ----------
    # 兩種校正：ts = 只有 temperature；bcts = temperature + 每類偏移（校正後的來源先驗仍視為 π_s）
    cals = {"": (T, 0.0), "_bcts": (T2, b2)}
    Dres = {}
    for t in TARGETS:
        ya, la, _ = D[f"{t}_add200"]
        yh, lh, _ = D[f"{t}_hold"]
        r = {"none": short(compute_metrics(yh, lh)), "true_pi": (np.bincount(yh, minlength=5) / len(yh)).tolist()}
        oracle = np.bincount(ya, minlength=5) / len(ya)
        bb = bbse_prior(lv.argmax(1), yv, la.argmax(1), pi_s)
        for suf, (Tc, bc) in cals.items():
            est = {"em": em_prior(softmax(la / Tc + bc), pi_s),
                   "em_hold": em_prior(softmax(lh / Tc + bc), pi_s),   # 直接用保留集本身（transductive）
                   "bbse": bb, "oracle": oracle, "cal_only": pi_s}
            for k, pi in est.items():
                r[k + suf] = {**short(compute_metrics(yh, adjust(lh, Tc, pi, pi_s, bc))), "pi": pi.tolist()}
        Dres[t] = r
    # APTOS test 上做同樣的 EM，確認無類別比例差異時不會傷害
    yt, lt_, _ = D["aptos_test"]
    Dres["aptos_test"] = {"none": short(compute_metrics(yt, lt_))}
    for suf, (Tc, bc) in cals.items():
        pi = em_prior(softmax(lt_ / Tc + bc), pi_s)
        Dres["aptos_test"]["em" + suf] = {**short(compute_metrics(yt, adjust(lt_, Tc, pi, pi_s, bc))), "pi": pi.tolist()}
    res["D"] = Dres

    # ---------- E. 分級界線 ----------
    E = {"aptos_test": boundary(D["aptos_test"][0], D["aptos_test"][1], T)}
    for t in TARGETS:
        E[t] = boundary(D[f"{t}_hold"][0], D[f"{t}_hold"][1], T)
    ceil = {}
    Xa, ya_ = D["aptos_test"][2], D["aptos_test"][0]
    i = strat_sub(ya_, 455, 0)
    ceil["aptos_test"] = cv_cut_auc(Xa[i], ya_[i])
    for t in TARGETS:
        X = np.concatenate([D[f"{t}_add200"][2], D[f"{t}_hold"][2]])
        y = np.concatenate([D[f"{t}_add200"][0], D[f"{t}_hold"][0]])
        i = strat_sub(y, 455, 0) if len(y) > 455 else np.arange(len(y))
        ceil[t] = cv_cut_auc(X[i], y[i])
    E["ceiling_auc"] = ceil
    res["E"] = E

    # ---------- F. 標籤數 ----------
    Fres = {}
    Xtr = D["aptos_train"][2]
    for t in TARGETS:
        ya, la, ea = D[f"{t}_add200"]
        yh, lh, eh = D[f"{t}_hold"]
        Fres[t] = {}
        for n in NS:
            rows = []
            for d in range(DRAWS[n]):
                idx = np.arange(len(ya)) if n == len(ya) else np.random.default_rng(1000 + d).choice(
                    len(ya), n, replace=False)
                b = fit_bias(la[idx], ya[idx])
                h, C = head_refit(np.concatenate([Xtr, ea[idx]]), np.concatenate([ytr, ya[idx]]), ev, yv)
                mb, mh = compute_metrics(yh, lh + b), compute_metrics(yh, h(eh))
                rows.append({"bias_f1": mb["macro_f1"], "bias_qwk": mb["qwk"],
                             "head_f1": mh["macro_f1"], "head_qwk": mh["qwk"], "C": C})
            Fres[t][n] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
            Fres[t][n]["draws"] = rows
            print(f"  F {t} n={n} bias {Fres[t][n]['bias_f1']:.3f} head {Fres[t][n]['head_f1']:.3f}", flush=True)
    res["F"] = Fres
    save_json(res, os.path.join(out, f"{res['run']}.json"))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", default="runs/2026-12-17_shift")
    ap.add_argument("--out", default="results/shift_probe2")
    ap.add_argument("--limit", type=int, default=0, help="只跑前幾個 run（測試用）")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = get_device()
    runs = sorted(d for d in glob.glob(os.path.join(args.run_dir, "*")) if os.path.exists(os.path.join(d, "best.pt")))
    if args.limit:
        runs = runs[:args.limit]
    print(f"{len(runs)} 個 run")
    size = load_yaml(os.path.join(runs[0], "config.yaml"))["data"]["img_size"]
    for r in runs:
        p = os.path.join(args.out, f"{os.path.basename(r)}.json")
        if os.path.exists(p):
            print("跳過（已完成）", r)
            continue
        print("==>", r, flush=True)
        probe_run(r, size, device, args.out)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
