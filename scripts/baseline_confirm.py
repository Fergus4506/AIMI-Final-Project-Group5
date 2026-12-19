"""組員 L-BFGS 分類頭在驗證 seed 的 10% 子集上補算，並與 pt3 / CORN 配對比較。"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "member_scripts"))
import run_aptos_lp_stage2 as s2

OLD, NEW = (17, 42, 2026), (101, 102, 103, 104, 105)
DS = ("aptos_val", "aptos_test", "idrid", "ddr")


def load(n):
    z = np.load(f"data/features_member/{n}.npz")
    x = z["features"].astype(np.float64)
    return z["path"], np.column_stack((x, np.ones(len(x)))), z["label"]


full, val = load("aptos_train_f1_s42"), load("aptos_val")
tests = {"aptos_val": val, "aptos_test": load("aptos_test"), "idrid": load("idrid_test"), "ddr": load("ddr_test")}
pos = {p: i for i, p in enumerate(full[0])}


def fit(s):
    idx = [pos[p] for p in pd.read_csv(f"data/splits_member/aptos_train_f0.1_s{s}.csv")["path"]]
    best, w, _ = s2.tune(tuple(a[idx] for a in full), val, [0.01, 0.1, 1, 10])
    return {"C": best["C"], **{n: s2.score(t[2], (t[1] @ w).argmax(1)) for n, t in tests.items()}}


ref = json.loads(Path("results/member_linear_lbfgs.json").read_text(encoding="utf-8"))
assert abs(fit(17)["idrid"]["macro_f1"] - ref["10_s17"]["idrid"]["macro_f1"]) < 1e-6
dst = Path("results/member_linear_lbfgs_confirm.json")
new = {f"10_s{s}": fit(s) for s in NEW}
dst.write_text(json.dumps(new, indent=2), encoding="utf-8")
ref.update(new)


def met(cm):
    c = np.array(cm, float)
    n, i = c.sum(), np.arange(5)
    w = (i[:, None] - i) ** 2
    e = np.outer(c.sum(1), c.sum(0)) / n
    f = 2 * np.diag(c) / np.maximum(c.sum(0) + c.sum(1), 1)
    return f.mean(), 1 - (w * c).sum() / (w * e).sum(), c[3, 3] / c[3].sum()


def run(v, f, s):
    g = "2026-12-12_member" if s in OLD else "2026-12-14_member_confirm"
    return json.loads(Path(f"runs/{g}/retfound_green_{v}_f{f}_s{s}/metrics.json").read_text(encoding="utf-8"))["results"]


for b, f in ((10, "0.1"), (100, "1")):
    for v in ("pt3", "pt3_corn"):
        for d in DS:
            y = np.array([met(ref[f"10_s{s}" if b == 10 else "100_s42"][d]["confusion_matrix"]) for s in OLD + NEW])
            r = [run(v, f, s)[d] for s in OLD + NEW]
            x = np.array([met(q["confusion_matrix"]) for q in r])
            assert np.allclose(x[:, 0], [q["macro_f1"] for q in r], atol=1e-4) and np.allclose(x[:, 1], [q["qwk"] for q in r], atol=1e-4)
            print(b, v, d, " | ".join(f"{n} {y[:, k].mean():.3f}->{x[:, k].mean():.3f} ({(x-y)[:, k].mean():+.3f}, {((x-y)[:, k] > 0).sum()}/8, p={ttest_rel(x[:, k], y[:, k]).pvalue:.4f})"
                                      for k, n in enumerate(("F1", "QWK", "rec3"))))
