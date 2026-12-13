import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "artifacts/aptos_lp/stage6_1/run01"
OUT = ROOT / "reports/aptos_linear_probe/stage6_2/run01/independent.json"


def summarize(y, probs):
    pred = probs.argmax(axis=1)
    cm = np.zeros((5, 5), dtype=int)
    np.add.at(cm, (y, pred), 1)
    recalls = np.divide(cm.diagonal(), cm.sum(axis=1), out=np.zeros(5), where=cm.sum(axis=1) != 0)
    f1 = np.divide(2 * cm.diagonal(), cm.sum(axis=0) + cm.sum(axis=1), out=np.zeros(5), where=(cm.sum(axis=0) + cm.sum(axis=1)) != 0)
    return pred, {
        "n": int(y.size), "accuracy": float(np.mean(pred == y)),
        "macro_f1": float(f1.mean()), "macro_recall": float(recalls.mean()),
        "class_counts": [int(x) for x in cm.sum(axis=1)],
        "correct_counts": [int(x) for x in cm.diagonal()],
        "recalls": [float(x) for x in recalls], "confusion": cm.tolist(),
    }

runs = []
for pct in ("10", "40"):
    for seed in ("17", "42", "2026"):
        path = SRC / pct / seed / "base.npz"
        with np.load(path, allow_pickle=False) as z:
            required = {"ids", "y", "folds", "C0", "C2", "C2-G"}
            if not required.issubset(z.files):
                raise ValueError(f"{path}: missing {sorted(required - set(z.files))}")
            y, folds = z["y"].astype(int), z["folds"].astype(int)
            c0, c2, c2g = z["C0"], z["C2"], z["C2-G"]
        if y.ndim != 1 or c0.shape != (len(y), 5) or c2.shape != c0.shape or c2g.shape != c0.shape or folds.shape != y.shape:
            raise ValueError(f"{path}: invalid OOF array shapes")
        if not np.isin(y, np.arange(5)).all() or not np.isfinite(np.concatenate([c0.ravel(), c2.ravel(), c2g.ravel()])).all():
            raise ValueError(f"{path}: invalid labels/probabilities")
        hard_l = c2.argmax(axis=1)
        hard_g = c2g.argmax(axis=1)
        c0_pred = c0.argmax(axis=1)
        c0_wrong = c0_pred != y
        c0_right = ~c0_wrong
        branch_counts = [
            int((c0_wrong & (hard_l == y) & (hard_g != y)).sum()),
            int((c0_wrong & (hard_g == y) & (hard_l != y)).sum()),
            int((c0_wrong & (hard_l == y) & (hard_g == y)).sum()),
            int((c0_right & (hard_l != y) & (hard_g == y)).sum()),
            int((c0_right & (hard_g != y) & (hard_l == y)).sum()),
        ]
        variants = {"C0": c0, "C3": (c0 + c2) / 2, "C3-G": (c0 + c2g) / 2}
        sm = {name: summarize(y, p) for name, p in variants.items()}
        p0 = sm["C0"][0]
        details = {}
        for name in ("C3", "C3-G"):
            pred, metrics = sm[name]
            d2to3 = (y == 2) & (pred == 3)
            d3to2 = (y == 3) & (pred == 2)
            rescue = (p0 != y) & (pred == y)
            new_error = (p0 == y) & (pred != y)
            details[name] = {**metrics,
                "dr2_to_3": int(d2to3.sum()), "dr3_to_2": int(d3to2.sum()),
                "rescues_vs_C0": int(rescue.sum()), "errors_vs_C0": int(new_error.sum()),
                "changed_correct_to_wrong": int(new_error.sum()),
                "changed_wrong_to_correct": int(rescue.sum()),
                "same_error_changed_prediction": int(((p0 != y) & (pred != y) & (p0 != pred)).sum()),
            }
        runs.append({"label_fraction": int(pct), "seed": int(seed),
            "n": int(len(y)), "fold_counts": {str(int(f)): int((folds == f).sum()) for f in np.unique(folds)},
            "class_counts": [int((y == c).sum()) for c in range(5)],
            "branch_counts": branch_counts,
            "complementary_counts": {"correct_C0": int((p0 == y).sum()),
                "wrong_C0": int((p0 != y).sum()),
                "C3_rescues": details["C3"]["rescues_vs_C0"], "C3_errors": details["C3"]["errors_vs_C0"],
                "C3_G_rescues": details["C3-G"]["rescues_vs_C0"], "C3_G_errors": details["C3-G"]["errors_vs_C0"]},
            "metrics": {"C0": sm["C0"][1], "C3": details["C3"], "C3-G": details["C3-G"]}})
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps({"source":"artifacts/aptos_lp/stage6_1/run01/{10,40}/{17,42,2026}/base.npz", "scope":"OOF only; y/folds/C0/C2/C2-G only; no val/test keys or data", "runs":runs}, indent=2) + "\n", encoding="utf-8")
print(OUT)
