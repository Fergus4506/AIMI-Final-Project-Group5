"""Post hoc D1 decision-region audit. No fitting, labels, or threshold changes."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def bounds(b):
    # q_j = sigmoid(score + b_j). Put z = exp(score + b_3).
    a, h = np.exp(b[[2, 1]] - b[3])
    denom = h*(a-2)+a
    assert h > a > 2 and denom > 0
    lower = (h-2*a+1)/denom  # P3 > P2 requires z > lower (ties go to 2).
    upper = (a-2)/a          # P3 >= P4 requires z <= upper.
    grid = np.geomspace(.0001, 100, 20001)
    q1, q2, q3 = [r*grid/(1+r*grid) for r in (h, a, 1)]
    np.testing.assert_array_equal((q2-q3) > (q1-q2), grid > lower)
    np.testing.assert_array_equal((q2-q3) >= q3, grid <= upper)
    return lower, upper


def main():
    assert Path(sys.prefix).resolve() == Path(".venv").resolve() and __debug__
    run = Path("artifacts/aptos_lp/stage6_3/run02")
    out = Path("reports/aptos_linear_probe/stage6_3/run02/shared_region.csv")
    seal = json.loads((run/"sealed.json").read_text(encoding="utf-8"))
    assert hashlib.sha256((run/"sealed.json").read_bytes()).hexdigest() == json.loads(
        (out.parent/"integrity.json").read_text(encoding="utf-8"))["seal"]
    rows = []
    for b in (10, 40):
        for seed in (17, 42, 2026):
            folder = run/str(b)/str(seed)
            for p in (folder/"D1.npz", folder/"scores.npz"):
                assert hashlib.sha256(p.read_bytes()).hexdigest() == seal[str(p)]
            with np.load(folder/"D1.npz") as model, np.load(folder/"scores.npz") as scores:
                low, high = bounds(model["5"][-4:])
                hits = int((scores["D1"].argmax(1) == 3).sum())
                if low >= high:
                    assert hits == 0
                rows.append(dict(budget=b, seed=seed, z_min_exclusive_vs_DR2=low,
                                 z_max_inclusive_vs_DR4=high, empty_region=low >= high,
                                 validation_predictions_DR3=hits))
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Empty DR3 regions:", sum(r["empty_region"] for r in rows), "/", len(rows))


if __name__ == "__main__":
    main()
