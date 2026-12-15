"""Stage 6.7 threshold and checkpoint-weight rules."""

import numpy as np


THRESHOLDS = (0.50, 0.48, 0.46, 0.44, 0.42)


def _inputs(raw, base):
    raw = np.asarray(raw, dtype=np.float64)
    base = np.asarray(base, dtype=np.float64)
    if base.ndim != 2 or base.shape[1] != 5 or raw.shape != (len(base), 5, 5):
        raise ValueError("Expected raw (n, 5, 5) and base (n, 5)")
    for probabilities in (raw, base):
        if not np.isfinite(probabilities).all() or (probabilities < 0).any():
            raise ValueError("Probabilities must be finite and nonnegative")
        if not np.allclose(probabilities.sum(-1), 1, atol=1e-6, rtol=0):
            raise ValueError('Probability sum')
    if np.any(base[:, 2:4].sum(1) == 0):
        raise ValueError('Undefined T5 score')
    return raw, base


def _ratio(p, fill):
    denominator = p[..., 2] + p[..., 3]
    return np.divide(
        p[..., 3], denominator,
        out=np.full_like(denominator, fill), where=denominator > 0,
    )


def _baseline(base):
    ranks = np.argsort(-base, axis=1, kind="stable")
    s = _ratio(base, np.nan)
    pair = (ranks[:, :2].min(axis=1) == 2) & (ranks[:, :2].max(axis=1) == 3)
    mask = pair & (s >= THRESHOLDS[-1]) & (s <= 0.58)
    return ranks[:, 0], mask, s


def _predict(baseline, mask, q, tau):
    result = baseline.copy()
    result[mask] = np.where(q[mask] > tau, 3, 2)
    return result


def fit(raw, y, base):
    """Fit one threshold and five checkpoint weights on training OOF rows."""
    raw, base = _inputs(raw, base)
    y = np.asarray(y)
    if y.shape != (len(base),) or not np.isin(y, np.arange(5)).all():
        raise ValueError("Expected one grade in 0..4 per row")
    if not {2, 3}.issubset(set(y)):
        raise ValueError('Missing calibration class')
    baseline, mask, s = _baseline(base)
    class2 = y == 2
    class3 = y == 3
    n2 = int(class2.sum())
    n3 = int(class3.sum())
    baseline_correct = int((baseline == y).sum())
    baseline_2 = int((baseline[class2] == 2).sum())

    grid = []
    for tau in THRESHOLDS:
        pred = _predict(baseline, mask, s, tau)
        correct = int((pred == y).sum())
        correct_2 = int((pred[class2] == 2).sum())
        correct_3 = int((pred[class3] == 3).sum())
        feasible = (
            100 * (baseline_correct - correct) <= len(y)
            and 100 * (baseline_2 - correct_2) <= n2
        )
        grid.append({
            "tau": tau,
            "correct": correct,
            "dr2_correct": correct_2,
            "dr3_correct": correct_3,
            "accuracy": correct / len(y) if len(y) else None,
            "dr2_recall": correct_2 / n2 if n2 else None,
            "dr3_recall": correct_3 / n3 if n3 else None,
            "feasible": feasible,
        })
    best = max(
        (row for row in grid if row["feasible"]),
        key=lambda row: (row["dr3_correct"], row["correct"], row["tau"]),
    )

    reliability = [None] * 5
    weights = np.full(5, 0.2)
    fallback = "missing_class"
    if n2 and n3:
        predicts_3 = raw[..., 3] > raw[..., 2]
        scores = ((~predicts_3[class2]).mean(axis=0)
                  + predicts_3[class3].mean(axis=0)) / 2
        reliability = scores.tolist()
        fallback = "zero_reliability"
        if scores.sum() > 0:
            weights = scores / scores.sum()
            fallback = None
    zero_pairs = ((raw[..., 2] == 0) & (raw[..., 3] == 0)).sum(axis=0)
    return {
        "tau": best["tau"], "weights": weights.tolist(), "R": reliability,
        "grid": grid, "fallback": fallback, "zero_pairs": zero_pairs.tolist(),
    }


def apply(raw, base, params):
    """Apply fitted rules with the same T5 candidate mask for every rule."""
    raw, base = _inputs(raw, base)
    baseline, mask, s = _baseline(base)
    weights = np.asarray(params["weights"], dtype=np.float64)
    r = _ratio(raw, 0.5)
    centered = r - 0.5
    q2 = 0.5 + centered.mean(axis=1)
    q3 = 0.5 + centered @ weights
    q4 = 0.5 + centered @ np.roll(weights, 1)
    result = {
        "mask": mask, "s": s, "q2": q2, "q3": q3, "q4": q4,
        "Bstar": _predict(baseline, mask, s, params["tau"]),
    }
    for i, tau in enumerate(THRESHOLDS):
        result[f"B{i}"] = _predict(baseline, mask, s, tau)
    for i, q in enumerate((q2, q3, q4), start=2):
        result[f"F{i}"] = _predict(baseline, mask, q, 0.5)
    return result


def tests():
    """Exercise candidate bounds, strict ties, rotation, and fallback."""
    base = np.zeros((7, 5))
    base[:5, 3] = [0.42, 0.50, 0.58, 0.41, 0.59]
    base[:5, 2] = 1 - base[:5, 3]
    base[5, :4] = [0.34, 0, 0.33, 0.33]
    base[6, 4] = 1
    raw = np.repeat(base[:, None, :], 5, axis=1)
    base[6] = [0, 0, .1, 0, .9]
    y = np.array([3, 3, 3, 2, 3, 0, 4])
    params = fit(raw, y, base)
    result = apply(raw, base, params)
    np.testing.assert_array_equal(result["mask"], [1, 1, 1, 0, 0, 0, 0])
    np.testing.assert_array_equal(result["B0"], base.argmax(axis=1))
    assert len(params["grid"]) == 5 and params["tau"] == 0.48
    assert result["B4"][0] == 2 and result["Bstar"][1] == 3
    np.testing.assert_array_equal(result["F2"], result["F3"])
    np.testing.assert_array_equal(result["F3"], result["F4"])
    assert result["F3"][1] == 2 and result["q3"][6] == 0.5

    raw.fill(0)
    raw[:, :, 2:4] = [0.6, 0.4]
    raw[:, 0, 2:4] = [0.1, 0.9]
    result = apply(raw, base, {"tau": 0.5, "weights": [1, 0, 0, 0, 0]})
    assert result["F3"][1] == 3 and result["F4"][1] == 2

    raw[y == 2, :, 2:4] = [0.4, 0.6]
    raw[y == 3, :, 2:4] = [0.6, 0.4]
    params = fit(raw, y, base)
    assert params["fallback"] == "zero_reliability"
    assert params["weights"] == [0.2] * 5
    with np.testing.assert_raises(ValueError):
        fit(raw, np.full(len(base), 3), base)
