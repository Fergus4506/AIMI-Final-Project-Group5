"""Independent numerical checks for Stage 6.7 calibration and the 40% G2 gate."""

from fractions import Fraction

import numpy as np


_THRESHOLDS = (0.50, 0.48, 0.46, 0.44, 0.42)


def _base_rows(probabilities):
    current, eligible, scores = [], [], []
    for row in probabilities:
        ranked = sorted(range(5), key=lambda grade: (-row[grade], grade))
        total = row[2] + row[3]
        if total == 0:
            raise ValueError("T5 DR 2 and DR 3 probability sum is zero")
        score = row[3] / total
        current.append(ranked[0])
        eligible.append(set(ranked[:2]) == {2, 3} and 0.42 <= score <= 0.58)
        scores.append(score)
    return np.asarray(current), np.asarray(eligible, dtype=bool), np.asarray(scores)


def _decide(current, eligible, scores, threshold):
    out = current.copy()
    out[eligible] = np.where(scores[eligible] > threshold, 3, 2)
    return out


def check(inner, y, trainbase, raw, base, params, result):
    """Raise on an inconsistent estimate or application and return True otherwise."""
    y = np.asarray(y)
    train_current, train_eligible, train_scores = _base_rows(trainbase)
    train_dr2 = y == 2
    train_dr3 = y == 3
    count2, count3 = int(train_dr2.sum()), int(train_dr3.sum())
    if min(count2, count3) == 0:
        raise ValueError("Calibration requires both DR 2 and DR 3")

    correct_base = np.count_nonzero(train_current == y)
    dr2_base = np.count_nonzero(train_current[train_dr2] == 2)
    feasible = []
    for threshold in _THRESHOLDS:
        labels = _decide(train_current, train_eligible, train_scores, threshold)
        correct = np.count_nonzero(labels == y)
        dr2 = np.count_nonzero(labels[train_dr2] == 2)
        if 100 * (correct_base - correct) <= len(y) and 100 * (dr2_base - dr2) <= count2:
            feasible.append((np.count_nonzero(labels[train_dr3] == 3), correct, threshold))
    tau = max(feasible)[2]

    reliability = []
    for epoch in range(5):
        binary = np.asarray(inner)[:, epoch, 3] > np.asarray(inner)[:, epoch, 2]
        reliability.append(((~binary[train_dr2]).sum() / count2 + binary[train_dr3].sum() / count3) / 2)
    reliability = np.asarray(reliability)
    weights = reliability / reliability.sum() if reliability.any() else np.full(5, 0.2)
    np.testing.assert_equal(params["tau"], tau, err_msg="tau")
    np.testing.assert_allclose(params["R"], reliability, atol=1e-6, rtol=0, err_msg="R")
    np.testing.assert_allclose(params["weights"], weights, atol=1e-6, rtol=0, err_msg="weights")

    current, eligible, scores = _base_rows(base)
    np.testing.assert_array_equal(result["mask"], eligible, err_msg="mask")
    np.testing.assert_allclose(result["s"], scores, atol=1e-6, rtol=0, err_msg="s")
    for index, threshold in enumerate(_THRESHOLDS):
        key = f"B{index}"
        np.testing.assert_array_equal(result[key], _decide(current, eligible, scores, threshold), err_msg=key)
    np.testing.assert_array_equal(result["Bstar"], _decide(current, eligible, scores, tau), err_msg="Bstar")

    p2, p3 = np.asarray(raw)[:, :, 2], np.asarray(raw)[:, :, 3]
    total = p2 + p3
    ratio = np.divide(p3, total, out=np.full_like(p3, 0.5), where=total != 0)
    for number, scores in (
        (2, ratio.mean(axis=1)),
        (3, (ratio * weights).sum(axis=1)),
        (4, (ratio * np.roll(weights, 1)).sum(axis=1)),
    ):
        np.testing.assert_allclose(result[f"q{number}"], scores, atol=1e-6, rtol=0, err_msg=f"q{number}")
        np.testing.assert_array_equal(
            result[f"F{number}"], _decide(current, eligible, scores, 0.50), err_msg=f"F{number}"
        )
    return True


def _classification_counts(labels, predictions):
    confusion = np.zeros((5, 5), dtype=np.int64)
    np.add.at(confusion, (labels, predictions), 1)
    return confusion


def _macro_f1(confusion):
    totals = confusion.sum(axis=0) + confusion.sum(axis=1)
    return sum(
        (Fraction(2 * int(hits), int(total)) for hits, total in zip(confusion.diagonal(), totals) if total),
        Fraction(0),
    ) / 5


def verify_gate(ylist, ref_list, pred_list):
    """Independently evaluate every 40% G2 candidate threshold across three seeds."""
    if not len(ylist) == len(ref_list) == len(pred_list) == 3:
        raise ValueError("G2 requires three seeds")
    baseline, candidate = [], []
    for labels, before, after in zip(ylist, ref_list, pred_list):
        labels, before, after = map(np.asarray, (labels, before, after))
        if labels.ndim != 1 or labels.shape != before.shape or labels.shape != after.shape:
            raise ValueError("G2 requires aligned one-dimensional labels and predictions")
        for values in (labels, before, after):
            if not np.issubdtype(values.dtype, np.integer) or np.any((values < 0) | (values > 4)):
                raise ValueError("G2 requires integer grades in the range 0 to 4")
        baseline.append(_classification_counts(labels, before))
        candidate.append(_classification_counts(labels, after))

    seed_dr3_delta = np.asarray([new[3, 3] - old[3, 3] for old, new in zip(baseline, candidate)])
    before, after = np.sum(baseline, axis=0), np.sum(candidate, axis=0)
    precision_before = Fraction(int(before[3, 3]), int(before[:, 3].sum()) or 1)
    precision_after = Fraction(int(after[3, 3]), int(after[:, 3].sum()) or 1)
    cross_grade = np.abs(np.arange(5)[:, None] - np.arange(5)) >= 2
    return bool(
        after[3, 3] >= max(62, before[3, 3] + 7)
        and np.count_nonzero(seed_dr3_delta > 0) >= 2
        and seed_dr3_delta.min() >= -1
        and after.trace() >= max(2345, before.trace() - 13)
        and after[2, 2] >= max(587, before[2, 2] - 6)
        and sum(map(_macro_f1, candidate)) >= sum(map(_macro_f1, baseline))
        and precision_after >= precision_before - Fraction(1, 20)
        and all(np.all(matrix.diagonal() > 0) for matrix in candidate)
        and after[cross_grade].sum() <= before[cross_grade].sum()
    )
