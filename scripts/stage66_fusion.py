"""Estimate and apply Stage 6.6 fusion to ordered epoch probabilities."""

import numpy as np


EPOCHS = (10, 20, 30, 50, 100)
METHODS = ("T0", "T1", "T2", "T3", "T4", "T5", "T6", "T7", "T2c", "T5c")
EPS = 1e-12
TOL = 1e-6
TEMPERATURES = (1.0, 0.5, 2.0)


def _check_probabilities(p):
    p = np.asarray(p, dtype=np.float64)
    if p.ndim != 3 or p.shape[1:] != (5, 5) or len(p) == 0:
        raise ValueError("expected nonempty N × 5 epochs × 5 classes")
    if not _valid_weights(p):
        raise ValueError("invalid probabilities")
    return p


def _valid_weights(values):
    return (
        np.all(np.isfinite(values))
        and np.all(values >= 0)
        and np.all(np.abs(values.sum(axis=-1) - 1) <= TOL)
    )


def _epoch_index(epoch):
    if isinstance(epoch, (bool, np.bool_)) or not isinstance(epoch, (int, np.integer)):
        raise ValueError("epoch must be an integer")
    return EPOCHS.index(int(epoch))


def _normalize(values):
    totals = values.sum(axis=-1, keepdims=True)
    if not np.all(np.isfinite(totals) & (totals > 0)):
        raise ValueError("invalid normalization denominator")
    return values / totals


def _softmax(values):
    return _normalize(np.exp(values - values.max(axis=-1, keepdims=True)))


def _mix(p, weights):
    return _normalize(np.einsum("ntc,ct->nc", p, weights))


def estimate(p, y, epoch):
    """Fit from one aligned, unique set of labeled training holdout rows."""
    p = _check_probabilities(p)
    _epoch_index(epoch)
    y = np.asarray(y)
    if y.shape != (len(p),) or y.dtype.kind not in "iu" or np.any((y < 0) | (y > 4)):
        raise ValueError("expected one integer class from 0 through 4 per row")
    y = y.astype(np.intp, copy=False)
    n = np.bincount(y, minlength=5)
    if np.any(n == 0):
        raise ValueError("estimation labels must include all five classes")

    predicted = p.argmax(axis=-1)
    confusion = np.stack([
        np.bincount(5 * y + column, minlength=25).reshape(5, 5)
        for column in predicted.T
    ])
    tp = np.diagonal(confusion, axis1=1, axis2=2)
    r = (2.0 * tp / (n + confusion.sum(axis=1))).T
    g = r.mean(axis=0)
    u = _softmax(g / 0.10)
    v = _softmax(r / 0.10)
    shrinkage = n / (n + len(p) / 5)
    w = (1 - shrinkage[:, None]) * u + shrinkage[:, None] * v
    t2 = _normalize(p.mean(axis=1))
    t5 = _mix(p, w)
    b = (t5.mean(axis=0) + EPS) / (t2.mean(axis=0) + EPS)

    log_p = np.log(np.maximum(p, EPS))
    rows = np.arange(len(p))[:, None]
    indices = np.arange(len(EPOCHS))
    losses = []
    for temperature in TEMPERATURES:
        calibrated = _softmax(log_p / temperature)
        true_probabilities = calibrated[rows, indices, y[:, None]]
        losses.append(-np.log(np.maximum(true_probabilities, EPS)).mean(axis=0))
    temperatures = np.asarray(TEMPERATURES)[np.argmin(losses, axis=0)]
    return {
        "epoch": int(epoch),
        "confusion": confusion.tolist(),
        "r": r.tolist(),
        "g": g.tolist(),
        "n": n.tolist(),
        "u": u.tolist(),
        "v": v.tolist(),
        "lambda": shrinkage.tolist(),
        "w": w.tolist(),
        "b": b.tolist(),
        "temperatures": temperatures.tolist(),
    }


def apply(p, params):
    """Return the ten Stage 6.6 probabilities without using target labels."""
    p = _check_probabilities(p)
    selected = _epoch_index(params["epoch"])
    u, v, w, b, temperatures = (
        np.asarray(params[key], dtype=np.float64)
        for key in ("u", "v", "w", "b", "temperatures")
    )
    if u.shape != (5,) or v.shape != (5, 5) or w.shape != (5, 5):
        raise ValueError("invalid fusion weight shapes")
    if not all(_valid_weights(weights) for weights in (u, v, w)):
        raise ValueError("invalid fusion weights")
    if b.shape != (5,) or not np.all(np.isfinite(b) & (b > 0)):
        raise ValueError("invalid class bias")
    if temperatures.shape != (5,) or not np.all(np.isin(temperatures, TEMPERATURES)):
        raise ValueError("invalid epoch temperatures")

    t2 = _normalize(p.mean(axis=1))
    calibrated = _softmax(np.log(np.maximum(p, EPS)) / temperatures[:, None])
    return {
        "T0": p[:, -1],
        "T1": p[:, selected],
        "T2": t2,
        "T3": _mix(p, np.broadcast_to(u, (5, 5))),
        "T4": _mix(p, v),
        "T5": _mix(p, w),
        "T6": _mix(p, np.roll(w, -1, axis=0)),
        "T7": _normalize(t2 * b),
        "T2c": _normalize(calibrated.mean(axis=1)),
        "T5c": _mix(calibrated, w),
    }


def _test():
    import json

    y = np.repeat(np.arange(5), [100, 40, 60, 12, 26])
    p = np.full((len(y), 5, 5), 0.2)
    params = json.loads(json.dumps(estimate(p, y, 20), allow_nan=False))
    np.testing.assert_allclose(params["w"], 0.2)
    np.testing.assert_allclose(params["lambda"][3], 12 / 59.6)
    assert params["temperatures"] == [1] * 5
    assert np.asarray(params["r"])[1:].sum() == 0
    outputs = apply(p, params)
    assert tuple(outputs) == METHODS
    for result in outputs.values():
        np.testing.assert_allclose(result, 0.2)
        assert np.all(result.argmax(axis=1) == 0)

    p = np.stack([np.eye(5)[(y + offset) % 5] for offset in range(5)], axis=1)
    p[y == 3, 0] = np.eye(5)[2]
    params = estimate(p, y, 50)
    outputs = apply(p, params)
    np.testing.assert_array_equal(outputs["T1"], p[:, 3])
    shifted = np.asarray(params["w"])[[1, 2, 3, 4, 0]]
    np.testing.assert_allclose(outputs["T6"], _mix(p, shifted))
    expected_bias = (outputs["T5"].mean(axis=0) + EPS) / (outputs["T2"].mean(axis=0) + EPS)
    np.testing.assert_allclose(params["b"], expected_bias)
    np.testing.assert_allclose(outputs["T7"], _normalize(outputs["T2"] * expected_bias))
    for result in outputs.values():
        assert _valid_weights(result)
    for endpoint, method in (("v", "T4"), ("u", "T3")):
        extreme = dict(params, w=np.broadcast_to(params[endpoint], (5, 5)))
        np.testing.assert_allclose(apply(p, extreme)["T5"], outputs[method])
    unit = apply(p, dict(params, temperatures=[1] * 5))
    for calibrated, original in (("T2c", "T2"), ("T5c", "T5")):
        np.testing.assert_allclose(unit[calibrated], unit[original], atol=TOL)

    bad_nan = p.copy()
    bad_nan[0, 0, 0] = np.nan
    bad_negative = p.copy()
    bad_negative[0, 0, 0] = -1
    for invalid_p, invalid_y, invalid_epoch in (
        (bad_nan, y, 10), (bad_negative, y, 10), (p, y % 4, 10), (p, y, 1),
    ):
        with np.testing.assert_raises(ValueError):
            estimate(invalid_p, invalid_y, invalid_epoch)
    print("Stage 6.6 synthetic fusion tests passed")


if __name__ == "__main__":
    _test()
