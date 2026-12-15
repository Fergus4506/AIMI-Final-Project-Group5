"""Independent float64 replay of the Stage 6.6 fusion calculations."""

import numpy as np


_EPOCHS = (10, 20, 30, 50, 100)
_CLASSES = range(5)
_TOLERANCE = 1e-6


def _softmax(values, axis):
    shifted = values - np.max(values, axis=axis, keepdims=True)
    exponents = np.exp(shifted)
    return exponents / np.sum(exponents, axis=axis, keepdims=True)


def _normalize(scores):
    return scores / np.sum(scores, axis=1, keepdims=True)


def _pool(probabilities, weights):
    scores = np.column_stack([
        np.sum(probabilities[:, :, grade] * weights[grade], axis=1)
        for grade in _CLASSES
    ])
    return _normalize(scores)


def _calibrated(probabilities, temperatures):
    return _softmax(
        np.log(np.maximum(probabilities, 1e-12))
        / np.asarray(temperatures, dtype=np.float64)[None, :, None],
        axis=2,
    )


def verify(p, y, epoch, held, params, results):
    """Compare independently reconstructed parameters, scores, and predictions."""
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y)
    held = np.asarray(held, dtype=np.float64)

    confusion = np.zeros((5, 5, 5), dtype=np.int64)
    r = np.zeros((5, 5), dtype=np.float64)
    n = np.array([np.count_nonzero(y == grade) for grade in _CLASSES])
    for index in _CLASSES:
        predicted = np.argmax(p[:, index, :], axis=1)
        for grade in _CLASSES:
            np.add.at(confusion[index, grade], predicted[y == grade], 1)
        for grade in _CLASSES:
            tp = confusion[index, grade, grade]
            support = n[grade] + np.count_nonzero(predicted == grade)
            if support:
                r[grade, index] = 2 * tp / support

    g = np.mean(r, axis=0)
    u = _softmax(g / 0.10, axis=0)
    v = _softmax(r / 0.10, axis=1)
    shrinkage = n / (n + len(y) / 5)
    w = (1 - shrinkage[:, None]) * u + shrinkage[:, None] * v

    choices = (1.0, 0.5, 2.0)
    losses = []
    for choice in choices:
        calibrated = _calibrated(p, [choice] * 5)
        true_probabilities = calibrated[np.arange(len(y)), :, y]
        losses.append(-np.mean(np.log(np.maximum(true_probabilities, 1e-12)), axis=0))
    temperatures = np.asarray(choices)[np.argmin(losses, axis=0)]

    baseline_mean = _normalize(p.mean(axis=1)).mean(axis=0)
    b = (_pool(p, w).mean(axis=0) + 1e-12) / (baseline_mean + 1e-12)
    expected_params = {
        "epoch": epoch,
        "confusion": confusion,
        "r": r,
        "g": g,
        "n": n,
        "u": u,
        "v": v,
        "lambda": shrinkage,
        "w": w,
        "b": b,
        "temperatures": temperatures,
    }

    baseline = _normalize(held.mean(axis=1))
    biased = baseline * b
    calibrated = _calibrated(held, temperatures)
    expected_results = {
        "T0": held[:, _EPOCHS.index(100)],
        "T1": held[:, _EPOCHS.index(epoch)],
        "T2": baseline,
        "T3": _pool(held, np.broadcast_to(u, (5, 5))),
        "T4": _pool(held, v),
        "T5": _pool(held, w),
        "T6": _pool(held, w[[1, 2, 3, 4, 0]]),
        "T7": _normalize(biased),
        "T2c": _normalize(calibrated.mean(axis=1)),
        "T5c": _pool(calibrated, w),
    }

    if set(params) != set(expected_params) or set(results) != set(expected_results):
        raise ValueError("Stage 6.6 replay received unexpected parameter or method keys")

    max_difference = 0.0
    for observed, expected, discrete in (
        (params, expected_params, {"epoch", "confusion", "n", "temperatures"}),
        (results, expected_results, set()),
    ):
        for name, expected_value in expected.items():
            actual = np.asarray(observed[name])
            target = np.asarray(expected_value)
            if actual.shape != target.shape or not np.isfinite(actual).all():
                raise ValueError(f"Stage 6.6 replay found an invalid {name}")
            difference = float(np.max(np.abs(actual - target), initial=0.0))
            if difference > _TOLERANCE or (name in discrete and difference):
                raise ValueError(f"Stage 6.6 replay mismatch in {name}: {difference:.8g}")
            max_difference = max(max_difference, difference)
            if observed is results:
                if actual.dtype != np.float64:
                    raise ValueError(f"Stage 6.6 replay expected float64 scores for {name}")
                if not np.array_equal(np.argmax(actual, axis=1), np.argmax(target, axis=1)):
                    raise ValueError(f"Stage 6.6 replay prediction mismatch in {name}")

    return max_difference
