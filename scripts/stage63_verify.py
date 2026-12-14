"""Independently check sealed Stage 6.3 scores without reading validation labels."""

import itertools
from pathlib import Path

import numpy as np


MODELS = ('C0', 'D0-W', 'D1', 'D2', 'P', 'D3a', 'D3b', 'D3c', 'D4', 'D5', 'D6-R', 'D6')
ATOL = 1e-6


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def probabilities(values, shape, name):
    require(values.shape == shape, f'{name}: expected {shape}, got {values.shape}')
    require(np.isfinite(values).all() and ((0 <= values) & (values <= 1)).all(),
            f'{name}: invalid probability')
    if shape[1] == 5:
        require(np.allclose(values.sum(axis=1), 1, atol=ATOL, rtol=0),
                f'{name}: rows must sum to one')


def restore(cumulative):
    """Enumerate partitions of four thresholds, choosing the feasible least-squares fit."""
    best_error = np.full(len(cumulative), np.inf)
    projected = np.empty_like(cumulative, dtype=float)
    for cuts in itertools.product((False, True), repeat=3):
        bounds = [0, *(i for i, cut in enumerate(cuts, 1) if cut), 4]
        candidate = np.empty_like(projected)
        for start, stop in zip(bounds, bounds[1:]):
            candidate[:, start:stop] = cumulative[:, start:stop].mean(axis=1, keepdims=True)
        error = ((cumulative - candidate)**2).sum(axis=1)
        better = (error < best_error) & (np.diff(candidate, axis=1) <= 0).all(axis=1)
        projected[better] = candidate[better]
        best_error[better] = error[better]
    return -np.diff(np.pad(projected, ((0, 0), (1, 1)), constant_values=(1, 0)), axis=1)


def fusion_weights(y, shared, independent):
    target = y[:, None] > np.arange(4)
    delta = independent - shared

    def least_squares(axis):
        numerator = (delta * (target - shared)).sum(axis=axis)
        denominator = (delta**2).sum(axis=axis)
        out = np.full(np.shape(denominator), .5)
        return np.clip(np.divide(numerator, denominator, out=out, where=denominator != 0), 0, 1)

    advantage = (shared - target)**2 - (independent - target)**2
    sides = np.array([[advantage[y == k, k].mean(), advantage[y == k + 1, k].mean()]
                      for k in range(4)])
    count = np.bincount(y, minlength=5)
    harmonic = 2 * count[:-1] * count[1:] / (count[:-1] + count[1:])
    shrinkage = harmonic / (harmonic + 20)

    def adaptive(d, r):
        return np.clip(.5 + 2 * (d.mean() + r * (d - d.mean())), 0, 1)

    weakest = sides.min(axis=1)
    d6 = adaptive(weakest, shrinkage)
    return {'D3a': .5, 'D3b': least_squares(None), 'D3c': least_squares(0),
            'D4': adaptive(sides.mean(axis=1), shrinkage), 'D5': adaptive(weakest, 1),
            'D6-R': d6[[1, 2, 3, 0]], 'D6': d6}


def verify(run):
    run = Path(run)
    historical = run.parents[1] / 'stage6_1' / 'run01'
    common_ids = None
    groups = []
    for budget, n in ((10, 238), (40, 953)):
        for seed in (17, 42, 2026):
            group = Path(str(budget)) / str(seed)
            with np.load(historical / group / 'base.npz', allow_pickle=False) as base:
                ids, y, folds, oof = (base[key] for key in ('ids', 'y', 'folds', 'C0'))
            with np.load(historical / group / 'pred.npz', allow_pickle=False) as predictions:
                historical_c0 = predictions['C0']
            with np.load(run / group / 'scores.npz', allow_pickle=False) as saved:
                verify_group(saved, group, n, ids, y, folds, oof, historical_c0)
                if common_ids is None:
                    common_ids = saved['ids']
                require(np.array_equal(saved['ids'], common_ids), f'{group}: validation IDs differ by group')
            groups.append(str(group))
    return {'groups': groups, 'predictions_verified': len(groups) * len(MODELS)}


def verify_group(saved, group, n, ids, y, folds, oof, historical_c0):
    require(ids.shape == (n + 421,) and np.unique(ids).size == n + 421,
            f'{group}: historical ID count or uniqueness differs')
    require(np.array_equal(ids[n:], saved['ids']), f'{group}: validation ID order differs')
    for name, expected in (('y', y), ('folds', folds)):
        require(expected.shape == (n,) and set(expected) == set(range(5)),
                f'{group}: invalid training {name}')
        require(np.array_equal(saved[name], expected), f'{group}: training {name} differs')
    for name, rows in (('S', n), ('I', n), ('Sv', 421), ('Iv', 421)):
        probabilities(saved[name], (rows, 4), f'{group}/{name}')
    for model in MODELS:
        probabilities(saved[model], (421, 5), f'{group}/{model}')
    probabilities(saved['oofC0'], (n, 5), f'{group}/oofC0')
    require(oof.shape == (n, 5) and np.array_equal(saved['oofC0'].argmax(axis=1), oof.argmax(axis=1)),
            f'{group}: C0 training OOF predictions differ')
    require(np.array_equal(saved['C0'].argmax(axis=1), historical_c0),
            f'{group}: C0 validation predictions differ')

    shared, independent = saved['Sv'], saved['Iv']
    weights = fusion_weights(y, saved['S'], saved['I'])
    alpha = saved['alpha']
    require(alpha.shape == (4,) and np.allclose(alpha, weights['D6'], atol=ATOL, rtol=0),
            f'{group}: D6 weights differ')
    raw = {'D1': shared, 'D2': independent, 'P': saved['Pv']}
    probabilities(raw['P'], (421, 4), f'{group}/Pv')
    for model, weight in weights.items():
        raw[model] = (1 - weight) * shared + weight * independent
    for model, cumulative in raw.items():
        expected = restore(cumulative)
        actual = saved[model]
        require(np.allclose(expected, actual, atol=ATOL, rtol=0), f'{group}/{model}: projection differs')
        require(np.array_equal(expected.argmax(axis=1), actual.argmax(axis=1)),
                f'{group}/{model}: predicted grades differ')
