"""Stage 6.4A nested CPU fits on frozen A1 vectors. Validation features and IDs only."""
import json
import os
import sys
from fractions import Fraction
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from stage61_fit import CS, stratified, _linear_probs
from stage62_audit import BASE, SRC, audit, read, sha
from stage63_fit import fit as historical_fit, run_head
from stage63_run import FEATURES, GROUPS, memory

RUN = BASE / "stage6_4/run01/A"
REF = BASE / "stage6_3/run02"
GAMMAS = (0., .25, .5, .75, 1.)
GRID = tuple((gamma, c) for gamma in GAMMAS for c in CS)
FIXED = ("A-g0", "A-g25", "A-g50", "A-g75", "A-g100")
METHODS = ("A-Acc", "A-F1", "A-Safe", *FIXED)


def save(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, allow_nan=False, indent=2)


def class_weights(y, gamma):
    assert np.isin(y, np.arange(5)).all()
    counts = np.bincount(y, minlength=5)
    if counts.min() == 0:
        raise ValueError("missing grade")
    weights = (len(y) / (5 * counts)) ** gamma
    mean = np.mean(weights[y])
    normalized = weights / mean
    np.testing.assert_allclose(normalized[y].mean(), 1., atol=1e-12, rtol=0)
    return counts, normalized


def objective(w, bias, x, target, weights, c):
    losses = F.cross_entropy(x @ w + bias, target, reduction="none")
    return (weights * losses).mean() + w.square().sum() / (2 * len(target) * c)


def fit(x, y, v, gamma, c):
    n, dim = x.shape
    counts, by_grade = class_weights(y, gamma)
    center = x.mean(0, dtype=np.float64)
    X = torch.from_numpy(x - center)
    target = torch.from_numpy(y)
    weights = torch.from_numpy(by_grade[y])
    params = X.new_zeros((dim + 1, 5), requires_grad=True)
    opt = torch.optim.LBFGS([params], lr=1, max_iter=300, max_eval=500,
                            tolerance_grad=1e-7, tolerance_change=1e-12,
                            history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = objective(params[:-1], params[-1], X, target, weights, c)
        loss.backward()
        return loss

    iterations = calls = restarts = 0
    while True:
        opt.param_groups[0].update(max_iter=300-iterations, max_eval=500-calls)
        opt.step(closure)
        loss = closure().item()
        state = opt.state[params]
        iterations += state["n_iter"]
        calls += state["func_evals"] + 1
        grad = params.grad.abs().max().item()
        if grad <= 1e-6 or iterations >= 300 or calls >= 498 or not np.isfinite(loss):
            break
        opt.state.clear()
        restarts += 1
    diag = dict(iterations=iterations, evaluations=calls, restarts=restarts, gradient_inf=grad,
                loss=loss, counts=counts.tolist(), class_weights=by_grade.tolist())
    if not (np.isfinite(loss) and grad <= 1e-6 and calls <= 500):
        raise RuntimeError((n, gamma, c, diag))
    coeff = params.detach().clone()
    coeff[-1] -= torch.from_numpy(center) @ coeff[:-1]
    return predict(v, coeff.numpy()), coeff.numpy(), diag


def predict(x, coeff):
    w = torch.from_numpy(coeff)
    logits = torch.from_numpy(x.astype(float)) @ w[:-1] + w[-1]
    probs = logits.softmax(1).numpy()
    assert np.isfinite(probs).all() and probs.min() >= 0
    np.testing.assert_allclose(probs.sum(1), 1, atol=1e-6, rtol=0)
    return probs


def metrics(y, p):
    matrix = np.bincount(5 * y + p.argmax(1), minlength=25).reshape(5, 5)
    tp = matrix.diagonal()
    denominators = matrix.sum(0) + matrix.sum(1)
    macro_f1 = sum(Fraction(int(2 * a), int(b)) for a, b in zip(tp, denominators)) / 5
    return int(tp.sum()), macro_f1, tp.tolist()


def choose(results):
    def acc(key):
        hits, f1, _ = results[key]
        return hits, f1, -key[0], -key[1]

    def f1(key):
        hits, score, _ = results[key]
        return score, hits, -key[0], -key[1]

    eligible = [key for key, result in results.items() if min(result[2]) > 0]
    best = max(results, key=acc)
    choices = {"A-Acc": best, "A-F1": max(results, key=f1),
               "A-Safe": max(eligible, key=acc) if eligible else best}
    for name, gamma in zip(FIXED, GAMMAS):
        choices[name] = max((key for key in results if key[0] == gamma), key=acc)
    return choices, not eligible


def run_fold(x, y, inner, v):
    fits = []

    def train(tr, vx, key, hold):
        start = perf_counter()
        p, model, diag = fit(x[tr], y[tr], vx, *key)
        fits.append(dict(gamma=key[0], C=key[1], inner=hold, n=int(tr.sum()),
                         seconds=perf_counter()-start, **diag))
        return p, model

    results = {}
    for key in GRID:
        merged = np.full((len(y), 5), np.nan)
        for k in np.unique(inner):
            held = inner == k
            merged[held], _ = train(~held, x[held], key, int(k))
        assert np.isfinite(merged).all()
        results[key] = metrics(y, merged)
    choices, fallback = choose(results)
    full = np.ones(len(y), dtype=bool)
    refits = {key: train(full, v, key, -1) for key in sorted(set(choices.values()))}
    candidates = [dict(gamma=g, C=c, hits=h, accuracy=h/len(y), macro_f1=float(f1), hits_by_grade=tp)
                  for (g, c), (h, f1, tp) in results.items()]
    info = dict(inner=inner.tolist(), candidates=candidates, selected=choices,
                safe_fallback=fallback, fits=fits)
    return {name: refits[key] for name, key in choices.items()}, info


def ranks(y, p):
    order = np.argsort(-p, axis=1, kind="stable")
    rank = (order == y[:, None]).argmax(1)
    first, second = order[:, :2].T
    margin = p[np.arange(len(y)), first] - p[np.arange(len(y)), second]
    by_grade = []
    for grade in range(5):
        mask = y == grade
        counts = np.bincount(np.minimum(rank[mask], 2), minlength=3)
        assert counts.sum() == mask.sum()
        by_grade.append(dict(rank_1_2_other=counts.tolist(),
                             top2_margin_quantiles=np.quantile(margin[mask], [0, .25, .5, .75, 1]).tolist()))
    flip = (first == 2) & (second == 3)
    rescue, loss = int(sum(flip & (y == 3))), int(sum(flip & (y == 2)))
    return dict(by_grade=by_grade, hypothetical=dict(rescue=rescue, loss=loss, net=rescue-loss,
                                                      other=int(flip.sum())-rescue-loss))


def group(budget, seed, all_ids, features, locks):
    start = perf_counter()
    rel = Path(str(budget)) / str(seed)
    path = RUN / rel
    assert not path.exists(), path
    audit(budget, seed, locks)
    ref = REF / rel
    sealed = read(REF / "sealed.json")
    for name in ("scores.npz", "C0.json", "D0-W.json"):
        file = ref / name
        assert sha(file) == sealed[str(file)], file
    with np.load(SRC / rel / "base.npz", allow_pickle=False) as z:
        ids, y, folds = (z[key] for key in ("ids", "y", "folds"))
    assert np.array_equal(ids[len(y):], all_ids[2383:])
    index = {key: i for i, key in enumerate(all_ids[:2383])}
    x = features[[index[key] for key in ids[:len(y)]]]
    v = features[2383:]
    path.mkdir(parents=True)
    scores = dict(ids=ids[len(y):], train_ids=ids[:len(y)], y=y, folds=folds)
    records = dict()
    with np.load(ref / "scores.npz", allow_pickle=False) as historical:
        assert np.array_equal(historical["ids"], scores["ids"])
        assert np.array_equal(historical["y"], y) and np.array_equal(historical["folds"], folds)
        for name in ("C0", "D0-W"):
            oof, pred = run_head(name, x, y, folds, seed, v, path)
            np.testing.assert_array_equal(oof.argmax(1), historical["oof"+name].argmax(1))
            np.testing.assert_array_equal(pred.argmax(1), historical[name].argmax(1))
            records[name] = dict(oof_max_difference=float(np.abs(oof-historical["oof"+name]).max()),
                                 val_max_difference=float(np.abs(pred-historical[name]).max()))
            scores["oof_"+name], scores[name] = oof, pred

    models = {name: {} for name in METHODS}
    oof = {name: np.full((len(y), 5), np.nan) for name in METHODS}
    selection = []
    for k in range(6):
        final = k == 5
        tr = np.ones(len(y), dtype=bool) if final else folds != k
        inner = folds if final else stratified(y[tr], seed+k, 3)
        outputs, info = run_fold(x[tr], y[tr], inner, v if final else x[~tr])
        selection.append(info)
        for name, (p, model) in outputs.items():
            models[name][str(k)] = model
            if final:
                scores[name] = p
                np.testing.assert_allclose(predict(v, model), p, atol=1e-12, rtol=0)
            else:
                oof[name][~tr] = p
        print("group", budget, seed, "fold", k, "seconds", round(perf_counter()-start, 2), flush=True)
    for name in METHODS:
        assert np.isfinite(oof[name]).all()
        scores["oof_"+name] = oof[name]
        np.savez(path / (name + ".npz"), **models[name])
    diagnostics = {name: ranks(y, scores["oof_"+name]) for name in (*METHODS, "C0", "D0-W")}
    solver = {}
    for new, old in (("A-g0", "C0"), ("A-g100", "D0-W")):
        solver[new] = dict(reference=old, by_fold=[])
        previous = read(path / (old + ".json"))["selected"]
        for k, info in enumerate(selection):
            gamma, c = info["selected"][new]
            tr = np.ones(len(y), dtype=bool) if k == 5 else folds != k
            # Compare at the new selection's C to isolate solver differences.
            held = v if k == 5 else x[~tr]
            reference, _, _ = historical_fit(x[tr], y[tr], held, c, old)
            p = scores[new] if k == 5 else oof[new][~tr]
            solver[new]["by_fold"].append(dict(fold=k, new_C=c, historical_C=previous[k]["C"],
                                                disagreements=int((reference.argmax(1) != p.argmax(1)).sum()),
                                                max_probability_difference=float(np.abs(reference-p).max())))
    np.savez(path / "scores.npz", **scores)
    save(path / "gamma.json", [info["selected"]["A-Safe"][0] for info in selection])
    save(path / "selection.json", dict(folds=selection, ranking=diagnostics, endpoints=records,
                                      solver_comparison=solver, synthetic=SYNTHETIC,
                                      parameters=1925, frozen="A1 full-image embeddings",
                                      input_shape=[392, 392], augmentation=None,
                                      threads=torch.get_num_threads(), torch=torch.__version__,
                                      numpy=np.__version__, python=sys.version,
                                      seconds=perf_counter()-start, peak_MiB=memory()))
    save(path / "done.json", {str(p): sha(p) for p in sorted(path.iterdir())})


def synthetic():
    y = np.repeat(np.arange(5), [4, 5, 6, 7, 8]).astype(np.int64)
    x = np.random.default_rng(64).normal(size=(len(y), 3))
    X = torch.from_numpy(x-x.mean(0))
    target = torch.from_numpy(y)
    w = torch.tensor([[25., -25., 0., 0., 0.]] * 3, requires_grad=True, dtype=torch.float64)
    bias = torch.zeros(5, requires_grad=True, dtype=torch.float64)
    outcomes = []
    for gamma in (0., 1.):
        counts, observed = class_weights(y, gamma)
        expected = np.ones(5) if gamma == 0 else len(y)/(5*counts)
        np.testing.assert_allclose(observed, expected, atol=1e-12, rtol=0)
        for c in CS:
            loss = objective(w, bias, X, target, torch.from_numpy(observed[y]), c)
            baseline = F.cross_entropy(X @ w + bias, target, reduction="none")
            if gamma == 1:
                baseline = baseline * torch.from_numpy(expected[y])
            reference = baseline.mean() + w.square().sum() / (2 * len(y) * c)
            grads = torch.autograd.grad(loss, (w, bias))
            ref_grads = torch.autograd.grad(reference, (w, bias))
            max_grad_delta = max((a-b).abs().max().item() for a, b in zip(grads, ref_grads))
            assert max_grad_delta <= 1e-12 and abs(loss.item()-reference.item()) <= 1e-12
            outcomes.append(dict(gamma=gamma, C=c, weights=observed.tolist(), expected=expected.tolist(),
                                 loss=loss.item(), expected_loss=reference.item(), gradient_error=max_grad_delta))
    try:
        class_weights(y[y != 4], .5)
    except ValueError:
        pass
    else:
        raise AssertionError("missing grade accepted")
    ties = dict.fromkeys(GRID, (4, Fraction(1, 5), [4, 0, 0, 0, 0]))
    selected, fallback = choose(ties)
    assert fallback and selected["A-Safe"] == selected["A-Acc"] == (0., .01)
    p = fit(np.ones_like(x), y, np.ones_like(x), 1., 1.)[0]
    np.testing.assert_allclose(p, .2, atol=1e-12, rtol=0)
    assert (p.argmax(1) == 0).all()
    return outcomes


def verify_saved(budget, seed, all_ids, features):
    path = RUN / str(budget) / str(seed)
    for name, digest in read(path / "done.json").items():
        assert sha(Path(name)) == digest, name
    with np.load(SRC / str(budget) / str(seed) / "base.npz", allow_pickle=False) as ref:
        ids, y, folds = (ref[key] for key in ("ids", "y", "folds"))
    info = read(path / "selection.json")
    gammas = read(path / "gamma.json")
    index = {key: i for i, key in enumerate(all_ids[:2383])}
    x = features[[index[key] for key in ids[:len(y)]]]
    errors = {}
    with np.load(path / "scores.npz", allow_pickle=False) as scores:
        np.testing.assert_array_equal(scores["ids"], ids[len(y):])
        np.testing.assert_array_equal(scores["ids"], all_ids[2383:])
        np.testing.assert_array_equal(scores["train_ids"], ids[:len(y)])
        np.testing.assert_array_equal(scores["y"], y)
        np.testing.assert_array_equal(scores["folds"], folds)
        for name in (*METHODS, "C0", "D0-W"):
            reload_probs = _linear_probs if name == "C0" else predict
            with np.load(path / (name + ".npz"), allow_pickle=False) as model:
                p = reload_probs(features[2383:], model["5"])
                oof = np.empty_like(scores["oof_"+name])
                for k in range(5):
                    oof[folds == k] = reload_probs(x[folds == k], model[str(k)])
            np.testing.assert_array_equal(p.argmax(1), scores[name].argmax(1))
            np.testing.assert_array_equal(oof.argmax(1), scores["oof_"+name].argmax(1))
            np.testing.assert_allclose(p, scores[name], atol=1e-6, rtol=0)
            np.testing.assert_allclose(oof, scores["oof_"+name], atol=1e-6, rtol=0)
            assert ranks(y, oof) == info["ranking"][name]
            errors[name] = dict(final=float(np.abs(p-scores[name]).max()),
                                oof=float(np.abs(oof-scores["oof_"+name]).max()))
    for k, row in enumerate(info["folds"]):
        n = len(y) if k == 5 else int((folds != k).sum())
        assert [(r["gamma"], r["C"]) for r in row["candidates"]] == list(GRID)
        results = {(r["gamma"], r["C"]): (r["hits"], r["macro_f1"], r["hits_by_grade"])
                   for r in row["candidates"]}
        choices, fallback = choose(results)
        assert {name: list(key) for name, key in choices.items()} == row["selected"]
        assert fallback == row["safe_fallback"]
        assert len(row["fits"]) == 20 * (5 if k == 5 else 3) + len(
            set(tuple(key) for key in row["selected"].values()))
        assert gammas[k] == row["selected"]["A-Safe"][0]
        for fit_row in row["fits"]:
            counts, weights = np.array(fit_row["counts"]), np.array(fit_row["class_weights"])
            assert fit_row["n"] == counts.sum()
            np.testing.assert_allclose(weights @ counts / counts.sum(), 1., atol=1e-12, rtol=0)
        assert len(row["inner"]) == n
    return errors


def save_verification(path, errors):
    report = path / "reload.json"
    result = dict(final_and_oof_models=errors, held_label_perturbation="exact equality",
                  scores_order_and_hashes="verified", selection_and_weights="verified")
    if report.exists():
        assert read(report) == result
    else:
        save(report, result)
    done = path / "done.json"
    manifest = read(done)
    manifest[str(report)] = sha(report)
    temporary = done.with_suffix(".tmp")
    save(temporary, manifest)
    temporary.replace(done)


def check_held_label_independence():
    rng = np.random.default_rng(64)
    y = np.repeat(np.arange(5), [7, 8, 9, 10, 11])
    x = rng.normal(size=(len(y), 4))
    held = stratified(y, 64, 5) == 0
    changed = y.copy()
    changed[held] = (changed[held] + 1) % 5
    p, a = run_fold(x[~held], y[~held], stratified(y[~held], 64, 3), x[held])
    q, b = run_fold(x[~held], changed[~held], stratified(changed[~held], 64, 3), x[held])
    assert a["selected"] == b["selected"]
    for name in METHODS:
        np.testing.assert_array_equal(p[name][0], q[name][0])
        np.testing.assert_array_equal(p[name][1], q[name][1])


if __name__ == "__main__":
    assert __debug__ and Path(sys.prefix).resolve() == Path(".venv").resolve()
    assert Path.cwd() == Path(__file__).resolve().parents[1]
    assert torch.get_num_threads() == 1 and os.environ["CUDA_VISIBLE_DEVICES"] == "-1"
    torch.set_num_interop_threads(1)
    SYNTHETIC = synthetic()
    assert sha(FEATURES) == "2296d609116fdd9f4a42d36ac2c8039789f684b820d1a4bc535ddedaba948e49"
    with np.load(FEATURES, allow_pickle=False) as data:
        all_ids, features = data["image_ids"], data["features"]
    assert len(set(all_ids)) == 2804 and features.shape == (2804, 384) and np.isfinite(features).all()
    roots = tuple(read(SRC / name) for name in ("locked.json", "sealed.json"))
    if sys.argv[1:2] == ["--verify"]:
        check_held_label_independence()
        for budget, seed in (GROUPS if len(sys.argv) == 2 else [tuple(map(int, sys.argv[2:]))]):
            errors = verify_saved(budget, seed, all_ids, features)
            save_verification(RUN / str(budget) / str(seed), errors)
            print(budget, seed, json.dumps(errors), flush=True)
    else:
        for budget, seed in (GROUPS if len(sys.argv) == 1 else [tuple(map(int, sys.argv[1:]))]):
            group(budget, seed, all_ids, features, roots)
