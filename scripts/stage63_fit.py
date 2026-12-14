"""Stage 6.3 CPU fits. No validation labels or evaluation code."""
import json
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from stage61_fit import CS, stratified, _linear_train, _linear_probs
from stage62_audit import restore

BASES = ("C0", "D0-W", "D1", "D2", "P")
FUSIONS = ("D3a", "D3b", "D3c", "D4", "D5", "D6-R", "D6")


def project(q):
    assert q.shape[1] == 4 and np.isfinite(q).all() and q.min() >= 0 and q.max() <= 1
    p = -np.diff(np.pad(q, ((0, 0), (1, 1)), constant_values=(1, 0)), axis=1)
    for i in np.flatnonzero((p < 0).any(1)):
        p[i] = restore(q[i])
    assert p.min() >= 0 and np.allclose(p.sum(1), 1, atol=1e-10)
    return p


def blend(y, s, i):
    counts = np.bincount(y, minlength=5)
    if counts.min() == 0:
        raise ValueError("missing grade")
    t = y[:, None] > np.arange(4)
    delta = (s-t)**2 - (i-t)**2
    sides = np.array([[delta[y == g, k].mean() for g in (k, k+1)] for k in range(4)])
    n = 2 / (1/counts[:-1] + 1/counts[1:])
    r = n / (n+20)

    def shrink(d, factor):
        return np.clip(.5+2*(factor*d+(1-factor)*d.mean()), 0, 1)

    def ls(axis):
        a = ((i-s)*(t-s)).sum(axis=axis)
        b = ((i-s)**2).sum(axis=axis)
        return np.clip(np.divide(a, b, out=np.full_like(a, .5), where=b != 0), 0, 1)

    d = sides.min(1)
    w = shrink(d, r)
    vals = [np.full(4, .5), np.full(4, ls(None)), ls(0), shrink(sides.mean(1), r),
            shrink(d, 1), np.roll(w, -1), w]
    return dict(zip(FUSIONS, vals)), dict(counts=counts.tolist(), sides=sides.tolist(), r=r.tolist())


def unpack(theta, name):
    if name == "D1":
        cuts = torch.cat([theta[-4:-3], F.softplus(theta[-3:])]).cumsum(0)
        return theta[:-4, None], -cuts
    w = theta.view(-1, 5 if name == "D0-W" else 4)
    return w[:-1], w[-1]


def fit(x, y, v, c, name):
    if name == "C0":
        w, diag = _linear_train(x, y, c)
        return _linear_probs(v, w), w, diag
    counts = np.bincount(y, minlength=5)
    assert counts.min() > 0
    n, dim = x.shape
    center = x.mean(0, dtype=np.float64)
    X = torch.from_numpy(x-center)
    target = torch.from_numpy(y)
    binary = (target[:, None] > torch.arange(4)).double()
    b = torch.logit(binary.mean(0))
    if name == "D1":
        params = torch.cat([X.new_zeros(dim), -b[:1], torch.expm1(-b.diff()).log()])
    elif name == "D0-W":
        params = X.new_zeros((dim+1)*5)
        weights = torch.from_numpy(n/(5*counts[y]))
    else:
        params = torch.cat([X.new_zeros(dim*4), b])
    params.requires_grad_()
    opt = torch.optim.LBFGS([params], lr=1, max_iter=300, max_eval=500,
                            tolerance_grad=1e-7, tolerance_change=1e-12,
                            history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        w, bias = unpack(params, name)
        logits = X @ w + bias
        if name == "D0-W":
            data = (weights*F.cross_entropy(logits, target, reduction="none")).mean()
        else:
            data = F.binary_cross_entropy_with_logits(logits, binary)
        penalty = w.square().sum()
        if name == "P":
            penalty = penalty + (w-w.mean(1, keepdim=True)).square().sum()
        loss = data + penalty/(2*n*c)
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
        # A flat objective can trigger tolerance_change before gradient convergence.
        # Reset curvature only, keeping the current parameters and the total budget.
        opt.state.clear()
        restarts += 1
    diag = dict(iterations=iterations, evaluations=calls, restarts=restarts, gradient_inf=grad, loss=loss)
    if not (np.isfinite(loss) and grad <= 1e-6 and diag["evaluations"] <= 500):
        raise RuntimeError((name, n, c, diag))
    with torch.no_grad():
        w, bias = unpack(params, name)
        coeff = torch.vstack([w.expand(-1, len(bias)), bias-torch.from_numpy(center) @ w])
        logits = torch.from_numpy(v.astype(float)) @ coeff[:-1] + coeff[-1]
        probs = logits.softmax(1) if name == "D0-W" else logits.sigmoid()
    stored = torch.cat((w[:, 0], coeff[-1])) if name == "D1" else coeff
    return probs.numpy(), stored.detach().numpy(), diag


def choose(rows):
    return max(CS, key=lambda c: (rows[c], -c))


def run_head(name, x, y, folds, seed, v, path):
    n = len(y)
    oof = np.full((n, 5 if name in BASES[:2] else 4), np.nan)
    records, models, selected = [], {}, []
    start = perf_counter()

    def train(tr, vx, c, fold, inner):
        before = perf_counter()
        pred, weights, diag = fit(x[tr], y[tr], vx, c, name)
        assert np.isfinite(pred).all() and np.isfinite(weights).all()
        records.append(dict(fold=fold, inner=inner, C=c, n=len(tr), seconds=perf_counter()-before, **diag))
        return pred, weights

    for fold in range(6):
        final = fold == 5
        tr = np.arange(n) if final else np.flatnonzero(folds != fold)
        inner = folds if final else stratified(y[tr], seed+fold, 3)
        hits = {}
        for c in CS:
            correct = 0
            for k in range(5 if final else 3):
                va = tr[inner == k]
                p, _ = train(tr[inner != k], x[va], c, fold, k)
                if p.shape[1] == 4:
                    p = project(p)
                correct += int((p.argmax(1) == y[va]).sum())
            hits[c] = correct
        best = choose(hits)
        selected.append(dict(fold=fold, C=best, hits=hits, inner=inner.tolist()))
        pred, models[str(fold)] = train(tr, v if final else x[folds == fold], best, fold, -1)
        if not final:
            oof[folds == fold] = pred
    assert len(records) == 86 and np.isfinite(oof).all()
    np.savez(path/(name+".npz"), **models)
    info = dict(selected=selected, fits=records, seconds=perf_counter()-start)
    (path/(name+".json")).write_text(json.dumps(info, allow_nan=False), encoding="utf-8")
    print(name, round(info["seconds"], 2), flush=True)
    return oof, pred


def group(x, y, folds, seed, v, ids, path):
    scores = dict(ids=ids, y=y, folds=folds)
    for name in BASES:
        oof, p = run_head(name, x, y, folds, seed, v, path)
        if name in BASES[:2]:
            scores["oof"+name], scores[name] = oof, p
        else:
            key = {"D1": "S", "D2": "I", "P": "Poof"}[name]
            scores[key], scores["Pv" if name == "P" else key+"v"] = oof, p
            scores[name] = project(p)
    s, i = scores["S"], scores["I"]
    weights, info = blend(y, s, i)
    info["weights"] = {k: w.tolist() for k, w in weights.items()}
    info["omit"] = []
    for k in range(5):
        m = folds != k
        info["omit"].append(blend(y[m], s[m], i[m])[0]["D6"].tolist())
    scores["alpha"] = weights["D6"]
    for name, w in weights.items():
        scores[name] = project((1-w)*scores["Sv"]+w*scores["Iv"])
    (path/"weights.json").write_text(json.dumps(info, allow_nan=False), encoding="utf-8")
    np.savez(path/"scores.npz", **scores)
