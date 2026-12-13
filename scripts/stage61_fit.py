"""Reusable Stage 6.1 fold fitting for frozen APTOS embeddings."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from run_aptos_lp_stage2 import fit as linear_fit, softmax

from stage5_heads import Attention


CS = (0.01, 0.1, 1.0, 10.0)
EPOCHS = 100
BATCH = 32


def _hash(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def _seed(seed):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def _validate(global_x, local_x, y, folds):
    n = len(y)
    if global_x.shape != (n + 421, 384) or global_x.dtype != np.float32:
        raise ValueError("global_x must be float32 [N+421,384]")
    if local_x.shape != (n + 421, 9, 384) or local_x.dtype != np.float32:
        raise ValueError("local_x must be float32 [N+421,9,384]")
    if y.shape != (n,) or y.dtype != np.int64 or folds.shape != (n,) or folds.dtype != np.int64:
        raise ValueError("y and folds must be int64 vectors of length N")
    if not np.isfinite(global_x).all() or not np.isfinite(local_x).all():
        raise ValueError("Features must be finite")
    if set(np.unique(folds).tolist()) != set(range(5)):
        raise ValueError("folds must contain values 0..4")
    if not np.isin(y, np.arange(5)).all():
        raise ValueError("Labels must be grades 0..4")


def _linear_train(x, y, c):
    # Match Stage 2's unpenalized intercept and L-BFGS objective.
    design = np.column_stack((x.astype(np.float64), np.ones(len(x))))
    w, diag = linear_fit(design, y, c)
    return w, diag


def _linear_probs(x, w):
    return softmax(np.column_stack((x.astype(np.float64), np.ones(len(x)))) @ w)


def stratified(y, seed, k):
    rng = np.random.default_rng(seed)
    folds = np.empty(len(y), dtype=np.int64)
    for grade in range(5):
        idx = rng.permutation(np.flatnonzero(y == grade))
        assert len(idx) >= k
        folds[idx] = np.arange(len(idx)) % k
    return folds


def _pick_c(x, y, fold_ids):
    """Nested selection: score each C on inner held-out folds by accuracy."""
    rows = []
    for c in CS:
        hits = total = 0
        for inner in sorted(np.unique(fold_ids)):
            tr, va = fold_ids != inner, fold_ids == inner
            if not tr.any() or not va.any():
                continue
            w, _ = _linear_train(x[tr], y[tr], c)
            hits += int((_linear_probs(x[va], w).argmax(1) == y[va]).sum())
            total += int(va.sum())
        rows.append({"C": c, "accuracy": hits / total if total else 0.0})
    best = max(rows, key=lambda r: (r["accuracy"], -r["C"]))
    return best["C"], rows


def _torch_fit(x, y, vx, seed, attention=False, balanced=False):
    _seed(seed)
    net = Attention(attention)
    model = net if attention else net.classifier
    initial = net.classifier.weight.detach().clone()
    steps = 0
    tx, ty = torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(y)
    loader_gen = torch.Generator().manual_seed(seed)
    sampler = None
    if balanced:
        counts = torch.bincount(ty, minlength=5).float()
        weights = 1.0 / counts[ty]
        sampler = WeightedRandomSampler(weights, len(ty), replacement=True, generator=loader_gen)
    loader = DataLoader(TensorDataset(tx, ty, torch.arange(len(ty))), batch_size=BATCH, shuffle=sampler is None,
                        sampler=sampler, generator=loader_gen, num_workers=0)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=.01)
    order_hashes = []
    for _epoch in range(1, EPOCHS + 1):
        model.train()
        order = []
        for xb, yb, indices in loader:
            order.extend(indices.tolist())
            opt.zero_grad(set_to_none=True)
            logits = model(xb)[0] if attention else model(xb)
            loss = nn.functional.cross_entropy(logits, yb)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            opt.step()
            steps += 1
        assert len(order) == len(y) and all(p.isfinite().all() for p in model.parameters())
        if _epoch == 1:
            assert not torch.equal(initial, net.classifier.weight)
        order_hashes.append(hashlib.sha256(np.asarray(order, dtype="<i4").tobytes()).hexdigest())
    assert steps == 100*((len(y)+31)//32)
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(np.ascontiguousarray(vx)))
        if attention:
            logits, att = logits
            assert att.shape == (len(vx),9,5) and att.min() >= 0 and (att.sum(1)-1).abs().max() <= 1e-6
        probs = torch.softmax(logits, dim=1).cpu().numpy()
    return model, probs, order_hashes


def fit_group(global_x, local_x, y, folds, seed, out, attention=False, final=False):
    """Fit five outer folds and full-data validation models, saving states and audit metadata.

    Returns OOF rows or, in a separate final pass, 421 validation rows.
    """
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    global_x, local_x = np.asarray(global_x), np.asarray(local_x)
    y, folds = np.asarray(y), np.asarray(folds)
    _validate(global_x, local_x, y, folds)
    out = Path(out)
    if not out.is_dir():
        raise ValueError("out must already exist")
    names = ("C7",) if attention else ("C0", "C1", "C2", "C2-G")
    n = len(y)
    all_scores = {name: np.zeros((n + 421, 5), dtype=np.float64) for name in names}
    audit = {"seed": int(seed), "n": n, "fold_hash": _hash(folds),
             "label_hash": _hash(y), "global_hash": _hash(global_x), "local_hash": _hash(local_x),
             "models": {name: {"folds": []} for name in names}}
    xglobal = global_x[:n]
    xlocal = local_x[:n]
    xmean = xlocal.mean(axis=1, dtype=np.float32)
    for name in names:
        started = perf_counter()
        config = audit["models"][name]
        for fold in ([] if final else range(5)):
            tr, va = folds != fold, folds == fold
            fold_seed = int(seed)
            if name == "C0":
                inner = stratified(y[tr], seed+fold, 3)
                c, c_trials = _pick_c(xglobal[tr], y[tr], inner)
                w, diag = _linear_train(xglobal[tr], y[tr], c)
                probs = _linear_probs(xglobal[va], w)
                state = {"weights": torch.from_numpy(w)}
                config["folds"].append({"fold": fold, "seed": fold_seed, "best_C": c,
                                        "inner_folds":inner.tolist(), "inner_candidates": c_trials, "fit": diag})
            elif name in ("C1", "C2", "C2-G"):
                feats = xmean if name in ("C1", "C2") else xglobal
                model, probs, orders = _torch_fit(feats[tr], y[tr], feats[va], fold_seed,
                                                   balanced=name != "C1")
                state = model.state_dict()
                config["folds"].append({"fold": fold, "seed": fold_seed, "order_hashes": orders})
            else:
                model, probs, orders = _torch_fit(xlocal[tr], y[tr], xlocal[va], fold_seed,
                                                   attention=True, balanced=True)
                state = model.state_dict()
                config["folds"].append({"fold": fold, "seed": fold_seed, "order_hashes": orders})
            if probs.shape != (int(va.sum()), 5) or not np.isfinite(probs).all() or not np.allclose(probs.sum(1), 1, atol=1e-6):
                raise ValueError(f"Invalid probabilities for {name} fold {fold}")
            all_scores[name][np.flatnonzero(va)] = probs
            model_path = out / f"{name}_fold{fold}.pt"
            torch.save(state, model_path)
            config["folds"][-1]["state_sha256"] = hashlib.sha256(model_path.read_bytes()).hexdigest()
            # Reload check: reconstruct and compare probabilities on the held-out fold.
            if name == "C0":
                check_probs = _linear_probs(xglobal[va], torch.load(model_path, weights_only=True)["weights"].numpy())
            else:
                check_model = Attention(True) if name == "C7" else nn.Linear(384, 5)
                check_model.load_state_dict(torch.load(model_path, weights_only=True))
                check_model.eval()
                with torch.no_grad():
                    check_feats = xlocal if name == "C7" else (xmean if name in ("C1", "C2") else xglobal)
                    out_logits = check_model(torch.from_numpy(np.ascontiguousarray(check_feats[va])))
                    if name == "C7":
                        out_logits = out_logits[0]
                    check_probs = torch.softmax(out_logits, 1).numpy()
            if not np.allclose(probs, check_probs, atol=1e-6, rtol=0):
                raise ValueError(f"Reload mismatch for {name} fold {fold}")

        # Final fit provides predictions for the untouched validation tail.
        final_seed = int(seed)
        if not final:
            if name == 'C0':
                c, trials = _pick_c(xglobal, y, folds)
                config["selection"] = dict(best_C=c,candidates=trials)
            config["training_seconds"] = perf_counter() - started
            continue
        if name == "C0":
            sel = json.loads((out/'metadata.json').read_text())['models']['C0']['selection']
            c, trials = sel['best_C'], sel['candidates']
            w, diag = _linear_train(xglobal, y, c)
            vp = _linear_probs(global_x[n:], w)
            torch.save({"weights": torch.from_numpy(w)}, out / f"{name}_validation.pt")
            config["validation"] = {"seed": final_seed, "best_C": c, "candidates": trials, "fit": diag}
        elif name in ("C1", "C2", "C2-G"):
            feats = np.concatenate((xmean, local_x[n:].mean(axis=1, dtype=np.float32))) if name in ("C1", "C2") else global_x
            model, vp, orders = _torch_fit(feats[:n], y, feats[n:], final_seed, balanced=name != "C1")
            torch.save(model.state_dict(), out / f"{name}_validation.pt")
            config["validation"] = {"seed": final_seed, "order_hashes": orders}
        else:
            model, vp, orders = _torch_fit(local_x[:n], y, local_x[n:], final_seed, attention=True, balanced=True)
            torch.save(model.state_dict(), out / f"{name}_validation.pt")
            config["validation"] = {"seed": final_seed, "order_hashes": orders}
        if not np.isfinite(vp).all() or not np.allclose(vp.sum(1), 1, atol=1e-6):
            raise ValueError(f"Invalid validation probabilities for {name}")
        all_scores[name][n:] = vp
        config["training_seconds"] = perf_counter() - started
        weights = torch.load(out / f"{name}_validation.pt",weights_only=True)
        if name == "C0":
            check = _linear_probs(global_x[n:],weights['weights'].numpy())
        else:
            reloaded = Attention(True) if attention else nn.Linear(384,5)
            reloaded.load_state_dict(weights)
            with torch.no_grad():
                logits = reloaded.eval()(torch.from_numpy(local_x[n:] if attention else feats[n:]))
                check = torch.softmax(logits[0] if attention else logits,1).numpy()
        np.testing.assert_allclose(check,vp,atol=1e-6,rtol=0)
    (out / ("final.json" if final else "metadata.json")).write_text(json.dumps(audit, indent=2, allow_nan=False), encoding="utf-8")
    return {k: v[n:] if final else v[:n] for k,v in all_scores.items()}
