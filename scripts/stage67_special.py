"""Stage 6.7 outer-fold D specialists. Frozen A1 and Stage 6.5 F states."""
import hashlib
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from stage65_fit import checked_rows
from stage65_setup import cd, digest, old, read, verify

PREVIOUS = old.BASE / "stage6_5/run02"
PREVIOUS_REPORT = old.OUT.parents[1] / "stage6_5/run02"
NAMES = ("S1", "S2")
TOLERANCE = 1e-6
MAX_ITER = 2000


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _memory(device):
    if device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
        if free < 2**30:
            raise RuntimeError("Stage 6.7 D requires at least 1 GiB free GPU memory")
        return {"free_gpu_bytes": free, "peak_gpu_bytes": torch.cuda.max_memory_allocated(device)}
    return {}


def _sealed_state(cache, b, s, k, folder, train_rows, train_y, held_rows):
    part = Path("fit") / str(b) / str(s) / "D-Count"
    relative = part / f"outer{k}" / "F/100.pth"
    if Path(folder).resolve() != (PREVIOUS / part).resolve():
        raise ValueError("Unexpected Stage 6.5 source folder")
    path = PREVIOUS / relative
    seal = PREVIOUS / "sealed.json"
    if digest(seal) != read(PREVIOUS_REPORT / "integrity.json")["seal"]:
        raise ValueError("Stage 6.5 seal mismatch")
    expected = read(seal)[str(path)]
    if digest(path) != expected:
        raise ValueError(f"Stage 6.5 checkpoint digest mismatch: {path}")
    state = torch.load(path, weights_only=True, map_location="cpu")
    meta = state["metadata"]
    ident = meta["identity"]
    if not np.array_equal(np.unique(train_y), np.arange(5)):
        raise ValueError("D-Count training must contain all grades")
    checks = {
        "name": "D-Count", "seed": s + k, "weight_decay": .01,
        "train_sha256": cd.order_key(train_rows), "held_sha256": cd.order_key(held_rows),
        "labels_sha256": cd.order_key(train_y),
        "counts": np.bincount(train_y, minlength=5).tolist(),
    }
    for label, rows in (("train", train_rows), ("held", held_rows)):
        encoded = "\0".join(cache.ids[rows]).encode("utf-8")
        checks[f"{label}_ids_sha256"] = hashlib.sha256(encoded).hexdigest()
    if meta["epoch"] != 100 or any(ident[key] != val for key, val in checks.items()):
        raise ValueError(f"Stage 6.5 checkpoint identity mismatch: {path}")
    if not all(torch.isfinite(value).all() for value in state["state"].values()):
        raise ValueError(f"Nonfinite D-Count state: {path}")
    torch.testing.assert_close(state["state"]["gate"], cd.fusion("D-Count", train_y))
    return state["state"], {"path": path.as_posix(), "sha256": expected, "identity": checks}


def _model(state, labels, seed, device):
    net = cd.network("D-Count", labels, seed, device)
    net.load_state_dict(state)
    return net.eval().requires_grad_(False)


def _local(net, patches):
    attention = net.attention(patches)[:, 2:4]
    if (not torch.isfinite(attention).all() or (attention < 0).any()
            or (attention.sum(dim=-1) - 1).abs().max().item() > TOLERANCE):
        raise ValueError("Invalid D-Count attention")
    return torch.bmm(attention, patches).flatten(1)


@torch.inference_mode()
def make_cache():
    """Verify cache provenance and time 5 warmup and 50 measured training-only batches."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    path = old.RUN / "sources.json"
    source = read(path)
    verify({str(cd.FEATURES): source[str(cd.FEATURES)]})
    started = time.perf_counter()
    cache = cd.Cache(old.RUN, device, load_valid=False)
    _sync(device)
    loading = time.perf_counter() - started
    _memory(device)
    p = PREVIOUS / "fit/40/17/D-Count"
    # Use only the training slice of the frozen Stage 6.1 subset.
    with np.load(cd.SOURCE / "40/17/base.npz", allow_pickle=False) as subset:
        y, folds = subset["y"], subset["folds"]
        ids = subset["ids"][:len(y)]
    positions = {key: i for i, key in enumerate(cache.ids[:cd.N_TRAIN])}
    rows = np.array([positions[key] for key in ids])
    train = folds != 0
    started = time.perf_counter()
    state, checkpoint = _sealed_state(cache, 40, 17, 0, p, rows[train], y[train], rows[~train])
    model = _model(state, y[train], 17, device)
    _sync(device)
    reload_seconds = time.perf_counter() - started
    index = torch.as_tensor(rows[train], device=device)
    cpu_model = _model(state, y[train], 17, torch.device("cpu"))
    started = time.perf_counter()
    _, patches = cache.batch("D-Count", index[:cd.BATCH])
    _local(cpu_model, patches.cpu())
    cpu_sample_seconds = time.perf_counter() - started

    batches = (torch.arange(55 * cd.BATCH, device=device) % len(index)).split(cd.BATCH)
    for step, batch in enumerate(batches):
        if step == 5:
            _sync(device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            started = time.perf_counter()
        _, patches = cache.batch("D-Count", index[batch])
        _local(model, patches)
    _sync(device)
    seconds = time.perf_counter() - started
    folds_at_max_budget = 30
    batches_per_fold = (len(rows) + 2 * (cd.BATCH - 1)) // cd.BATCH
    estimate = loading + folds_at_max_budget * (reload_seconds + seconds / 50 * batches_per_fold)
    disk_free = shutil.disk_usage(old.RUN).free
    # Outputs contain two scaler/classifier states and held scores per fold.
    if disk_free < 2**20 * folds_at_max_budget or estimate > 43200:
        raise RuntimeError("Stage 6.7 D feature extraction exceeds disk or time budget")
    return cache, {
        "device": str(device), "loading_seconds": loading, "cpu_sample_seconds": cpu_sample_seconds,
        "warmup_batches": 5, "measured_batches": 50, "seconds50": seconds,
        "feature_extraction_estimate_seconds": estimate, "reload_seconds": reload_seconds,
        "disk_free_bytes": disk_free, "checkpoint": checkpoint, "validation_tokens_loaded": False,
        **_memory(device),
    }


@torch.inference_mode()
def _features(cache, model, rows):
    index = torch.as_tensor(rows, device=cache.device)
    glob, local = [], []
    for block in index.split(cd.BATCH):
        g, patches = cache.batch("D-Count", block)
        glob.append(g.cpu().numpy())
        local.append(_local(model, patches).cpu().numpy())
    features = dict(zip(NAMES, (np.concatenate(glob), np.concatenate(local))))
    if any(not np.isfinite(value).all() for value in features.values()):
        raise ValueError("Nonfinite Stage 6.7 specialist feature")
    return features


def _fit(features, labels):
    """Match the balanced L2 logistic objective with C=1 and free intercept."""
    x = np.asarray(features, dtype=np.float64)
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale == 0] = 1
    x = torch.from_numpy((x - mean) / scale)
    binary = (labels == 3).astype(np.int64)
    counts = np.bincount(binary, minlength=2)
    if not counts.min():
        raise ValueError("Specialist requires both DR 2 and DR 3")
    sample_weights = torch.from_numpy(len(labels) / (2 * counts[binary]))
    target = torch.from_numpy(binary.astype(np.float64))
    params = torch.zeros(x.shape[1] + 1, dtype=torch.float64, requires_grad=True)
    solver = torch.optim.LBFGS([params], max_iter=MAX_ITER, tolerance_grad=TOLERANCE,
                              tolerance_change=1e-15, line_search_fn="strong_wolfe")

    def closure():
        solver.zero_grad()
        logits = x @ params[:-1] + params[-1]
        ce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        loss = (sample_weights * ce).mean() + params[:-1].square().sum() / (2 * len(labels))
        loss.backward()
        return loss

    solver.step(closure)
    loss = closure().item()
    grad = params.grad.abs().max().item()
    iters = solver.state[params]["n_iter"]
    if not np.isfinite([loss, grad]).all() or grad > TOLERANCE:
        raise RuntimeError(f"Stage 6.7 specialist did not converge (iteration={iters}, gradient={grad})")
    weights = params.detach().numpy().copy()
    return {"mean": mean, "scale": scale, "weights": weights}, {
        "iterations": iters, "gradient_max": grad, "loss": loss,
        "counts": {"2": int(counts[0]), "3": int(counts[1])},
    }


def _score(parameters, x):
    x = (x - parameters["mean"]) / parameters["scale"]
    weights = parameters["weights"]
    logits = x @ weights[:-1] + weights[-1]
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite specialist logit")
    return np.exp(-np.logaddexp(0, -logits))


def _training_selection(y, tr):
    labels = y[tr]
    mask = np.isin(labels, (2, 3))
    return tr[mask], labels[mask]


def run(cache, b, s, k, rows, y, tr, held, folder, dest):
    """Fit S1/S2 and return scores in the supplied held row order."""
    if not 0 <= k < 5 or (b, s) not in old.GROUPS or cache.valid is not None:
        raise ValueError("Invalid outer-fold request or validation token cache is resident")
    started = time.perf_counter()
    rows = checked_rows(rows, len(cache.train))
    tr = checked_rows(tr, len(rows))
    held = checked_rows(held, len(rows))
    y = np.asarray(y)
    if (y.shape != rows.shape or y.dtype.kind not in "iu"
            or not np.array_equal(np.sort(np.r_[tr, held]), np.arange(len(rows)))):
        raise ValueError("Invalid outer-fold partition or label shape")
    fold_labels = y[tr]
    state, source = _sealed_state(cache, b, s, k, folder, rows[tr], fold_labels, rows[held])
    model = _model(state, fold_labels, s + k, cache.device)
    selected, target = _training_selection(y, tr)
    if not np.array_equal(np.unique(target), [2, 3]):
        raise ValueError("Specialist requires both DR 2 and DR 3")
    perturbed = y.copy()
    perturbed[held] = (perturbed[held] + 1) % 5
    selection2, target2 = _training_selection(perturbed, tr)
    np.testing.assert_array_equal(selected, selection2)
    np.testing.assert_array_equal(target, target2)
    np.testing.assert_array_equal(fold_labels, perturbed[tr])
    train = _features(cache, model, rows[selected])
    test = _features(cache, model, rows[held])
    scores = {}
    methods = {}
    for name in NAMES:
        tick = time.perf_counter()
        params, stats = _fit(train[name], target)
        score = _score(params, test[name])
        path = Path(dest) / f"{name}.npz"
        cd.atomic_save(path, lambda stream: np.savez(stream, **params, scores=score))
        with np.load(path, allow_pickle=False) as saved:
            for key in params:
                np.testing.assert_array_equal(saved[key], params[key])
            replay = _score(saved, test[name])
            np.testing.assert_allclose(saved["scores"], replay, rtol=0, atol=TOLERANCE)
            np.testing.assert_array_equal(score >= .5, replay >= .5)
        scores[name] = score
        methods[name] = {**stats, "model_sha256": digest(path), "reload": "passed",
                         "seconds": time.perf_counter() - tick}
    return scores, {
        "budget": b, "seed": s, "fold": k, "source": source,
        "specialist_rows_sha256": cd.order_key(rows[selected]),
        "specialist_labels_sha256": cd.order_key(target),
        "held_label_perturbation": "identical fitting inputs",
        "seconds": time.perf_counter() - started, "methods": methods, **_memory(cache.device),
    }
