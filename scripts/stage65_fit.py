"""Train one Stage 6.5 trajectory against an already audited Stage 6.4 cache."""
import hashlib
from pathlib import Path

import numpy as np
import torch

from stage64_cd import (
    BATCH, WIDTH, atomic_save, diagnostic, network, order_key, predict, update, weights,
)

EPOCHS = (10, 20, 30, 50, 100)
HEADS = ("C-Match", "C-Mean", "C-Class", "C-CAB", "D-Count")
LR = 5e-4


def checked_rows(values, limit):
    values = np.asarray(values)
    if (values.ndim != 1 or values.dtype.kind not in "iu" or not values.size
            or values.min() < 0 or values.max() >= limit
            or np.unique(values).size != values.size):
        raise ValueError("Invalid training-cache row indices")
    return values.astype(np.int64, copy=False)


@torch.inference_mode()
def checkpoint_metrics(cache, model, index, weight, held, cuda_devices):
    training = model.training
    try:
        with torch.random.fork_rng(devices=cuda_devices):
            stats = diagnostic(cache, model, index[:BATCH], weight, None, None)
            if not np.isfinite(list(stats["gradient_l2"].values())).all():
                raise ValueError("Nonfinite gradient norm")
            model.eval()
            if model.name in ("C-Match", "C-Class", "D-Count"):
                _, x = cache.batch(model.name, index[:BATCH])
                attention = model.attention(x)
                error = (attention.sum(dim=-1) - 1).abs().max().item()
                if not np.isfinite(error) or error > 1e-6 or (attention < 0).any():
                    raise ValueError("Invalid patch attention normalization")
                stats["attention_sum_max_error"] = error
            if model.name == "C-CAB":
                _, x = cache.batch(model.name, index[:BATCH])
                grid = x.transpose(1, 2).reshape(-1, WIDTH, 28, 28)
                attention = model.cab.cab_attention(model.cab.gab_features(grid))
                if not torch.isfinite(attention).all():
                    raise ValueError("Nonfinite CAB attention")
                stats["cab_attention_max_abs"] = attention.abs().max().item()
            probs = predict(cache, model, held) if held is not None else None
    finally:
        model.train(training)
    return stats, probs


def fit(cache, name, y, rows, gamma, seed, held, wd, path):
    """Fit five checkpoints. y is aligned to rows, and held has no labels."""
    if name not in HEADS or gamma not in (0, .25, .5, .75, 1) or wd not in (.01, .10):
        raise ValueError("Invalid Stage 6.5 recipe")
    device = torch.device(cache.device)
    cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] \
        if device.type == "cuda" else []
    rows = checked_rows(rows, len(cache.train))
    if held is not None:
        held = checked_rows(held, len(cache.train))
        if np.intersect1d(rows, held).size:
            raise ValueError("Training and held rows overlap")
    y = np.asarray(y)
    if (y.shape != rows.shape or y.dtype.kind not in "iu"
            or not np.array_equal(np.unique(y), np.arange(5))):
        raise ValueError("Fitting labels must be aligned and contain all five grades")
    y = y.astype(np.int64, copy=False)
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)

    seed = int(seed)
    model = network(name, y, seed, device)
    # Hash parameters and buffers in the insertion order of the replay model.
    init_hash = hashlib.sha256()
    for value in model.state_dict().values():
        init_hash.update(value.detach().cpu().contiguous().numpy().tobytes())
    weight = weights(y, gamma, device)
    identity = {
        "version": 1, "name": name, "gamma": float(gamma), "seed": seed,
        "lr": LR, "weight_decay": float(wd), "batch": BATCH, "dtype": "float32",
        "train_sha256": order_key(rows), "labels_sha256": order_key(y),
        "held_sha256": None if held is None else order_key(held),
        "train_ids_sha256": hashlib.sha256(
            "\0".join(cache.ids[rows]).encode("utf-8")
        ).hexdigest(),
        "held_ids_sha256": None if held is None else hashlib.sha256(
            "\0".join(cache.ids[held]).encode("utf-8")
        ).hexdigest(),
        "initial_sha256": init_hash.hexdigest(),
        "counts": np.bincount(y, minlength=5).tolist(),
        "weights": weight.tolist(),
        "alpha": None if model.gate is None else model.gate.flatten().tolist(),
    }
    optim = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=wd)
    random = np.random.default_rng(seed)
    orders = [random.permutation(len(y)) for _ in range(EPOCHS[-1])]
    order_hashes = [order_key(rows[order]) for order in orders]
    steps_per_epoch = (len(y) + BATCH - 1) // BATCH
    result = {}
    history = []
    diagnostics = []
    last = None
    for epoch in EPOCHS:
        checkpoint = path / f"{epoch}.pth"
        if not checkpoint.exists():
            continue
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        meta = saved["metadata"]
        if (epoch != EPOCHS[len(result)] or meta["identity"] != identity
                or meta["epoch"] != epoch or meta["order_sha256"] != order_hashes[:epoch]
                or meta["steps"] != epoch * steps_per_epoch
                or meta["loss"][:len(history)] != history
                or meta["diagnostics"][:len(diagnostics)] != diagnostics
                or len(meta["loss"]) != epoch or not np.isfinite(meta["loss"]).all()):
            raise ValueError(f"Checkpoint trajectory mismatch: {checkpoint}")
        probs = saved["probs"]
        if held is None:
            if probs is not None:
                raise ValueError(f"Unexpected final prediction: {checkpoint}")
        elif (not isinstance(probs, torch.Tensor) or probs.shape != (len(held), 5)
              or not torch.isfinite(probs).all() or (probs < 0).any()
              or (probs.sum(1) - 1).abs().max().item() > 1e-6):
            raise ValueError(f"Invalid held predictions: {checkpoint}")
        if not all(torch.isfinite(t).all() for t in saved["state"].values()):
            raise ValueError(f"Nonfinite checkpoint state: {checkpoint}")
        history = meta["loss"]
        diagnostics = meta["diagnostics"]
        result[epoch] = None if probs is None else probs.numpy()
        last = saved

    if len(result) == len(EPOCHS):
        return result
    if last is not None:
        model.load_state_dict(last["state"])
        optim.load_state_dict(last["optimizer"])
        torch.set_rng_state(last["cpu_rng"])
        if cuda_devices:
            torch.cuda.set_rng_state(last["cuda_rng"], cuda_devices[0])

    labels = torch.as_tensor(y, dtype=torch.long, device=device)
    index = torch.as_tensor(rows, dtype=torch.long, device=device)
    for epoch in range(len(history) + 1, EPOCHS[-1] + 1):
        shuffled = torch.as_tensor(orders[epoch - 1], device=device)
        epoch_loss = torch.zeros((), device=device)
        for position in shuffled.split(BATCH):
            loss = update(cache, model, optim, weight, labels, index, position)
            epoch_loss += loss * len(position)
        history.append((epoch_loss / len(y)).item())
        if not np.isfinite(history[-1]):
            raise ValueError(f"Nonfinite loss at epoch {epoch}")
        if epoch not in EPOCHS:
            continue
        state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
        if not all(torch.isfinite(t).all() for t in state.values()):
            raise ValueError(f"Nonfinite parameters at epoch {epoch}")
        stats, probs = checkpoint_metrics(cache, model, index, weight, held, cuda_devices)
        diagnostics.append({"epoch": epoch, **stats})
        metadata = {
            "identity": identity, "epoch": epoch, "order_sha256": order_hashes[:epoch],
            "loss": history, "diagnostics": diagnostics,
            "steps": epoch * steps_per_epoch,
        }
        saved = {
            "state": state, "probs": probs, "metadata": metadata,
            "optimizer": optim.state_dict(), "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(cuda_devices[0]) if cuda_devices else None,
        }
        atomic_save(path / f"{epoch}.pth", lambda stream: torch.save(saved, stream))
        result[epoch] = None if probs is None else probs.numpy()
    return result
