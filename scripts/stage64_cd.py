"""Stage 6.4 token heads. Read only locked training labels and unlabeled validation inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

BASE = Path("artifacts/aptos_lp")
RUN = BASE / "stage6_4/run01"
FEATURES = BASE / "stage6/run01/A1/features.npz"
SOURCE = BASE / "stage6_1/run01"
SEEDS = (17, 42, 2026)
C = ("C-Global", "C-Mean", "C-Shared", "C-Match", "C-Class", "C-CAB")
D = ("D-Count", "D-Half", "D-Mean", "D-Reverse", "D-Rotate")
EPOCHS = 100
BATCH = 32
WIDTH = 384
PATCHES = 784
SHAPE = (PATCHES, WIDTH)
N_TRAIN = 2383
N_VALID = 421


class Head(nn.Module):
    def __init__(self, name, gate):
        super().__init__()
        self.name = name
        # Draw these in the same order for every model, including the controls.
        self.global_head = nn.Linear(WIDTH, 5)
        if name != "C-Global":
            self.local_weight = nn.Parameter(torch.empty(5, WIDTH))
            nn.init.uniform_(self.local_weight, -WIDTH ** -.5, WIDTH ** -.5)
        if name == "C-CAB":
            from stage64_b import SpatialCAB
            self.cab = SpatialCAB(WIDTH)
        if name in ("C-Shared", "C-Match", "C-Class", *D):
            self.project = nn.Linear(WIDTH, 64)
            if name in ("C-Shared", *D):
                self.shared = nn.Linear(64, 1)
            else:
                # Keep the RNG position for the category projection matched to D.
                nn.Linear(64, 1)
            if name != "C-Shared":
                self.category = nn.Linear(64, 5)
        self.register_buffer("gate", gate)

    def attention(self, x):
        hidden = self.project(x).tanh()
        if self.name == "C-Shared":
            return self.shared(hidden).transpose(1, 2).softmax(-1)
        category = self.category(hidden).transpose(1, 2).softmax(-1)
        if self.name == "C-Match":
            return category.mean(dim=1, keepdim=True)
        if self.name == "C-Class":
            return category
        shared = self.shared(hidden).transpose(1, 2).softmax(-1)
        return (1 - self.gate) * shared + self.gate * category

    def forward(self, g, x):
        logits = self.global_head(g)
        if self.name == "C-Global":
            return logits
        if self.name == "C-Mean":
            local = x.mean(dim=1, keepdim=True)
        elif self.name == "C-CAB":
            grid = x.transpose(1, 2).reshape(-1, WIDTH, 28, 28)
            local = self.cab(grid).mean(dim=(2, 3)).unsqueeze(1)
        else:
            local = torch.bmm(self.attention(x), x)
        return logits + (local * self.local_weight).sum(dim=-1)


def fusion(name, y):
    if name not in D:
        return None
    counts = np.bincount(y, minlength=5)
    if not counts.min():
        raise ValueError("Fusion requires training examples of every grade")
    gate = counts / (counts + len(y) / 5)
    if name == "D-Half":
        gate = np.full(5, .5)
    elif name == "D-Mean":
        gate = np.full(5, gate.mean())
    elif name == "D-Reverse":
        gate = 1 - gate
    elif name == "D-Rotate":
        gate = np.roll(gate, -1)
    return torch.as_tensor(gate, dtype=torch.float32).view(1, 5, 1)


def network(name, y, seed, device):
    torch.manual_seed(seed)
    return Head(name, fusion(name, y)).to(device)


def weights(y, gamma, device):
    counts = np.bincount(y, minlength=5)
    if not counts.min():
        raise ValueError("Weighted CE requires training examples of every grade")
    raw = (len(y) / (5 * counts)) ** gamma
    return torch.as_tensor(raw / np.mean(raw[y]), dtype=torch.float32, device=device)


class Cache:
    def __init__(self, run, device, load_valid=False):
        self.run = run
        self.device = device
        with np.load(FEATURES, allow_pickle=False) as data:
            self.ids, g = data["image_ids"], data["features"]
        if len(set(self.ids)) != N_TRAIN + N_VALID or g.shape != (len(self.ids), WIDTH):
            raise ValueError("Unexpected global feature IDs or shape")
        if not np.isfinite(g).all():
            raise ValueError("Nonfinite global features")
        self.g = torch.as_tensor(g, dtype=torch.float32, device=device)
        self.train = self.load("train", N_TRAIN)
        self.valid = self.load("valid", N_VALID) if load_valid else None

    def load(self, split, count):
        path = self.run / "tokens" / f"{split}.npy"
        audit = json.loads(path.with_name("audit.json").read_text(encoding="utf-8"))
        ids = path.with_name(f"{split}_ids.npy")
        for source in (path, ids):
            with source.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != audit["output_hashes"][source.name]:
                    raise ValueError(f"Token cache digest mismatch: {source}")
        expected = self.ids[:N_TRAIN] if split == "train" else self.ids[N_TRAIN:]
        if not np.array_equal(np.load(ids, allow_pickle=False), expected):
            raise ValueError(f"Token ID order mismatch: {split}")
        x = np.load(path, mmap_mode="r", allow_pickle=False)
        if x.dtype != np.float32 or x.shape != (count, *SHAPE):
            raise ValueError(f"Unexpected token shape or dtype in {path}")
        resident = torch.empty(x.shape, dtype=torch.float32, device=self.device)
        for start in range(0, count, BATCH):
            source = np.array(x[start:start + BATCH])
            if not np.isfinite(source).all():
                raise ValueError(f"Nonfinite tokens in {path} at row {start}")
            resident[start:start + len(source)].copy_(torch.from_numpy(source))
        return resident

    def batch(self, name, index, valid=False):
        x = self.valid if valid else self.train
        g = self.g[N_TRAIN:] if valid else self.g[:N_TRAIN]
        return g[index], None if name == "C-Global" else x[index]


def group(cache, budget, seed):
    relative = Path(str(budget)) / str(seed)
    with np.load(SOURCE / relative / "base.npz", allow_pickle=False) as source:
        ids, y, folds = (source[key] for key in ("ids", "y", "folds"))
    valid_ids = cache.ids[N_TRAIN:]
    if not np.array_equal(ids[len(y):], valid_ids):
        raise ValueError(f"Validation ID order differs for {relative}")
    if (len(y) != {10: 238, 40: 953}[budget] or folds.shape != y.shape
            or not np.array_equal(np.unique(folds), np.arange(5))
            or not np.array_equal(np.unique(y), np.arange(5))
            or len(set(ids)) != len(ids)):
        raise ValueError(f"Invalid training subset or folds for {relative}")
    positions = {key: i for i, key in enumerate(cache.ids[:N_TRAIN])}
    index = np.array([positions[key] for key in ids[:len(y)]])
    gamma = json.loads((cache.run / "A" / relative / "gamma.json").read_text(encoding="utf-8-sig"))
    if len(gamma) != 6 or any(value not in (0, .25, .5, .75, 1) for value in gamma):
        raise ValueError(f"Invalid gamma values for {relative}")
    return valid_ids, y, folds, index, gamma


def order_key(rows):
    return hashlib.sha256(np.asarray(rows, dtype="<i8").tobytes()).hexdigest()


def train(cache, name, y, rows, gamma, seed, calibration=False, held=None, held_y=None):
    device = cache.device
    model = network(name, y, seed, device)
    weight = weights(y, gamma, device)
    labels = torch.as_tensor(y, dtype=torch.long, device=device)
    index = torch.as_tensor(rows, dtype=torch.long, device=device)
    optim = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=.01)
    random = np.random.default_rng(seed)
    history = []
    order_hashes = []
    diagnostics = []
    start = time.perf_counter()
    if calibration:
        # Cycle full-size batches to time a consistent effective batch.
        blocks = (
            np.resize(order, ((len(order) + BATCH - 1) // BATCH) * BATCH).reshape(-1, BATCH)
            for order in (random.permutation(len(y)) for _ in range(55))
        )
        batches = iter(batch for epoch in blocks for batch in epoch)
        for step in range(55):
            if step == 5:
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                free, total = torch.cuda.mem_get_info(device)
                start = time.perf_counter()
            position = torch.as_tensor(next(batches), device=device)
            update(cache, model, optim, weight, labels, index, position)
        torch.cuda.synchronize(device)
        return {
            "seconds_50_steps": time.perf_counter() - start,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
            "free_bytes_after_warmup": free,
            "total_bytes": total,
        }
    for epoch in range(1, EPOCHS + 1):
        order = random.permutation(len(y))
        order_hashes.append(order_key(rows[order]))
        shuffled = torch.as_tensor(order, device=device)
        epoch_loss = torch.zeros((), device=device)
        for position in shuffled.split(BATCH):
            loss = update(cache, model, optim, weight, labels, index, position)
            epoch_loss += loss * len(position)
        history.append(epoch_loss / len(y))
        if epoch in (1, 20, 50, EPOCHS):
            stats = diagnostic(cache, model, index[:BATCH], weight, held, held_y)
            diagnostics.append({"epoch": epoch, **stats})
    losses = torch.stack(history).tolist()
    if not np.isfinite(losses).all():
        raise ValueError(f"Nonfinite loss for {name}")
    log = {
        "seconds": time.perf_counter() - start,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
        "loss": losses,
        "diagnostics": diagnostics,
        "order_sha256": order_hashes,
    }
    return model, log


@torch.inference_mode()
def diagnostic(cache, model, sample_index, weight, held, held_y):
    model.eval()
    metrics = {
        "gradient_l2": {key: param.grad.norm().item()
                        for key, param in model.named_parameters()}
    }
    if model.name in ("C-Shared", "C-Match", "C-Class", *D):
        _, x = cache.batch(model.name, sample_index)
        attention = model.attention(x)
        center = attention.mean(dim=1, keepdim=True)
        metrics["attention_mean_class_l1"] = (attention - center).abs().sum(dim=-1).mean().item()
        metrics["attention_mean_entropy"] = -(
            attention * attention.clamp_min(1e-30).log()
        ).sum(dim=-1).mean().item()
        if model.name == "C-Match":
            category = model.category(model.project(x).tanh()).transpose(1, 2).softmax(-1)
            center = category.mean(dim=1, keepdim=True)
            metrics["pre_average_mean_class_l1"] = (
                category - center
            ).abs().sum(dim=-1).mean().item()
    if held_y is not None:
        index = torch.as_tensor(held, dtype=torch.long, device=cache.device)
        target = torch.as_tensor(held_y, dtype=torch.long, device=cache.device)
        logits = torch.cat([model(*cache.batch(model.name, batch)) for batch in index.split(BATCH)])
        loss = F.cross_entropy(logits, target, reduction="none")
        metrics["outer_held_ce"] = loss.mean().item()
        metrics["outer_held_weighted_ce"] = (loss * weight[target]).mean().item()
    model.train()
    return metrics


def update(cache, model, optim, weight, labels, index, position):
    optim.zero_grad(set_to_none=True)
    g, x = cache.batch(model.name, index[position])
    target = labels[position]
    # Fixed mean-one training-set weights, divided by batch size.
    loss = (F.cross_entropy(model(g, x), target, reduction="none") * weight[target]).mean()
    loss.backward()
    optim.step()
    return loss.detach()


@torch.inference_mode()
def predict(cache, model, rows=None):
    model.eval()
    valid = rows is None
    if valid:
        rows = np.arange(N_VALID)
    index = torch.as_tensor(rows, dtype=torch.long, device=cache.device)
    probs = torch.cat([model(*cache.batch(model.name, batch, valid)).softmax(1)
                       for batch in index.split(BATCH)]).cpu()
    if not torch.isfinite(probs).all() or (probs < 0).any():
        raise ValueError(f"Invalid {model.name} probabilities")
    torch.testing.assert_close(probs.sum(1), torch.ones(len(probs)), rtol=0, atol=1e-6)
    return probs


def atomic_save(path, writer):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as file:
        writer(file)
    temporary.replace(path)


def fit_or_resume(cache, name, path, y, rows, gamma, seed, held, held_y=None):
    metadata = {
        "name": name,
        "gamma": gamma,
        "seed": seed,
        "epochs": EPOCHS,
        "batch": BATCH,
        "train_sha256": order_key(rows),
        "labels_sha256": order_key(y),
        "held_sha256": order_key(held) if held is not None else None,
        "held_labels_sha256": order_key(held_y) if held_y is not None else None,
    }
    if path.exists():
        result = torch.load(path, map_location="cpu", weights_only=True)
        if result["metadata"] != metadata:
            raise ValueError(f"Checkpoint metadata changed: {path}")
        log = result["log"]
        if held is None and not log.get("reload_label_parity"):
            raise ValueError(f"Checkpoint lacks reload parity: {path}")
        write_log(path, metadata, log)
        return result["probs"].numpy(), log["order_sha256"]
    if cache.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(cache.device)
    model, log = train(cache, name, y, rows, gamma, seed, held=held, held_y=held_y)
    probs = predict(cache, model, held)
    result = {"state": model.state_dict(), "metadata": metadata, "log": log, "probs": probs}
    if held is None:
        candidate = path.with_suffix(".pending")
        atomic_save(candidate, lambda file: torch.save(result, file))
        try:
            replay = network(name, y, seed, cache.device)
            replay.load_state_dict(torch.load(candidate, map_location="cpu", weights_only=True)["state"])
            replay_probs = predict(cache, replay)
            if not torch.equal(probs.argmax(1), replay_probs.argmax(1)):
                raise ValueError(f"Replay predictions changed: {path}")
            log["reload_label_parity"] = True
            log["reload_probability_max_abs_diff"] = (probs - replay_probs).abs().max().item()
        finally:
            candidate.unlink()
    atomic_save(path, lambda file: torch.save(result, file))
    write_log(path, metadata, log)
    print(path, f"{log['seconds']:.1f}s", flush=True)
    return probs.numpy(), log["order_sha256"]


def write_log(path, metadata, log):
    atomic_save(path.with_suffix(".json"), lambda file: file.write(json.dumps(
        {"metadata": metadata, **log}, indent=2, allow_nan=False).encode()))


def run_group(cache, track, budget, seed, oof_only):
    ids, y, folds, rows, gamma = group(cache, budget, seed)
    folder = cache.run / track / str(budget) / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    scores = dict(ids=ids, y=y, folds=folds)
    reference_orders = {}
    for name in C if track == "C" else D:
        models = folder / name
        models.mkdir(exist_ok=True)
        oof = np.empty((len(y), 5), dtype=np.float32)
        for fold in range(5):
            train_mask = folds != fold
            held_mask = ~train_mask
            oof[held_mask], order = fit_or_resume(
                cache, name, models / f"fold{fold}.pth", y[train_mask], rows[train_mask],
                gamma[fold], seed + fold, rows[held_mask], y[held_mask])
            if reference_orders.setdefault(fold, order) != order:
                raise ValueError("Fold batch order differs across models")
        scores[f"oof_{name}"] = oof
        if not oof_only:
            scores[name], order = fit_or_resume(
                cache, name, models / "final.pth", y, rows, gamma[5], seed, None)
            if reference_orders.setdefault("final", order) != order:
                raise ValueError("Final batch order differs across models")
    filename = "oof.npz" if oof_only else "scores.npz"
    atomic_save(folder / filename, lambda file: np.savez(file, **scores))


def calibrate(cache, seed):
    # Only training data and an outer training partition are used, even for full-size timing.
    _, y, folds, rows, gamma = group(cache, 10, seed)
    mask = folds != 0
    counts = []
    for budget in (10, 40):
        for group_seed in SEEDS:
            _, yy, ff, _, _ = group(cache, budget, group_seed)
            counts.extend(np.count_nonzero(ff != k) for k in range(5))
            counts.append(len(yy))
    steps = int(sum((n + BATCH - 1) // BATCH for n in counts) * EPOCHS)
    result = {}
    for name in (*C, *D):
        stats = train(cache, name, y[mask], rows[mask], gamma[0], seed, calibration=True)
        stats["images_per_second"] = BATCH * 50 / stats["seconds_50_steps"]
        stats["estimated_hours_all_groups"] = stats["seconds_50_steps"] / 50 * steps / 3600
        result[name] = stats
        print(name, stats, flush=True)
    result["estimated_hours"] = {
        "C": sum(result[name]["estimated_hours_all_groups"] for name in C),
        "D": sum(result[name]["estimated_hours_all_groups"] for name in D),
        "steps_per_model_all_groups": steps,
    }
    print(result["estimated_hours"], flush=True)
    atomic_save(cache.run / "cd_calibration.json", lambda file: file.write(json.dumps(
        result, indent=2, allow_nan=False).encode()))


def check():
    device = torch.device("cpu")
    torch.set_num_threads(1)
    y = np.repeat(np.arange(5), np.arange(1, 6))
    torch.testing.assert_close(fusion("D-Count", y).flatten(),
                               torch.arange(1, 6) / (torch.arange(1, 6) + 3))
    assert torch.equal(fusion("D-Rotate", y), fusion("D-Count", y).roll(-1, dims=1))
    torch.testing.assert_close(fusion("D-Reverse", y), 1 - fusion("D-Count", y))
    torch.testing.assert_close(fusion("D-Mean", y), fusion("D-Count", y).mean().expand(1, 5, 1))
    assert torch.equal(weights(y, 0, device), torch.ones(5))
    torch.testing.assert_close(weights(y, 1, device), torch.tensor([3., 1.5, 1., .75, .6]))
    torch.manual_seed(17)
    g = torch.randn(2, WIDTH)
    x = torch.randn(2, PATCHES, WIDTH)
    models = {name: network(name, y, 17, device) for name in (*C, *D)}
    for key, match in models["C-Match"].state_dict().items():
        assert torch.equal(match, models["C-Class"].state_dict()[key])
    for name, model in models.items():
        logits = model(g, x)
        assert logits.shape == (2, 5) and logits.isfinite().all()
        logits.sum().backward()
        assert all(parameter.grad is not None for parameter in model.parameters())
        if name in ("C-Shared", "C-Match", "C-Class", *D):
            attention = model.attention(x)
            torch.testing.assert_close(attention.sum(-1), torch.ones_like(attention[..., 0]))
            if name == "C-Match":
                torch.testing.assert_close(attention, models["C-Class"].attention(x).mean(1, keepdim=True))
                assert model.category.weight.grad.abs().sum() > 0
    mixed = models["D-Count"]
    with torch.no_grad():
        for end, name in ((0, "C-Shared"), (1, "C-Class")):
            mixed.gate.fill_(end)
            torch.testing.assert_close(mixed(g, x), models[name](g, x))
        a = models["C-Class"].attention(x)
        s = models["C-Shared"].attention(x)
        mixed.gate.fill_(.5)
        torch.testing.assert_close(mixed.attention(x), .5 * a + .5 * s)
    print("CPU synthetic head checks passed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("track", choices=("check", "calibrate", "C", "D"))
    parser.add_argument("--run-dir", type=Path, default=RUN)
    parser.add_argument("--budget", type=int, choices=(10, 40), action="append")
    parser.add_argument("--seed", type=int, choices=SEEDS, action="append")
    parser.add_argument("--oof-only", action="store_true")
    args = parser.parse_args()
    if args.track == "check":
        check()
        return
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Stage 6.4 training")
    if args.track in ("C", "D"):
        stats = json.loads((args.run_dir / "cd_calibration.json").read_text())
        if not 0 < stats["estimated_hours"][args.track] <= 12:
            raise RuntimeError("Time budget exceeded")
        if args.track == "D":
            trigger = Path("reports/aptos_linear_probe/stage6_4") / args.run_dir.name / "trigger_D.json"
            if json.loads(trigger.read_text())["trigger"] is not True:
                raise RuntimeError("D was not triggered")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    start = time.perf_counter()
    cache = Cache(args.run_dir, device, load_valid=args.track != "calibrate" and not args.oof_only)
    print(f"Resident cache loaded in {time.perf_counter() - start:.1f}s", flush=True)
    if args.track == "calibrate":
        calibrate(cache, (args.seed or SEEDS)[0])
        return
    for budget in args.budget or (10, 40):
        for seed in args.seed or SEEDS:
            if torch.cuda.mem_get_info()[0] < 2**30:
                raise RuntimeError("Insufficient free VRAM")
            run_group(cache, args.track, budget, seed, args.oof_only)


if __name__ == "__main__":
    main()
