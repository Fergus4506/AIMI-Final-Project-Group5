"""Fit Stage 7 token heads using training labels and unlabeled validation inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

import stage64_cd as cd
from stage65_fit import EPOCHS, checked_rows, fit

RUN = cd.BASE / "stage7/run01"
BUDGETS = {"A0": (10, 40), "A1": (5, 20, 100)}
HEADS = {"A0": ("D-Count",), "A1": ("C-Match", "D-Mean", "D-Count")}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, record):
    body = json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n"
    cd.atomic_save(path, lambda stream: stream.write(body.encode("utf-8")))


class BranchCache(cd.Cache):
    def __init__(self, branch, device):
        self.device = device
        self.run = cd.RUN if branch == "A1" else RUN / "A0"
        audit_path = self.run / "tokens/audit.json"
        features_path = cd.FEATURES if branch == "A1" else self.run / "tokens/features.npz"
        features_hash = digest(features_path)
        if branch == "A0":
            audited = json.loads(audit_path.read_text(encoding="utf-8"))
            if features_hash != audited["output_hashes"][features_path.name]:
                raise ValueError(f"Global feature digest mismatch: {features_path}")
        with np.load(features_path, allow_pickle=False) as source:
            self.ids, global_features = source["image_ids"], source["features"]
        count = cd.N_TRAIN + cd.N_VALID
        if (self.ids.shape != (count,) or len(set(self.ids)) != count
                or global_features.shape != (count, cd.WIDTH)
                or not np.isfinite(global_features).all()):
            raise ValueError(f"Invalid global feature cache: {features_path}")
        self.g = torch.as_tensor(global_features, dtype=torch.float32, device=device)
        self.train = self.load("train", cd.N_TRAIN)
        self.valid = self.load("valid", cd.N_VALID)
        self.sources = {str(features_path): features_hash, str(audit_path): digest(audit_path)}


def training_inputs(path, cache):
    with np.load(path, allow_pickle=False) as source:
        rows = checked_rows(source["rows"], cd.N_TRAIN)
        y, folds, gamma = (source[key] for key in ("y", "folds", "gamma"))
        if "ids" in source:
            np.testing.assert_array_equal(source["ids"], cache.ids[rows])
    if (y.shape != rows.shape or y.dtype.kind not in "iu"
            or folds.shape != rows.shape or folds.dtype.kind not in "iu"
            or not np.array_equal(np.unique(y), np.arange(5))
            or not np.array_equal(np.unique(folds), np.arange(5))
            or gamma.shape != (6,) or not np.isin(gamma, (0, .25, .5, .75, 1)).all()):
        raise ValueError(f"Invalid training inputs: {path}")
    for fold in range(5):
        if not np.array_equal(np.unique(y[folds != fold]), np.arange(5)):
            raise ValueError(f"Fit excludes a grade in fold {fold}: {path}")
    return y.astype(np.int64), folds, rows, gamma


def replay(cache, name, y, seed, checkpoint, rows=None, expected=None):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = cd.network(name, y, seed, cache.device)
    model.load_state_dict(saved["state"])
    probs = cd.predict(cache, model, rows).numpy()
    if expected is None:
        # Stage 6.5 final checkpoints contain no cached validation probabilities.
        # Rebuild the head independently and load tensors directly onto the target.
        direct = torch.load(checkpoint, map_location=cache.device, weights_only=True)
        other = cd.network(name, y, seed, cache.device)
        other.load_state_dict(direct["state"])
        expected = cd.predict(cache, other, rows).numpy()
    np.testing.assert_array_equal(probs.argmax(1), expected.argmax(1))
    np.testing.assert_allclose(probs, expected, atol=1e-6, rtol=0)
    return probs, float(np.abs(probs - expected).max())


def fit_head(cache, branch, budget, seed, name):
    relative = Path(branch) / str(budget) / str(seed)
    inputs = RUN / "data" / relative / "train.npz"
    dest = RUN / "fit" / relative / name
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "identity.json"
    code = [Path(__file__), Path(cd.__file__), Path(fit.__code__.co_filename)]
    identity = {
        "branch": branch, "budget": budget, "seed": seed, "head": name,
        "sources": {**cache.sources, **{str(p): digest(p) for p in [inputs, *code]}},
    }
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != identity:
            raise ValueError(f"Run inputs changed: {path}")
    else:
        save_json(path, identity)
    audit_path = dest / "audit.json"
    if audit_path.exists():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        for key, sha in audit["outputs"].items():
            if digest(dest / key) != sha:
                raise ValueError(f"Completed artifact digest mismatch: {dest / key}")
        print(f"verified {dest}", flush=True)
        return

    y, folds, rows, gamma = training_inputs(inputs, cache)
    if cache.device.type == "cuda": torch.cuda.reset_peak_memory_stats()
    scores = {"ids": cache.ids[cd.N_TRAIN:]}
    records = []
    start = time.perf_counter()
    if name == "D-Count":
        pooled = np.full((len(y), len(EPOCHS), 5), np.nan, dtype=np.float32)
        raw = np.empty((cd.N_VALID, len(EPOCHS), 5), dtype=np.float32)
        for fold in range(6):
            tr = folds != fold
            held = rows[~tr] if fold < 5 else None
            fit_seed = seed + fold if fold < 5 else seed
            directory = dest / (f"outer{fold}" if fold < 5 else "final")
            trajectory_start = time.perf_counter()
            predictions = fit(cache, name, y[tr], rows[tr], float(gamma[fold]),
                              fit_seed, held, .01, directory)
            differences = {}
            for index, epoch in enumerate(EPOCHS):
                probs, error = replay(cache, name, y[tr], fit_seed, directory / f"{epoch}.pth",
                                      held, predictions[epoch])
                differences[str(epoch)] = error
                if fold < 5:
                    pooled[~tr, index] = probs
                else:
                    raw[:, index] = probs
            records.append({"fit": directory.name, "seconds": time.perf_counter() - trajectory_start,
                            "reload_max_abs_diff": differences})
            print(branch, budget, seed, name, records[-1], flush=True)
        if not np.isfinite(pooled).all():
            raise ValueError(f"Incomplete OOF coverage: {dest}")
        scores.update(raw=raw, pooled=pooled)
    else:
        final = dest / "final"
        final.mkdir(exist_ok=True)
        checkpoint = final / "100.pth"
        probs, _ = cd.fit_or_resume(cache, name, checkpoint, y, rows, float(gamma[5]), seed, None)
        scores["T0"], error = replay(cache, name, y, seed, checkpoint, expected=probs)
        records.append({"fit": "final", "seconds": time.perf_counter() - start,
                        "reload_max_abs_diff": {"100": error}})

    score_path = dest / "scores.npz"
    cd.atomic_save(score_path, lambda stream: np.savez(stream, **scores))
    with np.load(score_path, allow_pickle=False) as saved:
        for key, values in scores.items():
            np.testing.assert_array_equal(saved[key], values)
    outputs = [path, score_path, *sorted(dest.glob("*/*.pth")), *sorted(dest.glob("*/*.json"))]
    save_json(audit_path, {
        "outputs": {p.relative_to(dest).as_posix(): digest(p) for p in outputs},
        "peak_bytes": torch.cuda.max_memory_allocated() if cache.device.type == "cuda" else 0,
        "fits": records,
        "seconds": time.perf_counter() - start,
    })
    print(f"completed {dest}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branch", choices=("all", *BUDGETS), default="all")
    parser.add_argument("--budget", type=int)
    parser.add_argument("--seed", type=int, choices=cd.SEEDS)
    parser.add_argument("--head", choices=HEADS["A1"])
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    branches = BUDGETS if args.branch == "all" else (args.branch,)
    groups = [(branch, budget, seed, head)
              for branch in branches for budget in BUDGETS[branch] for seed in cd.SEEDS
              for head in HEADS[branch]
              if args.budget in (None, budget) and args.seed in (None, seed)
              and args.head in (None, head)]
    if not groups:
        parser.error("No training groups match the requested filters")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    for branch in branches:
        selected = [group for group in groups if group[0] == branch]
        if selected:
            start = time.perf_counter()
            cache = BranchCache(branch, device)
            print(f"{branch} cache loaded in {time.perf_counter() - start:.1f}s", flush=True)
            for group in selected:
                if device.type == "cuda" and torch.cuda.mem_get_info()[0] < 2**30:
                    raise RuntimeError("VRAM minimum")
                receipt = RUN / "data" / branch / str(group[1]) / str(group[2]) / "receipt.json"
                since = time.perf_counter()
                while not receipt.exists() and time.perf_counter() - since < 900:
                    time.sleep(3)
                assert digest(receipt.with_name("train.npz")) == json.loads(receipt.read_text(encoding="utf-8"))["train_sha256"]
                fit_head(cache, *group)
            del cache


if __name__ == "__main__":
    main()
