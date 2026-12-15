"""Fit Stage 7 LP candidates using training labels and export unlabeled scores."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from prepare_aptos_lp_stage1 import read_csv, read_json, require, sha256
from run_aptos_lp_stage2 import fit, softmax, verified

BASE = Path("artifacts/aptos_lp")
STAGE1 = BASE / "stage1_venv"
STAGE6 = BASE / "stage6/run01"
RUN = BASE / "stage7/run01"
CS = (0.01, 0.1, 1.0, 10.0)
COUNTS = {5: 119, 10: 238, 20: 476, 40: 953, 100: 2383}
SEEDS = (17, 42, 2026)


def archived(arm, budget, seed, suffix):
    folder = "main" if arm == "A1" else "a0_check"
    return STAGE6 / "eval" / folder / f"{arm}_{budget}_{seed}_{suffix}"


def load_features(path, expected, ids, key):
    with np.load(verified(path, expected), allow_pickle=False) as z:
        positions = {image_id: idx for idx, image_id in enumerate(z["image_ids"])}
        require(len(positions) == len(z["image_ids"]) == 2804 and set(positions) == set(ids),
                f"Unexpected feature IDs in {path}")
        features = z[key][[positions[i] for i in ids]]
    require(features.shape == (2804, 384) and np.isfinite(features).all(),
            f"Invalid features in {path}")
    return np.column_stack((features, np.ones(len(ids))))


def main():
    require(sys.prefix != sys.base_prefix, "Use the project virtual environment")
    start = perf_counter()
    source_hashes = {}

    def record(path):
        source_hashes[str(path)] = sha256(path)
        return path

    audit = read_json(record(STAGE1 / "audit.json"))

    def manifest(name):
        path = verified(STAGE1 / name, audit["manifests"][name]["sha256"])
        return {row["image_id"]: int(row["grade"]) for row in read_csv(record(path))}

    train = manifest("train.csv")
    with np.load(record(archived("A1", 10, 17, "predictions.npz")), allow_pickle=False) as saved:
        val_ids = saved["image_ids"]
    ids = [*train, *val_ids]
    require(len(train) == 2383 and len(val_ids) == 421 and len(set(ids)) == 2804,
            "Unexpected train or validation identities")
    a0 = BASE / "pilot_import/stage4/aptos_reference.npz"
    a1 = STAGE6 / "A1/features.npz"
    a0_sha = next(digest for path, digest in audit["inputs_sha256"].items()
                  if Path(path).name == a0.name)
    a1_sha = read_json(record(a1.with_name("extract.json")))["sha256"]
    features = {
        "A0": load_features(record(a0), a0_sha, ids, "features"),
        "A1": load_features(record(a1), a1_sha, ids, "features"),
    }
    old = read_json(record(BASE / "stage4/baseline/run04/metrics.json"))["runs"]
    train_pos = {i: j for j, i in enumerate(train)}
    output = RUN / "lp"
    require(not output.exists(), f"Output exists: {output}")
    RUN.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".lp-", dir=RUN) as temp:
        run = Path(temp) / "lp"
        for arm, matrix in features.items():
            for budget, count in COUNTS.items():
                for seed in SEEDS if budget != 100 else (17,):
                    name = "train.csv" if budget == 100 else f"seed{seed}_{budget:02d}pct.csv"
                    labels = train if budget == 100 else manifest(name)
                    require(len(labels) == count and all(train.get(i) == y for i, y in labels.items()),
                            f"Invalid nested training labels in {name}")
                    x = matrix[[train_pos[i] for i in labels]]
                    y = np.asarray(list(labels.values()))
                    vx = matrix[len(train):]
                    weights, probabilities, trials = [], [], []
                    for c in CS:
                        tick = perf_counter()
                        w, diagnostics = fit(x, y, c)
                        p = softmax(vx @ w)
                        require(p.shape == (421, 5) and np.isfinite(p).all()
                                and np.allclose(p.sum(1), 1, rtol=0, atol=1e-12),
                                f"Invalid scores for {arm}/{budget}/{seed}/{c}")
                        weights.append(w)
                        probabilities.append(p)
                        trials.append(dict(C=c, seconds=perf_counter() - tick, **diagnostics))
                    reference = old[name] if arm == "A0" else None
                    replay = {}
                    if budget in (10, 40):
                        reference = read_json(record(archived(arm, budget, seed, "metrics.json")))
                        historical_c = reference["selected"]["C"]
                        with np.load(record(archived(arm, budget, seed, "predictions.npz")),
                                     allow_pickle=False) as saved:
                            np.testing.assert_array_equal(val_ids, saved["image_ids"])
                            np.testing.assert_array_equal(probabilities[CS.index(historical_c)].argmax(1),
                                                          saved["pred"])
                        replay.update(selected_argmax_match=True, historical_C=historical_c)
                    if reference is not None:
                        losses = [abs(trial["loss"] - saved["loss"])
                                  for trial, saved in zip(trials, reference["candidates"], strict=True)]
                        require(max(losses) <= 1e-8, "Historical objective mismatch")
                        replay.update(max_training_loss_delta=max(losses))
                    folder = run / arm / str(budget) / str(seed)
                    folder.mkdir(parents=True)
                    np.savez(folder / "scores.npz", ids=val_ids, probs=np.stack(probabilities), C=CS)
                    np.save(folder / "weights.npy", np.stack(weights), allow_pickle=False)
                    reloaded = np.load(folder / "weights.npy", allow_pickle=False)
                    for p, w in zip(probabilities, reloaded, strict=True):
                        np.testing.assert_allclose(softmax(vx @ w), p, rtol=0, atol=1e-12)
                    payload = dict(arm=arm, budget=budget, seed=seed, train_count=count,
                                   train_manifest=name, train_manifest_sha256=audit["manifests"][name]["sha256"],
                                   feature_sha256=a0_sha if arm == "A0" else a1_sha,
                                   scores_sha256=sha256(folder / "scores.npz"),
                                   weights_sha256=sha256(folder / "weights.npy"), candidates=trials,
                                   historical_replay=replay)
                    (folder / "fit.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
                    print(arm, budget, seed, sum(t["seconds"] for t in trials), replay, flush=True)
        summary = dict(seconds=perf_counter() - start, source_sha256=source_hashes,
                       files_sha256={str(p.relative_to(run)): sha256(p) for p in sorted(run.rglob("*"))
                                     if p.is_file()})
        (run / "integrity.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        run.rename(output)


if __name__ == "__main__":
    main()
