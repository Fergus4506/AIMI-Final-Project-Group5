"""Compare adjacent-grade prototypes on the locked APTOS 10% validation pilot."""
import argparse
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from prepare_aptos_lp_stage1 import grade_counts, read_csv, read_json, require, sha256
from run_aptos_lp_stage2 import GRADES, score, verified


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "artifacts/aptos_lp"
PILOT = ROOT / ".worktrees/retfound-green/artifacts"
SUBSET = "seed42_10pct.csv"


def unit_rows(matrix):
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    require(np.isfinite(norms).all() and (norms > 0).all(), "Invalid vector norm")
    return matrix / norms


def run(output):
    inputs = {}
    stage1 = BASE / "stage1_venv"
    audit_path = stage1 / "audit.json"
    audit = read_json(audit_path)
    inputs[str(audit_path.relative_to(ROOT))] = sha256(audit_path)
    paths = [PILOT / "stage3/aptos_reference.csv", PILOT / "stage4/aptos_reference.npz"]
    for path in paths:
        expected = next(v for k, v in audit["inputs_sha256"].items()
                        if Path(k.replace("\\", "/")).name == path.name)
        verified(path, expected)
        inputs[str(path.relative_to(ROOT))] = expected
    reference = read_csv(paths[0])
    with np.load(paths[1], allow_pickle=False) as cache:
        ids = cache["image_ids"].tolist()
        features = cache["features"]
    require(ids == [r["image_id"] for r in reference] and len(set(ids)) == len(ids)
            and features.shape == (len(ids), 384), "Invalid cache alignment or shape")
    position = {image_id: i for i, image_id in enumerate(ids)}

    def split(filename, size):
        path = stage1 / filename
        digest = audit["manifests"][filename]["sha256"]
        rows = read_csv(verified(path, digest))
        inputs[str(path.relative_to(ROOT))] = digest
        keys = [r["image_id"] for r in rows]
        require(len(keys) == len(set(keys)) == size, f"Invalid IDs in {filename}")
        indices = [position[key] for key in keys]
        for row, index in zip(rows, indices):
            require(all(row[k] == reference[index][k] for k in ("grade", "pixel_sha256")),
                    f"Reference mismatch: {row['image_id']}")
        grade_counts(rows)
        return (keys, unit_rows(features[indices].astype(np.float64)),
                np.array([int(r["grade"]) for r in rows]), {r["pixel_sha256"] for r in rows})

    train_ids, train, labels, train_hashes = split(SUBSET, 238)
    val_ids, validation, truth, val_hashes = split("validation.csv", 421)
    require(set(train_ids).isdisjoint(val_ids) and train_hashes.isdisjoint(val_hashes),
            "Training and validation overlap")
    counts = np.bincount(labels, minlength=5)
    means = np.stack([train[labels == grade].mean(axis=0) for grade in GRADES])
    midpoints = (means[:-2] + means[2:]) / 2
    np.save(output / "means.npy", means, allow_pickle=False)
    candidates = []
    for lam in (0, 2, 5):
        weights = np.zeros(5)
        weights[1:4] = lam / (counts[1:4] + lam)
        prototypes = means.copy()
        w = weights[1:4, None]
        prototypes[1:4] = (1 - w) * means[1:4] + w * midpoints
        np.save(output / f"prototypes_{lam}.npy", prototypes, allow_pickle=False)
        similarities = validation @ unit_rows(prototypes).T
        require(np.isfinite(similarities).all(), "Nonfinite cosine similarity")
        predictions = similarities.argmax(axis=1)
        with (output / f"validation_{lam}.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["image_id", "true_grade", "predicted_grade", *[f"cos{g}" for g in GRADES]])
            writer.writerows([key, actual, pred, *values] for key, actual, pred, values
                             in zip(val_ids, truth, predictions, similarities, strict=True))
        candidates.append({"lambda": lam, "weights": weights.tolist(), **score(truth, predictions)})

    baseline = BASE / "stage2_low" / SUBSET
    linear = read_csv(baseline)
    inputs[str(baseline.relative_to(ROOT))] = sha256(baseline)
    require([r["image_id"] for r in linear] == val_ids and
            [int(r["true_grade"]) for r in linear] == truth.tolist(), "Linear baseline mismatch")
    preds = np.array([int(r["predicted_grade"]) for r in linear])
    require(np.isin(preds, GRADES).all(), "Invalid linear prediction")
    baseline_metrics = score(truth, preds)
    require(f"{baseline_metrics['macro_f1']:.2%}" == "54.74%", "Unexpected linear baseline")
    best = max(candidates, key=lambda c: (c["macro_f1"], -c["lambda"]))
    result = {"python": sys.executable, "version": sys.version.split()[0], "numpy": np.__version__,
              "inputs_sha256": inputs, "train_counts": counts.tolist(), "id_overlap": 0,
              "pixel_hash_overlap": 0, "candidates": candidates, "chosen_lambda": best["lambda"],
              "linear": baseline_metrics}
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=BASE / "stage3_prototype")
    output = parser.parse_args().output
    require(Path(sys.prefix).resolve() == (ROOT / ".venv").resolve(), "Use the project .venv")
    require(not output.exists(), "Choose a fresh output directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".stage3-", dir=output.parent) as tmp:
        staging = Path(tmp) / "results"
        staging.mkdir()
        run(staging)
        staging.rename(output)
    print(output)


if __name__ == "__main__":
    main()
