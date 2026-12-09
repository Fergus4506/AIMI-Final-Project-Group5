"""Audit the pilot APTOS cache and prepare reproducible phase-one manifests."""
import argparse
from collections import Counter
import csv
from hashlib import file_digest
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np


GRADES = range(5)
SEEDS = (17, 42, 2026)
BUDGETS = (5, 10, 20, 40)
FIELDS = ("image_id", "grade", "pixel_sha256")
CHECKPOINT_SHA256 = "431de5dbc1bebbb32f60e2c0bcf8daa4f8bcbf06f7cb1e1dc97ec589713942e1"


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def grade_counts(rows):
    counts = Counter(int(row["grade"]) for row in rows)
    require(set(counts) == set(GRADES), "Expected all five DR grades")
    return dict(sorted(counts.items()))


def audit_cache(artifacts, labels_path, checkpoint_path):
    sources = {}
    stage3 = artifacts / "stage3"
    stage4 = artifacts / "stage4"
    audit3 = read_json(stage3 / "audit.json")
    audit4 = read_json(stage4 / "audit.json")
    for path in (stage3 / "audit.json", stage4 / "audit.json", labels_path, checkpoint_path):
        sources[str(path)] = sha256(path)
    require(
        sources[str(labels_path)] == audit3["sources"]["aptos"]["labels_sha256"],
        "Official APTOS labels differ from pilot input",
    )
    require(
        sources[str(checkpoint_path)] == audit4["checkpoint"]["sha256"] == CHECKPOINT_SHA256
        and audit4["checkpoint"]["release"] == "v0.1",
        "Checkpoint differs from the approved pilot release",
    )
    official_labels = {row["id_code"]: row["diagnosis"] for row in read_csv(labels_path)}

    splits = {}
    for name, size in (("aptos_reference", 2804), ("aptos_test", 700)):
        manifest = stage3 / f"{name}.csv"
        cache = stage4 / f"{name}.npz"
        metadata = audit4["splits"][name]
        sources[str(manifest)] = sha256(manifest)
        sources[str(cache)] = sha256(cache)
        require(
            sources[str(manifest)] == audit3["manifests"][name]["sha256"]
            == metadata["manifest_sha256"] and sources[str(cache)] == metadata["feature_sha256"],
            f"Manifest or cache hash mismatch: {name}",
        )
        rows = [{field: row[field] for field in FIELDS} for row in read_csv(manifest)]
        ids = [row["image_id"] for row in rows]
        require(len(ids) == len(set(ids)) == size, f"Unexpected rows or duplicate IDs: {name}")
        require(all(official_labels[row["image_id"]] == row["grade"] for row in rows),
                f"Grade mismatch against official labels: {name}")
        grade_counts(rows)
        with np.load(cache, allow_pickle=False) as saved:
            features = saved["features"]
            require(features.shape == (size, 384), f"Unexpected feature shape: {name}")
            require(np.isfinite(features).all(), f"Non-finite features: {name}")
            require(np.array_equal(saved["image_ids"], ids), f"Cache/manifest order mismatch: {name}")
        splits[name] = rows
    return splits, sources, audit4


def stratified_orders(rows, seed):
    rng = np.random.default_rng(seed)
    return {
        grade: rng.permutation(sorted(row["image_id"] for row in rows if int(row["grade"]) == grade))
        for grade in GRADES
    }


def validation_ids(reference):
    counts = grade_counts(reference)
    total = len(reference)
    quotas = {grade: divmod(421 * counts[grade], total) for grade in GRADES}
    remaining = 421 - sum(base for base, _ in quotas.values())
    extra = set(sorted(GRADES, key=lambda grade: (-quotas[grade][1], grade))[:remaining])
    return {
        image_id
        for grade, ids in stratified_orders(reference, 42).items()
        for image_id in ids[:quotas[grade][0] + (grade in extra)]
    }


def verify_disjoint(splits):
    for key in ("image_id", "pixel_sha256"):
        values = [row[key] for rows in splits.values() for row in rows]
        require(all(values) and len(values) == len(set(values)), f"Missing or duplicate {key}")


def write_manifest(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return {"count": len(rows), "by_grade": grade_counts(rows), "sha256": sha256(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-artifacts", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "Choose a new output directory")
    inputs, hashes, pilot = audit_cache(args.pilot_artifacts, args.labels, args.checkpoint)
    reference = inputs["aptos_reference"]
    selected = validation_ids(reference)
    splits = {
        "train": [row for row in reference if row["image_id"] not in selected],
        "validation": [row for row in reference if row["image_id"] in selected],
        "test": inputs["aptos_test"],
    }
    verify_disjoint(splits)
    train = splits["train"]
    by_id = {row["image_id"]: row for row in train}
    protocol = {
        "grades": list(GRADES),
        "validation_seed": 42,
        "subset_seeds": SEEDS,
        "budget_percentages": BUDGETS,
        "N": len(train),
        "V": len(splits["validation"]),
        "primary_metric": "Macro-F1 across grades 0–4, F1=0 for zero denominator",
        "secondary_metrics": ["Accuracy", "Recall per grade", "Confusion matrix"],
        "linear_head": {
            "input": "raw frozen 384-dimensional global embedding",
            "solver": "lbfgs",
            "objective": "multinomial softmax with L2, intercept, no class weights",
            "C_candidates": [0.01, 0.1, 1, 10],
            "selection": "highest validation Macro-F1; ties choose smaller C; all candidates converge",
        },
        "test_policy": "Score once after settings are locked; previously evaluated in the pilot",
        "patient_ids": "Unavailable in the official label file; verified exact pixel hashes",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".phase1-", dir=args.output.parent) as temporary:
        staging = Path(temporary)
        files = {f"{name}.csv": write_manifest(staging / f"{name}.csv", rows)
                 for name, rows in splits.items()}
        for seed in SEEDS:
            orders = stratified_orders(train, seed)
            previous = set()
            for budget in BUDGETS:
                ids = {image_id for order in orders.values()
                       for image_id in order[:max(1, (len(order) * budget + 50) // 100)]}
                require(previous < ids, f"Non-nested subsets for seed {seed} at {budget}%")
                filename = f"seed{seed}_{budget:02d}pct.csv"
                files[filename] = write_manifest(staging / filename, [by_id[key] for key in sorted(ids)])
                previous = ids
        audit = {
            "environment": {"python": platform.python_version(), "numpy": np.__version__},
            "inputs_sha256": hashes,
            "features": {"checkpoint": pilot["checkpoint"], "preprocess": pilot["preprocess"],
                         "model": pilot["model"], "shapes": [[2804, 384], [700, 384]],
                         "nonfinite_count": 0},
            "protocol": protocol,
            "manifests": files,
        }
        (staging / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        staging.rename(args.output)


if __name__ == "__main__":
    main()
