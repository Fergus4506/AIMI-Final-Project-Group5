"""Evaluate whole-image Stage 6 embeddings with the Stage 5 B0 linear-probe protocol."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from stage5_heads import CS, SEEDS, BUDGETS, linear, read_manifest, sha256, check

ROOT = Path(__file__).resolve().parents[1]
STAGE1 = ROOT / "artifacts/aptos_lp/stage1_venv"
BASE = ROOT / "artifacts/aptos_lp"
FEATURE_ROOT = BASE / "stage6/run01"
STAGE5 = BASE / "stage5/heads/run01"
OUTPUT_ROOT = FEATURE_ROOT / "eval"


def score_vector(metrics):
    return np.asarray([metrics["accuracy"], metrics["macro_f1"], *metrics["recall"]], dtype=float)


def read_prediction(path):
    with np.load(path, allow_pickle=False) as z:
        return z["image_ids"].astype(str), z["truth"].astype(np.int64), z["pred"].astype(np.int64)


def load_embedding(path, ids):
    check(path.is_file(), f"Missing features: {path}")
    with np.load(path, allow_pickle=False) as z:
        check({"image_ids", "features"}.issubset(z.files), f"Missing arrays in {path}")
        found, features = z["image_ids"].tolist(), z["features"]
    check(found == ids, f"Feature image_ids must exactly match Stage 1 train+validation order: {path}")
    check(features.shape == (2804, 384) and features.dtype == np.float32 and np.isfinite(features).all(),
          f"Expected finite float32 features [2804,384]: {path}")
    return features


def stage5_reference(prediction, selected, candidates, metrics, pred_path, ids, truth):
    """Require exact agreement with the archived Stage 5 B0 result for the same split."""
    stored = json.loads(metrics.read_text(encoding="utf-8-sig"))
    stored_ids, stored_truth, stored_pred = read_prediction(pred_path)
    check(stored_ids.tolist() == ids and np.array_equal(stored_truth, truth),
          f"Stage 5 B0 split mismatch: {pred_path}")
    check(np.array_equal(stored_pred, prediction), f"A0 predictions do not match stored Stage 5 B0: {pred_path}")
    stored_selected = stored.get("selected", {})
    check(stored_selected.get("C") == selected.get("C"), f"A0 selected C differs from Stage 5 B0: {metrics}")
    for key in ("accuracy", "macro_f1", "recall", "confusion_matrix"):
        check(np.allclose(np.asarray(stored_selected.get(key)), np.asarray(selected.get(key)), atol=1e-12, rtol=0),
              f"A0 {key} differs from Stage 5 B0: {metrics}")
    stored_candidates = stored.get("candidates", [])
    check(len(stored_candidates) == len(candidates) and
          all(a.get("C") == b.get("C") and a.get("accuracy") == b.get("accuracy") and
              a.get("macro_f1") == b.get("macro_f1") and a.get("recall") == b.get("recall")
              for a, b in zip(stored_candidates, candidates)),
          f"A0 candidate results differ from Stage 5 B0: {metrics}")
    return stored


def passed(values, reference, full_accuracy, full_exception=False):
    """Same win, macro-F1, accuracy, and zero-recall gate as stage5_audit.py."""
    delta = values.mean(axis=0) - reference.mean(axis=0)
    wins = int(np.sum(values[:, 0] > reference[:, 0]))
    zeros = [f"{seed}/DR{g}" for seed, row in zip(SEEDS, values) for g, recall in enumerate(row[2:]) if recall == 0]
    accuracy_ok = delta[0] >= .01 or (full_exception and values[:, 0].mean() >= full_accuracy and delta[0] > 0)
    ok = not zeros and wins >= 2 and delta[1] >= -.01000001 and accuracy_ok
    return {"pass": bool(ok), "wins": wins, "delta_accuracy_pp": float(delta[0] * 100),
            "delta_macro_f1_pp": float(delta[1] * 100), "zero_recall": zeros,
            "full_accuracy_reference": float(full_accuracy)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arms", nargs="+", choices=("A1", "A2"), default=[])
    ap.add_argument("--report", default="main", help="Fresh report directory name")
    args = ap.parse_args()
    check(Path.cwd() == ROOT and Path(sys.prefix).resolve() == ROOT / ".venv", "Use repo .venv from repo root")
    check(args.report and all(c.isalnum() or c in "-_" for c in args.report), "Unsafe report name")
    check(len(args.arms) == len(set(args.arms)), "Duplicate arm")
    check(not ("A2" in args.arms and "A1" not in args.arms), "A2 evaluation requires A1 for its paired gate")

    audit = json.loads((STAGE1 / "audit.json").read_text(encoding="utf-8-sig"))
    train_path = STAGE1 / "train.csv"
    check(sha256(train_path) == audit["manifests"]["train.csv"]["sha256"], "Training manifest hash")
    with train_path.open(encoding="utf-8-sig") as f:
        train_ids = [r["image_id"] for r in csv.DictReader(f)]
    val_ids, val_y = read_manifest(STAGE1 / "validation.csv", audit["manifests"]["validation.csv"])
    ids = train_ids + val_ids
    check(len(ids) == 2804 and len(set(ids)) == 2804 and len(val_ids) == 421, "Unexpected Stage 1 split")

    raw_path = BASE / "pilot_import/stage4/aptos_reference.npz"
    raw_hash = sha256(raw_path)
    expected = next(h for name, h in audit["inputs_sha256"].items() if Path(name).name == raw_path.name)
    check(raw_hash == expected, "A0 original feature cache hash mismatch")
    with np.load(raw_path, allow_pickle=False) as z:
        raw_ids, raw_features = z["image_ids"].tolist(), z["features"]
    pos = {image_id: i for i, image_id in enumerate(raw_ids)}
    check(all(image_id in pos for image_id in ids), "A0 cache misses Stage 1 train or validation IDs")
    # Preserve the original cache dtype for bit-for-bit parity with Stage 5 B0.
    features = {"A0": raw_features[[pos[i] for i in ids]]}
    check(features["A0"].shape == (2804, 384) and np.isfinite(features["A0"]).all(), "Invalid A0 cache")
    hashes = {"A0": raw_hash}
    for arm in args.arms:
        path = FEATURE_ROOT / arm / "features.npz"
        features[arm] = load_embedding(path, ids)
        hashes[arm] = sha256(path)

    report = OUTPUT_ROOT / args.report
    check(report.resolve().is_relative_to(OUTPUT_ROOT.resolve()), "Invalid report path")
    check(not report.exists(), f"Output exists; choose a fresh --report: {report}")
    report.mkdir(parents=True)

    full_metrics = json.loads((BASE / "stage4/baseline/run04/metrics.json").read_text(encoding="utf-8-sig"))["runs"]
    full_accuracy = next(c["accuracy"] for c in full_metrics["train.csv"]["candidates"]
                         if c["C"] == full_metrics["train.csv"]["selected_C"])
    runs, candidate_rows, summary_rows, paired_rows, confusion_rows = {}, [], [], [], []
    for budget in BUDGETS:
        for arm in ("A0", *args.arms):
            data = features[arm]
            val_x = data[len(train_ids):]
            yv = val_y
            seed_scores = []
            for seed in SEEDS:
                manifest = f"seed{seed}_{budget:02d}pct.csv"
                sampled_ids, sampled_y = read_manifest(STAGE1 / manifest, audit["manifests"][manifest])
                train_pos = {image_id: i for i, image_id in enumerate(train_ids)}
                check(all(i in train_pos for i in sampled_ids), f"Sample IDs outside train split: {manifest}")
                x = data[[train_pos[i] for i in sampled_ids]]
                result = linear(x, sampled_y, val_x, yv)  # exact Stage 5 B0 function and tie rule
                _, pred, _, candidates, chosen, _, _ = result
                candidate_rows.extend({"arm": arm, "budget": budget, "seed": seed, **row} for row in candidates)
                pred_file = report / f"{arm}_{budget}_{seed}_predictions.npz"
                np.savez_compressed(pred_file, image_ids=np.asarray(val_ids), truth=val_y, pred=pred)
                metrics_file = report / f"{arm}_{budget}_{seed}_metrics.json"
                metrics_file.write_text(json.dumps({"arm": arm, "budget": budget, "seed": seed,
                    "train_count": len(sampled_ids), "train_manifest_sha256": audit["manifests"][manifest]["sha256"],
                    "feature_sha256": hashes[arm], "selected": chosen, "candidates": candidates},
                    indent=2, allow_nan=False) + "\n", encoding="utf-8")
                if arm == "A0":
                    stage5_reference(pred, chosen, candidates,
                                     STAGE5 / "B0" / str(budget) / str(seed) / "metrics.json",
                                     STAGE5 / "B0" / str(budget) / str(seed) / "predictions.npz", val_ids, val_y)
                for grade, row in enumerate(chosen["confusion_matrix"]):
                    confusion_rows.append({"arm": arm, "budget": budget, "seed": seed,
                                           "true_grade": grade, **{f"pred_{j}": int(row[j]) for j in range(5)}})
                runs[arm, budget, seed] = {"pred": pred, "selected": chosen, "ids": val_ids}
                seed_scores.append(score_vector(chosen))
                summary_rows.append({"budget": budget, "arm": arm, "seed": seed, "C": chosen["C"],
                    "accuracy": chosen["accuracy"], "macro_f1": chosen["macro_f1"],
                    **{f"recall_{g}": chosen["recall"][g] for g in range(5)},
                    "zero_recall": ",".join(str(g) for g, v in enumerate(chosen["recall"]) if v == 0)})
            reference = np.asarray([score_vector(runs["A0", budget, seed]["selected"]) for seed in SEEDS])
            values = np.asarray(seed_scores)
            if arm != "A0":
                gate = passed(values, reference, full_accuracy, full_exception=True)
                for seed in SEEDS:
                    ref_pred = runs["A0", budget, seed]["pred"]
                    pred = runs[arm, budget, seed]["pred"]
                    paired_rows.append({"budget": budget, "comparison": f"{arm}-A0", "seed": seed,
                        "delta_accuracy_pp": float(100 * np.mean(pred == val_y) - 100 * np.mean(ref_pred == val_y)),
                        "delta_macro_f1_pp": float(100 * (runs[arm, budget, seed]["selected"]["macro_f1"]-
                                                          runs["A0", budget, seed]["selected"]["macro_f1"])),
                        "base_only_correct": int(np.sum((ref_pred == val_y) & (pred != val_y))),
                        "method_only_correct": int(np.sum((pred == val_y) & (ref_pred != val_y)))})
                summary_rows.append({"budget": budget, "arm": f"{arm}_vs_A0_GATE", **gate})
        if "A2" in args.arms:
            a2 = np.asarray([score_vector(runs["A2", budget, seed]["selected"]) for seed in SEEDS])
            a1 = np.asarray([score_vector(runs["A1", budget, seed]["selected"]) for seed in SEEDS])
            gate = passed(a2, a1, full_accuracy)
            gate["interpretation"] = "Require both A2 vs A0 and A2 vs A1 to pass at this budget."
            summary_rows.append({"budget": budget, "arm": "A2_vs_A1_GATE", **gate})
            for seed in SEEDS:
                r, m = runs["A1", budget, seed], runs["A2", budget, seed]
                paired_rows.append({"budget": budget, "comparison": "A2-A1", "seed": seed,
                    "delta_accuracy_pp": float(100 * np.mean(m["pred"] == val_y) - 100 * np.mean(r["pred"] == val_y)),
                    "delta_macro_f1_pp": float(100 * (m["selected"]["macro_f1"]-r["selected"]["macro_f1"])),
                    "base_only_correct": int(np.sum((r["pred"] == val_y) & (m["pred"] != val_y))),
                    "method_only_correct": int(np.sum((m["pred"] == val_y) & (r["pred"] != val_y)))})

    with (report / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        fields = sorted({key for row in summary_rows for key in row})
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(summary_rows)
    with (report / "paired.csv").open("w", newline="", encoding="utf-8-sig") as f:
        fields = sorted({key for row in paired_rows for key in row})
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(paired_rows)
    with (report / "candidates.csv").open("w", newline="", encoding="utf-8-sig") as f:
        fields = sorted({key for row in candidate_rows for key in row})
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(candidate_rows)
    with (report / "confusion_matrices.csv").open("w", newline="", encoding="utf-8-sig") as f:
        fields = sorted({key for row in confusion_rows for key in row})
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(confusion_rows)

    drift = []
    a0 = features["A0"].astype(np.float64)
    for arm in args.arms:
        x = features[arm].astype(np.float64)
        cos = np.sum(a0*x, axis=1) / np.maximum(np.linalg.norm(a0, axis=1)*np.linalg.norm(x, axis=1), 1e-12)
        drift.append({"arm": arm, "cosine_mean": float(cos.mean()), "cosine_median": float(np.median(cos)),
                      "cosine_min": float(cos.min()), "fraction_below_0_99": float(np.mean(cos < .99))})
    (report / "drift.json").write_text(json.dumps(drift, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (report / "protocol.json").write_text(json.dumps({"C_candidates": list(CS), "budgets": list(BUDGETS),
        "seeds": list(SEEDS), "selection": "maximum validation accuracy, ties choose smaller C",
        "gate": "stage5_audit.py criteria: zero recall blocks; >=2/3 paired accuracy wins; mean macro-F1 delta >= -1pp; and mean accuracy delta >=1pp or positive while at/above full-label LP accuracy",
        "A0_reference": "A0 is required to match each archived Stage 5 B0 seed/budget metrics and predictions exactly",
        "label_scope": "Stage 1 train labels only for the registered 10% and 40% subsets; validation labels for selection/evaluation; no test access",
        "feature_sha256": hashes}, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote Stage 6 evaluations to {report}")


if __name__ == "__main__":
    main()
