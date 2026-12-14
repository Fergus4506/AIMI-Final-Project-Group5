"""Report Stage 6.5 fixed-recipe training OOF diagnostics."""
import argparse
import csv
from io import StringIO
from itertools import product
from pathlib import Path

import numpy as np
import torch

from stage64_cd import SEEDS, SOURCE
from stage65_fit import EPOCHS, HEADS, atomic_save

RUN = Path("artifacts/aptos_lp/stage6_5/run02")
REPORT = Path("reports/aptos_linear_probe/stage6_5/run02")
GRADES = np.arange(5)


def load_oof(path, folds, epoch):
    probs = np.empty((len(folds), len(GRADES)), dtype=np.float64)
    weighted_loss = 0.0
    total_fitted = 0
    for fold in range(5):
        held = folds == fold
        checkpoint = path / f"outer{fold}" / "F" / f"{epoch}.pth"
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        p = saved["probs"].double().numpy()
        metadata = saved["metadata"]
        losses = metadata["loss"]
        if (metadata["epoch"] != epoch or len(losses) != epoch
                or not np.isfinite(losses).all()
                or p.shape != (held.sum(), len(GRADES))
                or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any()
                or not np.allclose(p.sum(axis=1), 1, rtol=0, atol=1e-6)):
            raise ValueError(f"Invalid fixed-recipe checkpoint: {checkpoint}")
        probs[held] = p
        fitted = int((~held).sum())
        weighted_loss += fitted * losses[-1]
        total_fitted += fitted
    return probs, weighted_loss / total_fitted


def evaluate(y, probs):
    pred = probs.argmax(axis=1)
    cm = np.bincount(5 * y + pred, minlength=25).reshape(5, 5)
    correct = pred == y
    true_prob = probs[np.arange(len(y)), y]
    ce = -np.log(np.maximum(true_prob, 1e-12))
    confidence = probs.max(axis=1)
    tp = cm.diagonal()
    metrics = {
        "n": len(y),
        "correct": int(correct.sum()),
        "accuracy": correct.mean(),
        "macro_f1": (2 * tp / (cm.sum(axis=1) + cm.sum(axis=0))).mean(),
        "ce": ce.mean(),
        **{f"recall_{i}": tp[i] / cm[i].sum() for i in GRADES},
        "dr2_as_dr3": int(cm[2, 3]),
        "dr3_as_dr2": int(cm[3, 2]),
        "mean_confidence": confidence.mean(),
    }
    return metrics, (correct, true_prob, ce, confidence)


def paired_changes(early, late):
    early_correct, *early_values = early
    late_correct, *late_values = late
    groups = {
        "persistently_correct": early_correct & late_correct,
        "became_incorrect": early_correct & ~late_correct,
        "became_correct": ~early_correct & late_correct,
        "persistently_incorrect": ~early_correct & ~late_correct,
    }
    for group, included in groups.items():
        row = {"group": group, "n": int(included.sum())}
        for key, at20, at100 in zip(("true_prob", "ce", "confidence"), early_values, late_values):
            row[f"{key}_20"] = at20[included].mean() if included.any() else ""
            row[f"{key}_100"] = at100[included].mean() if included.any() else ""
            row[f"{key}_delta"] = (at100[included] - at20[included]).mean() if included.any() else ""
        yield row


def write_csv(path, rows):
    def write(stream):
        data = StringIO(newline="")
        writer = csv.DictWriter(data, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        stream.write(data.getvalue().encode("utf-8"))

    atomic_save(path, write)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, choices=(10, 40), nargs="+", default=(10, 40))
    parser.add_argument("--seed", type=int, choices=SEEDS, nargs="+", default=SEEDS)
    parser.add_argument("--head", choices=HEADS, nargs="+", default=HEADS)
    args = parser.parse_args()

    by_epoch, by_group, by_seed, summaries = [], [], [], []
    for budget, head in product(dict.fromkeys(args.budget), dict.fromkeys(args.head)):
        signals = []
        for seed in dict.fromkeys(args.seed):
            key = {"budget": budget, "head": head, "seed": seed}
            relative = Path(str(budget), str(seed))
            with np.load(SOURCE / relative / "base.npz", allow_pickle=False) as source:
                y, folds = source["y"], source["folds"]
            if (y.shape != (238 if budget == 10 else 953,) or folds.shape != y.shape
                    or y.dtype.kind not in "iu" or not np.array_equal(np.unique(y), GRADES)
                    or not np.array_equal(np.unique(folds), np.arange(5))):
                raise ValueError(f"Invalid training subset for budget {budget}, seed {seed}")
            y = y.astype(np.int64, copy=False)
            epochs, paired = {}, {}
            for epoch in EPOCHS:
                probs, train_loss = load_oof(RUN / "fit" / relative / head, folds, epoch)
                metrics, values = evaluate(y, probs)
                epochs[epoch] = {"train_loss": train_loss, **metrics}
                paired[epoch] = values
                by_epoch.append({**key, "epoch": epoch, **epochs[epoch]})
            groups = list(paired_changes(paired[20], paired[100]))
            by_group.extend({**key, **row} for row in groups)
            delta = {
                metric: epochs[100][metric] - epochs[20][metric]
                for metric in ("train_loss", "ce", "correct", "accuracy")
            }
            signal = delta["train_loss"] < 0 and delta["ce"] > 0 and delta["correct"] < 0
            signals.append(signal)
            by_seed.append({
                **key, **{f"{k}_delta": v for k, v in delta.items()},
                "late_classification_decline_signal": signal,
                "persistently_incorrect_confidence_delta": groups[-1]["confidence_delta"],
            })
        summaries.append({
            "budget": budget, "head": head, "seeds_available": len(signals),
            "seeds_with_signal": sum(signals),
            "late_classification_decline_evidence": sum(signals) >= 2 if len(signals) == 3 else "",
        })

    REPORT.mkdir(parents=True, exist_ok=True)
    for name, rows in (
        ("epoch", by_epoch), ("paired", by_group), ("seed", by_seed), ("summary", summaries)
    ):
        write_csv(REPORT / f"diagnostic_{name}.csv", rows)


if __name__ == "__main__":
    main()
