"""Train and evaluate the stage-two APTOS linear probe on frozen embeddings."""
import argparse
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from prepare_aptos_lp_stage1 import read_csv, read_json, require, sha256


GRADES = np.arange(5)
MAX_ITER = 4000
GRAD_TOL = 1e-7


def softmax(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def objective(parameters, features, labels, c):
    weights = parameters.reshape(features.shape[1], len(GRADES))
    logits = features @ weights
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    normalizers = exponentials.sum(axis=1)
    rows = np.arange(len(labels))
    scale = 1 / (c * len(labels))
    value = (np.log(normalizers) - shifted[rows, labels]).mean()
    value += 0.5 * scale * np.square(weights[:-1]).sum()
    residual = exponentials / normalizers[:, None]
    residual[rows, labels] -= 1
    gradient = features.T @ residual / len(labels)
    gradient[:-1] += scale * weights[:-1]
    return float(value), gradient.ravel()


def search_direction(gradient, history):
    direction = gradient.copy()
    alphas = []
    for step, change, reciprocal in reversed(history):
        alpha = reciprocal * (step @ direction)
        alphas.append(alpha)
        direction -= alpha * change
    if history:
        step, change, _ = history[-1]
        direction *= (step @ change) / (change @ change)
    for (step, change, reciprocal), alpha in zip(history, reversed(alphas)):
        direction += step * (alpha - reciprocal * (change @ direction))
    return -direction


def fit(features, labels, c):
    # Center only for optimization. The unpenalized intercept absorbs this shift.
    center = features[:, :-1].mean(axis=0)
    features = features.copy()
    features[:, :-1] -= center
    parameters = np.zeros(features.shape[1] * len(GRADES))
    value, gradient = objective(parameters, features, labels, c)
    history = []
    for iteration in range(MAX_ITER + 1):
        grad_inf = float(np.abs(gradient).max())
        if grad_inf <= GRAD_TOL:
            weights = parameters.reshape(features.shape[1], len(GRADES))
            weights[-1] -= center @ weights[:-1]
            return weights, {
                "iterations": iteration, "gradient_inf": grad_inf, "loss": value,
            }
        direction = search_direction(gradient, history)
        slope = gradient @ direction
        require(slope < 0, f"Invalid descent direction for C={c}")
        step_size = 1.0
        for _ in range(40):
            step = step_size * direction
            trial = parameters + step
            next_value, next_gradient = objective(trial, features, labels, c)
            if next_value <= value + 1e-4 * step_size * slope:
                break
            step_size *= 0.5
        else:
            raise RuntimeError(f"Backtracking failed for C={c}")
        change = next_gradient - gradient
        curvature = step @ change
        if curvature > 0:
            history.append((step, change, 1 / curvature))
            history = history[-10:]
        parameters, value, gradient = trial, next_value, next_gradient
    raise RuntimeError(f"L-BFGS did not converge for C={c} (gradient={grad_inf})")


def confusion(truth, predicted):
    return np.bincount(5 * truth + predicted, minlength=25).reshape(5, 5)


def macro_f1(matrix):
    denominator = matrix.sum(axis=0) + matrix.sum(axis=1)
    return float(np.divide(2 * matrix.diagonal(), denominator, out=np.zeros(5),
                           where=denominator != 0).mean())


def score(truth, predicted):
    matrix = confusion(truth, predicted)
    support = matrix.sum(axis=1)
    require(np.all(support > 0), "Every evaluation split must include all five grades")
    return {
        "macro_f1": macro_f1(matrix),
        "accuracy": float(matrix.trace() / len(truth)),
        "recall": (matrix.diagonal() / support).tolist(),
        "support": support.tolist(),
        "correct": matrix.diagonal().tolist(),
        "undergraded": np.tril(matrix, -1).sum(axis=1).tolist(),
        "confusion_matrix": matrix.tolist(),
    }


def knn(train, target):
    ids, raw, labels = train
    order = np.argsort(ids)
    reference = raw[order, :-1]
    queries = target[1][:, :-1]
    similarity = ((queries / np.linalg.norm(queries, axis=1, keepdims=True))
                  @ (reference / np.linalg.norm(reference, axis=1, keepdims=True)).T)
    neighbors = labels[order][np.argsort(-similarity, axis=1, kind="stable")[:, :5]]
    votes = (neighbors[:, :, None] == GRADES).sum(axis=1)
    # In a tied vote, use the nearest neighbor whose grade has the most votes.
    tied = np.take_along_axis(votes, neighbors, axis=1) == votes.max(axis=1, keepdims=True)
    return neighbors[np.arange(len(queries)), tied.argmax(axis=1)]


def verified(path, expected):
    require(sha256(path) == expected, f"Input hash mismatch: {path}")
    return path


def load_cache(pilot, audit, name):
    path = pilot / "stage4" / f"{name}.npz"
    expected = next(
        digest for source, digest in audit["inputs_sha256"].items()
        if Path(source).name == path.name
    )
    verified(path, expected)
    with np.load(path, allow_pickle=False) as data:
        return data["image_ids"].tolist(), data["features"]


def load_split(stage1, audit, filename, cache):
    path = stage1 / filename
    rows = read_csv(verified(path, audit["manifests"][filename]["sha256"]))
    ids = [row["image_id"] for row in rows]
    cache_ids, features = cache
    positions = {image_id: index for index, image_id in enumerate(cache_ids)}
    matrix = features[[positions[image_id] for image_id in ids]].astype(np.float64)
    matrix = np.column_stack((matrix, np.ones(len(ids))))
    return np.asarray(ids), matrix, np.asarray([int(row["grade"]) for row in rows])


def tune(train, validation, candidates):
    results, weights_by_c = [], {}
    for c in candidates:
        start = perf_counter()
        weights, convergence = fit(train[1], train[2], c)
        probabilities = softmax(validation[1] @ weights)
        require(np.isfinite(probabilities).all() and np.allclose(probabilities.sum(axis=1), 1),
                "Invalid validation probabilities")
        results.append({"C": c, **convergence, "seconds": perf_counter() - start,
                        **score(validation[2], probabilities.argmax(axis=1))})
        weights_by_c[c] = weights
    best = max(results, key=lambda result: (result["macro_f1"], -result["C"]))
    return best, weights_by_c[best["C"]], results


def save_predictions(path, split, predicted, probabilities=None):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        columns = [] if probabilities is None else [f"p{g}" for g in GRADES]
        writer.writerow(["image_id", "true_grade", "predicted_grade", *columns])
        values = np.empty((len(predicted), 0)) if probabilities is None else probabilities
        writer.writerows([image_id, truth, grade, *row]
                         for image_id, truth, grade, row in zip(split[0], split[2], predicted, values))


def bootstrap(truth, linear, neighbors):
    rng = np.random.default_rng(42)
    strata = [np.flatnonzero(truth == grade) for grade in GRADES]
    differences = []
    for _ in range(2000):
        indices = np.concatenate([rng.choice(group, len(group), replace=True) for group in strata])
        sampled = truth[indices]
        differences.append(macro_f1(confusion(sampled, linear[indices]))
                           - macro_f1(confusion(sampled, neighbors[indices])))
    return np.quantile(differences, [0.025, 0.975]).tolist()


def full_baseline(staging, args, audit, train, validation, candidates):
    result, weights, trials = tune(train, validation, candidates)
    np.save(staging / "linear_weights.npy", weights, allow_pickle=False)
    majority = int(np.bincount(train[2]).argmax())
    locked = {
        "chosen_C": result["C"],
        "selection": audit["protocol"]["linear_head"]["selection"],
        "model_sha256": sha256(staging / "linear_weights.npy"),
        "stage1_audit_sha256": sha256(args.stage1 / "audit.json"),
        "validation_candidates": trials,
        "knn_reference_count": len(train[0]),
        "majority_grade": majority,
        "max_iterations": MAX_ITER,
        "gradient_inf_tolerance": GRAD_TOL,
    }
    (staging / "locked_config.json").write_text(json.dumps(locked, indent=2) + "\n", encoding="utf-8")
    validation_probabilities = softmax(validation[1] @ weights)
    save_predictions(staging / "validation_linear.csv", validation,
                     validation_probabilities.argmax(axis=1), validation_probabilities)
    test = load_split(args.stage1, audit, "test.csv", load_cache(args.pilot, audit, "aptos_test"))
    probabilities = softmax(test[1] @ weights)
    require(np.isfinite(probabilities).all() and np.allclose(probabilities.sum(axis=1), 1),
            "Invalid test probabilities")
    folds = {}
    for name, split, distribution in (("validation", validation, validation_probabilities),
                                      ("test", test, probabilities)):
        predictions = {"linear": distribution.argmax(axis=1), "knn": knn(train, split),
                       "majority": np.full(len(split[0]), majority)}
        folds[name] = {method: score(split[2], predicted) for method, predicted in predictions.items()}
        for method, predicted in predictions.items():
            if name == "validation" and method == "linear":
                continue
            save_predictions(staging / f"{name}_{method}.csv", split, predicted,
                             distribution if method == "linear" else None)
    folds["test_delta_95ci"] = bootstrap(test[2], predictions["linear"], predictions["knn"])
    return folds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage1", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("full", "low"), required=True)
    args = parser.parse_args()
    require(sys.prefix != sys.base_prefix, "Run in the project virtual environment")
    require(not args.output.exists(), "Choose a new output directory")
    start = perf_counter()
    audit = read_json(args.stage1 / "audit.json")
    reference = load_cache(args.pilot, audit, "aptos_reference")
    train = load_split(args.stage1, audit, "train.csv", reference)
    validation = load_split(args.stage1, audit, "validation.csv", reference)
    candidates = audit["protocol"]["linear_head"]["C_candidates"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".phase2-", dir=args.output.parent) as temporary:
        staging = Path(temporary)
        if args.mode == "full":
            results = full_baseline(staging, args, audit, train, validation, candidates)
        else:
            results = {}
            for filename in audit["manifests"]:
                if filename.startswith("seed"):
                    subset = load_split(args.stage1, audit, filename, reference)
                    best, weights, trials = tune(subset, validation, candidates)
                    probabilities = softmax(validation[1] @ weights)
                    save_predictions(staging / filename, validation, probabilities.argmax(axis=1), probabilities)
                    results[filename] = {"count": len(subset[0]), "best": best, "candidates": trials}
        payload = {"seconds": perf_counter() - start, "numpy": np.__version__,
                   "python": sys.version.split()[0], "results": results}
        (staging / "metrics.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        staging.rename(args.output)


if __name__ == "__main__":
    main()
