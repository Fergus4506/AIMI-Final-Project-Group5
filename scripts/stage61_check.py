"""Independent audit for Stage 6.1 frozen OOF rules and sealed predictions.

This is an audit only: it does not train models or change thresholds.  In
--sealed mode it never opens validation.csv and reports only integrity/rule
checks.  Without --sealed it scores the already-frozen 421 predictions.
"""
from __future__ import annotations

import argparse
import hashlib
import csv
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "artifacts/aptos_lp/stage6_1/run01"
VAL_CSV = ROOT / "artifacts/aptos_lp/stage1_venv/validation.csv"
DATA_ROOT = ROOT / "artifacts/aptos_lp/stage1_venv"
CLASSES = np.arange(5)
METHODS = ("C0", "C1", "C2", "C2-G", "C3", "C4", "C5", "C6", "C6-G", "C7")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sorted_top2(prob: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Top two class indices, with stable ties resolved toward the lower class."""
    order = np.argsort(-prob, axis=1, kind="stable")
    return order[:, 0], order[:, 1], prob[np.arange(len(prob)), order[:, 0]] - prob[np.arange(len(prob)), order[:, 1]]


def make_candidates(c0: np.ndarray, auxiliary: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    i, j, margin = sorted_top2(c0)
    aux_class = np.argmax(auxiliary, axis=1)  # np.argmax also resolves ties low.
    return i, j, (margin <= 0.20) & (aux_class == j)


def expected_rule_stats(y: np.ndarray, c0: np.ndarray, aux: np.ndarray) -> dict[str, dict[str, int | bool]]:
    """Reconstruct the 20 ordered-pair rules from OOF rows only."""
    i, j, candidate = make_candidates(c0, aux)
    p0 = np.argmax(c0, axis=1)
    result: dict[str, dict[str, int | bool]] = {}
    for source in CLASSES:
        for target in CLASSES:
            if source == target:
                continue
            key = f"{source}>{target}"
            m = int(np.sum((p0 == source) & (y == target)))
            denom = int(np.sum((p0 == source) & (y != source)))
            allowed5 = m >= 2 and denom > 0 and m / denom >= 0.25
            selected = candidate & (i == source) & (j == target)
            s = int(np.sum(selected & (y == target)))
            h = int(np.sum(selected & (y == source)))
            u = int(np.sum(selected & (y != source) & (y != target)))
            n = s + h + u
            allow = bool(allowed5 and n >= 3 and (s - h) / (n + 2) > 0)
            result[key] = {"M": m, "errors": denom, "n": n, "S": s, "H": h, "U": u, "allow": allow}
    return result


def compare_rule_table(actual: object, expected: dict[str, dict[str, int | bool]], tag: str) -> None:
    require(isinstance(actual, dict), f"rules.{tag} must be a mapping")
    require(set(actual) == set(expected), f"rules.{tag} must contain exactly the 20 directed class pairs")
    for key, want in expected.items():
        got = actual[key]
        require(isinstance(got, dict), f"rules.{tag}.{key} must be a mapping")
        require(abs(got['gain']-(want['S']-want['H'])/(want['n']+2))<1e-12, "gain mismatch")
        require(got['common']==(want['M']>=2 and want['M']*4>=want['errors']), "common mismatch")
        for field, value in want.items():
            require(field in got, f"rules.{tag}.{key} missing {field}")
            observed = got[field]
            if isinstance(value, bool):
                require(isinstance(observed, (bool, np.bool_)) and bool(observed) == value,
                        f"rules.{tag}.{key}.{field}: expected {value}, got {observed}")
            else:
                require(isinstance(observed, (int, np.integer)) and int(observed) == value,
                        f"rules.{tag}.{key}.{field}: expected {value}, got {observed}")


def verify_subset_and_folds(data: dict[str, np.ndarray], budget: int, seed: int) -> None:
    subset_path = DATA_ROOT / f"seed{seed}_{budget}pct.csv"
    require(subset_path.is_file(), f"missing frozen training subset: {subset_path}")
    with subset_path.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    require(rows and "image_id" in rows[0] and "grade" in rows[0],
            f"{subset_path.name} must contain image_id and grade columns")
    expected_ids = np.asarray([row["image_id"] for row in rows], dtype=str)
    expected_y = np.asarray([int(row["grade"]) for row in rows], dtype=np.int64)
    require(np.array_equal(data["ids"][:len(rows)].astype(str), expected_ids),
            f"{subset_path.name} IDs/order differ from frozen OOF IDs")
    require(np.array_equal(data["y"], expected_y), f"{subset_path.name} grades differ from frozen OOF labels")
    rng = np.random.default_rng(seed)
    expected_folds = np.full(len(expected_y), -1, dtype=np.int64)
    for grade in CLASSES:
        indices = np.flatnonzero(expected_y == grade)
        shuffled = rng.permutation(indices)
        expected_folds[shuffled] = np.arange(len(shuffled)) % 5
    require(np.array_equal(data["folds"], expected_folds),
            f"fold assignments do not reproduce seed={seed} stratification protocol")


def validate_data(data: dict[str, np.ndarray], budget: int, seed: int) -> tuple[int, int]:
    required = {"ids", "y", "folds", "C0", "C1", "C2", "C2-G"}
    require(required <= set(data), f"data.npz missing keys: {sorted(required - set(data))}")
    y = data["y"]
    n = len(y)
    expected_n = {10: 238, 40: 953}.get(budget)
    require(expected_n is not None and n == expected_n, f"expected {expected_n} OOF labels, found {n}")
    ids, folds = data["ids"], data["folds"]
    require(ids.ndim == 1 and len(ids) == n + 421, "ids must have N training IDs followed by 421 validation IDs")
    require(len(np.unique(ids.astype(str))) == len(ids), "IDs must be unique")
    require(folds.shape == (n,) and np.issubdtype(folds.dtype, np.integer), "folds must be N integer fold IDs")
    require(set(np.unique(folds).tolist()) == {0, 1, 2, 3, 4}, "OOF folds must be exactly 0..4")
    require(np.issubdtype(y.dtype, np.integer) and np.all((0 <= y) & (y <= 4)), "OOF y must be integer DR grades 0..4")
    for key in ("C0", "C1", "C2", "C2-G"):
        scores = data[key]
        require(scores.shape == (n + 421, 5), f"{key} scores must have shape (N+421, 5)")
        require(np.issubdtype(scores.dtype, np.number) and np.isfinite(scores).all(), f"{key} scores must be finite numeric probabilities")
        require(np.all(scores >= -1e-6) and np.all(scores <= 1 + 1e-6), f"{key} scores outside probability range")
        require(np.allclose(scores.sum(axis=1), 1, rtol=0, atol=1e-6), f"{key} rows are not normalized probabilities (1e-6)")
    if "C7" in data:
        scores = data["C7"]
        require(scores.shape == (n + 421, 5), "C7 scores must have shape (N+421, 5)")
        require(np.issubdtype(scores.dtype, np.number) and np.isfinite(scores).all(), "C7 scores must be finite numeric probabilities")
        require(np.all(scores >= -1e-6) and np.all(scores <= 1 + 1e-6), "C7 scores outside probability range")
        require(np.allclose(scores.sum(axis=1), 1, rtol=0, atol=1e-6), "C7 rows are not normalized probabilities (1e-6)")
    require(budget in (10, 40), "budget must be 10 or 40 percent")
    require(seed in (17, 42, 2026), "seed must be 17, 42, or 2026")
    return n, n + 421


def validate_rules(data: dict[str, np.ndarray], rule_doc: object, n: int) -> set[str]:
    require(isinstance(rule_doc, dict), "rules.json must be a mapping")
    c0 = data["C0"][:n]
    y = data["y"]
    tags = ("C6", "C6-G") + (("C7",) if "C7" in data else ())
    for tag in tags:
        require(tag in rule_doc, f"rules.json missing {tag}")
        aux_key = "C2-G" if tag == "C6-G" else ("C7" if tag == "C7" else "C2")
        expected = expected_rule_stats(y, c0, data[aux_key][:n])
        compare_rule_table(rule_doc[tag], expected, tag)
    if "C7" in data:
        require("C7" in rule_doc, "C7 scores require C7 rules")
    else:
        require("C7" not in rule_doc, "C7 rules present without C7 scores")
    return set(tags)


def load_prediction_file(path: Path, has_c7: bool) -> dict[str, np.ndarray]:
    require(path.is_file(), f"missing sealed prediction file: {path}")
    with np.load(path, allow_pickle=False) as archive:
        pred = {key: archive[key] for key in archive.files}
    keys = set(METHODS) - ({"C7"} if not has_c7 else set())
    require(keys <= set(pred), f"{path.name} missing predictions: {sorted(keys - set(pred))}")
    if not has_c7:
        require("C7" not in pred, f"{path.name} has C7 although trigger was not met")
    for key, value in pred.items():
        require(key in METHODS, f"unexpected prediction key {key} in {path.name}")
        require(value.shape == (421,), f"prediction {key} must have shape (421,)")
        require(np.issubdtype(value.dtype, np.integer) and np.all((0 <= value) & (value <= 4)),
                f"prediction {key} must contain integer classes 0..4")
    return pred


def reconstruct_predictions(data: dict[str, np.ndarray], rules: dict[str, object], n: int,
                            has_c7: bool) -> dict[str, np.ndarray]:
    """Rebuild every frozen validation decision from probabilities and OOF rules."""
    end = n + 421
    scores = {key: np.argmax(data[key][n:end], axis=1) for key in ("C0", "C1", "C2", "C2-G")}
    fused = (data["C0"][n:end] + data["C2"][n:end]) / 2
    scores["C3"] = np.argmax(fused, axis=1)
    for method, aux_key in (("C4", "C2"), ("C5", "C2"), ("C6", "C2"), ("C6-G", "C2-G")):
        source, target, candidate = make_candidates(data["C0"][n:end], data[aux_key][n:end])
        chosen = np.zeros(421, dtype=bool)
        for i in CLASSES:
            for j in CLASSES:
                if i == j:
                    continue
                pair = candidate & (source == i) & (target == j)
                if method == "C4":
                    allowed = True
                elif method == "C5":
                    rule_tag = "C6-G" if aux_key == "C2-G" else "C6"
                    allowed = bool(rules[rule_tag][f"{i}>{j}"]["M"] >= 2 and
                                   rules[rule_tag][f"{i}>{j}"]["errors"] > 0 and
                                   rules[rule_tag][f"{i}>{j}"]["M"] / rules[rule_tag][f"{i}>{j}"]["errors"] >= 0.25)
                else:
                    rule_tag = method
                    allowed = bool(rules[rule_tag][f"{i}>{j}"]["allow"])
                if allowed:
                    chosen |= pair
        scores[method] = np.where(chosen, target, source)
    if has_c7:
        source, target, candidate = make_candidates(data["C0"][n:end], data["C7"][n:end])
        chosen = np.zeros(421, dtype=bool)
        for i in CLASSES:
            for j in CLASSES:
                if i != j and bool(rules["C7"][f"{i}>{j}"]["allow"]):
                    chosen |= candidate & (source == i) & (target == j)
        scores["C7"] = np.where(chosen, target, source)
    return scores


def read_validation_labels(path: Path, expected_ids: np.ndarray) -> np.ndarray:
    """Read labels only in unsealed mode and verify the exact frozen ID order."""
    require(path.is_file(), f"missing validation labels: {path}")
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    require(len(rows) == 421, f"validation.csv must have 421 rows, found {len(rows)}")
    require(rows and "image_id" in rows[0] and "grade" in rows[0],
            "validation.csv must contain image_id and grade columns")
    got_ids = np.asarray([row["image_id"] for row in rows], dtype=str)
    require(np.array_equal(got_ids, expected_ids.astype(str)), "validation.csv IDs/order differ from frozen IDs")
    y = np.asarray([int(row["grade"]) for row in rows], dtype=np.int64)
    require(np.all((0 <= y) & (y <= 4)), "validation labels must be DR grades 0..4")
    return y


def metrics(y: np.ndarray, pred: np.ndarray) -> tuple[float, float, list[float]]:
    accuracy = float(np.mean(y == pred))
    recalls, f1s = [], []
    for grade in CLASSES:
        tp = int(np.sum((y == grade) & (pred == grade)))
        fp = int(np.sum((y != grade) & (pred == grade)))
        fn = int(np.sum((y == grade) & (pred != grade)))
        recalls.append(tp / (tp + fn) if tp + fn else 0.0)
        denom = 2 * tp + fp + fn
        f1s.append(2 * tp / denom if denom else 0.0)
    return accuracy, float(np.mean(f1s)), recalls


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sealed", action="store_true", help="verify frozen artifacts without reading validation labels")
    parser.add_argument("--data-root", type=Path, default=RUN)
    parser.add_argument("--validation-csv", type=Path, default=VAL_CSV)
    args = parser.parse_args()
    require(Path.cwd().resolve() == ROOT.resolve(), f"run from repository root: {ROOT}")
    require(Path(sys.prefix).resolve() == (ROOT / ".venv").resolve(),
            f"run with repository .venv Python: expected {(ROOT / '.venv').resolve()}, got {Path(sys.prefix).resolve()}")
    require(args.data_root.resolve()==RUN and args.validation_csv.resolve()==VAL_CSV,"Unexpected data paths")
    for seal in ('locked.json','sealed.json'):
        for key, expected in json.loads((RUN/seal).read_text()).items():
            require(hashlib.sha256((ROOT/key).read_bytes()).hexdigest()==expected, f"Seal mismatch: {key}")
    output_rows: list[dict[str, object]] = []
    budget_trigger_count: dict[int, int] = {}
    pending: list[tuple[int, int, dict[str, np.ndarray], dict[str, object], dict[str, np.ndarray]]] = []
    for budget in (10, 40):
        for seed in (17, 42, 2026):
            directory = args.data_root / str(budget) / str(seed)
            with np.load(directory / "data.npz", allow_pickle=False) as archive:
                data = {key: archive[key] for key in archive.files}
            actual_n, total = validate_data(data, budget, seed)
            verify_subset_and_folds(data, budget, seed)
            with (directory / "rules.json").open("r", encoding="utf-8") as handle:
                rule_doc = json.load(handle)
            validate_rules(data, rule_doc, actual_n)
            pred = load_prediction_file(directory / "pred.npz", "C7" in data)
            reconstructed = reconstruct_predictions(data, rule_doc, actual_n, "C7" in data)
            require(set(reconstructed) == set(pred), "prediction keys differ from independently reconstructed methods")
            for method in reconstructed:
                require(np.array_equal(pred[method], reconstructed[method]),
                        f"{directory.name} {method} predictions differ from probabilities and frozen rules")
            trigger = any(bool(item["allow"]) and int(item["S"]) > 0 and int(item["H"]) > 0
                          for item in rule_doc["C6"].values())
            budget_trigger_count[budget] = budget_trigger_count.get(budget, 0) + int(trigger)
            require(np.array_equal(data["ids"][-421:], pending[0][2]["ids"][-421:]) if pending else True, "Inconsistent validation IDs")
            pending.append((budget, seed, data, rule_doc, pred))
            if args.sealed:
                print(f"sealed OK: budget={budget}% seed={seed} N={actual_n} validation_predictions={total-actual_n} C7={'on' if 'C7' in pred else 'off'}")
    for budget in (10, 40):
        triggered = budget_trigger_count.get(budget, 0) >= 2
        budget_rows = [item for item in pending if item[0] == budget]
        expected_c7_count = 3 if triggered else 0
        require(sum("C7" in data for _, _, data, _, _ in budget_rows) == expected_c7_count,
                f"budget {budget}% C7 availability must be {'all three seeds' if triggered else 'no seeds'}; trigger requires at least two seeds with an allowed C6 pair where S>0 and H>0")
    if not args.sealed:
        # Validation labels are opened only after every prediction and cross-seed
        # trigger check has completed.
        validation_ids = pending[0][2]["ids"][pending[0][2]["y"].shape[0]:]
        y_val = read_validation_labels(args.validation_csv, validation_ids)
        for budget, seed, _, _, pred in pending:
            base = pred["C0"]
            for method in METHODS:
                if method not in pred:
                    continue
                p = pred[method]
                accuracy, macro_f1, recalls = metrics(y_val, p)
                wrong_base = base != y_val
                wrong_method = p != y_val
                changed = p != base
                output_rows.append({
                    "budget": budget, "seed": seed, "method": method,
                    "accuracy": accuracy, "macro_f1": macro_f1,
                    **{f"recall{grade}": recalls[grade] for grade in CLASSES},
                    "saved": int(np.sum(wrong_base & ~wrong_method)),
                    "harmed": int(np.sum(~wrong_base & wrong_method)),
                    "wrong_to_wrong": int(np.sum(wrong_base & wrong_method & changed)),
                })
    if args.sealed:
        return 0
    out_path = args.data_root / "audit_metrics.csv"
    fields = ["budget", "seed", "method", "accuracy", "macro_f1", "recall0", "recall1", "recall2", "recall3", "recall4", "saved", "harmed", "wrong_to_wrong"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output_rows)
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, KeyError, json.JSONDecodeError) as exc:
        print(f"stage61_check: {exc}", file=sys.stderr)
        raise SystemExit(2)
