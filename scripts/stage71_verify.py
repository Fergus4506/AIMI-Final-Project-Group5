"""Independently verify the Stage 7 seals and reproduce blind and train-only outputs."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from stage7_audit import check_split
from stage7_data import manifest
from stage65_replay import inspect

RUN = Path("artifacts/aptos_lp/stage7/run01")
OUT = Path("reports/aptos_linear_probe/stage7/run01")
AUDIT = RUN.parents[1] / "stage7_1/run01/audit"
REPORT = OUT.parents[1] / "stage7_1/run01"
EPOCHS = (10, 20, 30, 50, 100)
SEEDS = (17, 42, 2026)
ANCHORS = {
    "sealed.json": "a92272299f7ac8dc8a13d85737be7df6d58f179e1d417c0c78d51b7454f66364",
    "stage8.json": "dfce91a00f1dc4a8342819dbe8de91e758035587aad26c75fe5f0796383619d1",
}


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    resolved = path.resolve()
    assert resolved.is_relative_to(Path.cwd()), path
    names = {part.lower() for part in resolved.parts}
    assert not names.intersection({"validation.csv", "test.csv", "test", "idrid"}), path
    with resolved.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(files):
    for path, expected in files.items():
        assert digest(Path(path)) == expected, path


def integrity():
    verify({RUN / name: sha for name, sha in ANCHORS.items()})
    seal = load(RUN / "sealed.json")
    old = load(OUT / "integrity.json")
    used = load(RUN / "unseal.json")
    stage8 = load(RUN / "stage8.json")
    assert old["utc"] == used["utc"]
    assert old["seal"] == used["seal"] == stage8["seal"] == ANCHORS["sealed.json"]
    assert old["next_stage_config"] == ANCHORS["stage8.json"]
    assert stage8["budget"] == 40 and stage8["primary"] == "A1 D-Count T5"
    assert stage8["classes"] == list(range(5)) and stage8["epochs"] == list(EPOCHS)
    assert len(seal) > 0 and len(old["reports"]) > 0
    verify(seal)
    verify(stage8["sha256"])
    verify({OUT / n: h for n, h in old["reports"].items()})
    archived_dependencies = {}
    for seed in SEEDS:
        deploy = load(RUN / f"fit/A1/40/{seed}/D-Count/deploy.json")
        assert deploy["head"] == "D-Count" and tuple(deploy["epochs"]) == EPOCHS
        assert [int(Path(p).stem) for p in deploy["checkpoints"]] == list(EPOCHS)
        for path, expected in deploy["files"].items():
            assert archived_dependencies.setdefault(path, expected) == expected, path
    verify(archived_dependencies)
    lp = load(RUN / "lp/integrity.json")
    verify(lp["source_sha256"])
    verify({RUN / "lp" / n: h for n, h in lp["files_sha256"].items()})
    return {
        "anchors": ANCHORS, "stage7_integrity_sha256": digest(OUT / "integrity.json"),
        "stage7_unseal_sha256": digest(RUN / "unseal.json"),
        "sealed_entries": len(seal), "report_entries": len(old["reports"]),
        "stage8_dependencies": len(stage8["sha256"]),
        "a1_archived_dependencies": len(archived_dependencies),
        "lp_dependencies": len(lp["source_sha256"]) + len(lp["files_sha256"]),
    }


def probabilities(values, shape):
    if values.shape != shape or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Invalid probability tensor")
    np.testing.assert_allclose(values.sum(-1), 1, rtol=0, atol=1e-6)


def normalized(values):
    mass = values.sum(axis=-1, keepdims=True)
    if not np.isfinite(mass).all() or (mass <= 0).any():
        raise ValueError("Invalid normalization denominator")
    return values / mass


def fusion(raw, weight=None):
    probabilities(raw, (len(raw), 5, 5))
    if weight is None:
        return normalized(raw.mean(axis=1))
    if weight.shape != (5, 5) or not np.isfinite(weight).all() or (weight < 0).any():
        raise ValueError("Invalid fusion weights")
    np.testing.assert_allclose(weight.sum(axis=1), 1, rtol=0, atol=1e-6)
    return normalized(np.einsum("nec,ce->nc", raw, weight))


def check_ids(actual, expected):
    assert len(actual) == len(set(actual))
    np.testing.assert_array_equal(actual, expected)


def synthetic():
    values = np.full((2, 5, 5), 0.2)
    weights = np.full((5, 5), 0.2)
    np.testing.assert_allclose(fusion(values, weights), fusion(values), rtol=0, atol=1e-12)
    bad = values.copy()
    bad[0, 0, 0] = np.nan
    for operation, args in (
        (fusion, (values[:, :-1],)), (fusion, (bad,)),
        (fusion, (values, weights * 2)), (normalized, (np.zeros((2, 5)),)),
        (check_ids, (["b", "a"], ["a", "b"])), (check_ids, (["a", "a"], ["a", "a"])),
    ):
        with np.testing.assert_raises((AssertionError, ValueError)):
            operation(*args)


def train_scores(seed, y, pool):
    output = []
    for method, p in (("A0_T0", pool[:, -1]), ("M8", fusion(pool))):
        confusion = np.bincount(y * 5 + p.argmax(axis=1), minlength=25).reshape(5, 5)
        hits = confusion.diagonal()
        output.append(dict(
            method=method, seed=seed, split="training_oof", n=len(y),
            correct=int(hits.sum()), accuracy=float(hits.sum() / len(y)),
            macro_f1=float(np.mean(2 * hits / (confusion.sum(0) + confusion.sum(1)))),
            **{f"recall_{i}": float(v) for i, v in enumerate(hits / confusion.sum(1))},
            confusion=json.dumps(confusion.tolist(), separators=(",", ":")),
        ))
    return output


def exploratory():
    train = manifest("train.csv")
    assert len(train) == len({r["pixel_sha256"] for r in train}) == 2383
    ids = np.load(RUN.parents[1] / "stage6_4/run01/tokens/valid_ids.npy", allow_pickle=False)
    assert not set(ids).intersection(row["image_id"] for row in train)
    results, proof = [], []
    counts, searches = [], []
    with np.load(RUN / "heads.npz", allow_pickle=False) as historical:
        check_ids(historical["ids"], ids)
        for seed in SEEDS:
            y, folds, rows, gamma = check_split("A0", 40, seed, train, counts, searches)
            a1_y, a1_folds, a1_rows, _ = check_split("A1", 40, seed, train, counts, searches)
            for left, right in zip((y, folds, rows), (a1_y, a1_folds, a1_rows)):
                np.testing.assert_array_equal(left, right)
            train_path = RUN / f"data/A0/40/{seed}/train.npz"
            with np.load(train_path, allow_pickle=False) as source:
                check_ids(source["ids"], [train[row]["image_id"] for row in rows])
            folder = RUN / f"fit/A0/40/{seed}/D-Count"
            with np.load(folder / "scores.npz", allow_pickle=False) as source:
                check_ids(source["ids"], ids)
                raw, pool = source["raw"].astype(float), source["pooled"].astype(float)
            probabilities(raw, (421, 5, 5))
            probabilities(pool, (953, 5, 5))
            inspect(folder / "final", y, np.arange(len(y)), None, rows, gamma[-1],
                    seed, "D-Count", .01)
            coverage = np.zeros(len(y), dtype=int)
            for fold in range(5):
                fit, held = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
                assert len(held) and not np.intersect1d(rows[fit], rows[held]).size
                pois = y.copy()
                pois[held] = (pois[held] + 1) % 5
                outputs, _ = inspect(folder / f"outer{fold}", pois, fit, held, rows,
                                     gamma[fold], seed + fold, "D-Count", .01)
                np.testing.assert_allclose(pool[held], np.stack([outputs[e] for e in EPOCHS], axis=1),
                                           atol=1e-6, rtol=0)
                coverage[held] += 1
            np.testing.assert_array_equal(coverage, np.ones(len(y)))
            m7 = fusion(raw, np.asarray(load(folder / "params.json")["w"]))
            archived = historical[f"40_{seed}_RawT5"]
            np.testing.assert_array_equal(m7.argmax(1), archived.argmax(1))
            np.testing.assert_allclose(m7, archived, atol=1e-6, rtol=0)
            m8 = fusion(raw)
            direct = normalized(sum(raw[:, index] / 5 for index in range(5)))
            np.testing.assert_array_equal(direct.argmax(1), m8.argmax(1))
            np.testing.assert_allclose(direct, m8, atol=1e-6, rtol=0)
            probabilities(m8, (421, 5))
            proof.append(dict(seed=seed, rows=len(y), folds=np.bincount(folds).tolist(),
                              epochs=EPOCHS, train_sha256=digest(train_path),
                              blind_score_sha256=digest(folder / "scores.npz"),
                              m7_max_abs=float(np.max(np.abs(m7 - archived))),
                              m8_max_abs=float(np.max(np.abs(m8 - direct)))))
            results.extend(train_scores(seed, y, pool))
    return results, proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recheck", action="store_true", help="Verify the archive without writing evidence")
    args = parser.parse_args()
    if args.recheck:
        evidence = integrity()
        previous = load(AUDIT / "g0.json")
        assert all(previous[key] == value for key, value in evidence.items())
        verify(previous["documents"])
        print("Stage 7 archive, Stage 8 settings and frozen documents verified again", flush=True)
        return
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    assert head == (AUDIT.parent / "env/head.txt").read_text().strip()
    synthetic()
    print("Verifying Stage 7 sealed bytes and deployment dependencies", flush=True)
    evidence = integrity()
    AUDIT.mkdir(parents=True, exist_ok=True)
    evidence.update(parent=head, checked_at=datetime.now(timezone.utc).isoformat(),
                    documents={str(p): digest(p) for p in Path("docs/aptos_linear_probe").glob("6[123]_*.md")})
    (AUDIT / "g0.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print("G0 archive and anchors verified", evidence, flush=True)
    rows, proof = exploratory()
    REPORT.mkdir(parents=True, exist_ok=True)
    with (REPORT / "exploratory.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (AUDIT / "g4.json").write_text(json.dumps(proof, indent=2) + "\n", encoding="utf-8")
    print("G4 blind reproduction and training OOF verified", proof, flush=True)


if __name__ == "__main__":
    main()
