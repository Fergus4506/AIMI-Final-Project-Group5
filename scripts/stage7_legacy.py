"""Import sealed historical A1 predictions and verify training/deployment identity."""
import csv
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import stage64_cd as cd
import stage64_sources as old
from stage64_sources import digest
from stage66_inputs import PREV, RUN, OUT, PRIOR_REPORT, EPOCHS, checked
from stage66_verify import verify as verify_fusion


DEST = old.BASE / "stage7/run01/fit/A1"
STUDENT = Path("models/stage6/run01/A1/student.pth")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check_file(path, manifest):
    sha = digest(path)
    assert sha == manifest[str(path)], path
    return sha


def seal(run, report):
    path = run / "sealed.json"
    sha = digest(path)
    assert sha == read(report / "integrity.json")["seal"], path
    assert sha == read(run / "unseal.json")["seal"], path
    return read(path), {str(path): sha}


def probabilities(values, shape):
    assert values.shape == shape
    assert np.isfinite(values).all() and ((values >= 0) & (values <= 1)).all()
    np.testing.assert_allclose(values.sum(-1), 1, rtol=0, atol=1e-6)


def subset(cache, budget, seed, source, legacy):
    rel = Path(str(budget)) / str(seed)
    base = old.SRC / rel / "base.npz"
    fold_hashes = base.with_name("fold_hashes.json")
    manifest = old.BASE / "stage1_venv" / f"seed{seed}_{budget}pct.csv"
    gamma = old.RUN / "A" / rel / "gamma.json"
    files = {str(path): check_file(path, source) for path in (base, fold_hashes, manifest)}
    files[str(gamma)] = check_file(gamma, legacy)
    ids, y, folds, rows, gammas = cd.group(cache, budget, seed)
    train_ids = cache.ids[rows]
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        records = list(csv.DictReader(handle))
    assert train_ids.tolist() == [row["image_id"] for row in records]
    assert y.tolist() == [int(row["grade"]) for row in records]
    assert len(np.unique(rows)) == len(y)
    rng = np.random.default_rng(seed)
    for grade in range(5):
        positions = rng.permutation(np.flatnonzero(y == grade))
        np.testing.assert_array_equal(folds[positions], np.arange(len(positions)) % 5)
    for fold, hashes in enumerate(read(fold_hashes)):
        for key, mask in (("train", folds != fold), ("held", folds == fold)):
            assert hashlib.sha256(train_ids[mask].tobytes()).hexdigest() == hashes[key]
    return ids, y, folds, rows, gammas, files


def mean_scores(rel, ids, y, folds, rows, gammas, seed, legacy, files):
    name = "D-Mean"
    folder = old.RUN / "D" / rel
    src = folder / "scores.npz"
    files[str(src)] = check_file(src, legacy)
    with np.load(src) as archive:
        for key, expected in (("ids", ids), ("y", y), ("folds", folds)):
            np.testing.assert_array_equal(archive[key], expected)
        score = archive[name]
    ck = folder / name / "final.pth"
    files[str(ck)] = check_file(ck, legacy)
    state = torch.load(ck, map_location="cpu", weights_only=True)
    assert state["metadata"] == dict(name=name, gamma=gammas[5], seed=seed,
                                     epochs=100, batch=32, train_sha256=cd.order_key(rows),
                                     labels_sha256=cd.order_key(y), held_sha256=None,
                                     held_labels_sha256=None)
    assert state["log"]["reload_label_parity"]
    np.testing.assert_array_equal(score, state["probs"].numpy())
    probabilities(score, (421, 5))
    return dict(ids=ids, T0=score), [ck]


def archived_scores(cache, rel, ids, y, folds, rows, gammas, budget, seed, head,
                    manifests, files, prior):
    previous, current, prepared, inputs, blind_files = manifests
    folder = PREV / "fit" / rel / head
    blind = RUN / "blind" / f"{budget}_{seed}_{head}.npz"
    files[str(blind)] = check_file(blind, current)
    assert files[str(blind)] == blind_files[str(blind)]
    epochs = EPOCHS if head == "D-Count" else (100,)
    checkpoints = [folder / "final/F" / f"{epoch}.pth" for epoch in epochs]
    for ck in checkpoints:
        files[str(ck)] = check_file(ck, previous)
        assert files[str(ck)] == inputs[str(ck)]
    # The archived verifier checks every epoch in the arm and its training IDs.
    for epoch in EPOCHS:
        ck = folder / "final/F" / f"{epoch}.pth"
        files[str(ck)] = check_file(ck, previous)
        assert files[str(ck)] == inputs[str(ck)]
    checked(folder / "final/F", y, np.arange(len(y)), None, rows, gammas[5],
            seed, head, cache.ids)
    with np.load(blind) as archive:
        np.testing.assert_array_equal(archive["ids"], ids)
        raw = archive["raw"]
        np.testing.assert_array_equal(raw[:, -1], archive["T0"])
        np.testing.assert_array_equal(raw[:, -1].argmax(1), prior[head + "_F"].argmax(1))
        np.testing.assert_allclose(raw[:, -1], prior[head + "_F"], rtol=0, atol=1e-6)
        probabilities(raw, (421, 5, 5))
        if head == "C-Match":
            return dict(ids=ids, T0=raw[:, -1]), checkpoints

        fold_dir = RUN / "folds" / rel / head
        train = fold_dir / "train.npz"
        files[str(train)] = check_file(train, current)
        assert files[str(train)] == prepared[str(train)]
        with np.load(train) as training:
            for key, expected in (("y", y), ("folds", folds), ("rows", rows)):
                np.testing.assert_array_equal(training[key], expected)
            pooled, epoch = training["pooled"], int(training["epoch"])
        probabilities(pooled, (len(y), 5, 5))
        for k in range(5):
            held = np.flatnonzero(folds == k)
            tr = np.flatnonzero(folds != k)
            path = fold_dir / f"{k}.npz"
            files[str(path)] = check_file(path, current)
            assert files[str(path)] == prepared[str(path)]
            outer = folder / f"outer{k}/F"
            for e in EPOCHS:
                ck = outer / f"{e}.pth"
                files[str(ck)] = check_file(ck, previous)
                assert files[str(ck)] == inputs[str(ck)]
            recovered = checked(outer, y, tr, held, rows, gammas[k], seed + k, head, cache.ids)
            with np.load(path) as fold:
                np.testing.assert_array_equal(fold["held"], held)
                np.testing.assert_array_equal(fold["tr"], tr)
                np.testing.assert_array_equal(fold["outer"], pooled[held])
                np.testing.assert_array_equal(recovered, pooled[held])
        params_path = RUN / "final_params.json"
        params = read(params_path)[str((budget, seed, head))]
        files[str(params_path)] = current[str(params_path)]
        verify_fusion(pooled, y, epoch, raw, params,
                      {key: archive[key] for key in archive.files if key not in ("ids", "raw")})
    return dict(ids=ids, raw=raw, pooled=pooled), checkpoints


def save(rel, head, data, checkpoints, files):
    dest = DEST / rel / head
    dest.mkdir(exist_ok=True, parents=True)
    score = dest / "scores.npz"
    cd.atomic_save(score, lambda stream: np.savez(stream, **data))
    record = dict(head=head, checkpoints=[str(ck) for ck in checkpoints],
                  epochs=list(EPOCHS) if head == "D-Count" else [100],
                  files={**files, str(score): digest(score)})
    cd.atomic_save(dest / "deploy.json", lambda stream:
                   stream.write(json.dumps(record, indent=2, sort_keys=True).encode("utf-8")))


def main():
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == "-1"
    assert Path(sys.prefix).resolve() == Path(".venv").resolve()
    torch.set_num_threads(1)
    legacy, root = seal(old.RUN, old.OUT)
    previous, files = seal(PREV, PRIOR_REPORT)
    root.update(files)
    current, files = seal(RUN, OUT)
    root.update(files)
    source_path = old.RUN / "sources.json"
    root[str(source_path)] = check_file(source_path, legacy)
    source = read(source_path)
    for path in (STUDENT, cd.FEATURES):
        root[str(path)] = check_file(path, source)
    for name in ("prepared.json", "inputs.json", "blind.json", "final_params.json"):
        path = RUN / name
        root[str(path)] = check_file(path, current)
    inputs = read(RUN / "inputs.json")
    assert inputs[str(PREV / "sealed.json")] == root[str(PREV / "sealed.json")]
    tokens = old.RUN / "tokens"
    audit_path = tokens / "audit.json"
    root[str(audit_path)] = check_file(audit_path, legacy)
    audit = read(audit_path)
    assert audit["source_hashes"]["student"] == root[str(STUDENT)]
    assert audit["source_hashes"]["a1_features"] == root[str(cd.FEATURES)]
    for name in ("train_ids.npy", "valid_ids.npy", "valid.npy"):
        path = tokens / name
        root[str(path)] = check_file(path, legacy)
        assert root[str(path)] == audit["output_hashes"][name]
    with np.load(cd.FEATURES) as archive:
        cache = SimpleNamespace(ids=archive["image_ids"], run=old.RUN)
    assert len(set(cache.ids)) == len(cache.ids) == 2804
    np.testing.assert_array_equal(cache.ids[:2383], np.load(tokens / "train_ids.npy"))
    np.testing.assert_array_equal(cache.ids[2383:], np.load(tokens / "valid_ids.npy"))
    manifests = (previous, current, read(RUN / "prepared.json")["files"], inputs,
                 read(RUN / "blind.json")["files"])
    for budget, seed in old.GROUPS:
        rel = Path(str(budget)) / str(seed)
        ids, y, folds, rows, gammas, files = subset(cache, budget, seed, source, legacy)
        files.update(root)
        data, ck = mean_scores(rel, ids, y, folds, rows, gammas, seed, legacy, files.copy())
        mean = old.RUN / "D" / rel
        mean_files = {str(p): legacy[str(p)] for p in (mean / "scores.npz", *ck)}
        save(rel, "D-Mean", data, ck, {**files, **mean_files})
        comparison = PREV / "scores" / f"{budget}_{seed}.npz"
        files[str(comparison)] = check_file(comparison, previous)
        with np.load(comparison) as prior:
            np.testing.assert_array_equal(prior["ids"], ids)
            for head in ("C-Match", "D-Count"):
                evidence = files.copy()
                data, ck = archived_scores(cache, rel, ids, y, folds, rows, gammas,
                                           budget, seed, head, manifests, evidence, prior)
                save(rel, head, data, ck, evidence)
        print(f"A1 {budget}% seed {seed}: 3 historical heads verified", flush=True)


if __name__ == "__main__":
    import sys
    main()
