r"""Independently audit Stage 5.1 run records, predictions, and saved heads.

This is an inference-only verifier: it does not fit a head or update parameters.
Run from the repository root with ``.venv\Scripts\python.exe -B -s``.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

import stage5_heads


ROOT = Path(__file__).resolve().parents[1]
STAGE1 = ROOT / "artifacts/aptos_lp/stage1_venv"
FEATURES = ROOT / "artifacts/aptos_lp/stage5/features/run01/features.npz"
OUTPUT = ROOT / "artifacts/aptos_lp/stage5_1/run01"
MODELS = ROOT / "models/stage5_1/run01"
EXPECTED_FEATURE_SHA256 = "64251c490fbc562ac9741bedb401d4e64dbbbcb460ca34fe9f92cf819954028f"
MODELS_ALLOWED = ("B2-P", "B3", "B4")
SEEDS = (17, 42, 2026)
BUDGETS = (10, 40)
LRS = ("1e-4", "5e-4", "1e-3")
LOSSES = ("ce", "weighted", "focal", "sampler")
GRADES = 5


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def score(truth, pred):
    truth = np.asarray(truth, dtype=np.int64)
    pred = np.asarray(pred, dtype=np.int64)
    cm = np.zeros((GRADES, GRADES), dtype=np.int64)
    np.add.at(cm, (truth, pred), 1)
    support = cm.sum(1)
    require(np.all(support > 0), "A scored split is missing a grade")
    tp = np.diag(cm)
    precision = np.divide(tp, cm.sum(0), out=np.zeros(GRADES, dtype=float), where=cm.sum(0) > 0)
    recall = tp / support
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(GRADES, dtype=float), where=(precision + recall) > 0)
    return {
        "accuracy": float(tp.sum() / len(truth)),
        "macro_f1": float(f1.mean()),
        "recall": recall.tolist(), "support": support.tolist(),
        "correct": tp.tolist(), "undergraded": np.tril(cm, -1).sum(1).tolist(),
        "confusion_matrix": cm.tolist(),
    }


def assert_close(a, b, label, tol=1e-6):
    require(np.allclose(np.asarray(a), np.asarray(b), rtol=0, atol=tol), f"{label} mismatch")


def load_data():
    audit_path = STAGE1 / "audit.json"
    require(audit_path.is_file(), f"Missing stage1 audit: {audit_path}")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))

    def manifest(name):
        p = STAGE1 / name
        meta = audit["manifests"][name]
        require(sha256(p) == meta["sha256"], f"Manifest hash mismatch: {name}")
        with p.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        require(len(rows) == meta["count"], f"Manifest count mismatch: {name}")
        ids = [r["image_id"] for r in rows]
        y = np.asarray([int(r["grade"]) for r in rows], dtype=np.int64)
        require(len(ids) == len(set(ids)), f"Duplicate IDs: {name}")
        return ids, y

    train_ids, train_y = manifest("train.csv")
    valid_ids, valid_y = manifest("validation.csv")
    require(len(train_ids) + len(valid_ids) == 2804 and len(valid_ids) == 421,
            "Unexpected frozen Stage 1 split sizes")
    require(not (set(train_ids) & set(valid_ids)), "Train/validation ID overlap")
    require(sha256(FEATURES) == EXPECTED_FEATURE_SHA256, "Frozen feature cache hash mismatch")
    summary = json.loads(FEATURES.with_name("summary.json").read_text(encoding="utf-8"))
    require(summary.get("sha256") == EXPECTED_FEATURE_SHA256, "Feature summary hash mismatch")
    with np.load(FEATURES, allow_pickle=False) as z:
        ids = z["image_ids"].tolist()
        features = z["features"]
    require(ids == train_ids + valid_ids, "Feature cache IDs/order differ from frozen manifests")
    require(features.shape == (2804, 10, 384) and features.dtype == np.float32,
            f"Unexpected feature array: {features.shape} {features.dtype}")
    require(np.isfinite(features).all(), "Non-finite frozen features")
    return audit, train_ids, train_y, valid_ids, valid_y, features


def read_budget_manifest(seed, budget, audit):
    name = f"seed{seed}_{budget:02d}pct.csv"
    path = STAGE1 / name
    meta = audit["manifests"][name]
    require(sha256(path) == meta["sha256"], f"Budget manifest hash mismatch: {name}")
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    ids = [r["image_id"] for r in rows]
    labels = np.asarray([int(r["grade"]) for r in rows], dtype=np.int64)
    require(len(ids) == meta["count"] == (238 if budget == 10 else 953),
            f"Unexpected sample count in {name}")
    require(len(ids) == len(set(ids)), f"Duplicate training ID in {name}")
    return ids, labels, meta["sha256"]


def expected_data(model, x):
    return x.mean(axis=1) if model == "B2-P" else x


def expected_param_count(model):
    if model == "B2-P":
        return 384 * 5 + 5
    return sum(p.numel() for p in stage5_heads.Attention(model == "B4").parameters())


def predict_with(model_name, state, x):
    if model_name == "B2-P":
        model = nn.Linear(384, GRADES)
        model.load_state_dict(state, strict=True)
        model.eval()
        with torch.no_grad():
            logits = model(torch.from_numpy(np.asarray(x, dtype=np.float32)))
        return logits.argmax(1).numpy(), None
    model = stage5_heads.Attention(model_name == "B4")
    model.load_state_dict(state, strict=True)
    model.eval()
    with torch.no_grad():
        logits, att = model(torch.from_numpy(np.asarray(x, dtype=np.float32)))
    return logits.argmax(1).numpy(), att.numpy()


def check_metric_block(block, truth, pred, where):
    actual = score(truth, pred)
    for key, expected in actual.items():
        require(key in block, f"{where}: missing {key}")
        assert_close(block[key], expected, f"{where}.{key}")


def validate_run(metrics_path, loaded, initial_only=False):
    rel = metrics_path.parent.relative_to(OUTPUT)
    require(len(rel.parts) == 5, f"Unexpected run path: {rel}")
    model_name, budget_text, seed_text, lr, loss = rel.parts[:5]
    # Files are normally under model/budget/seed/lr/loss; reject extra nesting.
    budget, seed = int(budget_text), int(seed_text)
    require(model_name in MODELS_ALLOWED and budget in BUDGETS and seed in SEEDS,
            f"Unexpected run coordinates: {rel}")
    require(lr in LRS and loss in LOSSES, f"Unexpected LR/loss: {rel}")
    info = json.loads(metrics_path.read_text(encoding="utf-8"))
    require((info.get("model"), info.get("budget"), info.get("seed"), str(info.get("lr")),
             info.get("loss")) == (model_name, budget, seed, lr, loss), f"Metadata/path mismatch: {rel}")
    require(info.get("init_head") is not None, f"Missing init_head record: {rel}")
    if model_name != "B2-P":
        require(info.get("init_projection") is not None, f"Missing init_projection: {rel}")

    audit, train_ids, train_y, valid_ids, valid_y, features = loaded
    sub_ids, sub_y, sub_hash = read_budget_manifest(seed, budget, audit)
    labels = dict(zip(train_ids, train_y.tolist()))
    require(all(labels.get(k) == int(v) for k, v in zip(sub_ids, sub_y)),
            f"Training labels differ from frozen train manifest: {rel}")
    curve = info.get("curve")
    require(isinstance(curve, list) and curve, f"Missing epoch curve: {rel}")
    epochs = [int(row["epoch"]) for row in curve]
    require(epochs == list(range(1, epochs[-1] + 1)), f"Non-contiguous epoch curve: {rel}")
    require(all(int(row.get("steps", 0)) == row["epoch"] * math.ceil(len(sub_ids) / 32) for row in curve),
            f"Unexpected steps per epoch: {rel}")
    for i, row in enumerate(curve):
        order = row.get("order")
        require(len(order) == 64,
                f"Invalid order digest: {rel} epoch={i+1}")
        require(np.isfinite(np.asarray(row.get("grad"), dtype=float)).all(),
                f"Non-finite gradient record: {rel} epoch={i+1}")
        require(np.isfinite(float(row["train"]["loss"])) and np.isfinite(float(row["val"]["loss"])),
                f"Non-finite loss: {rel} epoch={i+1}")

    require(info.get("stop") in ("platform", "limit", "replay", "fixed"), f"Unknown stop code: {rel}")
    require(not (initial_only and info["stop"] != "replay"), f"--initial expects replay records: {rel}")
    require(int(info["params"]) == expected_param_count(model_name),
            f"Parameter count mismatch: {rel}")

    pred_path = metrics_path.parent / "predictions.npz"
    model_rel = metrics_path.parent.relative_to(OUTPUT)
    state_path = MODELS / model_rel / "states.pt"
    require(pred_path.is_file() and state_path.is_file(), f"Missing prediction/checkpoint: {rel}")
    x = expected_data(model_name, features[len(train_ids):])
    positions = {k:i for i,k in enumerate(train_ids)}
    train_x = expected_data(model_name, features[[positions[k] for k in sub_ids]])
    with np.load(pred_path, allow_pickle=False) as pred_data:
        require(pred_data["image_ids"].tolist() == valid_ids, f"Validation ID/order mismatch: {rel}")
        assert_close(pred_data["truth"], valid_y, f"{rel}.truth", tol=0)
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        require(isinstance(state, dict), f"Checkpoint must map epoch to state_dict: {rel}")
        state_epochs = sorted(int(k) for k in state)
        pred_epochs = sorted(int(k.removeprefix("pred_")) for k in pred_data.files if k.startswith("pred_"))
        require(state_epochs == pred_epochs, f"Saved epochs differ between states and predictions: {rel}")
        require(state_epochs and state_epochs[-1] <= epochs[-1], f"Checkpoint beyond curve: {rel}")
        for ep in state_epochs:
            stored = pred_data[f"pred_{ep}"]
            require(stored.shape == valid_y.shape and np.isin(stored, np.arange(GRADES)).all(),
                    f"Invalid predictions at epoch {ep}: {rel}")
            check_metric_block(curve[ep-1]["val"], valid_y, stored, f"{rel} val epoch {ep}")
            reloaded, att = predict_with(model_name, state[ep], x)
            assert_close(reloaded, stored, f"{rel} reloaded predictions epoch {ep}", tol=0)
            train_pred, _ = predict_with(model_name, state[ep], train_x)
            check_metric_block(curve[ep-1]["train"], sub_y, train_pred, f"{rel} training epoch {ep}")
            att_key = f"attention_{ep}"
            if model_name == "B2-P":
                require(att_key not in pred_data.files, f"Unexpected attention for B2-P: {rel}")
            else:
                require(att_key in pred_data.files, f"Missing attention map: {rel} epoch={ep}")
                saved_att = pred_data[att_key]
                require(saved_att.shape == att.shape and np.isfinite(saved_att).all() and saved_att.min()>=0,
                        f"Invalid attention shape/values: {rel} epoch={ep}")
                assert_close(saved_att, att, f"{rel} reloaded attention epoch {ep}", tol=1e-6)
                assert_close(saved_att.sum(axis=1), np.ones_like(saved_att.sum(axis=1)), f"{rel} attention normalization", tol=1e-6)
        require(info['manifest']==sub_hash and info['feature_sha256']==EXPECTED_FEATURE_SHA256, 'input hashes')
        require(curve[0]['grad']>0 and all(t.isfinite().all() for group in state.values() for t in group.values()), 'invalid weights')
        if loss!='ce':
            require(epochs[-1]==100 and info['stop']=='fixed' and state_epochs==[100], 'invalid rescue')
            if loss=='sampler':
                for r in curve:
                    idx=pred_data[f"order_{r['epoch']}"]
                    require(len(idx)==len(sub_ids) and idx.min()>=0 and idx.max()<len(sub_ids) and
                            hashlib.sha256(idx.astype('<i4').tobytes()).hexdigest()==r['order'],'sampler mismatch')
        elif initial_only:
            require(state_epochs==[5,10,15,20] and epochs[-1]==20,'missing replay')
            old=stage5_heads.DEFAULT_OUTPUT/model_name/str(budget)/str(seed)
            for c in json.loads((old/'metrics.json').read_text())['candidates']:
                for k in ('accuracy','macro_f1','recall','confusion_matrix'):
                    assert_close(c[k],curve[c['epoch']-1]['val'][k],str(rel))
            with np.load(old/'predictions.npz') as prev:
                assert_close(prev['pred'],pred_data['pred_20'],str(rel),0)
        else:
            require({20,25,50,75,100,epochs[-1]}<=set(state_epochs),'missing checkpoints')
            minimum=float('inf')
            count=0
            end=200
            for epoch in range(100,epochs[-1]+1,5):
                current=curve[epoch-1]['val']['loss']
                if current<=minimum-.0001:
                    minimum,count=current,0
                else:
                    count+=1
                if count==6:
                    end=epoch
                    break
            require(end==epochs[-1] and info['stop']==('platform' if count==6 else 'limit'),'early stop')
    return str(rel)


def verify_selection(truth):
    report = ROOT / "reports/aptos_linear_probe/stage5_1/run01"
    with (report / "selection.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == 18, "selection row count")
    for model in MODELS_ALLOWED:
        for budget in BUDGETS:
            for seed in SEEDS:
                selected, = [r for r in rows if (r["model"], int(r["budget"]), int(r["seed"])) ==
                             (model, budget, seed)]
                best = -1
                # Visit in tie-break order and replace only on a strict improvement.
                for epoch in (25, 50, 75, 100):
                    for lr in LRS:
                        path = OUTPUT / model / str(budget) / str(seed) / lr / "ce"
                        with np.load(path / "predictions.npz") as data:
                            pred = data[f"pred_{epoch}"]
                        hits = int((pred == truth).sum())
                        if hits > best:
                            best, choice, metrics = hits, (lr, epoch), score(truth, pred)
                require(choice == (selected["lr"], int(selected["epoch"])), "selection mismatch")
                actual = [float(selected[k]) for k in ("accuracy", "macro_f1", "recall0", "recall1",
                                                       "recall2", "recall3", "recall4")]
                assert_close(actual, [metrics["accuracy"], metrics["macro_f1"], *metrics["recall"]], model)
    print("PASS: 216 candidates, 18 selections")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="store_true", help="Recompute choices from predictions")
    parser.add_argument("--initial", action="store_true", help="Verify only the 12 LR=1e-4 CE replay runs")
    args = parser.parse_args()
    require(Path.cwd().resolve() == ROOT, "Run from repository root")
    require(Path(sys.prefix).resolve() == (ROOT / ".venv").resolve(), "Use repository .venv")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    loaded = load_data()
    paths = sorted(OUTPUT.glob("**/metrics.json"))
    if args.initial:
        paths = [p for p in paths if len(p.parent.relative_to(OUTPUT).parts) == 5
                 and p.parent.relative_to(OUTPUT).parts[0] in ("B3", "B4")
                 and p.parent.relative_to(OUTPUT).parts[3:] == ("1e-4", "ce")]
        require(len(paths) == 12, f"Expected 12 initial replay runs, found {len(paths)}")
    else:
        require(paths, f"No Stage 5.1 metrics found under {OUTPUT}")
    passed = [validate_run(p, loaded, args.initial) for p in paths]
    shared={}
    for p in paths:
        r=json.loads(p.read_text())
        key=(r['seed'],r['budget'])
        for field,value in [('head',r['init_head']),('projection',r['init_projection']),
                            ('sampler_order' if r['loss']=='sampler' else 'order',
                             [ep['order'] for ep in r['curve'][:100]])]:
            if value is not None:
                require(shared.setdefault((key,field),value)==value,f'Unpaired {field} {p}')
    if not args.initial:
        require(sum(p.parent.name=='ce' for p in paths)==54,'Expected 54 CE runs')
        if (OUTPUT/'decisions.json').exists():
            decisions=json.loads((OUTPUT/'decisions.json').read_text())
            expected={(model, str(b), str(seed), '1e-4', loss)
                      for b,decision in decisions.items() if decision['trigger']
                      for model in ('B2-P',decision['trigger']) for seed in SEEDS for loss in LOSSES[1:]}
            actual={p.parent.relative_to(OUTPUT).parts for p in paths if p.parent.name!='ce'}
            require(actual==expected,'Unexpected rescue experiment set')
    if args.report:
        verify_selection(loaded[4])
    print(f"PASS: independently verified {len(passed)} Stage 5.1 runs")
    for item in passed:
        print(f"PASS {item}")


if __name__ == "__main__":
    main()
