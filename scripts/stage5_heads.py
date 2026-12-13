"""Run Stage 5 frozen-feature head comparisons on CPU."""
import argparse
import csv
import hashlib
import json
from run_aptos_lp_stage2 import fit, score, softmax
from pathlib import Path
import random
import sys
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STAGE1 = ROOT / "artifacts/aptos_lp/stage1_venv"
DEFAULT_FEATURES = ROOT / "artifacts/aptos_lp/stage5/features/run01/features.npz"
DEFAULT_OUTPUT = ROOT / "artifacts/aptos_lp/stage5/heads/run01"
GRADES = 5
SEEDS = (17, 42, 2026)
BUDGETS = (10, 40)
CS = (0.01, 0.1, 1.0, 10.0)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_manifest(path, metadata):
    check(sha256(path) == metadata["sha256"], f"Manifest hash mismatch: {path}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    check(len(rows) == metadata["count"], f"Manifest count mismatch: {path}")
    ids = [row["image_id"] for row in rows]
    check(len(ids) == len(set(ids)), f"Duplicate IDs in {path}")
    return ids, np.asarray([int(row["grade"]) for row in rows], dtype=np.int64)



class Attention(nn.Module):
    def __init__(self, by_grade):
        super().__init__()
        self.projection = nn.Linear(384, 64)
        self.classifier = nn.Linear(384, GRADES)
        self.attention = nn.Linear(64, GRADES if by_grade else 1, bias=False)

    def forward(self, x):
        weights = self.attention(self.projection(x).tanh()).softmax(dim=1)
        pooled = weights.transpose(1, 2) @ x
        logits = (pooled * self.classifier.weight).sum(-1) + self.classifier.bias
        return logits, weights.squeeze(-1)


def linear(x, y, vx, vy):
    x = np.column_stack((x, np.ones(len(x))))
    vx = np.column_stack((vx, np.ones(len(vx))))
    candidates, models = [], []
    for c in CS:
        w, diag = fit(x, y, c)
        pred = softmax(vx @ w).argmax(1)
        candidates.append(dict(C=c, **diag, **score(vy, pred)))
        models.append((w, pred))
    best = max(range(4), key=lambda i: (candidates[i]['accuracy'], -CS[i]))
    w, pred = models[best]
    return (dict(weights=torch.from_numpy(w)), pred, {}, candidates, candidates[best], [], w.size)


def attention(x, y, vx, vy, seed, by_grade):
    random.seed(seed)
    torch.manual_seed(seed)
    model = Attention(by_grade)
    loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
                        batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=.01)
    curve, candidates, snapshots = [], [], []
    for epoch in range(1,21):
        model.train()
        losses = 0.
        for xb, yb in loader:
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(xb)[0], yb)
            loss.backward()
            opt.step()
            losses += loss.item()*len(yb)
        model.eval()
        with torch.no_grad():
            logits, att = model(torch.from_numpy(vx))
            pred = logits.argmax(1).numpy()
            info = dict(epoch=epoch, train_loss=losses/len(y), **score(vy, pred))
            curve.append(info)
            if epoch % 5 == 0:
                candidates.append(info)
                snapshots.append(({k:v.clone() for k,v in model.state_dict().items()},
                                  pred, dict(attention=att.numpy())))
    best = max(range(4), key=lambda i: (candidates[i]['accuracy'], -candidates[i]['epoch']))
    return (*snapshots[best], candidates, candidates[best], curve, sum(p.numel() for p in model.parameters()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--b4', action='store_true', help='Only run approved B4 rescue')
    parser.add_argument('--run', default='run01')
    args = parser.parse_args()
    check(Path.cwd()==ROOT and Path(sys.prefix).resolve()==ROOT/'.venv', 'Use repo .venv')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    base = ROOT/'artifacts/aptos_lp'
    output = DEFAULT_OUTPUT.parent/args.run
    models = ROOT/'models/stage5'/args.run
    check(output.resolve().parent==DEFAULT_OUTPUT.parent and models.resolve().parent==ROOT/'models/stage5', 'Invalid run')
    audit = json.loads((DEFAULT_STAGE1/'audit.json').read_text())
    def read(name):
        return read_manifest(DEFAULT_STAGE1/name, audit['manifests'][name])
    train, label = read('train.csv')
    valid, vy = read('validation.csv')
    labels = dict(zip(train,label))
    ids = train+valid
    check(len(set(ids))==len(ids)==2804 and len(valid)==421, 'Invalid splits')
    raw = base/'pilot_import/stage4/aptos_reference.npz'
    raw_hash = sha256(raw)
    check(raw_hash==next(v for k,v in audit['inputs_sha256'].items() if Path(k).name==raw.name), 'Invalid original cache')
    with np.load(raw,allow_pickle=False) as z:
        pos = {k:i for i,k in enumerate(z['image_ids'])}
        original = z['features'][[pos[k] for k in ids]]
    new_hash = sha256(DEFAULT_FEATURES)
    check(new_hash==json.loads(DEFAULT_FEATURES.with_name('summary.json').read_text())['sha256'], 'Invalid tile cache')
    with np.load(DEFAULT_FEATURES,allow_pickle=False) as z:
        check(z['image_ids'].tolist()==ids, 'Unexpected view order')
        views = z['features']
    check(views.shape==(2804,10,384) and views.dtype==np.float32 and np.isfinite(views).all(), 'Invalid features')
    pos = {k:i for i,k in enumerate(train)}
    for variant in (['B4'] if args.b4 else ['B0','B1','B2','B3']):
        data = {'B0':original, 'B1':views[:,0], 'B2':views.mean(axis=1)}.get(variant,views)
        for budget in BUDGETS:
            for seed in SEEDS:
                rel = Path(variant)/str(budget)/str(seed)
                target, weights = output/rel, models/rel
                check(target.resolve().is_relative_to(output) and weights.resolve().is_relative_to(models),'Invalid directory')
                check(not target.exists() and not weights.exists(), 'Use a fresh run')
                name = f'seed{seed}_{budget:02d}pct.csv'
                keys,y = read(name)
                check(all(labels[k]==v for k,v in zip(keys,y)), 'Label mismatch')
                x, vx = data[[pos[k] for k in keys]], data[len(train):]
                start = perf_counter()
                result = (linear(x,y,vx,vy) if data.ndim==2 else
                          attention(x,y,vx,vy,seed,variant=='B4'))
                state, pred, extra, trials, chosen, curve, count = result
                info = dict(variant=variant,budget=budget,seed=seed,parameter_count=count,
                            train_count=len(keys),train_manifest=audit['manifests'][name]['sha256'],
                            feature_sha256=raw_hash if variant=='B0' else new_hash,
                            selected=chosen,candidates=trials,training_curve=curve,seconds=perf_counter()-start)
                target.mkdir(parents=True)
                weights.mkdir(parents=True)
                torch.save(state, weights/'model.pt')
                np.savez(target/'predictions.npz',image_ids=np.array(valid),truth=vy,pred=pred,**extra)
                (target/'metrics.json').write_text(json.dumps(info,indent=2,allow_nan=False))
                print(rel,round(chosen['accuracy'],4),round(chosen['macro_f1'],4),chosen['correct'],flush=True)


if __name__=='__main__':
    main()
