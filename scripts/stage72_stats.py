"""Paired factorial estimates. Inputs are in memory, no label file access."""
from pathlib import Path
import csv
import numpy as np
from stage7_eval import metric_values, COUNTS, SEEDS

MODELS = ("M4", "M6", "M7", "M8")
NAMES = ("FA0", "FA1", "B2", "B5", "F", "B", "I")
PAIRS = ((2, 3), (1, 0), (0, 3), (1, 2))
METRICS = ("accuracy", "macro_f1", "recall_3")
HISTORY = Path("reports/aptos_linear_probe")
COEF = np.array([[0, 0, 1, -1], [-1, 1, 0, 0], [1, 0, 0, -1], [0, 1, -1, 0],
                 [-.5, .5, .5, -.5], [.5, .5, -.5, -.5], [-1, 1, -1, 1]])


def close(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=1e-6)


def effects(x):
    a, b, c, d = x
    f0, f1, b2, b5 = c-d, b-a, a-d, b-c
    close(f1-f0, b5-b2)
    return np.stack((f0, f1, b2, b5, (f0+f1)/2, (b2+b5)/2, f1-f0))


def check_reference(y, pred, idx, matrices, scores):
    # Independent random draw reconstruction, indicator sums and weighted kappa.
    rng = np.random.default_rng(7007)
    blocks = []
    for g, n in enumerate(COUNTS):
        group = np.where(y == g)[0]
        blocks.append(group[rng.integers(0, n, (2000, n))])
    np.testing.assert_array_equal(idx[1:], np.column_stack(blocks))
    tally = np.zeros((5, 5), dtype=int)
    np.add.at(tally, (y, pred), 1)
    np.testing.assert_array_equal(tally, matrices[0])
    truth, guess = y[idx], pred[idx]
    matched = truth == guess
    hit = np.stack([((truth == g) & matched).sum(1) for g in range(5)], axis=1)
    counts = np.stack([(guess == g).sum(1) for g in range(5)], axis=1)
    np.testing.assert_array_equal(matrices.sum(1), counts)
    np.testing.assert_array_equal(matrices.diagonal(axis1=1, axis2=2), hit)
    alt = np.column_stack((matched.mean(1), (2*hit/(counts+COUNTS)).mean(1), hit[:, 3]/21))
    close(alt, np.column_stack([scores[k] for k in METRICS]))
    for g in range(5):
        close(hit[0,g]/max(counts[0,g], 1), scores[f"precision_{g}"][0])
        close(hit[0,g]/COUNTS[g], scores[f"recall_{g}"][0])
    expected = sum((i-j)**2 * COUNTS[i] * counts[0,j] for i in range(5) for j in range(5))
    close(1-len(y)*np.sum((pred-y)**2)/expected, scores["qwk"][0])
    return alt


def gate(delta, min_recall, f1_diff):
    quality = bool(min_recall > 0 and f1_diff >= -.01-1e-12)
    return quality, bool(quality and sum(d > 0 for d in delta) >= 2 and sum(delta) >= 13)


def history_checks(tables):
    with (HISTORY/"stage7_1/run01/decisions_quality.csv").open(encoding="utf-8-sig") as f:
        prior = {(x["model"], int(x["seed"])):x for x in csv.DictReader(f)}
    for row, cm in zip(tables["metrics"], tables["confusion"]):
        if row["model"] == "M8":
            continue
        ref = prior[row["model"], row["seed"]]
        for k, v in {**row, **cm}.items():
            if k in ("model", "seed"):
                continue
            if isinstance(v, int):
                assert v == int(ref[k]), k
            else:
                close(v, float(ref[k]))
    with (HISTORY/"stage7/run01/val_paired_summary.csv").open(encoding="utf-8-sig") as f:
        pairs = {(x["right"],x["metric"]):x for x in csv.DictReader(f)
                 if x["left"] == "T5" and x["budget"] == "40"}
    for row in tables["contrasts"]:
        if row["contrast"] in ("FA1","B5"):
            ref = pairs["T2" if row["contrast"] == "FA1" else "RawT5", row["metric"]]
            for field in ("mean","sample_sd","min","max","ci_low","ci_high"):
                close(row[field+"_pp"], 100*float(ref[field]))


def evaluate(y, pred, historical):
    assert y.shape == (421,) and pred.shape == (4,3,421)
    assert pred.min() >= 0 and pred.max() <= 4
    np.testing.assert_array_equal(np.bincount(y), COUNTS)
    rng = np.random.default_rng(7007)
    draws = np.concatenate([rng.choice(np.flatnonzero(y==g), size=(2000,n))
                            for g,n in enumerate(COUNTS)], axis=1)
    idx = np.vstack((np.arange(len(y)), draws))
    offsets = 25*np.arange(len(idx))[:,None]
    tables = {k:[] for k in ("metrics","confusion","paired_seeds","contrasts","changes","gates")}
    x = np.empty((4,3,2001,3))
    alt = np.empty_like(x)
    for i, model in enumerate(MODELS):
        for j, seed in enumerate(SEEDS):
            p = pred[i,j]
            mats = np.bincount(((5*y+p)[idx]+offsets).ravel(), minlength=25*len(idx)).reshape(-1,5,5)
            stats = metric_values(mats)
            x[i,j] = np.column_stack([stats[k] for k in METRICS])
            alt[i,j] = check_reference(y,p,idx,mats,stats)
            key = dict(model=model, seed=seed)
            tables["metrics"].append({**key, **{k:v[0].item() for k,v in stats.items()}})
            tables["confusion"].append({**key, **{f"confusion_{g}_{h}":int(mats[0,g,h])
                                                   for g in range(5) for h in range(5)}})
    diff = effects(x)*100
    independent = np.einsum("km,msbi->ksbi", COEF, alt)*100
    close(diff, independent)
    for k, name in enumerate(NAMES):
        for m, metric in enumerate(METRICS):
            key = dict(contrast=name, metric=metric)
            v = diff[k,:,0,m]
            for seed,value in zip(SEEDS,v):
                tables["paired_seeds"].append(dict(**key,seed=seed,delta_pp=value))
            lo, hi = np.percentile(diff[k,:,1:,m].mean(0), [2.5,97.5])
            ordered = sorted(independent[k,:,1:,m].mean(0))
            close([lo,hi], [ordered[49]*.025+ordered[50]*.975,
                            ordered[1949]*.975+ordered[1950]*.025])
            tables["contrasts"].append(dict(**key,mean_pp=v.mean(),sample_sd_pp=v.std(ddof=1),
                min_pp=v.min(),max_pp=v.max(),positive=int(sum(v>1e-10)),zero=int(sum(abs(v)<=1e-10)),
                negative=int(sum(v< -1e-10)),ci_low_pp=lo,ci_high_pp=hi))
    for k,(a,b) in enumerate(PAIRS):
        left,right = pred[a]==y,pred[b]==y
        delta = left.sum(1)-right.sum(1)
        for j,seed in enumerate(SEEDS):
            fixed = int(sum(left[j] & ~right[j]))
            lost = int(sum(~left[j] & right[j]))
            assert fixed-lost == delta[j]
            tables["changes"].append(dict(contrast=NAMES[k],seed=seed,rescued=fixed,
                                           spoiled=lost,net=int(delta[j])))
        recall = min(row[f"recall_{g}"] for row in tables["metrics"]
                     if row["model"]==MODELS[a] for g in range(5))
        f1 = diff[k,:,0,1].mean()/100
        quality, passed = gate(delta, recall, f1)
        tables["gates"].append(dict(contrast=NAMES[k],left=MODELS[a],right=MODELS[b],
            net=int(delta.sum()),wins=int(sum(delta>0)),lowest_recall=recall,
            macro_f1_delta_pp=f1*100,quality=quality,stable=passed))
    assert [len(t) for t in tables.values()] == [12,12,63,21,12,4]
    if historical:
        history_checks(tables)
    return tables
