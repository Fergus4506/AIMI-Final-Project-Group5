"""Check locked inputs and projection diagnostics, unseal once, audit reports."""
import csv
from datetime import datetime, timezone
import hashlib
import io
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from stage63_run import RUN, OUT, BASE, GROUPS, FEATURES, check_lock, read, save, sha
from stage63_eval import METHODS, METRICS, evaluate, write_csv
from stage63_verify import verify


def rows(name):
    with (OUT/(name+".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def review():
    seal = read(RUN/"sealed.json")
    mandatory = [RUN/"locked.json", RUN/"review.json", *Path("scripts").glob("stage63*.py")]
    for b, s in GROUPS:
        folder = RUN/str(b)/str(s)
        mandatory.extend(folder/f for f in ("done.json", "weights.json", "timing.json", "scores.npz"))
        for model in ("C0", "D0-W", "D1", "D2", "P"):
            mandatory.extend([folder/(model+".json"), folder/(model+".npz")])
    assert all(str(p) in seal for p in mandatory)
    check_lock(RUN/"locked.json")
    check_lock(RUN/"sealed.json")
    assert verify(RUN)["predictions_verified"] == 72
    results, weights, fits, raw = {}, [], [], {}
    with np.load(FEATURES) as f:
        vx = f["features"][2383:].astype(float)
    for b, s in GROUPS:
        folder = RUN/str(b)/str(s)
        z = np.load(folder/"scores.npz")
        results[b, s] = {name: z[name] for name in METHODS}
        info = read(folder/"weights.json")
        assert np.ptp(z["alpha"]) > 0
        assert np.allclose(info["weights"]["D6"], z["alpha"])
        for k in range(4):
            omit = np.asarray(info["omit"])[:, k]
            weights.append(dict(budget=b, seed=s, boundary=k, lower_n=info["counts"][k],
                                upper_n=info["counts"][k+1], lower_gain=info["sides"][k][0],
                                upper_gain=info["sides"][k][1], r=info["r"][k],
                                omit_min=omit.min(), omit_max=omit.max(),
                                **{m: a[k] for m, a in info["weights"].items()}))
        raw[b, s] = {"D1":z["Sv"], "D2":z["Iv"], "P":z["Pv"]}
        for m, a in info["weights"].items():
            w = np.asarray(a)
            raw[b, s][m] = (1-w)*z["Sv"]+w*z["Iv"]
        for m in ("C0", "D0-W", "D1", "D2", "P"):
            with np.load(folder/(m+".npz")) as trained:
                coeff = trained["5"]
            logits = vx @ coeff[:-4, None] + coeff[-4:] if m == "D1" else vx @ coeff[:-1] + coeff[-1]
            if m in ("C0", "D0-W"):
                p = np.exp(logits-logits.max(1, keepdims=True))
                np.testing.assert_allclose(p/p.sum(1, keepdims=True), z[m], atol=1e-9, rtol=0)
            else:
                np.testing.assert_allclose(1/(1+np.exp(-logits)), raw[b,s][m], atol=1e-9, rtol=0)
            log = read(folder/(m+".json"))
            hist = log["fits"]
            assert len(hist) == 86
            assert all(r["gradient_inf"] <= 1e-6 and np.isfinite(r["loss"]) for r in hist)
            assert all(r["iterations"] <= 300 and r["evaluations"] <= 500 for r in hist if m != "C0")
            for fold in log["selected"]:
                assert fold["C"] == max(map(float, fold["hits"]), key=lambda c: (fold["hits"][str(c)], -c))
            fits.append(dict(budget=b, seed=s, method=m, fits=len(hist), seconds=log["seconds"],
                             final_C=log["selected"][-1]["C"], peak_gradient=max(r["gradient_inf"] for r in hist),
                             peak_iterations=max(r["iterations"] for r in hist),
                             restarts=sum(r.get("restarts", 0) for r in hist)))
        z.close()
    return results, weights, fits, raw


def diagnostics(y, results, raw):
    table = []
    target = y[:, None] > np.arange(4)
    for (b, s), group in raw.items():
        for m, before in group.items():
            p = results[b, s][m]
            after = np.cumsum(p[:, :0:-1], axis=1)[:, ::-1]
            assert np.all(np.diff(after, axis=1) <= 1e-12)
            for k in range(4):
                table.append(dict(budget=b, seed=s, method=m, boundary=k,
                                  brier_before=np.mean((before[:, k]-target[:, k])**2),
                                  brier_after=np.mean((after[:, k]-target[:, k])**2),
                                  any_violation_before=np.mean((np.diff(before, axis=1)>0).any(1)),
                                  any_violation_after=0, zero_DR3=int((p[:, 3] == 0).sum()),
                                  zero_DR3_true3=int(((p[:, 3] == 0) & (y == 3)).sum())))
    write_csv(OUT/"projection.csv", table)


def independent(y, results):
    from stage63_eval import historical_predictions
    values = {}
    details = rows("seeds")
    assert len(details) == 96
    for (b,s), group in results.items():
        with np.load(RUN/str(b)/str(s)/"scores.npz") as z:
            hist = historical_predictions(b, s, y, z["ids"])
        labels = {**hist, **{m: p.argmax(1) for m,p in group.items()}}
        for m, pred in labels.items():
            cm = np.zeros((5,5), int)
            np.add.at(cm, (y,pred), 1)
            assert cm.sum() == 421
            tp = cm.diagonal()
            recall = tp/cm.sum(1)
            f1 = np.mean(2*tp/(cm.sum(0)+cm.sum(1)))
            values[b,s,m] = np.r_[tp.sum()/421, f1, recall]
            row = next(r for r in details if (int(r["budget"]),int(r["seed"]),r["method"]) == (b,s,m))
            assert int(row["hits"]) == tp.sum() and int(row["DR3_hits"]) == tp[3]
            np.testing.assert_allclose(values[b,s,m], [float(row[k]) for k in METRICS], atol=1e-6, rtol=0)
    gates = rows("gates")
    assert len(gates) == 30
    for row in gates:
        b, ref = int(row["budget"]), row["reference"]
        a, baseline = [np.stack([values[b,s,m] for s in (17,42,2026)]) for m in ("D6",ref)]
        diff = (a-baseline)*100
        acc, f1 = diff.mean(0)[:2]
        assert np.allclose([acc,f1], [float(row["accuracy_pp"]),float(row["macro_f1_pp"])], atol=1e-6, rtol=0)
        ok = ((acc >= 1 or (ref == "A0" and acc > 0 and round(a[:,0].sum()*421) >= 1053))
              and (diff[:,0] > 0).sum() >= 2 and f1 >= -1 and (a[:,2:] > 0).all())
        assert str(bool(ok)) == row["stable_win"]
    save(OUT/"integrity.json", dict(seal=sha(RUN/"sealed.json"), verified_predictions=72,
                                    checked_metric_rows=len(values), checked_gates=len(gates)))


def main():
    if not __debug__ or Path(sys.prefix).resolve() != Path(".venv").resolve():
        raise RuntimeError("require repo .venv with assertions")
    predictions, weights, fits, raw = review()
    if sys.argv[1:] == ["check"]:
        print("Verified 72 predictions and", sum(f["fits"] for f in fits), "fits")
        return
    assert sys.argv[1:] == ["evaluate"] and not OUT.exists()
    OUT.mkdir(parents=True)
    save(RUN/"unseal.json", dict(time=datetime.now(timezone.utc).isoformat(), seal=sha(RUN/"sealed.json")))
    source = BASE/"stage1_venv/validation.csv"
    data = source.read_bytes()
    assert hashlib.sha256(data).hexdigest() == read(source.parent/"audit.json")["manifests"][source.name]["sha256"]
    truth = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
    with np.load(RUN/"10/17/scores.npz") as z:
        assert [r["image_id"] for r in truth] == z["ids"].tolist()
    y = np.array([int(r["grade"]) for r in truth])
    assert np.bincount(y).tolist() == [216,40,111,21,33]
    write_csv(OUT/"weights.csv", weights)
    write_csv(OUT/"fits.csv", fits)
    diagnostics(y, predictions, raw)
    print(evaluate(y, predictions, OUT))
    independent(y, predictions)
    check_lock(RUN/"sealed.json")
    print("Independent audit passed")


if __name__ == "__main__":
    main()
