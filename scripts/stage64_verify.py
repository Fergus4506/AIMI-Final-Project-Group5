"""Recompute validation decisions using the aggregate reports and in-memory grades."""
import csv
import numpy as np


def verify_results(out, truth, values, full_hits=351):
    def rows(name):
        with (out/f"{name}.csv").open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    def key(r):
        return r["budget"], r["seed"], r["method"]

    matrices = {}
    for r in rows("confusion"):
        matrices.setdefault(key(r), []).append([int(r[f"pred{i}"]) for i in range(5)])
    seeds = {key(r):r for r in rows("seeds")}
    for k, raw in matrices.items():
        m = np.array(raw)
        np.testing.assert_array_equal(m.sum(1), [216,40,111,21,33])
        if k[2] == "Full LP":
            assert m.trace() == full_hits
            continue
        r = seeds[k]
        assert m.trace() == int(r["hits"])
        for i in range(5):
            p = m[i,i] / max(1, m[:,i].sum())
            assert abs(p-float(r[f"precision{i}"])) <= 1e-6
            assert abs(m[i,i]/m[i].sum()-float(r[f"recall{i}"])) <= 1e-6
        f1 = np.mean(2*m.diagonal()/(m.sum(1)+m.sum(0)))
        assert abs(f1-float(r["macro_f1"])) <= 1e-6
    rank = {(key(r),int(r["grade"])):r for r in rows("rank")}
    flips = {key(r):r for r in rows("DR2_DR3_counterfactual")}
    for (b,s), group in values.items():
        for name, p in group.items():
            k = str(b),str(s),name
            pred = p.argmax(1)
            m = np.bincount(5*truth+pred, minlength=25).reshape(5,5)
            np.testing.assert_array_equal(m, matrices[k])
            q = p.copy()
            q[np.arange(len(q)),pred] = -1
            second = q.argmax(1)
            for i in range(5):
                r = rank[k,i]
                assert int(r["rank1"]) == m[i,i]
                assert int(r["rank2"]) == ((second==i)&(truth==i)).sum()
            changed = np.where((pred==2)&(second==3),3,pred)
            assert int(flips[k]["delta_hits"]) == (changed==truth).sum()-m.trace()
    wins = {}
    for r in rows("gates"):
        b, a, ref = r["budget"],r["method"],r["reference"]
        lhs, rhs = [[seeds[b,s,name] for s in ("17","42","2026")] for name in (a,ref)]
        diffs = [int(l["hits"])-int(t["hits"]) for l,t in zip(lhs,rhs)]
        gap = sum(float(l["macro_f1"])-float(t["macro_f1"]) for l,t in zip(lhs,rhs))
        enough = sum(diffs)>=13 or (ref=="A0" and sum(int(l["hits"]) for l in lhs)>=1053 and sum(diffs)>0)
        ok = (enough and sum(d>0 for d in diffs)>=2 and gap>=-.03 and
              all(float(l[f"recall{i}"])>0 for l in lhs for i in range(5)))
        assert sum(diffs)==int(r["delta_hits"]) and ok == (r["stable_win"]=="True")
        wins[b,a,ref] = ok
    for r in rows("decisions"):
        b = r["budget"]
        for ref,field in zip(("C0","D0-W","A-Acc"),("C0","D0_W","A_Acc")):
            assert wins[b,"A-Safe",ref] == (r["A_Safe_vs_"+field]=="True")
        assert wins[b,"C-Mean","C-Global"] == (r["extra_spatial_features_gate"]=="True")
        for candidate, refs, field in [
            ("C-Class", ["C-Mean","C-Shared","C-Match"], "class_attention_gate"),
            ("D-Count", ["C-Shared","C-Class","D-Half","D-Mean","D-Reverse","D-Rotate"],
             "D_mechanism_gate")]:
            passed = all(wins.get((b,candidate,ref),False) for ref in refs)
            assert passed == (r[field]=="True")
        ready = r["D_mechanism_gate"]=="True" and all(
            wins[b,"D-Count",ref] for ref in ("A0","C0","A1","C3","A-Safe"))
        assert ready == (r["D_candidate_gate"]=="True")
    return dict(matrices=len(matrices), gates=len(wins), rank_rows=len(rank))
