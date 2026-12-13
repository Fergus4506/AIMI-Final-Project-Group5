"""Independent Stage 5 output audit for the APTOS whole/local-feature probe."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
GRADES = tuple(range(5))
METHODS = ("B0", "B1", "B2", "B3", "B4")
SEEDS = (17, 42, 2026)
BUDGETS = (10, 40)


def jread(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def score(truth, pred):
    cm = np.zeros((5, 5), dtype=np.int64)
    np.add.at(cm, (truth, pred), 1)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    recall = np.divide(np.diag(cm), support, out=np.zeros(5, dtype=float), where=support != 0)
    precision = np.divide(np.diag(cm), predicted, out=np.zeros(5, dtype=float), where=predicted != 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(5, dtype=float), where=(precision + recall) != 0)
    return {"n": int(len(truth)), "accuracy": float(np.mean(truth == pred)),
            "macro_f1": float(np.mean(f1)), "recall": recall.tolist(),
            "support": support.tolist(), "confusion_matrix": cm.tolist()}


def close(a, b, tol=1e-6):
    return bool(np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), atol=tol, rtol=0))


def scalar_text(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def load_job(metrics_path):
    metrics = jread(metrics_path)
    folder = metrics_path.parent
    pred_path = folder / "predictions.npz"
    if not pred_path.is_file():
        raise ValueError(f"缺少 predictions.npz：{folder}")
    with np.load(pred_path, allow_pickle=False) as z:
        missing = {"image_ids", "truth", "pred"} - set(z.files)
        if missing:
            raise ValueError(f"{pred_path} 缺少欄位 {sorted(missing)}")
        ids = z["image_ids"].astype(str)
        truth = np.asarray(z["truth"], dtype=np.int64)
        pred = np.asarray(z["pred"], dtype=np.int64)
        attention = z["attention"].copy() if "attention" in z.files else None
    if ids.ndim != 1 or truth.shape != ids.shape or pred.shape != ids.shape:
        raise ValueError(f"ID、truth、pred 必須是一維且筆數一致：{pred_path}")
    if len(set(ids.tolist())) != len(ids):
        raise ValueError(f"image_ids 有重複：{pred_path}")
    if len(ids) != 421 or np.any((truth < 0) | (truth > 4)) or np.any((pred < 0) | (pred > 4)):
        raise ValueError(f"truth/pred 必須是非空 DR 0–4：{pred_path}")
    calc = score(truth, pred)
    selected = metrics.get("selected", {})
    if not isinstance(selected, dict):
        raise ValueError(f"{metrics_path}: selected 須為物件")
    checks = []
    for key, actual in (("accuracy", calc["accuracy"]), ("macro_f1", calc["macro_f1"])):
        if key in selected:
            ok = close(selected[key], actual)
            checks.append(ok)
            if not ok:
                raise ValueError(f"{metrics_path}: selected.{key} 不符 NPZ 複算值")
    rec = selected.get("recall", selected.get("recall_by_grade"))
    if rec is not None:
        if isinstance(rec, dict):
            rec = [rec.get(str(g), rec.get(g)) for g in GRADES]
        ok = close(rec, calc["recall"])
        checks.append(ok)
        if not ok:
            raise ValueError(f"{metrics_path}: selected.recall 不符 NPZ 複算值")
    cm = selected.get("confusion_matrix", selected.get("confusion_matrix_true_rows"))
    if cm is not None:
        if not np.array_equal(np.asarray(cm, dtype=np.int64), np.asarray(calc["confusion_matrix"])):
            raise ValueError(f"{metrics_path}: selected confusion matrix 不符 NPZ 複算值")
    model = metrics_path.parts[-4] if len(metrics_path.parts) >= 4 else "?"
    budget = metrics_path.parts[-3]
    seed = metrics_path.parts[-2]
    if model not in METHODS or budget not in ("10", "40") or seed not in ("17", "42", "2026"):
        # Permit alternate parent depth, but preserve the canonical folders' semantics.
        rel = metrics_path.relative_to(metrics_path.parents[3]) if len(metrics_path.parents) > 3 else metrics_path
        raise ValueError(f"輸入路徑需包含 <B0..B4>/<10|40>/<17|42|2026>/metrics.json：{rel}")
    if model in ("B3", "B4") and attention is None:
        raise ValueError(f"{model} 缺少注意力張量：{pred_path}")
    if model not in ("B3", "B4") and attention is not None:
        # Presence is retained and reported, but is suspicious for methods without attention.
        raise ValueError("Unexpected attention")
    expected_attention_shape = (421, 10) if model == "B3" else (421, 10, 5) if model == "B4" else None
    if attention is not None and (attention.ndim < 2 or attention.shape[0] != len(ids) or not np.isfinite(attention).all()):
        raise ValueError(f"attention 必須有限且第一維與樣本數相同：{pred_path}")
    if expected_attention_shape is not None and attention.shape != expected_attention_shape:
        raise ValueError(f"{model} attention shape 應為 {expected_attention_shape}：{pred_path}")
    return {"method": model, "budget": int(budget), "seed": int(seed), "path": folder,
            "metrics": metrics, "selected": selected, "ids": ids, "truth": truth,
            "pred": pred, "attention": attention, "score": calc,
            "params": selected.get("trainable_params", metrics.get("parameter_count", metrics.get("trainable_params", metrics.get("parameters")))),
            "selection": selected.get("C", selected.get("epoch", metrics.get("selection")))}


def paired(base, other):
    if not np.array_equal(base["ids"], other["ids"]):
        if set(base["ids"].tolist()) != set(other["ids"].tolist()):
            raise ValueError(f"配對樣本 ID 集合不同：{base['path']} vs {other['path']}")
        idx = {v: i for i, v in enumerate(other["ids"].tolist())}
        order = np.asarray([idx[v] for v in base["ids"].tolist()])
        ot = other["truth"][order]
        op = other["pred"][order]
    else:
        ot, op = other["truth"], other["pred"]
    if not np.array_equal(base["truth"], ot):
        raise ValueError(f"配對 truth 標籤不同：{base['path']} vs {other['path']}")
    truth, bp = base["truth"], base["pred"]
    confusion = np.zeros((5, 5), dtype=np.int64)
    np.add.at(confusion, (bp, op), 1)  # rows=baseline prediction, columns=method prediction
    err = {"both_correct": int(np.sum((bp == truth) & (op == truth))),
           "base_only_correct": int(np.sum((bp == truth) & (op != truth))),
           "method_only_correct": int(np.sum((bp != truth) & (op == truth))),
           "both_wrong": int(np.sum((bp != truth) & (op != truth)))}
    transitions = []
    for g in (1, 3):
        mask = truth == g
        moved_to_2 = int(np.sum(mask & (bp != 2) & (op == 2)))
        recovered_from_2 = int(np.sum(mask & (bp == 2) & (op != 2)))
        transitions.append({"grade": g, "base_to_grade2": moved_to_2, "recovered_from_grade2": recovered_from_2})
    return {"confusion": confusion.tolist(), "errors": err, "dr13_to2": transitions,
            "delta_accuracy": float(np.mean(op == truth) - np.mean(bp == truth))}


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    out += ["| " + " | ".join(str(v).replace("|", "\\|").replace("\n", " ") for v in row) + " |" for row in rows]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?", default="run01")
    ap.add_argument("--initial",action="store_true")
    args=ap.parse_args()
    base=ROOT/'artifacts/aptos_lp'
    source=base/'stage5/heads'/args.run
    output=base/'stage5/audit'/args.run/('initial' if args.initial else 'final')
    assert ROOT==Path.cwd() and Path(sys.prefix).resolve()==ROOT/'.venv'
    assert source.resolve().parent==base/'stage5/heads' and output.resolve().parent.parent==base/'stage5/audit'
    legacy=jread(base/'stage4/baseline/run04/metrics.json')['runs']
    with (base/'stage1_venv/validation.csv').open(encoding='utf-8-sig') as f:
        manifest=list(csv.DictReader(f))
    ids=[r['image_id'] for r in manifest]
    truth=[int(r['grade']) for r in manifest]
    assert len(ids)==421
    methods=METHODS[:4] if args.initial or not (source/'B4').exists() else METHODS
    details, comparisons, summary, weights=[],[],[],[]
    full=next(c['accuracy'] for c in legacy['train.csv']['candidates'] if c['C']==legacy['train.csv']['selected_C'])
    for b in BUDGETS:
        jobs={}
        for i,m in enumerate(methods):
            results=[]
            for seed in SEEDS:
                job=load_job(source/m/str(b)/str(seed)/'metrics.json')
                jobs[m,seed]=job
                assert job['ids'].tolist()==ids and job['truth'].tolist()==truth
                a=job['attention']
                if a is not None:
                    assert (a>=0).all() and close(a.sum(axis=1),np.ones_like(a[:,0]))
                    weights.append([m,b,seed,float(a[:,0].mean()),float(a.max(axis=1).mean())])
                key='C' if i<=2 else 'epoch'
                trials=job['metrics']['candidates']
                assert [r[key] for r in trials]==([.01,.1,1,10] if i<=2 else [5,10,15,20])
                assert max(trials,key=lambda r:(r['accuracy'],-r[key]))==job['selected']
                r=job['score']
                cm=np.asarray(r['confusion_matrix'])
                if m=='B0':
                    prior=legacy[f'seed{seed}_{b}pct.csv']
                    expected=next(c for c in prior['candidates'] if c['C']==prior['selected_C'])
                    assert job['selected']['C']==expected['C']
                    assert all(close(r[k],expected[k]) for k in ('accuracy','macro_f1','recall','confusion_matrix'))
                details.append([b,m,seed,job['selection'],job['params'],r['accuracy'],r['macro_f1'],*r['recall'],
                                cm[1,2],cm[2,1],cm[3,2],cm[2,3]])
                results.append([r['accuracy'],r['macro_f1'],*r['recall']])
                if i:
                    for prev in dict.fromkeys(['B0',methods[i-1]]):
                        ref=jobs[prev,seed]
                        p=paired(ref,job)
                        comparisons.append([b,seed,prev,m,100*p['delta_accuracy'],
                            100*(r['macro_f1']-ref['score']['macro_f1']),p['errors']['base_only_correct'],
                            p['errors']['method_only_correct'],*[z[k] for z in p['dr13_to2']
                                for k in ('base_to_grade2','recovered_from_grade2')]])
            mat=np.array(results)
            avg=mat.mean(axis=0)
            if not i:
                baseline=mat
            delta=avg-baseline.mean(axis=0)
            wins=int(np.sum(mat[:,0]>baseline[:,0]))
            zeros=[f'{seed}/DR{g}' for seed,row in zip(SEEDS,mat) for g in GRADES if row[g+2]==0]
            decision='基準'
            if i:
                decision='未達標'
                if zeros:
                    decision='零召回'
                elif wins>=2 and delta[1]>=-.01000001 and (delta[0]>=.01 or (avg[0]>=full and delta[0]>0)):
                    decision='推進'
                elif delta[1]>=.02 and delta[0]>=-.01000001:
                    decision='局部價值'
            summary.append([b,m,*[f'{x*100:.2f}' for x in avg],f'{delta[0]*100:+.2f}',f'{delta[1]*100:+.2f}',wins,', '.join(zeros) or '—',decision])
    output.mkdir(parents=True,exist_ok=False)
    def export(name,header,rows):
        with (output/name).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f)
            w.writerow(header.split())
            w.writerows(rows)
    export('metrics.csv','budget model seed C_or_epoch params accuracy macro_f1 R0 R1 R2 R3 R4 DR1_to_2 DR2_to_1 DR3_to_2 DR2_to_3',details)
    export('paired.csv','budget seed reference model delta_acc_pp delta_f1_pp lost gained DR1_into_2 DR1_out_of_2 DR3_into_2 DR3_out_of_2',comparisons)
    export('weights.csv','model budget seed mean_global mean_highest',weights)
    table=md_table('預算% 組別 Acc% F1% R0% R1% R2% R3% R4% ΔAcc_pp ΔF1_pp 勝出種子數 零召回 判定'.split(),summary)
    (output/'report.md').write_text('# Stage 5 驗證集三種子平均\n\n差值與勝出次數以同預算 B0 為參照。R0–R4 為各級 Recall。\n\n'+table+'\n',encoding='utf-8')
    print(table)


if __name__=='__main__':
    main()
