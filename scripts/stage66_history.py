"""Compare Stage 6.6 T5 against archived aggregate validation results."""
import csv

from stage63_eval import ROOT, require, write_csv
from stage66_eval import SUPPORT
from stage66_metrics import BUDGETS, HEADS, SEEDS

ARCHIVE = ROOT / "reports/aptos_linear_probe/stage6_5/run02"
REFERENCES = ("A0", "A1", "C3")


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def history(out):
    """Read aggregate CSVs and write differences, signed as T5 minus reference."""
    t5_rows = [row for row in read_rows(out / "val_metrics.csv") if row["method"] == "T5"]
    t5 = {(int(row["budget"]), int(row["seed"]), row["head"]): row for row in t5_rows}
    require(len(t5_rows) == len(t5)
            and set(t5) == {(b, s, h) for b in BUDGETS for s in SEEDS for h in HEADS},
            "Incorrect T5 history comparison coverage")
    archived = [row for row in read_rows(ARCHIVE / "summary.csv")
                if row["method"] in REFERENCES]
    refs = {(int(row["budget"]), row["method"]): row for row in archived}
    require(len(archived) == len(refs)
            and set(refs) == {(b, name) for b in BUDGETS for name in REFERENCES},
            "Incorrect archived baseline coverage")
    full_rows = read_rows(ARCHIVE / "historical_full.csv")
    require(len(full_rows) == 1 and full_rows[0]["method"] == "Full LP",
            "Incorrect full-label LP archive")
    full = full_rows[0]

    records = []
    prediction_count = len(SEEDS) * sum(SUPPORT)
    support3 = len(SEEDS) * SUPPORT[3]
    for budget in BUDGETS:
        for head in HEADS:
            group = [t5[budget, seed, head] for seed in SEEDS]
            hits = sum(int(row["hits"]) for row in group)
            hits3 = sum(int(row["hits3"]) for row in group)
            macro_f1 = sum(float(row["macro_f1"]) for row in group) / len(SEEDS)
            for name in (*REFERENCES, "Full LP"):
                is_full = name == "Full LP"
                ref = full if is_full else refs[budget, name]
                ref_n = sum(SUPPORT) if is_full else int(ref["prediction_count"])
                ref_support3 = int(ref["DR3_support"])
                require((ref_n, ref_support3) == ((sum(SUPPORT), SUPPORT[3]) if is_full
                                                  else (prediction_count, support3)),
                        f"Unexpected historical denominators in {budget}/{name}")
                multiplier = len(SEEDS) if is_full else 1
                ref_hits = int(ref["hits"])
                ref_hits3 = int(ref["DR3_hits"])
                ref_macro_f1 = float(ref["macro_f1"])
                delta_hits = hits - multiplier * ref_hits
                delta_hits3 = hits3 - multiplier * ref_hits3
                records.append({
                    "budget": budget, "head": head, "candidate": "T5", "reference": name,
                    "reference_source": ref["source"], "sample_pairing": "aggregate only",
                    "candidate_hits": hits, "candidate_prediction_count": prediction_count,
                    "reference_hits": ref_hits, "reference_prediction_count": ref_n,
                    "candidate_macro_f1": macro_f1, "reference_macro_f1": ref_macro_f1,
                    "candidate_dr3_hits": hits3, "candidate_dr3_support": support3,
                    "reference_dr3_hits": ref_hits3, "reference_dr3_support": ref_support3,
                    "reference_count_multiplier": multiplier, "delta_hits": delta_hits,
                    "delta_accuracy_pp": 100 * delta_hits / prediction_count,
                    "delta_macro_f1_pp": 100 * (macro_f1 - ref_macro_f1),
                    "delta_dr3_hits": delta_hits3, "delta_dr3_recall_pp": 100 * delta_hits3 / support3,
                })
    write_csv(out / "val_history.csv", records)
    return records
