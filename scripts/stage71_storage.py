"""Count shared training files once per physical source, separately from deployment."""
import csv
from pathlib import Path

base = Path("artifacts/aptos_lp")
out = Path("reports/aptos_linear_probe/stage7_1/run01/storage.csv")
rows = []


def record(arm, seed, group, paths):
    sizes = [p.stat().st_size for p in paths]
    assert sizes and min(sizes) > 0
    rows.append([arm, seed, group, len(sizes), sum(sizes), min(sizes), max(sizes)])


for arm, glob, local in [
    ("A0", "pilot_import/stage4/aptos_reference.npz", "stage7/run01/A0"),
    ("A1", "stage6/run01/A1/features.npz", "stage6_4/run01"),
]:
    record(arm, "shared", "global_archive", [base / glob])
    record(arm, "shared", "local_train", [base / local / "tokens/train.npy"])
    for seed in ("17", "42", "2026"):
        lp = base / "stage7/run01/lp" / arm
        record(arm, seed, "lp40", [lp / "40" / seed / "weights.npy"])
        if arm == "A0" and seed == "17":
            record(arm, seed, "lp100", [lp / "100" / seed / "weights.npy"])
        root = base / ("stage7/run01/fit/A0" if arm == "A0" else "stage6_5/run02/fit")
        root = root / "40" / seed / "D-Count"
        final = root / "final"
        selected = final if arm == "A0" else final / "F"
        record(arm, seed, "epoch100", [selected / "100.pth"])
        record(arm, seed, "all_final", final.rglob("*.pth"))
        for i in range(5):
            record(arm, seed, f"outer{i}", (root / f"outer{i}").rglob("*.pth"))
with out.open("w", encoding="utf-8", newline="") as stream:
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["arm", "seed", "group", "files", "bytes", "min_bytes", "max_bytes"])
    writer.writerows(rows)
