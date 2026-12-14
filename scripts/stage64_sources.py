"""Verify the training inputs for Stage 6.4 without opening any validation grades."""
import hashlib
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import stage62_audit as previous

BASE = previous.BASE
SRC = previous.SRC
PRIOR = BASE/"stage6_3/run02"
RUN = BASE/"stage6_4/run01"
OUT = Path("reports/aptos_linear_probe/stage6_4/run01")
FEATURES = BASE/"stage6/run01/A1/features.npz"
GROUPS = [(b, s) for b in (10, 40) for s in (17, 42, 2026)]
DOCS = Path("docs/aptos_linear_probe")


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def environment():
    root = Path(__file__).resolve().parents[1]
    check(__debug__ and root == Path.cwd() and Path(sys.prefix).resolve() == root/".venv", "repo/.venv")
    for p in [RUN, OUT, Path(os.environ["TEMP"]), Path(os.environ["TMP"])]:
        check(p.resolve().is_relative_to(root), str(p))
    check(all(os.environ[key] == "1" for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                                 "OPENBLAS_NUM_THREADS", "HF_HUB_OFFLINE")), "environment")


def verify(files):
    for file, expected in files.items():
        check(digest(Path(file)) == expected, file)


def save_once(path, record):
    body = json.dumps(record, indent=2, sort_keys=True, allow_nan=False)
    if path.exists():
        check(json.loads(path.read_text(encoding="utf-8")) == record, "changed: "+str(path))
    else:
        with path.open("x", encoding="utf-8") as handle:
            handle.write(body+"\n")


def main():
    environment()
    read = previous.read
    ref = read(previous.OUT/"audit.json")
    sealed = PRIOR/"sealed.json"
    check(digest(sealed) == read(OUT.parent.parent/"stage6_3/run02/integrity.json")["seal"], "6.3 seal")
    old = read(sealed)
    verify({PRIOR/"locked.json": old[str(PRIOR/"locked.json")], SRC/"locked.json": ref["locked"],
            SRC/"sealed.json": ref["sealed"]})
    locks = read(SRC/"locked.json"), read(SRC/"sealed.json")
    source = read(PRIOR/"locked.json")
    student = Path("models/stage6/run01/A1/student.pth")
    verify({p:source[str(p)] for p in (student, FEATURES)})
    with np.load(FEATURES) as z:
        ids = z["image_ids"]
        check(len(set(ids)) == 2804 and z["features"].shape == (2804,384)
              and np.isfinite(z["features"]).all(), "A1 data")
    paths = [FEATURES, student, PRIOR/"locked.json", sealed, SRC/"locked.json", SRC/"sealed.json",
             *DOCS.glob("3[678]*.md"), *RUN.glob("env/*.txt"), RUN/"env/gpu.csv",
             Path("scripts/stage64_sources.py")]
    check(len(list(DOCS.glob("3[678]*.md"))) == 3, "stage documents")
    for j, (b,s) in enumerate(GROUPS):
        sub = Path(str(b))/str(s)
        prior_scores = PRIOR/sub/"scores.npz"
        verify({prior_scores:old[str(prior_scores)]})
        check(previous.audit(b,s,locks) == ref["groups"][j], str(sub))
        base = SRC/sub/"base.npz"
        with np.load(base) as z:
            n = len(z["y"])
            check(set(z["ids"][:n]) <= set(ids[:2383]) and np.array_equal(z["ids"][n:], ids[2383:]), "ID split")
            print(b,s,n,np.bincount(z["y"]).tolist())
        paths += [prior_scores,base,SRC/sub/"fold_hashes.json",BASE/"stage1_venv"/f"seed{s}_{b}pct.csv"]
    save_once(RUN/"sources.json", {str(p):digest(p) for p in paths})
    print("Verified training manifests, A1, folds, ID order and 6.3 seal")


if __name__ == "__main__":
    main()
