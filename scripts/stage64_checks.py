"""Offline smoke tests. No real images, grades, or model checkpoints."""
import sys
from pathlib import Path
import tempfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch

import stage64_cd as cd
import stage64_review as review
from stage64_sources import GROUPS, digest, verify, environment


def rejected(operation):
    try:
        operation()
    except (ValueError, AssertionError, FileNotFoundError):
        return
    raise AssertionError("Expected a rejection")


def main():
    environment()
    cd.check()
    report = review.report
    y = np.repeat(np.arange(5), report.VALIDATION_SUPPORT)
    ids = np.arange(len(y))
    prob = np.full((len(y), 5), .2)
    assert review.metrics(y, prob)["correct"] == 216
    rejected(lambda: review.metrics(y[:-33], prob[:-33]))
    rejected(lambda: review.metrics(y, prob * np.nan))
    for name in cd.D:
        np.testing.assert_allclose(cd.fusion(name, np.arange(5)).numpy(), .5)
    # Same training inputs, varying only the held labels used in diagnostics.
    class Toy:
        device = torch.device("cpu")
        g = torch.arange(15 * cd.WIDTH).view(15, -1).float() / 6000

        def batch(self, name, index, valid=False):
            return self.g[index], None

    with patch.object(cd, "EPOCHS", 2):
        states = [cd.train(Toy(), "C-Global", np.arange(10)%5, np.arange(10), .5, 17,
                           held=np.arange(10, 15), held_y=(np.arange(5)+i)%5)[0].state_dict()
                  for i in (0, 1)]
        for key, value in states[0].items():
            assert torch.equal(value, states[1][key])
    print("Synthetic ties 216/421, missing grade and NaN rejected, held labels invariant")
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        fake = root/"archive.csv"
        fake.write_text("unchanged")
        manifest = {fake: digest(fake)}
        verify(manifest)
        fake.write_text("changed")
        rejected(lambda: verify(manifest))
        with patch.object(review, "RUN", root), patch.object(review, "environment"), \
                patch.object(review, "read", return_value={}), patch.object(review, "collect", return_value={}), \
                patch.object(review, "inventory", return_value={"changed": True}), \
                patch.object(sys, "argv", ["review", "evaluate"]), patch.object(Path, "read_bytes") as load:
            rejected(review.main)
            load.assert_not_called()
        pred = np.zeros_like(y)
        matrix = report.from_predictions(y, pred)
        stats = report.score_matrix(matrix)
        fake.unlink()
        report.write_csv(fake, [dict(budget=b, seed=s, method=m, **stats)
                                for b,s in GROUPS for m in (*report.HISTORICAL, "C0")])
        historic = dict.fromkeys((*report.HISTORICAL, "C0"), pred)
        with patch.object(report, "STAGE61_REPORT", fake), \
                patch.object(report, "historical_full", return_value=(matrix, {})), \
                patch.object(report, "historical_predictions", return_value=historic):
            for i, optional in enumerate(((), cd.D, report.B, (*report.B,*cd.D))):
                out = root/str(i)
                out.mkdir()
                groups = {key:dict.fromkeys((*report.A, *cd.C, *optional), prob) for key in GROUPS}
                rejected(lambda: report.validate(y, ids*0, groups))
                decisions = report.evaluate(y, ids, groups, out)
                # This fixture predicts grade zero for every case, including the mock full LP.
                review.verify_results(out, y, groups, full_hits=216)
                assert not any(row["class_attention_gate"] for row in decisions)
                del groups[10,17]["C-Class"]
                rejected(lambda: report.validate(y, ids, groups))
    print("Corrupt seal prevented reads. All four synthetic matrices and missing-group checks passed.")


if __name__ == "__main__":
    main()
