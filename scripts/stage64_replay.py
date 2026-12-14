"""Verify every spatial head against its training partition and saved scores."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch

import stage64_cd as cd
from stage64_sources import RUN, OUT, GROUPS, check, digest, save_once
from stage64_review import table


def main(track):
    check(track in ("C", "D"), "track")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cache = cd.Cache(RUN, torch.device("cuda"), load_valid=True)
    records, hashes, curves = [], {}, []
    for budget, seed in GROUPS:
        ids, labels, folds, rows, gamma = cd.group(cache, budget, seed)
        folder = RUN / track / str(budget) / str(seed)
        scores = folder / "scores.npz"
        hashes[str(scores)] = digest(scores)
        with np.load(scores) as archive:
            np.testing.assert_array_equal(archive["ids"], ids)
            for k in range(6):
                train = folds != k
                held = rows[~train] if k < 5 else None
                y = labels[train]
                init = seed + k if k < 5 else seed
                rng = np.random.default_rng(init)
                orders = [cd.order_key(rows[train][rng.permutation(len(y))]) for _ in range(100)]
                for name in cd.C if track == "C" else cd.D:
                    path = folder / name / (f"fold{k}.pth" if k < 5 else "final.pth")
                    hashes[str(path)] = digest(path)
                    state = torch.load(path, map_location="cpu", weights_only=True)
                    meta, log = state["metadata"], state["log"]
                    check(meta["name"] == name and meta["seed"] == init and meta["gamma"] == gamma[k]
                          and meta["train_sha256"] == cd.order_key(rows[train])
                          and meta["labels_sha256"] == cd.order_key(y)
                          and meta["held_sha256"] == (cd.order_key(held) if k < 5 else None)
                          and log["order_sha256"] == orders and len(log["loss"]) == 100
                          and np.isfinite(log["loss"]).all(), str(path))
                    model = cd.network(name, y, init, cache.device)
                    model.load_state_dict(state["state"])
                    params = sum(p.numel() for p in model.parameters())
                    check([d["epoch"] for d in log["diagnostics"]] == [1,20,50,100], name)
                    for d in log["diagnostics"]:
                        grads = np.array(list(d["gradient_l2"].values()))
                        check(np.isfinite(grads).all() and grads.max() > 0, name)
                        curves.append(dict(budget=budget, seed=seed, method=name, fold=k,
                                           epoch=d["epoch"], train=log["loss"][d["epoch"]-1],
                                           held_ce=d.get("outer_held_ce", ""),
                                           held_weighted_ce=d.get("outer_held_weighted_ce", ""),
                                           gradient_norm=np.linalg.norm(grads),
                                           attention_l1=d.get("attention_mean_class_l1", ""),
                                           entropy=d.get("attention_mean_entropy", "")))
                    gate = {}
                    if track == "D":
                        n = np.bincount(y)
                        a = n / (n + n.mean())
                        expected = {"D-Count": a, "D-Half": np.full(5, .5),
                                    "D-Mean": np.full(5, a.mean()), "D-Reverse": 1-a,
                                    "D-Rotate": np.roll(a, -1)}[name]
                        actual = model.gate.flatten().cpu().numpy()
                        np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=0)
                        gate = {f"alpha{i}": v for i, v in enumerate(actual)}
                    replay = cd.predict(cache, model, held).numpy()
                    original = archive["oof_"+name][~train] if k < 5 else archive[name]
                    np.testing.assert_array_equal(original, state["probs"].numpy())
                    np.testing.assert_array_equal(replay.argmax(1), original.argmax(1))
                    np.testing.assert_allclose(replay, original, atol=1e-6, rtol=0)
                    records.append(dict(budget=budget, seed=seed, method=name, fold=k,
                                        n=len(y), parameters=params, steps=100*((len(y)+31)//32),
                                        gamma=gamma[k], loss1=log["loss"][0],
                                        loss100=log["loss"][-1], seconds=log["seconds"],
                                        peak_bytes=log["peak_allocated_bytes"],
                                        max_error=np.abs(original-replay).max(), **gate))
    table(OUT/f"replay_{track}.csv", records)
    table(OUT/f"curves_{track}.csv", curves)
    save_once(RUN/f"replay_{track}.json", hashes)
    print("Replayed", len(records), "checkpoints")


if __name__ == "__main__":
    main(sys.argv[1])
