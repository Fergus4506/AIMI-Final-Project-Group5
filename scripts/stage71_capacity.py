"""Export Stage 7.1 inference state and verify CPU reload on training inputs."""

import csv
from pathlib import Path
import tempfile

import numpy as np
import torch
import timm

import stage64_cd as cd
import stage66_fusion as fusion
import stage7_data as data
import stage7_tokens as encoder
from stage7_heads import digest, save_json
from stage7_legacy import STUDENT, read
from stage7_lp import CS, softmax

OLD = cd.BASE / "stage7/run01"
DEPLOY = cd.BASE / "stage7_1/run01/deploy"
REPORT = Path("reports/aptos_linear_probe/stage7_1/run01/capacity.csv")
MODELS = (
    ("A0", 40, "LP"), ("A0", 100, "LP"), ("A1", 40, "LP"),
    ("A1", 40, "T0"), ("A1", 40, "T2"), ("A1", 40, "T2c"),
    ("A1", 40, "T5"), ("A0", 40, "T5"), ("A0", 40, "T2"),
)


def load_state(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def make_backbone(state):
    net = timm.create_model(encoder.MODEL, img_size=encoder.SIZE,
                            num_classes=0, pretrained=False)
    net.load_state_dict(state, strict=True)
    net.global_pool = "avg"
    return net.requires_grad_(False).eval()


def make_head(state):
    net = cd.Head("D-Count", torch.empty((1, 5, 1)))
    net.load_state_dict(state, strict=True)
    return net.eval()


def predict(method, values, calibration):
    if method == "T0":
        return values[:, 0]
    values = values.astype(np.float64)
    if method == "T5":
        return fusion._mix(values, calibration)
    if method == "T2c":
        values = fusion._softmax(np.log(np.maximum(values, fusion.EPS)) / calibration[:, None])
    return fusion._normalize(values.mean(axis=1))


def decide(method, heads, recipe, g, tokens):
    if method == "LP":
        return softmax(np.column_stack((g.cpu().numpy(), np.ones(len(g)))) @ recipe)
    values = np.stack([head(g, tokens).softmax(1).cpu().numpy() for head in heads], axis=1)
    return predict(method, values, recipe)


def load_deploy(model, seed, root=DEPLOY):
    """Return an eval encoder and a decision function accepting global and local tensors."""
    manifest = read(root / model / str(seed) / "manifest.json")
    net = make_backbone(load_state(root / manifest["backbone"]))
    heads, recipe = load_decision(root, manifest)
    return net, lambda g, tokens=None: decide(manifest["method"], heads, recipe, g, tokens)


def load_decision(root, manifest):
    recipe = (load_state(root / manifest["recipe"]).numpy()
              if manifest["recipe"] else None)
    return [make_head(load_state(root / p)) for p in manifest["heads"]], recipe


def inventory(tensors):
    tensors = tuple(tensors)
    numel = sum(t.numel() for t in tensors)
    size = sum(t.numel() * t.element_size() for t in tensors)
    return numel, size


def layer_inventory(module):
    report = {}
    for name, layer in module.named_modules():
        prefix = f"{name}." if name else ""
        for kind, fields in (("parameter", layer.named_parameters(recurse=False)),
                             ("buffer", layer.named_buffers(recurse=False))):
            for key, tensor in fields:
                report[prefix + key] = dict(kind=kind, shape=list(tensor.shape),
                                            dtype=str(tensor.dtype), numel=tensor.numel(),
                                            bytes=tensor.numel() * tensor.element_size())
    assert set(report) == set(module.state_dict())
    return report


def reference(method, head_models, recipe, g, tokens):
    if method == "LP":
        return softmax(np.column_stack((g.numpy(), np.ones(len(g)))) @ recipe)
    scores = np.stack([head(g, tokens).softmax(1).numpy() for head in head_models], axis=1)
    if method == "T0":
        return scores[:, 0]
    scores = scores.astype(np.float64)
    if method == "T5":
        combined = (scores * recipe.T).sum(axis=1)
    elif method == "T2c":
        scores = np.maximum(scores, fusion.EPS) ** (1 / recipe[:, None])
        combined = (scores / scores.sum(axis=2, keepdims=True)).mean(axis=1)
    else:
        combined = scores.sum(axis=1) / len(fusion.EPOCHS)
    return combined / combined.sum(axis=1, keepdims=True)


def legacy_paths(arm, seed):
    folder = OLD / "fit" / arm / "40" / str(seed) / "D-Count"
    if arm == "A1":
        deployment = read(folder / "deploy.json")
        assert tuple(deployment["epochs"]) == fusion.EPOCHS
        checkpoints = [Path(p) for p in deployment["checkpoints"]]
        assert all(digest(path) == deployment["files"][str(path)] for path in checkpoints)
    else:
        checkpoints = [folder / "final" / f"{e}.pth" for e in fusion.EPOCHS]
        outputs = read(folder / "audit.json")["outputs"]
        assert all(digest(path) == outputs[path.relative_to(folder).as_posix()] for path in checkpoints)
    return checkpoints, folder / "params.json"


def features(branch, rows, train):
    source, expected = data.FEATURE_SOURCES[branch]
    assert digest(source) == expected
    with np.load(source, allow_pickle=False) as archive:
        positions = {image: row for row, image in enumerate(archive["image_ids"])}
        select = [positions[train[row]["image_id"]] for row in rows]
        g = torch.from_numpy(archive["features"][select].copy())
    cache = encoder.TOKENS if branch == "A0" else cd.RUN / "tokens"
    np.testing.assert_array_equal(np.load(cache / "train_ids.npy")[rows],
                                  [train[row]["image_id"] for row in rows])
    path = cache / "train.npy"
    tokens = torch.from_numpy(np.load(path, mmap_mode="r", allow_pickle=False)[rows].copy())
    assert g.shape == (len(rows), 384) and tokens.shape == (len(rows), 784, 384)
    assert g.isfinite().all() and tokens.isfinite().all()
    return g, tokens


@torch.inference_mode()
def export(root):
    rows = []
    with (REPORT.parents[1].parent / "stage7/run01/val_lp.csv").open(encoding="utf-8-sig") as stream:
        choices = {(r["method"], int(r["budget"]), int(r["seed"])): float(r["C"])
                   for r in csv.DictReader(stream) if r["selected"] == "True"}
    train = data.manifest("train.csv")
    _, _, positions = data.group(train, 40, 17)
    positions = positions[:8]
    pixels = np.load(encoder.OUT / "pool.npy", mmap_mode="r", allow_pickle=False)[positions].copy()
    (root / "backbones").mkdir(parents=True)
    for arm in ("A0", "A1"):
        original = encoder.build_cpu()[0]
        source = encoder.CK if arm == "A0" else STUDENT
        if arm == "A1":
            assert digest(source) == "b7aac200a503d03eaa802f82e6b673bd91f74a96d91b2afed9b8f1322f8ec314"
            original.load_state_dict(load_state(source), strict=True)
        else:
            assert digest(source) == encoder.CONFIG["checkpoint"]
        backbone = Path("backbones") / f"{arm}.pth"
        torch.save(original.state_dict(), root / backbone)
        backbone_count, backbone_bytes = inventory(original.parameters())
        buffer_count, buffer_bytes = inventory(original.buffers())
        backbone_inventory = layer_inventory(original)
        assert sum(t["numel"] for t in backbone_inventory.values()) == backbone_count + buffer_count
        assert sum(t["bytes"] for t in backbone_inventory.values()) == backbone_bytes + buffer_bytes
        x = encoder.pilot_input(pixels, "cpu") if arm == "A0" else (
            torch.from_numpy(pixels).float().div_(255).sub_(.5).div_(.5))
        vector = original.forward_features(x)
        g_image = original.forward_head(vector)
        t_image = vector[:, encoder.PREFIX:]
        g_cache, t_cache = features(arm, positions, train)
        shared = {}
        for index, (branch, budget, method) in enumerate(MODELS):
            if branch != arm:
                continue
            model = f"M{index}"
            for seed in ((17,) if budget == 100 else cd.SEEDS):
                dest = root / model / str(seed)
                dest.mkdir(parents=True)
                heads, paths, recipe, recipe_path, source_bytes = [], [], None, None, 0
                source_hashes = {source.as_posix(): digest(source)}
                if method == "LP":
                    folder = OLD / "lp" / arm / str(budget) / str(seed)
                    weight_path = folder / "weights.npy"
                    source_hashes[weight_path.as_posix()] = digest(weight_path)
                    assert source_hashes[weight_path.as_posix()] == read(folder / "fit.json")["weights_sha256"]
                    recipe = np.load(weight_path, allow_pickle=False)[CS.index(choices[arm, budget, seed])]
                    assert recipe.shape == (385, 5)
                    source_bytes = weight_path.stat().st_size
                else:
                    if seed not in shared:
                        checkpoints, params_path = legacy_paths(arm, seed)
                        states = [(load_state(path)["state"], digest(path)) for path in checkpoints]
                        shared[seed] = checkpoints, params_path, states
                    checkpoints, params_path, states = shared[seed]
                    selected = (-1,) if method == "T0" else range(len(fusion.EPOCHS))
                    for ind in selected:
                        path = checkpoints[ind]
                        state, sha = states[ind]
                        head_path = Path("heads") / arm / str(seed) / f"{fusion.EPOCHS[ind]}.pth"
                        path_out = root / head_path
                        if not path_out.exists():
                            path_out.parent.mkdir(parents=True, exist_ok=True)
                            torch.save(state, path_out)
                        paths.append(head_path.as_posix())
                        heads.append(make_head(state))
                        source_hashes[path.as_posix()] = sha
                        source_bytes += path.stat().st_size
                    if method in ("T2c", "T5"):
                        key = "temperatures" if method == "T2c" else "w"
                        recipe = np.asarray(read(params_path)[key], dtype=np.float64)
                        source_hashes[params_path.as_posix()] = digest(params_path)
                        source_bytes += params_path.stat().st_size
                if recipe is not None:
                    recipe_path = (dest / "recipe.pth").relative_to(root).as_posix()
                    torch.save(torch.from_numpy(recipe), root / recipe_path)
                filenames = [backbone.as_posix(), *paths]
                if recipe_path:
                    filenames.append(recipe_path)
                manifest = dict(model=model, seed=seed, budget=budget, arm=arm, method=method,
                                backbone=backbone.as_posix(), heads=paths, recipe=recipe_path,
                                classes=list(range(5)), ties="smallest grade",
                                transform="stage7_tokens.pilot_input" if arm == "A0" else "stage64_tokens.image_input",
                                input_shape=[1, 3, 392, 392],
                                epoch_order=[] if method == "LP" else [100] if method == "T0" else list(fusion.EPOCHS),
                                source_sha256=source_hashes,
                                tensor_inventory=dict(backbone=backbone_inventory,
                                                      heads=[layer_inventory(head) for head in heads],
                                                      recipe=None if recipe is None else
                                                      dict(shape=list(recipe.shape), dtype=str(recipe.dtype),
                                                           numel=recipe.size, bytes=recipe.nbytes)),
                                sha256={name: digest(root / name) for name in filenames})
                manifest_path = dest / "manifest.json"
                save_json(manifest_path, manifest)
                reloaded, decision = load_deploy(model, seed, root)
                replay = reloaded.forward_features(x)
                errors = []
                for name, g, t, replay_g, replay_t in (
                        ("image", g_image, t_image, reloaded.forward_head(replay), replay[:, encoder.PREFIX:]),
                        ("cached", g_cache, t_cache, g_cache, t_cache)):
                    expected = reference(method, heads, recipe, g, t)
                    obtained = decision(replay_g, replay_t)
                    assert obtained.shape == (len(g), 5) and np.isfinite(obtained).all() and (obtained >= 0).all()
                    np.testing.assert_array_equal(expected.argmax(1), obtained.argmax(1))
                    np.testing.assert_allclose(obtained, expected, rtol=0, atol=1e-6)
                    np.testing.assert_allclose(obtained.sum(1), 1, rtol=0, atol=1e-6)
                    errors.append(float(np.abs(obtained - expected).max()))
                del reloaded, replay
                trainable, weight_bytes = inventory(p for h in heads for p in h.parameters())
                gate_count, gate_bytes = inventory(b for h in heads for b in h.buffers())
                fusion_count, fusion_bytes = (0, 0)
                if method == "LP":
                    trainable, weight_bytes = recipe.size, recipe.nbytes
                elif recipe is not None:
                    fusion_count, fusion_bytes = recipe.size, recipe.nbytes
                tensor_bytes = backbone_bytes + buffer_bytes + weight_bytes + gate_bytes + fusion_bytes
                serialized_bytes = sum((root / p).stat().st_size for p in filenames) + manifest_path.stat().st_size
                rows.append(dict(model=model, seed=seed, arm=arm, budget=budget, method=method,
                                 backbone_numel=backbone_count, backbone_bytes=backbone_bytes,
                                 backbone_buffer_numel=buffer_count, backbone_buffer_bytes=buffer_bytes,
                                 backbone_dtype="float32", heads=len(heads) or 1,
                                 head_trainable_numel=trainable, head_trainable_bytes=weight_bytes,
                                 head_dtype="float64" if method == "LP" else "float32",
                                 gate_numel=gate_count, gate_bytes=gate_bytes,
                                 gate_dtype="float32" if gate_count else "",
                                 fusion_numel=fusion_count, fusion_bytes=fusion_bytes,
                                 fusion_dtype="float64" if fusion_count else "",
                                 deployment_numel=backbone_count + buffer_count + trainable + gate_count + fusion_count,
                                 deployment_tensor_bytes=tensor_bytes, deployment_tensor_mib=tensor_bytes / 2**20,
                                 serialized_bytes=serialized_bytes, serialized_mib=serialized_bytes / 2**20,
                                 serialization_overhead_bytes=serialized_bytes - tensor_bytes,
                                 source_backbone_checkpoint_bytes=source.stat().st_size,
                                 source_decision_files_bytes=source_bytes,
                                 cache_global_bytes_per_image=384 * 4,
                                 cache_local_bytes_per_image=784 * 384 * 4 if heads else 0,
                                 cache_dtype="float32", reload_training_images=len(x),
                                 image_reload_max_abs_error=errors[0], cached_reload_max_abs_error=errors[1],
                                 reload_argmax_equal=True,
                                 manifest=(DEPLOY / manifest_path.relative_to(root)).as_posix()))
                print(model, seed, tensor_bytes, serialized_bytes, errors, flush=True)
    return sorted(rows, key=lambda row: (row["model"], cd.SEEDS.index(row["seed"])))


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    DEPLOY.parent.mkdir(exist_ok=True, parents=True)
    REPORT.parent.mkdir(exist_ok=True, parents=True)
    if DEPLOY.exists() or REPORT.exists():
        raise FileExistsError("Capacity outputs already exist")
    with tempfile.TemporaryDirectory(dir=DEPLOY.parent) as temporary:
        root = Path(temporary) / "deploy"
        rows = export(root)
        assert len(rows) == 25
        table_path = Path(temporary) / "capacity.csv"
        with table_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        root.rename(DEPLOY)
        table_path.replace(REPORT)


if __name__ == "__main__":
    main()
