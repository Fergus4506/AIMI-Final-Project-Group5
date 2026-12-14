"""Stage 6.4 B: fixed DenseNet-121 ablations with offline weights."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
import torch
from torch import nn
from PIL import Image, ImageOps
from torchvision import __version__ as torchvision_version
from torchvision.models import densenet121
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF


class SpatialCAB(nn.Module):
    """CABNet equations (1)–(6), He et al., DOI 10.1109/TMI.2020.3023463."""

    def __init__(self, channels, gab=True, cab=True, drop=False):
        super().__init__()
        self.drop = drop
        self.channel = None
        self.category = None
        if gab:
            hidden = max(1, channels // 16)
            self.channel = nn.Sequential(
                nn.Conv2d(channels, hidden, 1), nn.ReLU(),
                nn.Conv2d(hidden, channels, 1),
            )
        if cab:
            self.category = nn.Conv2d(channels, 25, 1)

    def gab_features(self, x):
        # Eq. 1: global average, two pointwise convolutions, channel gate.
        channel_gate = self.channel(x.mean((2, 3), keepdim=True)).sigmoid()
        x = x * channel_gate
        # Eq. 2: cross-channel average and spatial gate.
        return x * x.mean(dim=1, keepdim=True).sigmoid()

    def category_statistics(self, maps):
        # Fig. 3: 25 channels indexed by (grade, channel within grade).
        maxima = maps.amax((3, 4))
        if self.training and self.drop:
            # Zero exactly one spatial map per sample and grade, without rescaling.
            drop = torch.randint(5, maxima.shape[:2], device=maps.device)
            maxima = maxima.scatter(2, drop.unsqueeze(-1), 0)
        # Eq. 3 uses masked maps. Eq. 4 uses the original maps.
        return maxima.mean(2), maps.mean(2)

    def cab_attention(self, x):
        maps = self.category(x).unflatten(1, (5, 5))
        importance, class_maps = self.category_statistics(maps)
        # Eq. 5: average importance-weighted class maps.
        return (importance[..., None, None] * class_maps).mean(dim=1, keepdim=True)

    def forward(self, x):
        if self.channel is not None:
            x = self.gab_features(x)
        if self.category is not None:
            # Eq. 6: same multiplier for every channel at each location.
            x = x * self.cab_attention(x)
        return x

ROOT = Path(__file__).resolve().parents[1]
BASE = Path("artifacts/aptos_lp")
RUN = BASE / "stage6_4/run01/B"
SOURCE = BASE / "stage6_1/run01"
MANIFEST = BASE / "stage1_venv"
IMAGE_DIR = Path("data/raw/aptos2019/train_images")
WEIGHTS = RUN / "densenet121-a639ec97.pth"
WEIGHT_SHA = "a639ec97d7c33b07ae66f0b5fb7d0192f95a3b11b7576c66c0126c2a727c4395"
METHODS = {
    "B-Base": (False, False, False), "B-G": (True, False, False),
    "B-C": (False, True, False), "B-GC": (True, True, False),
    "B-Drop": (True, True, True),
}
BATCH = 16
EPOCHS = 70
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
BUDGETS = {10: 238, 40: 953}
SEEDS = (17, 42, 2026)
TRAIN_EXAMPLES = 5 * sum(BUDGETS.values()) * len(SEEDS) * len(METHODS) * EPOCHS


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, content):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(content, stream, indent=2, allow_nan=False)


def pretrained():
    if sha(WEIGHTS) != WEIGHT_SHA:
        raise ValueError("DenseNet-121 checkpoint hash mismatch")
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    pattern = re.compile(r"^(.*denselayer\d+\.(?:norm|relu|conv))\.([12]\.(?:weight|bias|running_mean|running_var))$")
    renamed = {pattern.sub(r"\1\2", key): value for key, value in state.items()}
    return renamed


class DenseCAB(nn.Module):
    def __init__(self, method, weights=None):
        super().__init__()
        backbone = densenet121(weights=None)
        if weights is not None:
            backbone.load_state_dict(weights, strict=True)
        self.features = backbone.features
        self.reduce = nn.Conv2d(1024, 512, 1)
        self.classifier = nn.Linear(512, 5)
        # Initialize shared layers before any ablation-dependent parameters.
        gab, cab, drop = METHODS[method]
        self.attention = SpatialCAB(512, drop=drop)
        if not gab:
            self.attention.channel = None
        if not cab:
            self.attention.category = None

    def forward(self, x):
        x = self.reduce(self.features(x).relu())
        return self.classifier(self.attention(x).mean((2, 3)))


def label_counts(y):
    if set(y) != set(range(5)):
        raise ValueError("expected all five DR grades")
    return np.bincount(y, minlength=5).tolist()


def group(budget, seed, include_inference):
    folder = SOURCE / str(budget) / str(seed)
    base = folder / "base.npz"
    folds_file = folder / "fold_hashes.json"
    locks = read(SOURCE / "locked.json")
    for file in (base, folds_file):
        if sha(file) != locks[str(file)]:
            raise ValueError(f"source hash mismatch: {file}")
    train = MANIFEST / f"seed{seed}_{budget}pct.csv"
    audit = read(MANIFEST / "audit.json")["manifests"]
    if sha(train) != audit[train.name]["sha256"]:
        raise ValueError("training manifest hash mismatch")
    with np.load(base, allow_pickle=False) as archive:
        ids, y, folds = (archive[key] for key in ("ids", "y", "folds"))
    n = BUDGETS[budget]
    with train.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if (len(rows) != n or y.shape != (n,) or folds.shape != (n,)
            or ids.shape != (n + 421,) or len(set(ids)) != len(ids)
            or ids[:n].tolist() != [r["image_id"] for r in rows]
            or y.tolist() != [int(r["grade"]) for r in rows]):
        raise ValueError("training labels or IDs do not match locked order")
    label_counts(y)
    if set(folds) != set(range(5)):
        raise ValueError("invalid outer folds")
    for k, hashes in enumerate(read(folds_file)):
        for name, mask in (("train", folds != k), ("held", folds == k)):
            if hashlib.sha256(ids[:n][mask].tobytes()).hexdigest() != hashes[name]:
                raise ValueError(f"fold {k} {name} differs from source")
        label_counts(y[folds != k])
    train_hashes = {r["image_id"]: r["pixel_sha256"] for r in rows}
    evaluation = ids[n:] if include_inference else None
    return ids[:n], y, folds, train_hashes, evaluation


def pixels(image_id, expected_hash):
    if re.fullmatch("[0-9a-f]{12}", image_id) is None:
        raise ValueError(f"invalid APTOS image ID: {image_id}")
    file = IMAGE_DIR / (image_id + ".png")
    if not file.resolve().is_relative_to(IMAGE_DIR.resolve()):
        raise ValueError(f"invalid image path: {file}")
    with Image.open(file) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    if expected_hash is not None:
        digest = hashlib.sha256(str(image.size).encode("ascii"))
        digest.update(image.tobytes())
        if digest.hexdigest() != expected_hash:
            raise ValueError(f"unexpected pixels for {image_id}")
    return image.resize((512, 512), Image.Resampling.BILINEAR)


def cache_training(hashes):
    cache = RUN / "train_uint8"
    cache.mkdir(exist_ok=True)
    for image_id, digest in hashes.items():
        path = cache / f"{image_id}-{digest}.npy"
        if not path.exists():
            with path.open("xb") as stream:
                np.save(stream, np.asarray(pixels(image_id, digest)), allow_pickle=False)


def training_image(image_id, digest):
    path = RUN / "train_uint8" / f"{image_id}-{digest}.npy"
    resized = np.load(path, allow_pickle=False)
    if resized.shape != (512, 512, 3) or resized.dtype != np.uint8:
        raise ValueError(f"invalid cached pixels: {image_id}")
    return Image.fromarray(resized)


def batches(ids, train_hashes, labels, order_rng=None, augment_rng=None):
    ordering = np.arange(len(ids)) if order_rng is None else order_rng.permutation(len(ids))
    for start in range(0, len(ordering), BATCH):
        indices = ordering[start:start + BATCH]
        images = []
        for i in indices:
            image_id = ids[i]
            if image_id in train_hashes:
                image = training_image(image_id, train_hashes[image_id])
            else:
                image = pixels(image_id, None)
            if augment_rng is not None:
                horizontal, vertical = augment_rng.random(2) < 0.5
                if horizontal:
                    image = TF.hflip(image)
                if vertical:
                    image = TF.vflip(image)
                image = TF.rotate(image, float(augment_rng.uniform(-15, 15)),
                                  interpolation=InterpolationMode.BILINEAR)
            images.append(TF.pil_to_tensor(image))
        targets = None if labels is None else torch.from_numpy(labels[indices]).long()
        yield torch.stack(images), targets


def normalize(x, device):
    x = x.to(device).float().div_(255)
    return TF.normalize(x, MEAN, STD, inplace=True).contiguous(memory_format=torch.channels_last)


def update(model, optimizer, images, targets, amp):
    optimizer.zero_grad(set_to_none=True)
    x = normalize(images, "cuda")
    with torch.autocast("cuda", enabled=amp, dtype=torch.bfloat16):
        loss = nn.functional.cross_entropy(model(x), targets.to("cuda"))
    loss.backward()
    optimizer.step()
    if not loss.isfinite():
        raise FloatingPointError("nonfinite training loss")
    return float(loss.detach())


def fresh_model(method, weights, seed):
    torch.manual_seed(seed)
    model = DenseCAB(method, weights)
    return model.to(device="cuda", memory_format=torch.channels_last)


def calibrate(amp):
    if (RUN / "calibration.json").exists():
        raise FileExistsError("calibration already recorded")
    ids, y, _, hashes, _ = group(10, 17, False)
    cache_start = time.perf_counter()
    cache_training(hashes)
    cache_seconds = time.perf_counter() - cache_start
    model = fresh_model("B-Drop", pretrained(), 17)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    # A disposable model/optimizer and independent RNG protect formal initial states.
    rng = np.random.default_rng(17)
    augmentation = np.random.default_rng(17)
    torch.cuda.reset_peak_memory_stats()
    n = 0
    batch_count = 0
    start = 0
    while batch_count < 55:
        for images, targets in batches(ids, hashes, y, rng, augmentation):
            # Keep calibration at the specified microbatch and conservative full batches.
            if len(images) != BATCH:
                continue
            update(model, optimizer, images, targets, amp)
            batch_count += 1
            if batch_count == 5:
                torch.cuda.synchronize()
                start = time.perf_counter()
            elif batch_count > 5:
                n += len(images)
            if batch_count == 55:
                break
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    free, total = torch.cuda.mem_get_info()
    result = dict(method="B-Drop", budget=10, seed=17, input=[3, 512, 512],
                  warmup_batches=5, measured_batches=50, batch=BATCH, bf16=amp,
                  seconds=seconds, measured_examples=n, images_per_second=n / seconds,
                  cache_seconds=cache_seconds, channels_last=True,
                  training_examples=TRAIN_EXAMPLES, training_hours=TRAIN_EXAMPLES * seconds / n / 3600,
                  peak_allocated=torch.cuda.max_memory_allocated(),
                  peak_reserved=torch.cuda.max_memory_reserved(), free=free, total=total,
                  gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  torchvision=torchvision_version, cuda=torch.version.cuda,
                  weights=WEIGHT_SHA, code=sha(Path(__file__)))
    save_json(RUN / "calibration.json", result)
    print(json.dumps(result), flush=True)

def probabilities(logits):
    if not logits.isfinite().all():
        raise FloatingPointError("nonfinite logits")
    scores = logits.float().softmax(1).cpu().numpy()
    check_scores(scores, len(logits))
    return scores


def check_scores(scores, rows):
    if (scores.shape != (rows, 5) or not np.isfinite(scores).all() or (scores < 0).any()
            or not np.allclose(scores.sum(1), 1, atol=1e-6, rtol=0)):
        raise ValueError("invalid five-grade probabilities")


@torch.inference_mode()
def predict(model, ids, hashes, amp):
    model.eval()
    scores = []
    for images, _ in batches(ids, hashes, None):
        with torch.autocast("cuda", enabled=amp, dtype=torch.bfloat16):
            logits = model(normalize(images, "cuda"))
        scores.append(probabilities(logits))
    return np.concatenate(scores)


def fit_one(method, weights, seed, ids, y, hashes, evaluation, amp, checkpoint):
    model = fresh_model(method, weights, seed)
    counts = label_counts(y)
    order = np.random.default_rng(seed)
    augment = np.random.default_rng(seed + 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    best, misses, steps = float("inf"), 0, 0
    losses = []
    gradient = {}
    tr_start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        loss_sum = 0.0
        active_lr = optimizer.param_groups[0]["lr"]
        for images, targets in batches(ids, hashes, y, order, augment):
            loss_sum += update(model, optimizer, images, targets, amp) * len(images)
            steps += 1
            if steps == 1:
                for name, param in model.named_parameters():
                    if param.grad is None or not param.grad.isfinite().all():
                        raise FloatingPointError(f"missing or nonfinite gradient: {name}")
                    gradient[name] = float(param.grad.norm())
        loss = loss_sum / len(ids)
        losses.append(dict(epoch=epoch, loss=loss, lr=active_lr))
        if loss < best:
            best, misses = loss, 0
        else:
            misses += 1
            if misses == 3:
                optimizer.param_groups[0]["lr"] *= 0.8
                misses = 0
    scores = predict(model, evaluation, hashes, amp)
    with checkpoint.open("xb") as stream:
        torch.save({"method": method, "state_dict": model.state_dict(), "bf16": amp}, stream)
    summary = dict(seconds=time.perf_counter() - tr_start, n=len(ids),
                   counts=counts, params=sum(p.numel() for p in model.parameters()),
                   frozen_params=0, steps=steps, peak=torch.cuda.max_memory_allocated(),
                   reserved=torch.cuda.max_memory_reserved(), batch=BATCH, bf16=amp,
                   shapes={"input": [3, 512, 512], "backbone": [1024, 16, 16],
                           "reduce": [512, 16, 16], "logits": [5]},
                   initial_gradient_norms=gradient, losses=losses)
    save_json(checkpoint.with_suffix(".json"), summary)
    print(method, checkpoint.stem, "seconds", round(summary["seconds"], 1), flush=True)
    return scores


def fit_group(budget, seed):
    measure = read(RUN / "calibration.json")
    if measure["training_hours"] > 12 or measure["free"] < 2**30:
        raise RuntimeError("B calibration exceeds the run budget")
    if measure["weights"] != WEIGHT_SHA:
        raise RuntimeError("calibration used different weights")
    amp = measure["bf16"]
    ids, y, folds, hashes, validation = group(budget, seed, True)
    folder = RUN / str(budget) / str(seed)
    folder.mkdir(parents=True)
    start = time.perf_counter()
    weights = pretrained()
    cache_training(hashes)
    scores = {"ids": validation, "train_ids": ids, "y": y, "folds": folds}
    for name in METHODS:
        oof = np.empty((len(y), 5), dtype=np.float32)
        for fold in range(5):
            held = folds == fold
            checkpoint = folder / f"{name}_fold{fold}.pth"
            oof[held] = fit_one(name, weights, seed + fold, ids[~held], y[~held], hashes,
                                ids[held], amp, checkpoint)
        check_scores(oof, len(y))
        scores[f"oof_{name}"] = oof
        scores[name] = fit_one(name, weights, seed, ids, y, hashes, validation, amp,
                               folder / f"{name}_final.pth")
    np.savez(folder / "scores.npz", **scores)
    save_json(folder / "timing.json", dict(seconds=time.perf_counter() - start))
    save_json(folder / "done.json", {path.name: sha(path) for path in folder.iterdir()})


def verify_group(budget, seed):
    ids, y, folds, hashes, validation = group(budget, seed, True)
    folder = RUN / str(budget) / str(seed)
    for name, digest in read(folder / "done.json").items():
        if sha(folder / name) != digest:
            raise ValueError(f"corrupt B artifact: {name}")
    with np.load(folder / "scores.npz", allow_pickle=False) as z:
        for key, expected in (("ids", validation), ("train_ids", ids),
                              ("y", y), ("folds", folds)):
            np.testing.assert_array_equal(z[key], expected)
        for method in METHODS:
            for fold in (*range(5), "final"):
                final = fold == "final"
                tag = "final" if final else f"fold{fold}"
                state = torch.load(folder / f"{method}_{tag}.pth", map_location="cpu",
                                   weights_only=True)
                if state["method"] != method:
                    raise ValueError("checkpoint method mismatch")
                model = DenseCAB(method)
                model.load_state_dict(state["state_dict"], strict=True)
                model = model.to(device="cuda", memory_format=torch.channels_last)
                actual = predict(model, validation if final else ids[folds == fold],
                                 hashes, state["bf16"])
                expected = z[method] if final else z[f"oof_{method}"][folds == fold]
                np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=0)
                np.testing.assert_array_equal(actual.argmax(1), expected.argmax(1))


def checks():
    # One input channel, five grade maps with offsets 0 through 4.
    # For a grade c, maxima are 3+c and its mean map is [2+c, 3+c].
    block = SpatialCAB(1, gab=False)
    with torch.no_grad():
        block.category.weight.fill_(1)
        block.category.bias.copy_(torch.arange(5).repeat_interleave(5))
    sample = torch.tensor([[[[2., 3.]]]])
    expected_attention = torch.tensor([[[[22., 27.]]]])
    torch.testing.assert_close(block.cab_attention(sample), expected_attention)
    expected_output = torch.tensor([[[[44., 81.]]]])
    torch.testing.assert_close(block(sample), expected_output)
    block.drop = True
    # Every within-grade map is identical so each random mask removes exactly 1/5
    # of Eq. 3, while Eq. 4 and the output shape stay constant.
    torch.testing.assert_close(block(sample), expected_output * .8)
    block.eval()
    torch.testing.assert_close(block(sample), expected_output)
    assert torch.equal(block(sample), block(sample))
    gab = SpatialCAB(1, cab=False)
    with torch.no_grad():
        for param in gab.parameters():
            param.zero_()
    scaled = sample * .5
    torch.testing.assert_close(gab(sample), scaled * scaled.sigmoid())
    probabilities(torch.tensor([[10000., -10000., 0., 1., 3.], [0., 0., 0., 0., 0.]]))
    baseline_weights = pretrained()
    shared = None
    outputs = {}
    for method in METHODS:
        torch.manual_seed(17)
        net = DenseCAB(method, baseline_weights).eval()
        train_input = torch.randn(2, 3, 64, 64)
        result = net(train_input)
        assert result.shape == (2, 5) and result.isfinite().all()
        result.square().mean().backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())
        params = {k: v for k, v in net.state_dict().items() if not k.startswith("attention.")}
        if shared is None:
            shared = params
        else:
            assert all(torch.equal(v, shared[k]) for k, v in params.items())
        outputs[method] = sum(p.numel() for p in net.parameters())
    info = dict(expected=expected_output.flatten().tolist(), actual=block(sample).flatten().tolist(),
                training_drop_output=(expected_output * .8).flatten().tolist(), params=outputs)
    if not (RUN / "synthetic.json").exists():
        save_json(RUN / "synthetic.json", info)
    print(info, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "calibrate", "fit", "verify"))
    parser.add_argument("--budget", type=int, choices=BUDGETS, default=10)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=17)
    parser.add_argument("--fp32", action="store_true", help="calibrate without BF16")
    args = parser.parse_args()
    if Path.cwd() != ROOT or Path(sys.prefix).resolve() != ROOT / ".venv" or not __debug__:
        raise RuntimeError("run from repo with its .venv and assertions enabled")
    torch.set_num_threads(1)
    if args.command == "check":
        checks()
    elif args.command == "calibrate":
        calibrate(not args.fp32)
    elif args.command == "fit":
        fit_group(args.budget, args.seed)
    else:
        verify_group(args.budget, args.seed)


if __name__ == "__main__":
    main()
