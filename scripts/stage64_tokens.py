"""Extract Stage 6.4 A1 patch features without loading validation labels."""
import argparse
import hashlib
import json
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from stage6_cache import BASE, OUT, ROOT, digest, resize
from stage6_train import TARGET, WEIGHTS, save_json, setup

OUTPUT = BASE / 'stage6_4/run01/tokens'
SPLITS = {'train': 2383, 'valid': 421}
GRID = (28, 28)
WIDTH = 384
PATCHES = 784
PREFIX = 5
BATCH = 8
TOL = 1e-5


def verified(path, record):
    actual = digest(path)
    expected = json.loads(record.read_text(encoding='utf-8'))['sha256']
    if actual != expected:
        raise ValueError(f'Hash mismatch: {path}')
    return actual


def verify_ids(ids, expected):
    if not np.array_equal(ids, expected):
        raise ValueError('ID order differs from the locked order')


def synthetic():
    grid = np.arange(PATCHES).reshape(*GRID)
    seq = np.concatenate([np.full(PREFIX, -1), grid.ravel()])
    recovered = seq[PREFIX:].reshape(*GRID)
    np.testing.assert_array_equal(recovered, grid)
    np.testing.assert_array_equal(recovered.ravel(), np.arange(PATCHES))
    expected = np.array(['train-example', 'valid-example'])
    verify_ids(expected.copy(), expected)
    with np.testing.assert_raises(ValueError):
        verify_ids(expected[::-1], expected)
    with tempfile.TemporaryDirectory(dir=OUTPUT) as folder:
        fixture = Path(folder) / 'file'
        record = fixture.with_suffix('.json')
        fixture.write_bytes(b'expected bytes')
        save_json(record, {'sha256': digest(fixture)})
        verified(fixture, record)
        fixture.write_bytes(b'damaged bytes')
        with np.testing.assert_raises(ValueError):
            verified(fixture, record)
    return dict(grid_corners_expected=[0, 27, 756, 783],
                grid_corners_actual=recovered[[0, 0, 27, 27], [0, 27, 0, 27]].tolist(),
                reversed_ids_rejected=True, corrupt_hash_rejected=True)


def load_sources():
    features_path = TARGET / 'features.npz'
    pool_path = OUT / 'pool.npy'
    hashes = {
        'a1_features': verified(features_path, TARGET / 'extract.json'),
        'historical_pool_record': digest(OUT / 'cache.json'),
        'student': verified(WEIGHTS / 'student.pth', TARGET / 'final.json'),
    }
    with np.load(features_path, allow_pickle=False) as archive:
        features = archive['features']
        ids = archive['image_ids']
    assert features.shape == (sum(SPLITS.values()), WIDTH) and features.dtype == np.float32
    assert np.isfinite(features).all()
    assert ids.shape == (sum(SPLITS.values()),) and len(set(ids)) == len(ids)
    assert all(re.fullmatch(r'[0-9a-f]{12}', item) for item in ids)
    train_manifest = BASE / 'stage1_venv/train.csv'
    manifest_hash = digest(train_manifest)
    audit = json.loads(train_manifest.with_name('audit.json').read_text(encoding='utf-8'))
    assert manifest_hash == audit['manifests']['train.csv']['sha256']
    import csv
    with train_manifest.open(encoding='utf-8-sig', newline='') as file:
        train_ids = np.array([row['image_id'] for row in csv.DictReader(file)])
    verify_ids(ids[:SPLITS['train']], train_ids)
    cache = np.load(pool_path, mmap_mode='r', allow_pickle=False)[:SPLITS['train']]
    assert cache.shape == (SPLITS['train'], 3, 392, 392) and cache.dtype == np.uint8
    hashes['train_pixel_cache_prefix'] = hashlib.sha256(memoryview(cache)).hexdigest()
    return features, ids, cache, dict(**hashes, train_manifest=manifest_hash)


def valid_pixels(item):
    image = ROOT / 'data/raw/aptos2019/train_images' / f'{item}.png'
    with Image.open(image) as source:
        return resize(ImageOps.exif_transpose(source).convert('RGB')).numpy()


def image_input(pixels):
    return torch.from_numpy(pixels).cuda().float().div_(255).sub_(.5).div_(.5)


def extract(net, x, expected):
    result = net.forward_features(x)
    assert result.shape == (len(x), PREFIX + PATCHES, WIDTH)
    tokens = result[:, PREFIX:]
    pooled = net.forward_head(result)
    error = (pooled - torch.from_numpy(expected.copy()).cuda()).abs().max().item()
    assert tokens.dtype == torch.float32 and tokens.isfinite().all() and error <= TOL, error
    return tokens.cpu().numpy(), error


def audit_model(net, x, expected):
    embed = net.patch_embed
    assert net.num_prefix_tokens == PREFIX and embed.grid_size == GRID
    assert embed.patch_size == (14, 14) and embed.flatten and not embed.dynamic_img_pad
    conv = embed.proj(x)
    flattened = conv.permute(0, 2, 3, 1).reshape(len(x), PATCHES, WIDTH)
    grid_error = (embed(x) - embed.norm(flattened)).abs().max().item()
    result = net.forward_features(x)
    pooled = net.forward_head(result)
    forward_error = (pooled - net(x)).abs().max().item()
    historical = (pooled - torch.from_numpy(expected.copy()).cuda()).abs().max().item()
    mean_error = (pooled - result[:, PREFIX:].mean(dim=1)).abs().max().item()
    assert max(grid_error, forward_error, historical) <= TOL
    return dict(grid_error=grid_error, forward_head_error=forward_error,
                audit_historical_error=historical, patch_mean_error=mean_error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['calibrate', 'extract'])
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    features, ids, images, source_hashes = load_sources()
    code_hash = digest(Path(__file__))
    calibration = OUTPUT / 'calibration.json'
    net, modules = setup()
    net.load_state_dict(torch.load(WEIGHTS / 'student.pth', map_location='cpu', weights_only=True))
    assert not net.training and all(not p.requires_grad for p in net.parameters())
    assert all(p.dtype == torch.float32 for p in net.parameters())
    environment = dict(python=sys.executable, torch=torch.__version__, cuda=torch.version.cuda,
                       gpu=torch.cuda.get_device_name(), threads=torch.get_num_threads(),
                       modules=modules, batch=BATCH)
    total_bytes = len(ids) * PATCHES * WIDTH * np.dtype(np.float32).itemsize
    free_disk = shutil.disk_usage(OUTPUT).free
    assert free_disk >= total_bytes + 2**20
    with torch.inference_mode():
        if args.phase == 'calibrate':
            audit = audit_model(net, image_input(images[:BATCH].copy()), features[:BATCH])
            checks = synthetic()
            free = torch.cuda.mem_get_info()[0]
            with tempfile.TemporaryDirectory(dir=OUTPUT) as folder:
                disk = np.lib.format.open_memmap(Path(folder) / 'sample.npy', mode='w+',
                                                 dtype=np.float32, shape=(400, PATCHES, WIDTH))
                for step in range(55):
                    if step == 5:
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        start = time.perf_counter()
                    first = step * BATCH
                    sl = slice(first, first + BATCH)
                    values, _ = extract(net, image_input(images[sl].copy()), features[sl])
                    free = min(free, torch.cuda.mem_get_info()[0])
                    if step >= 5:
                        disk[first - 40:first - 40 + BATCH] = values
                disk.flush()
                del disk
            seconds = time.perf_counter() - start
            ips = 400 / seconds
            result = dict(seconds=seconds, images_per_second=ips, warmup_batches=5,
                          measured_batches=50, projected_seconds=len(ids)/ips + 421,
                          validation_decode_allowance_seconds=421, free_vram_min_bytes=free,
                          allocated_peak_bytes=torch.cuda.max_memory_allocated(),
                          reserved_peak_bytes=torch.cuda.max_memory_reserved(), disk_free_bytes=free_disk,
                          environment=environment, source_hashes=source_hashes, code_hash=code_hash,
                          synthetic=checks, **audit)
            save_json(calibration, result)
            print(json.dumps(result, indent=2), flush=True)
            return
        evidence = json.loads(calibration.read_text(encoding='utf-8'))
        assert evidence['source_hashes'] == source_hashes and evidence['code_hash'] == code_hash
        assert evidence['projected_seconds'] <= 12 * 3600 and evidence['free_vram_min_bytes'] >= 2**30
        assert not any((OUTPUT / f'{split}.npy').exists() for split in SPLITS)
        start = time.perf_counter()
        maximum = {}
        hashes = {}
        with tempfile.TemporaryDirectory(dir=OUTPUT) as folder:
            offset = 0
            for split, count in SPLITS.items():
                disk = np.lib.format.open_memmap(Path(folder) / f'{split}.npy', mode='w+',
                                                 dtype=np.float32, shape=(count, PATCHES, WIDTH))
                max_error = 0.0
                for i in range(0, count, BATCH):
                    end = min(i + BATCH, count)
                    sl = slice(offset + i, offset + end)
                    pixels = images[sl].copy() if split == 'train' else np.stack(
                        [valid_pixels(item) for item in ids[sl]])
                    disk[i:end], error = extract(net, image_input(pixels), features[sl])
                    max_error = max(max_error, error)
                    assert torch.cuda.mem_get_info()[0] >= 2**30, 'Free GPU memory below 1 GiB'
                disk.flush()
                del disk
                maximum[split] = max_error
                ids_path = Path(folder) / f'{split}_ids.npy'
                np.save(ids_path, ids[offset:offset + count], allow_pickle=False)
                verify_ids(np.load(ids_path, allow_pickle=False), ids[offset:offset + count])
                print(split, count, max_error, time.perf_counter() - start, flush=True)
                offset += count
            for path in Path(folder).glob('*.npy'):
                hashes[path.name] = digest(path)
                path.rename(OUTPUT / path.name)
        result = dict(seconds=time.perf_counter() - start, output_hashes=hashes, counts=SPLITS,
                      dtype='float32', shape_per_image=[PATCHES, WIDTH], validation_source='A1 image_ids',
                      historical_pool_max_abs_error=maximum, source_hashes=source_hashes,
                      environment=environment, code_hash=code_hash)
        save_json(OUTPUT / 'audit.json', result)
        print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
