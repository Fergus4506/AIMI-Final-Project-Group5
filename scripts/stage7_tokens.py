"""Prepare original RETFound-Green patch features for Stage 7 offline."""
import argparse
import ctypes
import hashlib
from importlib import metadata
import json
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
import timm
import PIL

from extract_stage4 import MODEL, SIZE
from stage6_cache import BASE, OUT, ROOT, digest
from stage6_train import CK, CONFIG, save_json
from stage64_tokens import BATCH, GRID, PATCHES, PREFIX, SPLITS, TOL, WIDTH
from stage64_tokens import audit_model, extract, valid_pixels, verify_ids

DEST = BASE / 'stage7/run01/A0'
TOKENS = DEST / 'tokens'
REFERENCE = BASE / 'pilot_import/stage4/aptos_reference.npz'
LOCKED = BASE / 'stage6_4/run01/tokens'
CHECKSUMS = {
    REFERENCE: '09b01ff30627d4723d8848fa7e16bf8e2198209147b00c98df0d82e889af242c',
    LOCKED / 'train_ids.npy': 'b22e9c7fcd8fe446a6fc46ff7198b4b4bc108710ed60dc9d7e6ec9dd19d6b7fa',
    LOCKED / 'valid_ids.npy': 'c8ad8afc4e1ea8f8050659ae691246125759a16e162994eae621a3e33de6f5f2',
    CK: CONFIG['checkpoint'],
}
TRAIN_PIXELS_SHA = 'aadbcc64412318d3c8844e1a1b007a5c1aad24b90da0c904716564a8ed9d7ed4'
GIB = 2**30
LIMIT = 12 * 3600


def sources(smoke=False):
    hashes = {}
    for path, expected in CHECKSUMS.items():
        hashes[path.name] = digest(path)
        if hashes[path.name] != expected:
            raise ValueError(f'Source digest mismatch: {path}')
    ids_by_split = {
        split: np.load(LOCKED / f'{split}_ids.npy', allow_pickle=False) for split in SPLITS
    }
    for split, count in SPLITS.items():
        if ids_by_split[split].shape != (count,):
            raise ValueError(f'Unexpected ID shape for {split}')
    ids = np.concatenate(list(ids_by_split.values()))
    if len(set(ids)) != len(ids) or not all(re.fullmatch(r'[0-9a-f]{12}', i) for i in ids):
        raise ValueError('Duplicate or malformed locked IDs')
    with np.load(REFERENCE, allow_pickle=False) as archive:
        historical = archive['features']
        ref_ids = archive['image_ids']
    if (ref_ids.shape != ids.shape or set(ref_ids) != set(ids)
            or historical.shape != (len(ids), WIDTH) or historical.dtype != np.float32
            or not np.isfinite(historical).all()):
        raise ValueError('Unexpected historical A0 features or IDs')
    positions = {item: row for row, item in enumerate(ref_ids)}
    historical = historical[[positions[item] for item in ids]]
    # Hash and access only the audited training prefix of the resized array.
    pixels = np.load(OUT / 'pool.npy', mmap_mode='r', allow_pickle=False)[:SPLITS['train']]
    if pixels.shape != (SPLITS['train'], 3, 392, 392) or pixels.dtype != np.uint8:
        raise ValueError('Unexpected training pixel cache layout')
    if smoke:
        return ids, historical, pixels[:BATCH].copy(), hashes
    # Stream exactly the training prefix, never the rest of the pool.
    target = np.empty(pixels.shape, dtype=np.uint8)
    with (OUT / 'pool.npy').open('rb') as f:
        f.seek(pixels.offset)
        assert f.readinto(target) == target.nbytes
    pixels = target
    hashes['train_pixel_cache_prefix'] = hashlib.sha256(memoryview(pixels)).hexdigest()
    if hashes['train_pixel_cache_prefix'] != TRAIN_PIXELS_SHA:
        raise ValueError('Training pixels changed since Stage 6.4')
    return ids, historical, pixels, hashes


def available_ram():
    class MemoryStatus(ctypes.Structure):
        _fields_ = [('length', ctypes.c_uint32), ('load', ctypes.c_uint32),
                    ('total_physical', ctypes.c_uint64), ('available_physical', ctypes.c_uint64),
                    ('total_pagefile', ctypes.c_uint64), ('available_pagefile', ctypes.c_uint64),
                    ('total_virtual', ctypes.c_uint64), ('available_virtual', ctypes.c_uint64),
                    ('available_extended_virtual', ctypes.c_uint64)]

    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError('Cannot query available system RAM')
    return status.available_physical


def free_vram():
    free, _ = torch.cuda.mem_get_info()
    if free < GIB:
        raise RuntimeError('Free GPU memory fell below 1 GiB')
    return free


def build_cpu():
    for line in (ROOT / 'docs/aptos_linear_probe/requirements-stage4.txt').read_text(
            encoding='utf-8-sig').splitlines():
        if '==' in line:
            name, version = line.split('==')
            if metadata.version(name) != version:
                raise ValueError(f'Unexpected package version for {name}')
    modules = {m.__name__: m.__file__ for m in (torch, torchvision, timm, PIL, np)}
    if any(not Path(path).resolve().is_relative_to(ROOT / '.venv') for path in modules.values()):
        raise ValueError('Model modules must come from the repo virtual environment')
    torch.set_num_threads(1)
    torch.manual_seed(CONFIG['seed'])
    net = timm.create_model(MODEL, img_size=SIZE, num_classes=0, pretrained=False)
    state = torch.load(CK, map_location='cpu', weights_only=True)
    net.load_state_dict(state.get('state_dict', state), strict=True)
    net.global_pool = 'avg'
    return net.requires_grad_(False).eval(), modules


def pilot_input(pixels, device):
    transforms = torchvision.transforms.v2.functional
    x = torch.from_numpy(pixels)
    x = transforms.to_dtype(x, dtype=torch.float32, scale=True)
    return transforms.normalize(x, mean=[.5] * 3, std=[.5] * 3).to(device)


def image_input(pixels):
    return pilot_input(pixels, 'cuda')


def round_tf32(values):
    bits = values.contiguous().view(torch.int32)
    return ((bits + 4095 + ((bits >> 13) & 1)) & -8192).view(torch.float32)


def check_cpu(net, pixels, expected):
    x = pilot_input(pixels[:1].copy(), 'cpu')
    seq = net.forward_features(x)
    pooled = net.forward_head(seq)
    error = (pooled - torch.from_numpy(expected[:1])).abs().max().item()
    if (seq.shape != (1, PREFIX + PATCHES, WIDTH) or not seq.isfinite().all()
            or not np.isfinite(error)):
        raise ValueError(f'CPU model smoke check failed, max error {error:.8g}')
    return error

def calibrate(net, ids, historical, pixels):
    evidence = audit_model(net, image_input(pixels[:BATCH].copy()), historical[:BATCH])
    x = image_input(pixels[:BATCH].copy())
    seq = net.forward_features(x)
    # The original global feature pools patches. Verify the separate CLS path too.
    net.global_pool = 'token'
    try:
        cls_error = (net.forward_head(seq, pre_logits=True) - net.fc_norm(seq[:, 0])).abs().max().item()
    finally:
        net.global_pool = 'avg'
    if not np.isfinite(cls_error) or cls_error > TOL:
        raise ValueError('CLS indexing disagrees with the model token-pooling path')
    free = free_vram()
    with tempfile.TemporaryDirectory(dir=DEST) as folder:
        path = Path(folder) / 'timing.npy'
        disk = np.lib.format.open_memmap(path, mode='w+', dtype=np.float32,
                                         shape=(50 * BATCH, PATCHES, WIDTH))
        for step in range(55):
            if step == 5:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                started = time.perf_counter()
            start = step * BATCH
            sl = slice(start, start + BATCH)
            values, _ = extract(net, image_input(pixels[sl].copy()), historical[sl])
            free = min(free, free_vram())
            if step >= 5:
                disk[start - 5 * BATCH:start - 4 * BATCH] = values
        disk.flush()
        del disk
        seconds = time.perf_counter() - started
        digest(path)
    ips = 50 * BATCH / seconds
    result = dict(seconds=seconds, warmup_batches=5, measured_batches=50,
                  images_per_second=ips, projected_seconds=len(ids) / ips + SPLITS['valid'],
                  validation_decode_allowance_seconds=SPLITS['valid'],
                  free_vram_min_bytes=free, allocated_peak_bytes=torch.cuda.max_memory_allocated(),
                  reserved_peak_bytes=torch.cuda.max_memory_reserved(), cls_error=cls_error, **evidence)
    if result['projected_seconds'] > LIMIT:
        raise RuntimeError('Projected token extraction exceeds 12 hours')
    return result


def publish(net, ids, historical, pixels, evidence):
    started = time.perf_counter()
    free = free_vram()
    torch.cuda.reset_peak_memory_stats()
    with tempfile.TemporaryDirectory(dir=DEST) as folder:
        staged = Path(folder) / 'tokens'
        staged.mkdir()
        offset = 0
        maximum = {}
        q = DEST / 'development_pixels.npy'
        receipt = json.loads(q.with_suffix('.json').read_text(encoding='utf-8'))
        assert receipt['sha'] == digest(q) and receipt['ids_hash'] == CHECKSUMS[LOCKED / 'valid_ids.npy']
        valid = np.load(q, allow_pickle=False)
        assert valid.shape == (421, 3, 392, 392) and valid.dtype == np.uint8
        for split, count in SPLITS.items():
            disk = np.lib.format.open_memmap(staged / f'{split}.npy', mode='w+',
                                             dtype=np.float32, shape=(count, PATCHES, WIDTH))
            max_error = 0.0
            for start in range(0, count, BATCH):
                end = min(start + BATCH, count)
                sl = slice(offset + start, offset + end)
                batch = pixels[sl].copy() if split == 'train' else valid[start:end].copy()
                disk[start:end], error = extract(net, image_input(batch), historical[sl])
                max_error = max(max_error, error)
                free = min(free, free_vram())
                if time.perf_counter() - started > LIMIT:
                    raise RuntimeError('Token extraction exceeded 12 hours')
                if start % 400 == 0:
                    print(f'{split}: {end}/{count}', flush=True)
            disk.flush()
            del disk
            maximum[split] = max_error
            selected = ids[offset:offset + count]
            ids_path = staged / f'{split}_ids.npy'
            np.save(ids_path, selected, allow_pickle=False)
            verify_ids(np.load(ids_path, allow_pickle=False), selected)
            offset += count
        np.savez(staged / 'features.npz', image_ids=ids, features=historical)
        result = dict(**evidence, counts=SPLITS, dtype='float32', shape_per_image=[PATCHES, WIDTH],
                      grid=list(GRID), prefix_tokens=PREFIX, global_pool='avg',
                      historical_pool_max_abs_error=maximum,
                      output_hashes={p.name: digest(p) for p in staged.iterdir()},
                      seconds=time.perf_counter() - started, free_vram_min_bytes=free,
                      allocated_peak_bytes=torch.cuda.max_memory_allocated(),
                      reserved_peak_bytes=torch.cuda.max_memory_reserved())
        save_json(staged / 'audit.json', result)
        staged.rename(TOKENS)
    return result


def check_training_pixels(pixels):
    if not np.array_equal(pixels[0], valid_pixels(np.load(
            LOCKED / 'train_ids.npy', allow_pickle=False)[0])):
        raise ValueError('Prepared pixels disagree with exact pilot decoding')


def setup_cuda(net):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    if 'RTX 4070' not in torch.cuda.get_device_name():
        raise RuntimeError('Stage 6.4 GPU identity check failed')
    free_vram()
    net.cuda()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['calibrate', 'extract', 'smoke', 'precheck', 'pixels'])
    args = parser.parse_args()
    if args.phase == 'pixels':
        torch.set_num_threads(1)
        DEST.mkdir(parents=True, exist_ok=True)
        ids, _, _, hashes = sources(smoke=True)
        t = time.perf_counter()
        images = []
        for i in range(SPLITS['train'], len(ids)):
            images.append(valid_pixels(ids[i]))
            if len(images) % 100 == 0:
                print('decoded', len(images), flush=True)
        q = DEST / 'development_pixels.npy'
        np.save(q, np.stack(images))
        save_json(q.with_suffix('.json'), dict(sha=digest(q), ids_hash=hashes['valid_ids.npy'],
                                                seconds=time.perf_counter()-t))
        return
    if args.phase == 'smoke':
        ids, historical, pixels, _ = sources(smoke=True)
        net, _ = build_cpu()
        transform = torchvision.transforms.v2.ToDtype(torch.float32, scale=True)
        with torch.inference_mode():
            for key, px in [('training_copy', pixels[:1]), ('decoded', valid_pixels(ids[0])[None])]:
                direct = torch.from_numpy(px)
                for name, x in [('divide', direct.float().div_(255).sub_(.5).div_(.5)),
                                ('pilot', transform(direct).sub_(.5).div_(.5))]:
                    seq = net.forward_features(x)
                    pools = {'avg': net.forward_head(seq), 'cls': seq[:, 0]}
                    for pool, y in pools.items():
                        expected = torch.from_numpy(historical[:1])
                        print(key, name, pool, 'max_error', (y - expected).abs().max().item(),
                              'norms', y.norm().item(), expected.norm().item())
            proj = net.patch_embed.proj
            original = proj.weight.detach().clone()
            expected = torch.from_numpy(historical[:1])

            def tf32(values, nearest):
                bits = values.contiguous().view(torch.int32)
                if nearest:
                    bits = bits + 4095 + ((bits >> 13) & 1)
                return (bits & -8192).view(torch.float32)

            x = transform(torch.from_numpy(pixels[:1])).sub_(.5).div_(.5)
            for nearest in (True, False):
                for round_weights, round_input in ((True, True), (True, False), (False, True)):
                    proj.weight.copy_(tf32(original, nearest) if round_weights else original)
                    handle = proj.register_forward_pre_hook(
                        lambda module, args: (tf32(args[0], nearest),)
                    ) if round_input else None
                    y = net(x)
                    if handle is not None:
                        handle.remove()
                    print('conv_tf32', nearest, round_weights, round_input,
                          'max_error', (y - expected).abs().max().item(),
                          'norms', y.norm().item(), expected.norm().item())
            print('cpu_smoke_max_error', check_cpu(net, pixels, historical))
        return
    if args.phase == 'precheck':
        _, historical, pixels, _ = sources(smoke=True)
        net, _ = build_cpu()
        with torch.inference_mode():
            cpu_error = check_cpu(net, pixels, historical)
            check_training_pixels(pixels)
            setup_cuda(net)
            result = audit_model(net, image_input(pixels), historical[:BATCH])
        print(json.dumps(dict(cpu_smoke_max_abs_error=cpu_error, **result)), flush=True)
        return
    if TOKENS.exists():
        raise FileExistsError(TOKENS)
    DEST.mkdir(parents=True, exist_ok=True)
    ids, historical, pixels, hashes = sources()
    disk = shutil.disk_usage(DEST).free
    ram = available_ram()
    if disk < len(ids) * PATCHES * WIDTH * 4 + GIB or ram < GIB:
        raise RuntimeError('Insufficient disk or system RAM for token extraction')
    net, modules = build_cpu()
    with torch.inference_mode():
        cpu_error = check_cpu(net, pixels, historical)
    check_training_pixels(pixels)
    setup_cuda(net)
    evidence = dict(source_hashes=hashes, code_hash=digest(Path(__file__)),
                    cpu_smoke_max_abs_error=cpu_error,
                    environment=dict(python=sys.executable, torch=torch.__version__,
                                     cuda=torch.version.cuda, modules=modules, batch=BATCH,
                                     gpu=torch.cuda.get_device_name(), threads=torch.get_num_threads(),
                                     matmul_tf32=False, cudnn_tf32=True))
    with torch.inference_mode():
        path = DEST / 'token_calibration.json'
        if args.phase == 'calibrate':
            result = dict(**evidence, disk_free_bytes=disk, ram_available_bytes=ram,
                          **calibrate(net, ids, historical, pixels))
            save_json(path, result)
        else:
            prior = json.loads(path.read_text(encoding='utf-8'))
            if (any(prior.get(key) != value for key, value in evidence.items())
                    or not 0 < prior['projected_seconds'] <= LIMIT
                    or prior['free_vram_min_bytes'] < GIB):
                raise ValueError('Calibration requirements failed')
            result = publish(net, ids, historical, pixels, evidence)
        print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
