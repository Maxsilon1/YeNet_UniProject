"""Reversible SciPy cost-guided *prototypes* (NOT reference HUGO/WOW/S-UNIWARD/HILL).

All named cost models below are approximations. Embedding uses block parity,
not the STC simulator of canonical steganography. Do not report these datasets
as genuine HUGO/WOW/S-UNIWARD/HILL in a reproducibility study.
"""
import argparse
import hashlib
import json
import math
import os
import zlib
from pathlib import Path

import numpy as np
from scipy import ndimage
from dataset_common import covers, read_image, write_image

METHODS = ('hugo', 'wow', 's_uniward', 'hill')
MAGIC = b'STG1'
HEADER = 12  # magic, payload length, CRC32

def costs(img, method):
    """Illustrative distortion approximations, not published reference costs."""
    x = img.astype(np.float64)
    eps = 1.0
    if method == 'hugo':
        r = [x - ndimage.shift(x, (dy, dx), order=0, mode='reflect')
             for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1))]
        c = sum(1 / (eps + ndimage.uniform_filter(np.abs(v), size=5)) for v in r)
    elif method == 'wow':
        kernels = [np.array([[-1, 2, -1]], dtype=float), np.array([[-1], [2], [-1]], dtype=float),
                   np.array([[-1, 0, 1], [0, 0, 0], [1, 0, -1]], dtype=float)]
        c = sum(1 / (eps + ndimage.uniform_filter(np.abs(ndimage.convolve(x, k, mode='reflect')), 5))
                for k in kernels)
    elif method == 's_uniward':
        kernels = [np.array([[1, -2, 1]], dtype=float), np.array([[1], [-2], [1]], dtype=float),
                   np.array([[1, 0, -1], [0, 0, 0], [-1, 0, 1]], dtype=float)]
        c = sum(ndimage.convolve(1 / (eps + np.abs(ndimage.convolve(x, k, mode='reflect'))),
                                 np.abs(k), mode='reflect') for k in kernels)
    elif method == 'hill':
        # Illustrative high-pass -> low-pass -> low-pass cost construction.
        # Not the original HILL reference cost implementation.
        highpass = np.array([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]], dtype=float)
        residual = np.abs(ndimage.convolve(x, highpass, mode='reflect'))
        local = ndimage.uniform_filter(residual, size=3, mode='reflect')
        c = ndimage.uniform_filter(1.0 / (eps + local), size=15, mode='reflect')
    else:
        raise ValueError(method)
    c[(img == 0) | (img == 255)] = np.inf
    return c.ravel()

def indices(shape, key):
    seed = int.from_bytes(hashlib.sha256(key.encode('utf-8')).digest()[:8], 'little')
    return np.random.default_rng(seed).permutation(int(np.prod(shape)))

def embed(cover, message, method, key, block_size=5):
    frame = MAGIC + len(message).to_bytes(4, 'big') + zlib.crc32(message).to_bytes(4, 'big') + message
    bits = np.unpackbits(np.frombuffer(frame, dtype=np.uint8))
    flat = cover.copy().ravel()
    order = indices(cover.shape, key)
    if len(bits) > len(order) // block_size:
        raise ValueError(f'Payload too large: {len(bits)} bits > {len(order) // block_size} capacity')
    weights = costs(cover, method)
    for n, bit in enumerate(bits):
        group = order[n * block_size:(n + 1) * block_size]
        if (sum(int(flat[j]) & 1 for j in group) & 1) == int(bit):
            continue
        valid = group[np.isfinite(weights[group])]
        if not valid.size:
            # A boundary pixel can always be moved inward without overflow.
            j = int(group[0])
        else:
            j = int(valid[np.argmin(weights[valid])])
        # Deterministic +/-1 change, preserving image range.
        value = int(flat[j])
        flat[j] = value + (1 if value < 255 else -1)
    return flat.reshape(cover.shape)

def extract(stego, key, block_size=5):
    flat = stego.ravel()
    order = indices(stego.shape, key)
    capacity = len(order) // block_size
    if capacity < HEADER * 8:
        raise ValueError('Image too small')
    def read_bits(count):
        b = np.fromiter((sum(int(flat[j]) & 1 for j in order[n * block_size:(n + 1) * block_size]) & 1
                         for n in range(count)), dtype=np.uint8, count=count)
        return np.packbits(b).tobytes()
    header = read_bits(HEADER * 8)
    if header[:4] != MAGIC:
        raise ValueError('Bad payload header')
    length = int.from_bytes(header[4:8], 'big')
    if (HEADER + length) * 8 > capacity:
        raise ValueError('Payload length exceeds image capacity')
    frame = read_bits((HEADER + length) * 8)
    payload = frame[HEADER:]
    if zlib.crc32(payload) != int.from_bytes(header[8:12], 'big'):
        raise ValueError('Payload CRC mismatch')
    return payload

def key_for(relative_name, method, seed):
    return f'{seed}:{method}:{relative_name}'


def save_manifest(path, rows):
    """Atomic checkpoint; interruption never leaves a truncated JSON manifest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(rows, indent=2), encoding='utf-8')
    os.replace(temporary, path)

def distribute_covers(files, methods, seed, limit=None, disjoint=False):
    """Stable assignment: increasing limit never reassigns earlier images."""
    if not disjoint:
        selected = files[:limit] if limit else files
        return {method: selected for method in methods}
    # Shuffle ALL covers, not just the first --limit, so --limit can grow safely.
    ordered = list(files)
    np.random.default_rng(seed).shuffle(ordered)
    selected = ordered[:limit] if limit else ordered
    return {method: selected[i::len(methods)] for i, method in enumerate(methods)}


def generate(cover_dir, output_dir, methods, bpp, seed, limit=None, disjoint=False):
    if not math.isfinite(bpp) or not 0 < bpp <= 1:
        raise ValueError('bpp must satisfy 0 < bpp <= 1')
    block_size = max(1, math.floor(1 / bpp + 1e-10))
    if limit is not None and limit <= 0:
        raise ValueError('--limit must be positive')
    if len(set(methods)) != len(methods):
        raise ValueError('Method names must be unique')
    root, files = covers(cover_dir)
    if limit is not None and limit > len(files):
        raise ValueError(f'--limit {limit} exceeds available covers: {len(files)}')
    allocation = 'disjoint' if disjoint else 'full'
    groups = distribute_covers(files, methods, seed, limit, disjoint)
    out = Path(output_dir).expanduser().resolve()
    if out == root or root in out.parents or out in root.parents:
        raise ValueError('Cover and output trees must be separate')
    # Preflight all methods before creating anything. Never mix allocation schemes.
    for method in methods:
        manifest_path = out / method / 'manifest.json'
        if manifest_path.exists():
            previous = json.loads(manifest_path.read_text(encoding='utf-8'))
            if any(row.get('allocation', 'full') != allocation for row in previous):
                raise ValueError(f'Existing {method} dataset uses a different allocation scheme; '
                                 'choose a new --output-dir')
        if disjoint:
            allowed = {str((out / method / src.relative_to(root).with_suffix('.bmp')).resolve())
                       for src in groups[method]}
            stray = [p for p in (out / method).rglob('*.bmp') if str(p.resolve()) not in allowed]
            if stray:
                raise ValueError(f'Existing {method} folder contains unassigned files: {stray[:3]}; '
                                 'choose a new --output-dir')
    for method in methods:
        method_files = groups[method]
        manifest_path = out / method / 'manifest.json'
        old_rows = json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.exists() else []
        existing = {}
        for row in old_rows:
            if row['cover'] in existing:
                raise ValueError(f'Duplicate cover in manifest: {row["cover"]}')
            existing[row['cover']] = row
        rows = []
        added = 0
        recovered = 0
        for index, src in enumerate(method_files, start=1):
            cover = read_image(src)
            relative = src.relative_to(root)
            # bpp includes 12-byte framing overhead, ensuring block capacity.
            # Round the framed bit count down to full bytes and to the actual block capacity.
            total_bytes = min(math.floor(cover.size * bpp / 8),
                              (cover.size // block_size) // 8)
            nbytes = total_bytes - HEADER
            if nbytes <= 0:
                raise ValueError(f'Image too small for header at {bpp} bpp: {src}')
            key = key_for(relative.as_posix(), method, seed)
            rngseed = int.from_bytes(hashlib.sha256((key + ':payload').encode()).digest()[:8], 'little')
            message = np.random.default_rng(rngseed).bytes(nbytes)
            dest = out / method / relative.with_suffix('.bmp')
            old = existing.get(relative.as_posix())
            if old:
                if (old.get('allocation', 'full') != allocation or
                        old.get('bpp_requested', 0.2) != bpp or
                        old.get('block_size', 5) != block_size or
                        old['stego'] != str(dest.relative_to(out))):
                    raise ValueError(f'Existing dataset parameters differ: {dest}')
            if dest.exists():
                stored = read_image(dest)
                if stored.shape != cover.shape or extract(stored, key, block_size) != message:
                    raise RuntimeError(f'Existing BMP does not match parameters: {dest}')
                changed = int(np.count_nonzero(cover != stored))
                if old and (old['payload_sha256'] != hashlib.sha256(message).hexdigest() or
                            old.get('changed_pixels') != changed):
                    raise RuntimeError(f'Existing manifest differs: {dest}')
                if not old:
                    recovered += 1
            else:
                if old:
                    raise FileNotFoundError(f'Manifest lists a missing BMP: {dest}')
                stego = embed(cover, message, method, key, block_size=block_size)
                write_image(dest, stego)
                if extract(read_image(dest), key, block_size=block_size) != message:
                    raise RuntimeError(f'Extract mismatch after writing: {dest}')
                changed = int(np.count_nonzero(cover != stego))
                added += 1
            rows.append({'cover': relative.as_posix(), 'stego': str(dest.relative_to(out)),
                         'payload_sha256': hashlib.sha256(message).hexdigest(), 'payload_bytes': nbytes,
                         'changed_pixels': changed,
                         'bpp_requested': bpp, 'block_size': block_size,
                         'allocation': allocation, 'extract_ok': True})
            if index % 100 == 0:
                save_manifest(manifest_path, rows)
                print(f'{method}: {index}/{len(method_files)} (new {added}, recovered {recovered})', flush=True)
        if set(existing) - {src.relative_to(root).as_posix() for src in method_files}:
            raise ValueError(f'Existing manifest contains images outside requested --limit for {method}')
        save_manifest(manifest_path, rows)
        print(f'{method}: total {len(rows)}, new {added}, recovered {recovered}, verified', flush=True)
    verify(out, methods, seed)

def verify(output_dir, methods, seed):
    out = Path(output_dir).resolve()
    checked = 0
    seen_disjoint = set()
    for method in methods:
        manifest = out / method / 'manifest.json'
        rows = json.loads(manifest.read_text(encoding='utf-8'))
        if not rows:
            raise ValueError(f'Empty manifest: {manifest}')
        for row in rows:
            if row.get('allocation') == 'disjoint':
                if row['cover'] in seen_disjoint:
                    raise RuntimeError(f'Disjoint cover appears in multiple methods: {row["cover"]}')
                seen_disjoint.add(row['cover'])
            image = out / row['stego']
            key = key_for(row['cover'], method, seed)
            actual = extract(read_image(image), key, block_size=row.get('block_size', 5))
            if hashlib.sha256(actual).hexdigest() != row['payload_sha256']:
                raise RuntimeError(f'Extract hash mismatch: {image}')
            checked += 1
        print(f'{method}: independent extract verified: {len(rows)}')
    print(f'PASS: verified all {checked} messages byte-for-byte (SHA-256)')

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cover-dir')
    p.add_argument('--output-dir', required=True)
    p.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    p.add_argument('--bpp', type=float, default=0.2)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--limit', type=int)
    p.add_argument('--disjoint', action='store_true',
                   help='Assign each cover to exactly one stego method; --limit is total covers')
    p.add_argument('--check-only', action='store_true')
    a = p.parse_args()
    if a.check_only:
        verify(a.output_dir, a.methods, a.seed)
    else:
        if not a.cover_dir:
            p.error('--cover-dir required')
        generate(a.cover_dir, a.output_dir, a.methods, a.bpp, a.seed, a.limit, a.disjoint)
