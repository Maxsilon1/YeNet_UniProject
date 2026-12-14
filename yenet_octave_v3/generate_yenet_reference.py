#!/usr/bin/env python3
"""Dataset infrastructure using research MATLAB sources via GNU Octave."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict, Counter
import hashlib
import importlib.metadata
import json
import math
import os
import fcntl
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image

METHODS = ('wow', 's_uniward', 'hill')
PAYLOADS = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5)
EXTS = {'.pgm', '.png', '.bmp', '.tif', '.tiff'}


def files(root: Path):
    paths = sorted((p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in EXTS),
                   key=lambda p: p.relative_to(root).as_posix())
    if not paths:
        raise ValueError(f'No lossless images in {root}')
    return paths


def read_gray(path: Path):
    with Image.open(path) as im:
        if im.mode == 'L':
            x = np.array(im)
        elif im.mode in ('RGB', 'P'):
            if im.mode == 'P' and 'transparency' in im.info:
                raise ValueError(f'Palette transparency not supported: {path}')
            rgb = np.array(im.convert('RGB') if im.mode == 'P' else im)
            if not (np.array_equal(rgb[:, :, 0], rgb[:, :, 1]) and
                    np.array_equal(rgb[:, :, 0], rgb[:, :, 2])):
                raise ValueError(f'Image is not true grayscale: {path}')
            x = rgb[:, :, 0].copy()
        else:
            raise ValueError(f'Expected native 8-bit grayscale or identical RGB, got {im.mode}: {path}')
    if x.dtype != np.uint8 or x.ndim != 2:
        raise ValueError(f'Expected uint8 single-channel: {path}')
    return x


def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def derive_seed(master, *parts):
    # Separate random stream for each source, method, and payload.
    raw = json.dumps([master, *parts], separators=(',', ':'), ensure_ascii=False).encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:4], 'little')


def preprocess(x, mode):
    if mode != 'prepared' or x.shape != (256, 256):
        raise ValueError(f'Expected prepared 256x256 image; got {x.shape}. Use prepare_covers_octave.py for 512x512 inputs.')
    return np.ascontiguousarray(x)


def save_gray(path, x):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.stem + '.tmp' + path.suffix)
    Image.fromarray(x).save(temp)
    if not np.array_equal(read_gray(temp), x):
        raise RuntimeError(f'Lossless write check failed: {path}')
    temp.replace(path)


def atomic_json(path, value):
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w', encoding='utf-8') as fp:
        json.dump(value, fp, indent=2, allow_nan=False)
        fp.flush()
        os.fsync(fp.fileno())
    temp.replace(path)


def checked_bpp(actual, target):
    actual = float(actual)
    if not math.isfinite(actual) or abs(actual-target) > target/1000:
        raise ValueError(f'Invalid entropy: actual={actual}, target={target}')
    return actual


def split_sources(boss, bows, seed, limit):
    if limit is None:
        if len(boss) != 10000 or (bows and len(bows) != 10000):
            raise ValueError('Paper protocol requires 10000 BOSSbase and, if used, 10000 BOWS2 images. '
                             'Use --limit only for a smoke test.')
    else:
        if not 10 <= limit <= len(boss):
            raise ValueError('--limit must be between 10 and available BOSS covers')
        if bows and limit > len(bows):
            raise ValueError('--limit exceeds available BOWS2 covers')
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(boss))
    if limit is not None:
        idx = idx[:limit]
    n = len(idx)
    n_train, n_val = n*4//10, n//10
    rows = [('boss', boss[int(i)], 'train' if j < n_train else
             'val' if j < n_train+n_val else 'test') for j, i in enumerate(idx)]
    if bows:
        bowidx = rng.permutation(len(bows))[:limit]
        rows += [('bows2', bows[int(i)], 'train') for i in bowidx]
    return rows


def group_duplicate_splits(plan, policy):
    """Keep exact pixel groups in one split, preserving BOSS quotas and BOWS train-only.

    Use the original seeded assignments where possible. Allocate duplicate groups
    first, then retain singleton assignments where capacity permits; move remaining
    singletons into unused slots. Fail closed if greedy packing cannot fit.
    """
    groups = defaultdict(list)
    for row in plan:
        groups[row['cover_sha256']].append(row)
    duplicates = [g for g in groups.values() if len(g) > 1]
    if duplicates and policy == 'reject':
        g = duplicates[0]
        raise ValueError(f'Duplicate preprocessed pixels: {g[0]["path"]} and {g[1]["path"]}; '
                         'verify source data or explicitly use --duplicate-policy group')
    original = {p['pair_id']: p['split'] for p in plan}
    splits = ('train', 'val', 'test')
    target = Counter(p['split'] for p in plan if p['source'] == 'boss')
    remaining = dict(target)
    if duplicates:
        # Cross-source groups must stay in train because BOWS2 is train-only.
        ordered = sorted(duplicates, key=lambda g: (
            not any(p['source'] == 'bows2' for p in g),
            -sum(p['source'] == 'boss' for p in g)))
        for group in ordered:
            n = sum(p['source'] == 'boss' for p in group)
            forced = any(p['source'] == 'bows2' for p in group)
            votes = Counter(p['split'] for p in group if p['source'] == 'boss')
            options = ['train'] if forced else sorted(splits, key=lambda k: -votes[k])
            chosen = next((k for k in options if remaining.get(k, 0) >= n), None)
            if chosen is None:
                raise ValueError('Cannot fit duplicate group into exact split quotas; no output written')
            for p in group:
                p['split'] = chosen
            remaining[chosen] = remaining.get(chosen, 0) - n
        deferred = []
        for group in groups.values():
            if len(group) != 1:
                continue
            p = group[0]
            if p['source'] == 'bows2':
                continue
            k = p['split']
            if remaining.get(k, 0) > 0:
                remaining[k] -= 1
            else:
                deferred.append(p)
        for p in deferred:
            k = next((k for k in splits if remaining.get(k, 0) > 0), None)
            if k is None:
                raise RuntimeError('No remaining split slot')
            p['split'] = k
            remaining[k] -= 1
    if Counter(p['split'] for p in plan if p['source'] == 'boss') != target:
        raise RuntimeError('BOSS split quotas changed')
    if any(p['split'] != 'train' for p in plan if p['source'] == 'bows2'):
        raise RuntimeError('BOWS2 must remain in train')
    if any(len({p['split'] for p in g}) != 1 for g in groups.values()):
        raise RuntimeError('Exact cover hash crosses split boundaries')
    report = dict(policy=policy, total_images=len(plan), unique_images=len(groups),
                  duplicate_groups=len(duplicates), extra_copies=len(plan)-len(groups),
                  moved_images=sum(p['split'] != original[p['pair_id']] for p in plan),
                  boss_split_counts=dict(target),
                  all_split_counts=dict(Counter(p['split'] for p in plan)),
                  groups=[dict(cover_sha256=g[0]['cover_sha256'], split=g[0]['split'],
                               images=[dict(source=p['source'], source_file=p['source_file'],
                                            original_split=original[p['pair_id']]) for p in g])
                          for g in duplicates])
    return report


def check_pair(x, y):
    if y.shape != x.shape or y.dtype != np.uint8:
        raise ValueError('Simulator must return an image with same shape and dtype uint8')
    delta = y.astype(np.int16) - x.astype(np.int16)
    if np.any(np.abs(delta) > 1):
        raise ValueError('Non-ternary modifications detected')
    plus, minus = int((delta == 1).sum()), int((delta == -1).sum())
    if not plus+minus:
        raise ValueError('Simulator returned unchanged image; investigate cover and payload')
    return plus, minus


def simulate(cl, x, method, alpha, seed):
    with tempfile.TemporaryDirectory() as tmp:
        inp, out = Path(tmp)/'cover.pgm', Path(tmp)/'stego.pgm'
        save_gray(inp, x)
        actual = checked_bpp(cl.reference_embed(str(inp), str(out), method, float(alpha), float(seed), nargout=1), alpha)
        y = read_gray(out)
    plus, minus = check_pair(x, y)
    return y, plus, minus, actual


def transforms(x):
    for k in range(4):
        r = np.rot90(x, k)
        yield f'r{k*90}', r
        yield f'r{k*90}_flip', np.fliplr(r)


def generate(a, cl):
    boss_root = Path(a.cover_dir).expanduser().resolve()
    bows_root = Path(a.bows_dir).expanduser().resolve() if a.bows_dir else None
    out = Path(a.output_dir).expanduser().resolve()
    for root in [boss_root] + ([bows_root] if bows_root else []):
        if out == root or root in out.parents or out in root.parents:
            raise ValueError('Input and output trees must not overlap')
    if bows_root and (bows_root == boss_root or boss_root in bows_root.parents or bows_root in boss_root.parents):
        raise ValueError('BOSS and BOWS2 roots must be separate')
    rows = split_sources(files(boss_root), files(bows_root) if bows_root else [], a.seed, a.limit)
    if a.augment and not bows_root:
        raise ValueError('Paper BOSS+BOWS2+AUG profile requires --bows-dir')
    # Validate all inputs and resolve exact duplicate groups BEFORE generating output.
    plan = []
    for source, path, split in rows:
        root = boss_root if source == 'boss' else bows_root
        rel = path.relative_to(root).as_posix()
        pair_id = source + '_' + hashlib.sha256(rel.encode()).hexdigest()[:20]
        raw = read_gray(path)
        x = preprocess(raw, a.preprocess)
        h = digest(x)
        plan.append(dict(source=source, source_file=rel, pair_id=pair_id, split=split,
                         raw_sha256=digest(raw), cover_sha256=h, path=path))
    ids = {p['pair_id'] for p in plan}
    if len(ids) != len(plan):
        raise ValueError('Duplicate pair IDs')
    duplicate_report = group_duplicate_splits(plan, a.duplicate_policy)
    print(f'Duplicate groups: {duplicate_report["duplicate_groups"]}; '
          f'moved images: {duplicate_report["moved_images"]}; '
          f'BOSS splits: {duplicate_report["boss_split_counts"]}', flush=True)
    # Freeze all source identities, algorithm files and run settings before writing pairs.
    plan_data = [{k:v for k,v in p.items() if k != 'path'} for p in plan]
    ref = Path(a.reference_dir).resolve()
    provenance = json.loads((ref/'provenance.json').read_text(encoding='utf-8'))
    for name in ('WOW','S_UNIWARD','HILL'):
        record = provenance['sources'][name]
        for path, key in [(ref/(name+'.m'), 'working_sha256'), (ref/'original'/(name+'.m'), 'original_sha256')]:
            if hashlib.sha256(path.read_bytes()).hexdigest() != record[key]:
                raise ValueError(f'Reference source hash mismatch: {path}')
    config = dict(protocol='Ye2017 reference reproduction Octave v3', seed=a.seed, methods=a.methods,
                  bpp=a.bpp, preprocess=a.preprocess, format=a.format,
                  augment_train=a.augment, smoke_limit=a.limit, duplicate_policy=a.duplicate_policy,
                  boss_root=str(boss_root), bows_root=str(bows_root) if bows_root else None,
                  octave=str(cl.version()), reference_provenance=provenance,
                  tool_sha256={name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in ('reference_embed.m','octave_worker.m','octave_backend.py')},
                  generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  numpy=np.__version__, pillow=importlib.metadata.version('Pillow'), python=sys.version)
    if not a.resume:
        out.mkdir(parents=True, exist_ok=False)
    elif not out.is_dir():
        raise FileNotFoundError(out)
    # Linux process lock: no concurrent writers to one dataset.
    with (out/'.generation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        generate_locked(a, cl, out, plan, plan_data, duplicate_report, config)


def generate_locked(a, cl, out, plan, plan_data, duplicate_report, config):
    if a.resume:
        saved = json.loads((out/'config.json').read_text(encoding='utf-8'))
        saved.pop('status', None)
        if saved != config or json.loads((out/'splits.json').read_text(encoding='utf-8')) != plan_data:
            raise ValueError('Resume configuration or input plan differs; choose a new output directory')
    else:
        atomic_json(out/'config.json', dict(config, status='incomplete'))
        atomic_json(out/'splits.json', plan_data)
        atomic_json(out/'duplicate_report.json', duplicate_report)
    checkpoints = out/'checkpoints'
    checkpoints.mkdir(exist_ok=True)
    atomic_json(out/'config.json', dict(config, status='incomplete'))
    conditions = [(m, alpha) for m in a.methods for alpha in a.bpp]
    used_seeds = set()
    fields = ['pair_id','source','source_file','split','method','bpp','actual_bpp','embedding_seed',
              'cover','stego','cover_sha256','stego_sha256','changed_pixels','plus1','minus1',
              'change_rate','transform']
    stats = {f'{m}/{alpha:g}': dict(pairs=0, plus1=0, minus1=0, pixels=0,
                                   max_payload_error=0., sum_payload_error=0.) for m, alpha in conditions}
    csv_temp = out/'pairs.csv.tmp'
    reused = 0
    with csv_temp.open('w', newline='', encoding='utf-8') as fp:
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        for index, p in enumerate(plan, 1):
            raw = read_gray(p['path'])
            x = preprocess(raw, a.preprocess)
            if digest(raw) != p['raw_sha256'] or digest(x) != p['cover_sha256']:
                raise RuntimeError(f'Input changed during generation: {p["path"]}')
            aug = a.augment and p['split'] == 'train'
            variants = list(transforms(x)) if aug else [('r0', x)]
            def relpath(folder, tag):
                suffix = '' if tag == 'r0' else '_' + tag
                return Path(folder) / p['split'] / (p['pair_id'] + suffix + '.' + a.format)
            def make_row(method, alpha, seed, actual, tag, xx, yy):
                plus, minus = check_pair(xx, yy)
                return dict(pair_id=p['pair_id'], source=p['source'], source_file=p['source_file'],
                            split=p['split'], method=method,bpp=alpha,actual_bpp=actual,embedding_seed=seed,
                            cover=relpath('cover',tag).as_posix(),
                            stego=relpath(f'stego/{method}/{alpha:g}bpp',tag).as_posix(),
                            cover_sha256=digest(xx),stego_sha256=digest(yy),changed_pixels=plus+minus,
                            plus1=plus,minus1=minus,change_rate=(plus+minus)/x.size,transform=tag)
            seeds = []
            for method, alpha in conditions:
                seed = derive_seed(a.seed, 'embedding', p['pair_id'], method, f'{alpha:g}')
                while seed in used_seeds:
                    seed = (seed + 1) % (2**32)
                used_seeds.add(seed)
                seeds.append(seed)
            checkpoint = checkpoints/(p['pair_id']+'.json')
            stored = json.loads(checkpoint.read_text(encoding='utf-8')) if checkpoint.exists() else None
            records = []
            if stored is not None:
                if len(stored) != len(conditions)*len(variants):
                    raise ValueError(f'Incomplete checkpoint: {checkpoint}')
                for tag, xx in variants:
                    if not np.array_equal(read_gray(out/relpath('cover',tag)), xx):
                        raise ValueError(f'Cover mismatch: {p["source_file"]}')
                for ci, ((method, alpha), seed) in enumerate(zip(conditions, seeds)):
                    ys = []
                    for vi, (tag, xx) in enumerate(variants):
                        old = stored[ci*len(variants)+vi]
                        actual = checked_bpp(old['actual_bpp'], alpha)
                        yy = read_gray(out/relpath(f'stego/{method}/{alpha:g}bpp',tag))
                        row = make_row(method,alpha,seed,actual,tag,xx,yy)
                        if row != old:
                            raise ValueError(f'Checkpoint/file mismatch: {p["source_file"]} {method} {alpha} {tag}')
                        records.append(row)
                        ys.append(yy)
                    if aug and any(not np.array_equal(yy, expected) for yy, (_, expected) in zip(ys, transforms(ys[0]))):
                        raise ValueError('Stego augmentation mismatch in checkpoint')
                reused += 1
            else:
                for tag, xx in variants:
                    save_gray(out / relpath('cover', tag), xx)
                for (method, alpha), seed in zip(conditions, seeds):
                    try:
                        y, plus, minus, actual = simulate(cl, x, method, alpha, seed)
                    except Exception as e:
                        raise RuntimeError(f'Source {p["source_file"]}, method {method}, bpp {alpha}, seed {seed}') from e
                    ys = list(transforms(y)) if aug else [('r0', y)]
                    for (tag, xx), (ytag, yy) in zip(variants, ys, strict=True):
                        if tag != ytag or check_pair(xx, yy) != (plus, minus):
                            raise RuntimeError('Pair augmentation mismatch')
                        save_gray(out/relpath(f'stego/{method}/{alpha:g}bpp',tag), yy)
                        records.append(make_row(method,alpha,seed,actual,tag,xx,yy))
                atomic_json(checkpoint, records)
            writer.writerows(records)
            for row in records:
                if row['transform'] != 'r0':
                    continue
                stat = stats[f'{row["method"]}/{row["bpp"]:g}']
                stat['pairs'] += 1
                stat['plus1'] += row['plus1']
                stat['minus1'] += row['minus1']
                stat['pixels'] += x.size
                error = abs(row['actual_bpp']-row['bpp'])
                stat['max_payload_error'] = max(stat['max_payload_error'], error)
                stat['sum_payload_error'] += error
            if index % 100 == 0 or index == len(plan):
                fp.flush()
                print(f'{index}/{len(plan)} source images complete (reused {reused})', flush=True)
    # Only publish the final manifest after every source has passed verification.
    csv_temp.replace(out/'pairs.csv')
    for key, s in stats.items():
        changes = s['plus1'] + s['minus1']
        s['change_rate'] = changes / s['pixels']
        s['plus_fraction'] = s['plus1'] / changes
        s['mean_payload_error'] = s.pop('sum_payload_error') / s['pairs']
        if not 0.45 <= s['plus_fraction'] <= 0.55:
            print(f'WARNING: investigate directional imbalance for {key}: {s["plus_fraction"]:.4f}')
    atomic_json(out/'statistics.json', stats)
    atomic_json(out/'config.json', dict(config, status='complete'))
    print(f'Complete: {out}')


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cover-dir', required=True, help='BOSSbase 1.01, original covers')
    p.add_argument('--bows-dir', help='Optional BOWS2 (training only)')
    p.add_argument('--output-dir', required=True, help='New directory, or existing v3 directory with --resume')
    p.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    p.add_argument('--bpp', nargs='+', type=float, default=[0.2], help='Separate datasets per payload')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--preprocess', choices=['prepared'], default='prepared',
                   help='prepared: externally processed 256x256 covers, e.g. Octave imresize')
    p.add_argument('--augment', action='store_true', help='8 paired D4 transforms on train only')
    p.add_argument('--format', choices=['bmp','pgm','png'], default='bmp')
    p.add_argument('--limit', type=int, help='Smoke test: number per source; NOT paper protocol')
    p.add_argument('--duplicate-policy', choices=['reject', 'group'], default='reject',
                   help='group: keep identical preprocessed covers in one split, preserving quotas')
    p.add_argument('--reference-dir', default='reference_octave_checked')
    p.add_argument('--resume', action='store_true', help='Verify and reuse complete source checkpoints')
    p.add_argument('--octave-bin', help='Optional path to octave-cli')
    p.add_argument('--octave-timeout', type=float, default=180, help='Maximum seconds per Octave response')
    a = p.parse_args()
    if not math.isfinite(a.octave_timeout) or a.octave_timeout <= 0:
        p.error('Positive finite --octave-timeout required')
    if a.seed < 0 or len(set(a.methods)) != len(a.methods) or len(set(a.bpp)) != len(a.bpp):
        p.error('Nonnegative seed and unique methods/payloads required')
    if any(not math.isfinite(v) or not 0 < v <= 1 for v in a.bpp):
        p.error('Payload must satisfy 0 < bpp <= 1')
    if any(v not in PAYLOADS for v in a.bpp):
        print('NOTE: requested payload is outside the paper resampled/cropped comparison table')
    return a


def main():
    a = parse_args()
    from octave_backend import OctaveEngine
    with OctaveEngine(a.reference_dir, a.octave_bin, a.octave_timeout) as engine:
        print(engine.version(), flush=True)
        generate(a, engine)

if __name__ == '__main__':
    main()
