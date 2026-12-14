"""Audit the current Ye-Net BOSS/BOWS split without training or loading weights."""
import argparse
import hashlib
import json
from collections import defaultdict, Counter
from pathlib import Path

import numpy as np
from PIL import Image
from arguments_boss_bows import make_dataset_splits


def get_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--boss-cover', type=Path, required=True)
    p.add_argument('--boss-stego-paths', type=Path, nargs='+', required=True)
    p.add_argument('--bows-cover', type=Path, required=True)
    p.add_argument('--bows-stego-paths', type=Path, nargs='+', required=True)
    p.add_argument('--bows-mode', choices=['full', 'disjoint'], default='full')
    p.add_argument('--boss-size', type=int, default=10000)
    p.add_argument('--seed', type=int, default=314)
    p.add_argument('--checkpoint', type=Path, help='Optional OWN trusted full checkpoint; loads pickle')
    p.add_argument('--output', type=Path, default=Path('data_leakage_report.json'))
    return p.parse_args()


def fingerprint(path):
    with Image.open(path) as im:
        a = np.asarray(im.convert('L'), dtype=np.uint8)[:256, :256]
    if a.shape != (256, 256):
        raise ValueError(f'Unexpected input shape {a.shape}: {path}')
    def digest(x):
        return hashlib.sha256(x.tobytes()).hexdigest()
    exact = digest(a)
    # Detect identical crops under 90-degree rotations and reflections.
    canonical = min(digest(x) for k in range(4)
                    for x in (np.rot90(a, k), np.fliplr(np.rot90(a, k))))
    return exact, canonical


def index_split(name, files, labels, cache):
    indexes = {k: defaultdict(list) for k in ('path', 'pixels', 'rotation_flip', 'cover_rotation_flip')}
    for i, (file, label) in enumerate(zip(files, labels), 1):
        path = str(Path(file).resolve())
        label = int(label)
        if label not in (0, 1):
            raise ValueError(f'Unexpected label: {label}')
        if path not in cache:
            cache[path] = fingerprint(path)
        exact, canonical = cache[path]
        record = (path, label)
        for kind, key in [('path', path), ('pixels', exact), ('rotation_flip', canonical)]:
            indexes[kind][key].append(record)
        if label == 0:
            indexes['cover_rotation_flip'][canonical].append(record)
        if i % 2000 == 0 or i == len(files):
            print(f'{name}: {i}/{len(files)}', flush=True)
    counts = Counter(map(int, labels))
    conflicts = []
    for key, records in indexes['pixels'].items():
        if len({r[1] for r in records}) > 1:
            conflicts.append({'hash': key, 'files': sorted(set(records))})
    return indexes, {'total': len(files), 'cover': counts[0], 'stego': counts[1],
                     'unique_paths': len(indexes['path']), 'unique_pixel_hashes': len(indexes['pixels']),
                     'conflicting_label_hashes': len(conflicts), 'label_conflict_examples': conflicts[:20]}


def compare(a, b):
    result = {}
    for kind in a:
        shared = sorted(a[kind].keys() & b[kind].keys())
        result[kind] = {'shared_keys': len(shared),
                        'examples_in_first': sum(len(a[kind][h]) for h in shared),
                        'examples_in_second': sum(len(b[kind][h]) for h in shared),
                        'matches': [{'key': h, 'first': sorted(set(a[kind][h])),
                                     'second': sorted(set(b[kind][h]))} for h in shared]}
    return result


def check_config(args):
    if args.checkpoint is None:
        return {'status': 'not_checked'}
    import torch
    # Only use with checkpoints created by yourself or another trusted source.
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    config = ckpt.get('config')
    if not isinstance(config, dict):
        return {'status': 'missing_config'}
    expected = {k: getattr(args, k) for k in ('seed', 'boss_size', 'bows_mode')}
    for k in ('boss_cover', 'bows_cover'):
        expected[k] = str(getattr(args, k).resolve())
    for k in ('boss_stego_paths', 'bows_stego_paths'):
        expected[k] = [str(p.resolve()) for p in getattr(args, k)]
    differences = {k: {'checkpoint': config.get(k), 'current': v}
                   for k, v in expected.items() if config.get(k) != v}
    return {'status': 'mismatch' if differences else 'match', 'epoch': ckpt.get('epoch'),
            'differences': differences}


def main():
    args = get_args()
    config = check_config(args)
    print('Checkpoint config:', config, flush=True)
    splits = make_dataset_splits(args)
    names = ('train', 'validation', 'test')
    cache, indexes, stats = {}, {}, {}
    for name, (files, labels) in zip(names, splits):
        indexes[name], stats[name] = index_split(name, files, labels, cache)
        print(name, {k: v for k, v in stats[name].items() if k != 'label_conflict_examples'})
    comparisons = {}
    for first, second in [('train', 'test'), ('train', 'validation'), ('validation', 'test')]:
        name = f'{first}/{second}'
        comparisons[name] = compare(indexes[first], indexes[second])
        print(f'\n{name}:')
        for kind, result in comparisons[name].items():
            print(f'  {kind}: {result["shared_keys"]} shared keys')
            for match in result['matches'][:2]:
                print(f'    {match["first"][0]} <-> {match["second"][0]}')
    overlap = any(r['shared_keys'] for c in comparisons.values() for r in c.values())
    conflicts = any(s['conflicting_label_hashes'] for s in stats.values())
    report = {'checkpoint_config': config, 'splits': stats, 'comparisons': comparisons,
              'overlap_detected': overlap, 'label_conflicts_detected': conflicts,
              'limitations': ['Current reconstructed split only; historical split requires saved manifest.',
                              'Exact pixels and rotations/reflections of the same crop only; not arbitrary near duplicates.',
                              'No evaluation of generator artifacts or model accuracy.']}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'\nReport: {args.output.resolve()}')
    print('Overlap:', 'DETECTED' if overlap else 'NOT DETECTED by these checks')
    print('Label conflicts:', 'DETECTED' if conflicts else 'NOT DETECTED')
    if config['status'] != 'match':
        print('Historical training configuration not verified or differs.')
    return 1 if overlap or conflicts or config['status'] == 'mismatch' else 0


if __name__ == '__main__':
    raise SystemExit(main())
