"""Produce three separate Ye-Net experiments on BOSSbase and BOWS2.

This delegates to the existing reversible SciPy PROTOTYPE generator. Its WOW,
S-UNIWARD and HILL modes are NOT canonical research implementations.
"""
import argparse
from pathlib import Path

from generate_adaptive_scipy import generate, verify


METHODS = ('wow', 's_uniward', 'hill')


def build(boss_cover, bows_cover, output_root, bpp, seed, boss_limit=None, bows_limit=None):
    root = Path(output_root).expanduser().resolve()
    for source_name, cover_dir, limit in (
        ('BOSSbase', boss_cover, boss_limit),
        ('BOWS2', bows_cover, bows_limit),
    ):
        print(f'\n=== {source_name}: {METHODS}, bpp={bpp} ===', flush=True)
        generate(cover_dir, root / source_name, METHODS, bpp, seed,
                 limit=limit, disjoint=False)
    print('\nAll three Ye-Net datasets are ready (BOSSbase + BOWS2).', flush=True)


def check(output_root, seed):
    root = Path(output_root).expanduser().resolve()
    for source_name in ('BOSSbase', 'BOWS2'):
        print(f'\nChecking {source_name}', flush=True)
        verify(root / source_name, METHODS, seed)
    print('\nPASS: independent extraction verified in both sources.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--boss-cover', type=Path)
    parser.add_argument('--bows-cover', type=Path)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--bpp', type=float, default=0.4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--boss-limit', type=int)
    parser.add_argument('--bows-limit', type=int)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    if args.check_only:
        check(args.output_root, args.seed)
    else:
        if not args.boss_cover or not args.bows_cover:
            parser.error('--boss-cover and --bows-cover are required for generation')
        build(args.boss_cover, args.bows_cover, args.output_root, args.bpp,
              args.seed, args.boss_limit, args.bows_limit)
