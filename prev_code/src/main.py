"""YeNet training on paired BOWS2 cover/stego BMP/PGM images.

Supports: archives (.zip), extracted folders, optional generator manifest.csv.
Cover images must be supplied separately (original BOWS2 cover archive or directory).
"""
import argparse
import csv
import io
import json
import random
import time
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

from YeNet import YeNet

EXTS = {'.bmp', '.pgm', '.png', '.tif', '.tiff'}


def get_args():
    base = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description='Train YeNet cover vs stego')
    p.add_argument('--dataset-dir', type=Path, default=base / 'datasets')
    p.add_argument('--stego', type=Path, default=None, help='Stego zip/folder; otherwise discover inside datasets')
    p.add_argument('--cover', type=Path, default=None, help='Original cover zip/folder; otherwise discover inside datasets')
    p.add_argument('--manifest', type=Path, default=None, help='Generator CSV; autodetected if found')
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--batch-size', type=int, default=4, help='GTX 1060 6 GB: start at 4, reduce to 2 for OOM')
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--train-ratio', type=float, default=0.8, help='Original experiment: 80%% train, 20%% validation')
    p.add_argument('--max-pairs', type=int, default=10000, help='All 10000 cover/stego pairs (20000 total images)')
    p.add_argument('--split-policy', choices=['reference', 'generator'], default='reference', help='reference: seeded 80/20; generator: use explicit train/val in manifest/ZIP')
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--seed', type=int, default=314)
    p.add_argument('--val-every', type=int, default=1)
    p.add_argument('--output-dir', type=Path, default=base / 'checkpoints')
    p.add_argument('--resume', type=Path, default=None)
    p.add_argument('--dry-run', action='store_true', help='Inspect index and check forward pass; no training')
    p.add_argument('--require-pairs', type=int, default=10000, help='Fail if the number of matched pairs differs')
    return p.parse_args()


class ImageSource:
    def __init__(self, path):
        self.path = Path(path)
        self.is_zip = self.path.is_file() and self.path.suffix.lower() == '.zip'
        if not self.is_zip and not self.path.is_dir():
            raise ValueError(f'Expected image zip or directory: {self.path}')
        if self.is_zip:
            with zipfile.ZipFile(self.path) as z:
                names = [n for n in z.namelist() if Path(n).suffix.lower() in EXTS and not n.startswith('__MACOSX/')]
        else:
            names = [str(p.relative_to(self.path)).replace('\\', '/') for p in self.path.rglob('*') if p.is_file() and p.suffix.lower() in EXTS]
        self.names = sorted(names)
        self.name_set = set(self.names)
        # BOWS2 usually has unique original stems. Fail rather than silently choose a wrong matching cover.
        self.by_stem = {}
        for name in self.names:
            stem = Path(name).stem.lower()
            self.by_stem.setdefault(stem, []).append(name)
        if not names:
            raise ValueError(f'No images in {path}')
        ambiguous = {k: v for k, v in self.by_stem.items() if len(v) > 1}
        if ambiguous:
            example = next(iter(ambiguous.items()))
            raise ValueError(f'Duplicate image stems in {self.path}: {example}')
        print(f'[DATA] {self.path}: {len(names)} images')

    def resolve(self, name):
        name = str(name).replace('\\', '/')
        if name in self.name_set:
            return name
        # Match original BOWS2 name, independent of extension and directory location.
        matches = self.by_stem.get(Path(name).stem.lower(), [])
        if len(matches) != 1:
            raise ValueError(f'Cannot uniquely match {name!r} in {self.path}: matches={len(matches)}')
        return matches[0]

    def load(self, name):
        if self.is_zip:
            # Each worker uses its own handle; avoid sharing ZipFile across fork/spawn.
            with zipfile.ZipFile(self.path) as z:
                raw = z.read(name)
            img = Image.open(io.BytesIO(raw))
        else:
            img = Image.open(self.path / name)
        with img:
            if img.size != (256, 256):
                raise ValueError(f'Expected 256x256, got {img.size}: {name}')
            arr = np.array(img.convert('L'), dtype=np.float32, copy=True)
        return torch.from_numpy(arr).unsqueeze(0)


def discover_file(folder, explicit, patterns, descriptor):
    if explicit:
        return explicit.resolve()
    found = []
    for pat in patterns:
        found.extend(folder.glob(pat))
    found = sorted(set(p.resolve() for p in found if p.exists()))
    if len(found) != 1:
        raise ValueError(f'Cannot auto-select {descriptor}. Found {len(found)} candidates: {found}. Pass explicit --{descriptor}.')
    return found[0]


def read_manifest(path, stego):
    if path is None:
        return None
    rows = []
    with open(path, newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            if row.get('status', 'ok').lower() not in ('ok', 'success', ''):
                continue
            output = row.get('output_name') or row.get('stego_name')
            cover = row.get('cover_name') or row.get('source_name')
            if not output or not cover:
                raise ValueError('Manifest needs output_name and cover_name columns.')
            split = (row.get('split') or '').strip().lower()
            if split not in ('train', 'val', 'validation'):
                raise ValueError(f'Invalid manifest split: {split!r}; expected train/val')
            rows.append((stego.resolve(output), cover, 'val' if split == 'validation' else split))
    if not rows:
        raise ValueError('Manifest has no successful records')
    return rows


def build_pairs(stego, cover, manifest, ratio, seed, max_pairs=5000, split_policy="reference"):
    data = read_manifest(manifest, stego)
    if data is None:
        # If ZIP entries already have train/ and val/ prefixes, preserve split.
        paths = stego.names
        split_known = all(name.split('/')[0].lower() in ('train', 'val') for name in paths)
        data = [(name, name, name.split('/')[0].lower() if split_known else None) for name in paths]
    pair_rows = []
    cover_seen = set()
    for s_name, c_name, split in data:
        c_resolved = cover.resolve(c_name)
        # Require unique base carrier, avoiding train/val leakage.
        if c_resolved in cover_seen:
            raise ValueError(f'Original cover reused by multiple stego samples: {c_resolved}')
        cover_seen.add(c_resolved)
        pair_rows.append([s_name, c_resolved, split])
    # Reference mode emulates the original script's 1..5000 selection and
    # np.random.seed(314), but splits whole cover/stego pairs (no data leakage).
    if split_policy == 'reference':
        def order_key(row):
            stem = Path(row[1]).stem
            return (0, int(stem)) if stem.isdecimal() else (1, stem.lower())
        pair_rows.sort(key=order_key)
        if max_pairs is not None and max_pairs > 0:
            if len(pair_rows) < max_pairs:
                raise ValueError(f'Need {max_pairs} pairs, found only {len(pair_rows)}')
            pair_rows = pair_rows[:max_pairs]
        rng = np.random.RandomState(seed)
        indices = rng.permutation(len(pair_rows))
        val_n = len(pair_rows) - int(round(len(pair_rows) * ratio))
        val_ids = set(indices[:val_n])
        for i, row in enumerate(pair_rows):
            row[2] = 'val' if i in val_ids else 'train'
        return pair_rows
    split_states = {row[2] for row in pair_rows}
    if split_states == {None}:
        rng = random.Random(seed)
        indices = list(range(len(pair_rows)))
        rng.shuffle(indices)
        train_n = int(round(len(indices) * ratio))
        train_ids = set(indices[:train_n])
        for i, row in enumerate(pair_rows):
            row[2] = 'train' if i in train_ids else 'val'
    elif not split_states.issubset({'train', 'val'}):
        raise ValueError('Mixed explicit / missing split labels; pass complete manifest')
    if not any(r[2] == 'train' for r in pair_rows) or not any(r[2] == 'val' for r in pair_rows):
        raise ValueError('Need both train and val pairs')
    return pair_rows


class PairedDataset(Dataset):
    def __init__(self, rows, cover, stego):
        self.rows = rows
        self.cover = cover
        self.stego = stego

    def __len__(self):
        return 2 * len(self.rows)

    def __getitem__(self, idx):
        pair_idx, label = divmod(idx, 2)
        name = self.rows[pair_idx][1] if label == 0 else self.rows[pair_idx][0]
        src = self.cover if label == 0 else self.stego
        return src.load(name), label


def evaluate(model, loader, criterion, device):
    model.eval()
    total, correct, loss_sum = 0, 0, 0.0
    with torch.inference_mode():
        for images, labels in loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            logits = model(images)
            loss_sum += criterion(logits, labels).item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)
    return loss_sum / total, 100 * correct / total


def main():
    args = get_args()
    if not 0 < args.train_ratio < 1:
        raise ValueError('--train-ratio must be in (0,1)')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    base = args.dataset_dir.resolve()
    stego_path = discover_file(base, args.stego, ['BOWS2_stego_10000/', 'BOWS2_stego_10000.zip', '*stego*.zip'], 'stego')
    cover_path = discover_file(base, args.cover, ['BOWS2_cover_images/BOWS2_cover_images/', 'BOWS2_cover_images/', 'BOWS2_cover_images.zip', '*cover*.zip'], 'cover')
    manifest = args.manifest
    # In reference mode the stego filenames already contain matching cover IDs.
    # Do not automatically import an old generator split or CSV with incompatible columns.
    if manifest is None and args.split_policy == 'generator':
        candidates = list(base.glob('*manifest*.csv'))
        if len(candidates) == 1:
            manifest = candidates[0]
    stego = ImageSource(stego_path)
    cover = ImageSource(cover_path)
    rows = build_pairs(stego, cover, manifest, args.train_ratio, args.seed, args.max_pairs, args.split_policy)
    if len(rows) != args.require_pairs:
        raise ValueError(f'Expected {args.require_pairs} matched cover/stego pairs, got {len(rows)}. Check source folders and generation output.')
    print(f'[CONFIG] seed={args.seed}; split_policy={args.split_policy}; train_ratio={args.train_ratio}; pairs={len(rows)}')
    train_rows = [r for r in rows if r[2] == 'train']
    val_rows = [r for r in rows if r[2] == 'val']
    print(f'[SPLIT] pairs: train={len(train_rows)}, val={len(val_rows)}; samples (cover+stego): train={len(train_rows)*2}, val={len(val_rows)*2}')
    # A paired cover/stego split prevents the same source image from leaking between subsets.
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'[DEVICE] {device}' + (f' / {torch.cuda.get_device_name(0)}' if device.type == 'cuda' else ''))
    model = YeNet(kernel_path=Path(__file__).with_name('SRM_Kernels.npy'), trainable=True).to(device)
    if args.dry_run:
        for ds in [PairedDataset(train_rows, cover, stego), PairedDataset(val_rows, cover, stego)]:
            x, y = ds[0]
            with torch.inference_mode():
                out = model(x.unsqueeze(0).to(device))
            print(f'[CHECK] image={tuple(x.shape)}, label={y}, output={tuple(out.shape)}')
        print('[OK] Dry run complete; no training started')
        return
    if device.type != 'cuda':
        print('[WARNING] CUDA is unavailable; training on CPU will be much slower')
    pin = device.type == 'cuda'
    train_loader = DataLoader(PairedDataset(train_rows, cover, stego), batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=pin)
    val_loader = DataLoader(PairedDataset(val_rows, cover, stego), batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=pin)
    criterion = nn.CrossEntropyLoss()
    srm, other = [], []
    for name, p in model.named_parameters():
        (srm if name == 'sequential.0.weight' else other).append(p)
    optimizer = torch.optim.AdamW([{'params': srm, 'lr': args.lr * 0.05}, {'params': other, 'lr': args.lr}], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    start_epoch, best_acc = 0, -1.0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        if 'scheduler_state_dict' in ckpt:
            scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        start_epoch = ckpt['epoch']
        best_acc = ckpt.get('best_val_acc', -1.0)
        print(f'[RESUME] epoch={start_epoch}, best={best_acc:.2f}%')
    history = []
    for epoch in range(start_epoch, args.epochs):
        epoch_started = time.perf_counter()
        model.train()
        correct, total, total_loss = 0, 0, 0.0
        for images, labels in train_loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)
        scheduler.step()
        stats = {'epoch': epoch + 1, 'train_loss': total_loss / total, 'train_acc': 100 * correct / total}
        if (epoch + 1) % args.val_every == 0 or epoch + 1 == args.epochs:
            stats['val_loss'], stats['val_acc'] = evaluate(model, val_loader, criterion, device)
            if stats['val_acc'] > best_acc:
                best_acc = stats['val_acc']
                torch.save(model.state_dict(), args.output_dir / 'best_yenet.pth')
        stats['epoch_seconds'] = round(time.perf_counter() - epoch_started, 2)
        history.append(stats)
        print('[EPOCH] ' + ' '.join(f'{k}={v:.4f}' if isinstance(v, float) else f'{k}={v}' for k, v in stats.items()), flush=True)
        torch.save({'epoch': epoch + 1, 'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(), 'scheduler_state_dict': scheduler.state_dict(), 'best_val_acc': best_acc}, args.output_dir / 'last_checkpoint.pth')
        (args.output_dir / 'history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
