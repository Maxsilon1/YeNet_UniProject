"""YeNet: all BOWS2 in train, half BOSSbase reserved for independent test.
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import json
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as opt
from torch.optim import lr_scheduler as lr
from torch.utils.data import DataLoader, Dataset

import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path

from YeNet import YeNet


IMAGE_EXTENSIONS = {".bmp", ".pgm", ".png", ".tif", ".tiff"}


class StegoDataset(Dataset):
    def __init__(self, file_paths, labels):
        self.file_paths = file_paths
        self.labels = labels

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        with Image.open(self.file_paths[idx]) as img:
            image = np.array(img.convert("L"), dtype=np.float32)

        image = image[:256, :256]

        image_tensor = torch.from_numpy(image).unsqueeze(0)
        label_tensor = torch.tensor(int(self.labels[idx]), dtype=torch.long)

        return image_tensor, label_tensor


def get_args():
    BASE_DIR = Path(__file__).resolve().parent
    DATASET_DIR = (BASE_DIR / "../datasets/").resolve()

    parser = argparse.ArgumentParser(description="Train YeNet cover vs stego")

    # Пути. Можно передать как обычную папку, так и папку с вложенными подпапками.
    parser.add_argument("--boss-cover", type=Path, required=True)
    parser.add_argument("--boss-stego-paths", nargs="+", type=Path, required=True)
    parser.add_argument("--bows-cover", type=Path, required=True)
    parser.add_argument("--bows-stego-paths", nargs="+", type=Path, required=True)
    parser.add_argument("--bows-mode", choices=("disjoint", "full"), default="disjoint")

    # Основные параметры обучения.
    parser.add_argument("--boss-size", type=int, default=10000,
                        help="Number of BOSS cover identities; 10000 gives 4000/1000/5000")
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=314)
    parser.add_argument("--workers", type=int, default=0)

    # Параметры optimizer/scheduler. Значения совпадают с main.py.
    parser.add_argument("--srm-lr", type=float, default=1e-5)
    parser.add_argument("--no-decay-lr", type=float, default=1e-4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--eta-min", type=float, default=1e-6)

    parser.add_argument("--accumulation_steps", type=int,default=4)
    parser.add_argument("--val-every", type=int, default=4)
    parser.add_argument("--save-dir", type=Path, default=BASE_DIR / "checkpoints")
    parser.add_argument("--resume", type=Path, default=None,
                        help="Continue from a full checkpoint, e.g. last_checkpoint.pth")
    parser.add_argument("--save-every", type=int, default=10,
                        help="Additionally archive a full checkpoint every N epochs; 0 disables archives")

    return parser.parse_args()


def find_images(folder):
    """Находит изображения и в обычной папке, и во вложенной структуре."""
    folder = Path(folder).expanduser().resolve()

    if not folder.exists():
        raise FileNotFoundError(f"Папка не найдена: {folder}")
    if not folder.is_dir():
        raise ValueError(f"Ожидалась папка с изображениями: {folder}")

    files = [
        path for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]

    if not files:
        raise FileNotFoundError(f"В папке нет изображений: {folder}")

    return files


def index_by_stem(folder):
    result = {}
    for path in find_images(folder):
        stem = path.stem.casefold()
        if stem in result:
            raise ValueError(f"Duplicate filename stem '{stem}' in {folder}")
        result[stem] = path
    return result


def build_image_pairs(cover_path, stego_paths, dataset_size):
    """Return aligned cover list and a list of per-method stego lists."""
    if not stego_paths:
        raise ValueError("At least one stego path is required")
    cover = index_by_stem(cover_path)
    methods = [index_by_stem(path) for path in stego_paths]
    common = set(cover)
    for method in methods:
        common.intersection_update(method)

    def stem_sort_key(stem):
        return (0, int(stem)) if stem.isdigit() else (1, stem)

    common = sorted(common, key=stem_sort_key)
    if dataset_size <= 0:
        dataset_size = len(common)
    if len(common) < dataset_size:
        raise ValueError(f"Requested {dataset_size} cover identities, only {len(common)} "
                         "are present in every stego folder")
    common = common[:dataset_size]
    return ([str(cover[s]) for s in common],
            [[str(method[s]) for s in common] for method in methods])


def build_grouped_samples(cover_files, stego_groups, validation_split, seed):
    """Repeat each cover once per method to maintain 1:1 class balance.

    All variants of a given cover stay together in the same split.
    """
    n = len(cover_files)
    if n < 2:
        raise ValueError("At least two cover identities are needed")
    pair_indices = np.random.default_rng(seed).permutation(n)
    n_val = max(1, min(n - 1, int(n * validation_split)))
    val_pairs, train_pairs = pair_indices[:n_val], pair_indices[n_val:]

    def samples(indices):
        paths, labels = [], []
        for idx in indices:
            for group in stego_groups:
                paths.extend((cover_files[idx], group[idx]))
                labels.extend((0, 1))
        return np.asarray(paths), np.asarray(labels, dtype=np.int64)

    return samples(train_pairs), samples(val_pairs)


def pair_samples(cover, stego_groups, selected_indices):
    """One cover is repeated per available stego variant, keeping 50:50 labels."""
    paths, labels = [], []
    for i in selected_indices:
        for group in stego_groups:
            if group[i] is not None:
                paths.extend((cover[i], group[i]))
                labels.extend((0, 1))
    return paths, labels


def load_bows_pairs(cover_path, stego_paths, mode):
    cover = index_by_stem(cover_path)
    methods = [index_by_stem(path) for path in stego_paths]
    stems = sorted(cover)
    covers_list, stego_groups = [], [[] for _ in methods]
    for stem in stems:
        present = [stem in method for method in methods]
        if mode == 'disjoint' and sum(present) != 1:
            raise ValueError(f'BOWS2 {stem}: expected exactly one stego method, got {sum(present)}')
        if mode == 'full' and not all(present):
            raise ValueError(f'BOWS2 {stem}: missing stego method')
        covers_list.append(str(cover[stem]))
        for group, method in zip(stego_groups, methods):
            group.append(str(method[stem]) if stem in method else None)
    # Reject stego images without matching covers.
    for method in methods:
        if set(method) - set(cover):
            raise ValueError('BOWS2 stego contains unmatched cover names')
    return covers_list, stego_groups


def make_dataset_splits(args):
    boss_cover, boss_stego = build_image_pairs(args.boss_cover, args.boss_stego_paths, args.boss_size)
    bows_cover, bows_stego = load_bows_pairs(args.bows_cover, args.bows_stego_paths, args.bows_mode)
    if len(args.boss_stego_paths) != len(args.bows_stego_paths):
        raise ValueError('BOSS and BOWS must specify the same methods in the same order')
    if len(boss_cover) < 10:
        raise ValueError('BOSS sample too small for 40/10/50 split')
    order = np.random.default_rng(args.seed).permutation(len(boss_cover))
    test_count = len(boss_cover) // 2
    val_count = len(boss_cover) // 10
    test_ids = order[:test_count]
    val_ids = order[test_count:test_count + val_count]
    train_ids = order[test_count + val_count:]
    train_paths, train_labels = pair_samples(boss_cover, boss_stego, train_ids)
    bows_paths, bows_labels = pair_samples(bows_cover, bows_stego, range(len(bows_cover)))
    train_paths.extend(bows_paths)
    train_labels.extend(bows_labels)
    val_paths, val_labels = pair_samples(boss_cover, boss_stego, val_ids)
    test_paths, test_labels = pair_samples(boss_cover, boss_stego, test_ids)
    assert not (set(boss_cover[i] for i in train_ids) & set(boss_cover[i] for i in test_ids))
    print(f'BOSS unique covers: train={len(train_ids)}, val={len(val_ids)}, test={len(test_ids)}')
    print(f'BOWS unique covers: all {len(bows_cover)} in train ({args.bows_mode})')
    return [(np.asarray(p), np.asarray(y, dtype=np.int64)) for p, y in
            ((train_paths, train_labels), (val_paths, val_labels), (test_paths, test_labels))]


def main():
    args = get_args()
    torch.set_num_threads(1)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    print("Загрузка данных...", flush=True)

    EPOCHS = args.epochs
    BATCH_SIZE = args.batch_size
    if args.save_every < 0 or args.val_every <= 0 or args.epochs <= 0:
        raise ValueError("--save-every >= 0; --val-every > 0; --epochs > 0 are required")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Используется устройство: {device}", flush=True)

    (train_files, train_labels), (val_files, val_labels), (test_files, test_labels) = make_dataset_splits(args)

    train_dataset = StegoDataset(train_files, train_labels)
    validation_dataset = StegoDataset(val_files, val_labels)
    test_dataset = StegoDataset(test_files, test_labels)

    train_generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=args.workers,
        generator=train_generator,
    )
    val_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=args.workers,
    )
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=args.workers)

    print(f"Данные готовы! Train: {len(train_dataset)}, Val: {len(validation_dataset)}, "
          f"Test: {len(test_dataset)}; "
          "классы сбалансированы 50/50", flush=True)
    print("Начало обучения...", flush=True)
    train(train_loader, val_loader, EPOCHS, device, args, train_generator)
    # Evaluate independent BOSS test only after training, never for model selection.
    save_dir = args.save_dir.resolve()
    best = YeNet(trainable=True).to(device)
    best.load_state_dict(torch.load(save_dir / 'best_yenet.pth', map_location=device,
                                    weights_only=True))
    test_loss, test_accuracy = validation(best, test_loader, nn.CrossEntropyLoss(), device)
    report = {'test_loss': test_loss, 'test_accuracy': test_accuracy,
              'test_count': len(test_dataset), 'seed': args.seed}
    (save_dir / 'test_metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'Independent BOSS test accuracy: {test_accuracy:.2f}%', flush=True)


def save_plots(history, save_dir):
    epochs = list(range(1, len(history["train_loss"]) + 1))
    val_epochs = history["val_epochs"]

    plt.figure(figsize=(12, 5))

    # 1. График Loss
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history["train_loss"], label="Train loss", color="blue")
    if len(val_epochs) > 0:
        plt.plot(val_epochs, history["val_loss"], label="Validation loss", color="green", marker="o")
    plt.xlabel("Эпоха")
    plt.ylabel("Loss")
    plt.title("График функции потерь (Loss)")
    plt.grid(True)
    plt.legend()

    # 2. График Accuracy
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history["train_acc"], label="Train accuracy", color="blue")
    if len(val_epochs) > 0:
        plt.plot(val_epochs, history["val_acc"], label="Validation accuracy", color="green", marker="o")
    plt.xlabel("Эпоха")
    plt.ylabel("Accuracy (%)")
    plt.title("График точности (Accuracy)")
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.savefig(save_dir / "training_plot.png", dpi=150)
    plt.close()


def validation(model, val_loader, criterion, device):
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for img, labels in val_loader:
            img = img.to(device)
            labels = labels.to(device)

            logits = model(img)
            loss = criterion(logits, labels)

            preds = logits.argmax(dim=1)

            val_loss += loss.item()
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    avg_loss = val_loss / len(val_loader)
    avg_acc = (correct / total) * 100

    print(f"Validation...\n Loss - {avg_loss:.4f} | Accuracy - {avg_acc:.2f}%")
    return avg_loss, avg_acc



def build_optimizer(model, args):
    optimizer = opt.Adadelta(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        rho=0.95,
        eps=1e-8,
        weight_decay=args.weight_decay
    )

    print(optimizer, flush=True)

    return optimizer


"""
def build_optimizer(model, args):
    srm_params = []
    no_decay_params = []
    decay_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        # Собираем параметры SRM-слоя в отдельную группу для тонкой донастройки
        if "sequential.0" in name:
            srm_params.append(param)
        elif "bias" in name or "bn" in name or param.ndim == 1:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    optimizer = opt.AdamW([
        {"params": srm_params, "lr": args.srm_lr, "weight_decay": 0.0},
        {"params": no_decay_params, "lr": args.no_decay_lr, "weight_decay": 0.0},
        {"params": decay_params, "lr": args.lr, "weight_decay": args.weight_decay},
    ])
    return optimizer

"""


def experiment_config(args):
    """Inputs that must remain identical for safe continuation."""
    return {
        "boss_cover": str(args.boss_cover.resolve()),
        "boss_stego_paths": [str(path.resolve()) for path in args.boss_stego_paths],
        "boss_size": args.boss_size,
        "bows_cover": str(args.bows_cover.resolve()),
        "bows_stego_paths": [str(path.resolve()) for path in args.bows_stego_paths],
        "bows_mode": args.bows_mode,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "workers": args.workers,
        "srm_lr": args.srm_lr,
        "no_decay_lr": args.no_decay_lr,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "eta_min": args.eta_min,
        "val_every": args.val_every,
        "accum_steps": args.accumulation_steps
    }


def save_checkpoint(path, payload):
    """Atomic replacement keeps the previous checkpoint if saving is interrupted."""
    temporary = path.with_name(path.name + '.tmp')
    torch.save(payload, temporary)
    os.replace(temporary, path)


def train(train_loader, val_loader, epochs, device, args, train_generator):
    print("1. Инициализация модели YeNet (SRM trainable=True)...", flush=True)
    model = YeNet(trainable=True).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(model, args)
    #scheduler = lr.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=args.eta_min)
    scheduler = lr.MultiStepLR(
        optimizer,
        milestones=[500000, 600000, 650000],
        gamma=0.2
    )

    

    save_dir = args.save_dir.resolve()
    save_dir.mkdir(parents=True, exist_ok=True)
    print(f"2. Веса будут сохраняться в: {save_dir}", flush=True)

    best_val_acc = -1.0
    history = {"train_loss": [], "train_acc": [], "val_epochs": [], "val_loss": [], "val_acc": []}
    start_epoch = 0
    config = experiment_config(args)
    if args.resume is not None:
        checkpoint = torch.load(args.resume.resolve(), map_location=device, weights_only=False)
        if checkpoint.get('config') != config:
            raise ValueError('Checkpoint arguments differ from this run. Keep dataset, seed, '
                             'training parameters and total --epochs unchanged when resuming.')
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        history = checkpoint['history']
        best_val_acc = checkpoint['best_val_acc']
        start_epoch = int(checkpoint['epoch'])
        random.setstate(checkpoint['python_rng_state'])
        np.random.set_state(checkpoint['numpy_rng_state'])
        torch.set_rng_state(checkpoint['torch_rng_state'].cpu())
        if torch.cuda.is_available() and checkpoint.get('cuda_rng_states') is not None:
            torch.cuda.set_rng_state_all(checkpoint['cuda_rng_states'])
        train_generator.set_state(checkpoint['loader_rng_state'])
        print(f'Resumed at epoch {start_epoch}; next epoch {start_epoch + 1}', flush=True)
    elif (save_dir / 'last_checkpoint.pth').exists():
        raise FileExistsError('Existing checkpoint found. Use --resume to continue, '
                              'or choose a new --save-dir to start fresh.')

    for epoch in range(start_epoch, epochs):
        new_best = False
        model.train()
        train_loss = 0.0
        correct = 0
        total = 0


        print(f"3. Начинаем эпоху {epoch + 1}/{epochs}...", flush=True)
        accumulation_steps = args.accumulation_steps
        optimizer.zero_grad(set_to_none=True)
        num_batches = len(train_loader)
        for batch_idx, (img, labels) in enumerate(train_loader, start=1):
            #optimizer.zero_grad(set_to_none=True)

            img = img.to(device)
            labels = labels.to(device)

            logits = model(img)
            loss = criterion(logits, labels)

            
            (loss / accumulation_steps).backward()
            if batch_idx % accumulation_steps == 0:
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            train_loss += loss.item()
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            if batch_idx % 4 == 0 or batch_idx == 1:
                curr_loss = train_loss / batch_idx
                curr_acc = (correct / total) * 100
                pred_zeros = (preds == 0).sum().item()
                pred_ones = (preds == 1).sum().item()

                if hasattr(model, "linear") and model.linear.weight.grad is not None:
                    grad_norm = model.linear.weight.grad.norm().item()
                else:
                    grad_norm = 0.0

                sample_logit = logits[0].detach().cpu().numpy()

                print(
                    f"[Эпоха {epoch + 1}/{epochs} | Батч {batch_idx:4d}/{len(train_loader)}] "
                    f"Loss: {curr_loss:.4f} | Acc: {curr_acc:.2f}% | "
                    f"Ответов (0/1): {pred_zeros}/{pred_ones} | "
                    f"Grad: {grad_norm:.4f} | "
                    f"Пример выходов: [{sample_logit[0]:.2f}, {sample_logit[1]:.2f}]",
                    flush=True,
                )

        # --- Итоги эпохи, валидация и сохранение весов ---
        avg_train_loss = train_loss / len(train_loader)
        train_acc = (correct / total) * 100

        history["train_loss"].append(avg_train_loss)
        history["train_acc"].append(train_acc)

        #scheduler.step()
        #current_lr = scheduler.get_last_lr()[-1]
        print(
            f"==> Epoch {epoch + 1}/{epochs} | Train Loss: {avg_train_loss:.6f} | ",
            #f"Train Acc: {train_acc:.2f}% | LR: {current_lr:.6f}",
            flush=True,
        )
        
        

        # Валидация каждые N эпох (и на 1-й эпохе)
        if epoch % args.val_every == 0 or epoch == 1 or epoch == epochs - 1:
            val_loss, val_acc = validation(model, val_loader, criterion, device)

            history["val_epochs"].append(epoch + 1)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                new_best = True
                best_model_path = save_dir / "best_yenet.pth"
                save_checkpoint(best_model_path, model.state_dict())
                print(f"*** Новый максимум валидации ({best_val_acc:.2f}%) сохранен в {best_model_path} ***", flush=True)

        # Full restorable state, including scheduler, RNG and data-loader shuffle.
        snapshot = {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "train_loss": avg_train_loss,
                "train_acc": train_acc,
                "best_val_acc": best_val_acc,
                "history": history,
                "config": config,
                "python_rng_state": random.getstate(),
                "numpy_rng_state": np.random.get_state(),
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_states": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "loader_rng_state": train_generator.get_state(),
            }
        save_checkpoint(save_dir / "last_checkpoint.pth", snapshot)
        if new_best:
            save_checkpoint(save_dir / "best_full_checkpoint.pth", snapshot)
        if args.save_every and (epoch + 1) % args.save_every == 0:
            save_checkpoint(save_dir / f"checkpoint_epoch_{epoch + 1:04d}.pth", snapshot)
        (save_dir / 'history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')

        # Обновление графиков
        save_plots(history, save_dir)


if __name__ == "__main__":
    main()
