import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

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


def main():
    torch.set_num_threads(1)

    print("Загрузка данных...", flush=True)
    BASE_DIR = Path(__file__).resolve().parent
    DATASET_DIR = (BASE_DIR / "../datasets/").resolve()

    COVER_PATH = DATASET_DIR / "cover"
    STEGO_PATH = DATASET_DIR / "stego"# Пофиксить BOWS2_stego_10000 нужно чтобы было только cover и stego

    if not COVER_PATH.exists() or not STEGO_PATH.exists():
        raise FileNotFoundError(f"Папки cover или stego не найдены в: {DATASET_DIR}")

    IMAGE_FORMAT = "png"
    DATASET_SIZE = 2000

    EPOCHS = 400
    BATCH_SIZE = 4
    VALIDATION_SPLIT = 0.20

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Используется устройство: {device}", flush=True)

    cover_label_files = []
    stego_label_files = []

    # Формируем пути от 0000.png до 1999.png
    for i in range(DATASET_SIZE):
        filename = f"{i:04d}.{IMAGE_FORMAT}"
        cover_file = COVER_PATH / filename
        stego_file = STEGO_PATH / filename
        
        if not cover_file.exists():
            raise FileNotFoundError(f"Не найден cover-файл: {cover_file}")
        if not stego_file.exists():
            raise FileNotFoundError(f"Не найден stego-файл: {stego_file}")

        cover_label_files.append(str(cover_file))
        stego_label_files.append(str(stego_file))

    files = np.asarray(cover_label_files + stego_label_files)
    labels = np.asarray([0] * DATASET_SIZE + [1] * DATASET_SIZE, dtype=np.int64)

    pair_indices = np.arange(DATASET_SIZE)

    np.random.seed(314)
    np.random.shuffle(pair_indices)

    val_pairs_count = int(DATASET_SIZE * VALIDATION_SPLIT)

    train_pairs = pair_indices[val_pairs_count:]
    val_pairs = pair_indices[:val_pairs_count]

    train_indices = np.concatenate([train_pairs, train_pairs + DATASET_SIZE])
    validation_indices = np.concatenate([val_pairs, val_pairs + DATASET_SIZE])

    train_dataset = StegoDataset(files[train_indices], labels[train_indices])
    validation_dataset = StegoDataset(files[validation_indices], labels[validation_indices])

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(validation_dataset, batch_size=BATCH_SIZE, shuffle=False)

    print(f"Данные готовы! Train: {len(train_dataset)}, Val: {len(validation_dataset)}", flush=True)
    print("Начало обучения...", flush=True)
    train(train_loader, val_loader, EPOCHS, device)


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


def build_optimizer(model):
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
        {"params": srm_params, "lr": 1e-5, "weight_decay": 0.0},       # Размороженные SRM-фильтры
        {"params": no_decay_params, "lr": 1e-4, "weight_decay": 0.0},  # Смещения (bias)
        {"params": decay_params, "lr": 2e-4, "weight_decay": 1e-4}     # Остальные сверточные слои
    ])
    return optimizer


def train(train_loader, val_loader, epochs, device):
    print("1. Инициализация модели YeNet (SRM trainable=True)...", flush=True)
    model = YeNet(trainable=True).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(model)
    scheduler = lr.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    save_dir = Path(__file__).resolve().parent / "checkpoints"
    save_dir.mkdir(parents=True, exist_ok=True)
    print(f"2. Веса будут сохраняться в: {save_dir}", flush=True)

    best_val_acc = 0.0
    history = {"train_loss": [], "train_acc": [], "val_epochs": [], "val_loss": [], "val_acc": []}

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        correct = 0
        total = 0

        print(f"3. Начинаем эпоху {epoch + 1}/{epochs}...", flush=True)
        for batch_idx, (img, labels) in enumerate(train_loader, start=1):
            optimizer.zero_grad(set_to_none=True)
            
            img = img.to(device)
            labels = labels.to(device)

            logits = model(img)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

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
                    flush=True
                )

        # --- Итоги эпохи, валидация и сохранение весов ---
        avg_train_loss = train_loss / len(train_loader)
        train_acc = (correct / total) * 100

        history["train_loss"].append(avg_train_loss)
        history["train_acc"].append(train_acc)

        scheduler.step()
        current_lr = scheduler.get_last_lr()[-1]
        print(
            f"==> Epoch {epoch + 1}/{epochs} | Train Loss: {avg_train_loss:.6f} | "
            f"Train Acc: {train_acc:.2f}% | LR: {current_lr:.6f}",
            flush=True
        )

        # Валидация каждые 4 эпохи (и на 1-й эпохе)
        if epoch % 4 == 0 or epoch == 1:
            val_loss, val_acc = validation(model, val_loader, criterion, device)

            history["val_epochs"].append(epoch + 1)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_model_path = save_dir / "best_yenet.pth"
                torch.save(model.state_dict(), best_model_path)
                print(f"*** Новый максимум валидации ({best_val_acc:.2f}%) сохранен в {best_model_path} ***", flush=True)

        # Сохранение последнего чекпоинта
        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_loss": avg_train_loss,
                "train_acc": train_acc,
                "best_val_acc": best_val_acc,
                "history": history,
            },
            save_dir / "last_checkpoint.pth",
        )

        # Обновление графиков
        save_plots(history, save_dir)

if __name__ == "__main__":
    main()