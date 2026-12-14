import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from YeNet import YeNet
from arguments_boss_bows import (
    StegoDataset,
    make_dataset_splits
)


def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--boss-cover", type=Path, required=True)
    parser.add_argument("--boss-stego-paths", nargs="+", type=Path, required=True)

    parser.add_argument("--bows-cover", type=Path, required=True)
    parser.add_argument("--bows-stego-paths", nargs="+", type=Path, required=True)

    parser.add_argument("--bows-mode", default="full")
    parser.add_argument("--boss-size", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=314)

    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)

    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("test_metrics.json"))

    return parser.parse_args()


def main():
    args = get_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Восстанавливаем оригинальное разбиение
    _, _, (test_files, test_labels) = make_dataset_splits(args)

    test_dataset = StegoDataset(test_files, test_labels)

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers
    )

    # Загружаем модель
    model = YeNet(trainable=False).to(device)

    checkpoint = torch.load(
        args.weights,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(checkpoint)
    model.eval()

    criterion = nn.CrossEntropyLoss(reduction="sum")

    total_loss = 0.0

    TP = 0
    TN = 0
    FP = 0
    FN = 0

    print(f"Test images: {len(test_dataset)}")

    with torch.inference_mode():
        for batch_idx, (img, labels) in enumerate(
            test_loader, start=1
        ):
            img = img.to(device)
            labels = labels.to(device)

            logits = model(img)

            total_loss += criterion(logits, labels).item()

            preds = logits.argmax(dim=1)

            TP += ((preds == 1) & (labels == 1)).sum().item()
            TN += ((preds == 0) & (labels == 0)).sum().item()

            FP += ((preds == 1) & (labels == 0)).sum().item()
            FN += ((preds == 0) & (labels == 1)).sum().item()

            if batch_idx % 100 == 0:
                print(
                    f"Test: {batch_idx}/{len(test_loader)}",
                    flush=True
                )

    total = TP + TN + FP + FN

    accuracy = (TP + TN) / total
    precision = TP / max(TP + FP, 1)
    recall = TP / max(TP + FN, 1)

    f1 = 2 * precision * recall / max(
        precision + recall, 1e-12
    )

    P_FA = FP / (FP + TN)
    P_MD = FN / (FN + TP)

    P_E = 0.5 * (P_FA + P_MD)

    results = {
        "test_count": total,
        "test_loss": total_loss / total,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "P_FA": P_FA,
        "P_MD": P_MD,
        "P_E": P_E,
        "TP": TP,
        "TN": TN,
        "FP": FP,
        "FN": FN,
        "seed": args.seed
    }

    print("\n===== TEST RESULTS =====")

    for name, value in results.items():
        print(f"{name}: {value}")

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    args.output.write_text(
        json.dumps(results, indent=4),
        encoding="utf-8"
    )


if __name__ == "__main__":
    main()