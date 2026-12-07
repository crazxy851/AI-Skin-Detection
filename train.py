from __future__ import annotations

import argparse
import random
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms

# Must match predictor.py CLASSES indices:
# 0: Acne, 1: Eczema, 2: Psoriasis, 3: Fungal Infection, 4: Rosacea, 5: Suspicious Lesion
YOLO_TO_TARGET = {
    0: 0,  # Acne -> Acne
    2: 1,  # Eczema -> Eczema
    6: 2,  # Psoriasis -> Psoriasis
    7: 3,  # Ringworm -> Fungal Infection
}
TARGET_NAMES = ["Acne", "Eczema", "Psoriasis", "Fungal Infection"]
NUM_CLASSES = 6

DEFAULT_DATASET = Path("skin disease.v2i.yolov8")
DEFAULT_OUTPUT = Path("models/skin_model.pth")


def collect_samples(
    dataset_dir: Path, split: str, max_per_class: int = 0, seed: int = 42
) -> tuple[list[tuple[Path, int]], dict[int, int]]:
    img_dir = dataset_dir / split / "images"
    lbl_dir = dataset_dir / split / "labels"
    by_class: dict[int, list[Path]] = defaultdict(list)

    for lbl_path in lbl_dir.glob("*.txt"):
        classes = {
            YOLO_TO_TARGET[int(line.split()[0])]
            for line in lbl_path.read_text().splitlines()
            if line.strip() and int(line.split()[0]) in YOLO_TO_TARGET
        }
        if len(classes) != 1:
            continue
        target = next(iter(classes))
        stem = lbl_path.stem
        for ext in (".jpg", ".jpeg", ".png", ".webp"):
            candidate = img_dir / f"{stem}{ext}"
            if candidate.exists():
                by_class[target].append(candidate)
                break

    rng = random.Random(seed)
    samples: list[tuple[Path, int]] = []
    counts: dict[int, int] = {}
    for cls_idx, paths in sorted(by_class.items()):
        rng.shuffle(paths)
        if max_per_class > 0:
            paths = paths[:max_per_class]
        counts[cls_idx] = len(paths)
        samples.extend((p, cls_idx) for p in paths)
        print(f"  [{split}] {TARGET_NAMES[cls_idx]}: {len(paths)}")

    rng.shuffle(samples)
    return samples, counts


class SkinDataset(Dataset):
    def __init__(self, samples: list[tuple[Path, int]], transform: transforms.Compose) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        with Image.open(path) as img:
            tensor = self.transform(img.convert("RGB"))
        return tensor, label


def build_model() -> nn.Module:
    try:
        net = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
        print("Loaded pretrained ImageNet weights for MobileNetV3-small.")
    except Exception:
        net = models.mobilenet_v3_small(weights=None)
        print("Pretrained weights unavailable offline; training MobileNetV3-small from scratch.")
    in_features = net.classifier[-1].in_features
    net.classifier[-1] = nn.Linear(in_features, NUM_CLASSES)
    return net


def train(
    dataset_dir: Path,
    output_path: Path,
    epochs: int,
    batch_size: int,
    max_per_class: int,
    workers: int,
) -> None:
    torch.manual_seed(42)
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    if use_cuda:
        torch.backends.cudnn.benchmark = True
        print(f"GPU: {torch.cuda.get_device_name(0)} | Epochs: {epochs} | Batch: {batch_size} | AMP: True")
    else:
        print(f"Device: cpu | Epochs: {epochs} | Batch: {batch_size} | AMP: False")

    train_samples, train_counts = collect_samples(dataset_dir, "train", max_per_class=max_per_class)
    valid_samples, _ = collect_samples(dataset_dir, "valid", max_per_class=0)
    if not train_samples or not valid_samples:
        raise RuntimeError(f"No samples found under {dataset_dir}")

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(25),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.03),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # Balance class sampling per epoch without discarding majority-class images
    sample_weights = [1.0 / train_counts[label] for _, label in train_samples]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_samples), replacement=True)

    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": workers,
        "pin_memory": use_cuda,
        "persistent_workers": workers > 0,
    }
    train_loader = DataLoader(SkinDataset(train_samples, train_tf), sampler=sampler, **loader_kwargs)
    val_loader = DataLoader(SkinDataset(valid_samples, val_tf), shuffle=False, **loader_kwargs)

    model = build_model().to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW([
        {"params": model.features.parameters(), "lr": 3e-4},
        {"params": model.classifier.parameters(), "lr": 1e-3},
    ], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    best_macro_acc = -1.0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        for x, y in train_loader:
            x = x.to(device, non_blocking=use_cuda)
            y = y.to(device, non_blocking=use_cuda)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_cuda):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item() * x.size(0)
        scheduler.step()

        model.eval()
        cls_correct = [0] * len(TARGET_NAMES)
        cls_total = [0] * len(TARGET_NAMES)
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device, non_blocking=use_cuda)
                y = y.to(device, non_blocking=use_cuda)
                with torch.amp.autocast("cuda", enabled=use_cuda):
                    preds = model(x).argmax(dim=1)
                for c in range(len(TARGET_NAMES)):
                    mask = y == c
                    cls_total[c] += int(mask.sum().item())
                    cls_correct[c] += int((preds[mask] == c).sum().item())

        per_cls_acc = [cls_correct[c] / max(cls_total[c], 1) for c in range(len(TARGET_NAMES))]
        macro_acc = sum(per_cls_acc) / len(TARGET_NAMES)
        overall_acc = sum(cls_correct) / max(sum(cls_total), 1)
        train_loss = running_loss / len(train_samples)
        dt = time.time() - t0

        cls_str = " | ".join(f"{TARGET_NAMES[c]}:{per_cls_acc[c]:.2f}" for c in range(len(TARGET_NAMES)))
        print(
            f"Epoch {epoch:02d}/{epochs} | loss={train_loss:.4f} | "
            f"val_acc={overall_acc:.3f} | macro_acc={macro_acc:.3f} | {cls_str} | {dt:.1f}s"
        )

        if macro_acc > best_macro_acc:
            best_macro_acc = macro_acc
            torch.save(model.state_dict(), output_path)
            print(f"  -> Saved best checkpoint to {output_path} (macro_acc={best_macro_acc:.3f})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 6-class MobileNetV3-small skin classifier on GPU/CPU.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-per-class", type=int, default=0, help="0 = use all training images")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    train(args.dataset, args.output, args.epochs, args.batch_size, args.max_per_class, args.workers)


if __name__ == "__main__":
    main()
