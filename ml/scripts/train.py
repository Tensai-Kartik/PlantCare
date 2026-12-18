"""
Model Training Script for PlantCare
Trains and fine-tunes EfficientNet-B0 and MobileNetV3-Small using Transfer Learning
with validation-selected weak-class mitigation (RandomResizedCrop field augmentation,
inverse-sqrt class weighting, label smoothing, and composite val accuracy/macro-F1 selection).
"""

import argparse
import json
import os
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import datasets, models, transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "dataset" / "processed"
DATASET_META_PATH = PROJECT_ROOT / "dataset" / "dataset_metadata.json"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# ImageNet normalization constants
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]

WEAK_PRIORITY_CLASSES = [
    "tomato_bacterial_spot",
    "potato_early_blight",
    "tomato_early_blight",
    "potato_late_blight",
    "pepper_bell_bacterial_spot",
]


class CachedImageDataset(Dataset):
    """Pre-decodes RGB thumbnails in RAM once to avoid repeated JPEG decode overhead on CPU."""

    def __init__(self, samples, transform=None, max_side: int = 320):
        self.samples = samples
        self.transform = transform
        self.imgs = []
        for path, label in samples:
            with Image.open(path) as im:
                rgb = im.convert("RGB")
                rgb.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
                self.imgs.append((rgb, label))

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        im, label = self.imgs[idx]
        if self.transform:
            im = self.transform(im)
        return im, label


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_data_transforms(img_size: int = 224, aug_mode: str = "field_rrc"):
    if aug_mode == "baseline":
        train_transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=NORM_MEAN, std=NORM_STD),
        ])
    elif aug_mode == "light_rrc":
        train_transform = transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.70, 1.0), ratio=(0.85, 1.15)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.25),
            transforms.RandomRotation(degrees=20),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=NORM_MEAN, std=NORM_STD),
        ])
    elif aug_mode == "field_rrc":
        train_transform = transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.55, 1.0), ratio=(0.8, 1.25)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.25),
            transforms.RandomRotation(degrees=25),
            transforms.ColorJitter(brightness=0.22, contrast=0.22, saturation=0.22),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))], p=0.12),
            transforms.ToTensor(),
            transforms.Normalize(mean=NORM_MEAN, std=NORM_STD),
            transforms.RandomErasing(p=0.15, scale=(0.02, 0.12)),
        ])
    else:
        raise ValueError(f"Unsupported aug_mode: {aug_mode}")

    val_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=NORM_MEAN, std=NORM_STD),
    ])

    return train_transform, val_transform


def build_model(model_name: str, num_classes: int, pretrained: bool = True):
    print(f"Building model: {model_name} with {num_classes} output classes (pretrained={pretrained})...")
    if model_name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Sequential(
            nn.Dropout(p=0.2, inplace=True),
            nn.Linear(in_features, num_classes),
        )
    elif model_name == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, num_classes)
    elif model_name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
    else:
        raise ValueError(f"Unsupported model architecture: {model_name}")

    return model


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = (correct / total) * 100.0
    return epoch_loss, epoch_acc


def evaluate(model, loader, criterion, device, classes):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(labels.cpu().numpy())

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    total = len(all_targets)
    epoch_loss = running_loss / total
    epoch_acc = float(np.mean(all_preds == all_targets) * 100.0)
    _, _, macro_f1, _ = precision_recall_fscore_support(
        all_targets, all_preds, average="macro", zero_division=0
    )
    _, _, per_f1, _ = precision_recall_fscore_support(
        all_targets, all_preds, average=None, zero_division=0
    )
    weak5_f1 = float(np.mean([per_f1[classes.index(c)] for c in WEAK_PRIORITY_CLASSES if c in classes]))
    return epoch_loss, epoch_acc, float(macro_f1), weak5_f1


def compute_class_weights(labels, classes, mode: str, weak_boost: float = 1.0):
    if mode == "none":
        return None
    counts = Counter(labels)
    max_c = max(counts.values())
    w_list = []
    for idx, c_name in enumerate(classes):
        c_cnt = max(counts[idx], 1)
        w = (max_c / c_cnt) ** 0.5 if mode == "inv_sqrt" else (max_c / c_cnt)
        if c_name in WEAK_PRIORITY_CLASSES:
            w *= weak_boost
        w_list.append(w)
    weights = torch.FloatTensor(w_list)
    weights = weights / weights.mean()
    return weights


def main():
    parser = argparse.ArgumentParser(description="Train PlantCare Computer Vision Models")
    parser.add_argument("--model", type=str, default="efficientnet_b0", choices=["efficientnet_b0", "mobilenet_v3_small", "resnet18"])
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=2e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--class-weighting", type=str, default="inv_sqrt", choices=["none", "inv_sqrt", "inverse"])
    parser.add_argument("--weak-class-boost", type=float, default=1.0)
    parser.add_argument("--use-sampler", action="store_true")
    parser.add_argument("--aug-mode", type=str, default="field_rrc", choices=["baseline", "light_rrc", "field_rrc"])
    parser.add_argument("--select-metric", type=str, default="composite", choices=["composite", "val_acc", "val_macro_f1"])
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--img-size", type=int, default=224)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training using device: {device}")

    dataset_version = "unknown"
    if DATASET_META_PATH.exists():
        dataset_version = json.loads(DATASET_META_PATH.read_text(encoding="utf-8")).get("dataset_version", "unknown")

    train_transform, val_transform = get_data_transforms(args.img_size, args.aug_mode)

    train_folder = datasets.ImageFolder(str(PROCESSED_DIR / "train"))
    val_folder = datasets.ImageFolder(str(PROCESSED_DIR / "val"))
    num_classes = len(train_folder.classes)
    class_names = train_folder.classes

    print(f"Caching train ({len(train_folder.samples)}) & val ({len(val_folder.samples)}) thumbnails for dataset v{dataset_version}...")
    train_dataset = CachedImageDataset(train_folder.samples, transform=train_transform, max_side=320)
    val_dataset = CachedImageDataset(val_folder.samples, transform=val_transform, max_side=320)

    train_labels = [lbl for _, lbl in train_folder.samples]
    if args.use_sampler:
        counts = Counter(train_labels)
        sample_weights = torch.DoubleTensor([(1.0 / max(counts[l], 1)) ** 0.75 for l in train_labels])
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_labels), replacement=True)
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=sampler, num_workers=0)
    else:
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)

    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    loss_weights = compute_class_weights(train_labels, class_names, args.class_weighting, args.weak_class_boost)
    if loss_weights is not None:
        loss_weights = loss_weights.to(device)

    model = build_model(args.model, num_classes=num_classes, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(weight=loss_weights, label_smoothing=args.label_smoothing)
    val_criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_score = -1.0
    best_val_acc = 0.0
    best_val_macro_f1 = 0.0
    best_epoch = 0
    epochs_without_improve = 0
    best_checkpoint_path = MODELS_DIR / f"{args.model}_best.pth"
    history = {
        "dataset_version": dataset_version,
        "config": vars(args),
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_macro_f1": [],
        "val_weak5_mean_f1": [],
    }

    print(f"\n--- Starting Training for {args.model} on v{dataset_version} ({args.epochs} max epochs, patience={args.patience}) ---")
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, val_macro_f1, val_weak5_f1 = evaluate(model, val_loader, val_criterion, device, class_names)
        scheduler.step()
        elapsed = time.time() - t0

        history["train_loss"].append(round(train_loss, 4))
        history["train_acc"].append(round(train_acc, 2))
        history["val_loss"].append(round(val_loss, 4))
        history["val_acc"].append(round(val_acc, 2))
        history["val_macro_f1"].append(round(val_macro_f1, 4))
        history["val_weak5_mean_f1"].append(round(val_weak5_f1, 4))

        if args.select_metric == "val_acc":
            score = val_acc / 100.0
        elif args.select_metric == "val_macro_f1":
            score = val_macro_f1
        else:
            score = 0.5 * (val_acc / 100.0) + 0.5 * val_macro_f1

        print(
            f"Epoch [{epoch:02d}/{args.epochs:02d}] ({elapsed:.1f}s) - "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | "
            f"Val Macro-F1: {val_macro_f1:.4f} | Weak5-F1: {val_weak5_f1:.4f}",
            flush=True,
        )

        if score >= best_score:
            best_score = score
            best_val_acc = val_acc
            best_val_macro_f1 = val_macro_f1
            best_epoch = epoch
            epochs_without_improve = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "model_name": args.model,
                "dataset_version": dataset_version,
                "num_classes": num_classes,
                "classes": class_names,
                "epoch": epoch,
                "val_acc": val_acc,
                "val_macro_f1": val_macro_f1,
                "val_weak5_mean_f1": val_weak5_f1,
                "training_config": vars(args),
                "img_size": args.img_size,
                "norm_mean": NORM_MEAN,
                "norm_std": NORM_STD,
            }, best_checkpoint_path)
            print(f"  --> [BEST] Saved {best_checkpoint_path.name} (Val Acc: {val_acc:.2f}%, Val Macro-F1: {val_macro_f1:.4f})", flush=True)
        else:
            epochs_without_improve += 1
            if epochs_without_improve >= args.patience:
                print(f"Early stopping triggered at epoch {epoch} (no val improvement for {args.patience} epochs).")
                break

    total_time = time.time() - start_time
    history["best_epoch"] = best_epoch
    history["best_val_acc"] = round(best_val_acc, 2)
    history["best_val_macro_f1"] = round(best_val_macro_f1, 4)
    history["training_seconds"] = round(total_time, 1)
    print(f"\nTraining completed in {total_time:.1f}s. Best Val Acc: {best_val_acc:.2f}% | Best Val Macro-F1: {best_val_macro_f1:.4f} (ep {best_epoch})")

    with open(OUTPUTS_DIR / f"{args.model}_history.json", "w") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()
