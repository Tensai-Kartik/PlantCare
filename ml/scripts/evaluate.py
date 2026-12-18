"""
Model Evaluation Script for PlantCare
Computes real classification metrics (Accuracy, Precision, Recall, F1, Per-class, Confusion Matrix)
and measures CPU inference latency.
"""

import os
import argparse
import json
import platform
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support

from train import build_model, NORM_MEAN, NORM_STD

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "dataset" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

def evaluate_model(model_name: str, batch_size: int = 16):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = MODELS_DIR / f"{model_name}_best.pth"

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}. Train the model first.")

    print(f"Loading checkpoint from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    classes = checkpoint["classes"]
    num_classes = len(classes)
    img_size = checkpoint.get("img_size", 224)

    model = build_model(model_name, num_classes=num_classes, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    val_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=NORM_MEAN, std=NORM_STD)
    ])

    test_dataset = datasets.ImageFolder(str(PROCESSED_DIR / "test"), transform=val_transform)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    all_preds = []
    all_targets = []
    latencies = []

    print(f"Evaluating {model_name} on test set ({len(test_dataset)} images)...")
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            t0 = time.perf_counter()
            outputs = model(images)
            t1 = time.perf_counter()

            batch_latency = (t1 - t0) / images.size(0) * 1000.0  # ms per image
            latencies.extend([batch_latency] * images.size(0))

            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(probs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(labels.numpy())

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)

    # Calculate overall metrics
    acc = np.mean(all_preds == all_targets) * 100.0
    precision, recall, f1, _ = precision_recall_fscore_support(all_targets, all_preds, average="weighted", zero_division=0)
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(all_targets, all_preds, average="macro", zero_division=0)
    batched_latency = float(np.mean(latencies))

    # Dedicated single-image (batch_size=1) CPU latency with warm-up and repetitions
    def measure_single_latency(n_threads: int, warmup: int = 20, reps: int = 200):
        prev_threads = torch.get_num_threads()
        torch.set_num_threads(n_threads)
        dummy = torch.randn(1, 3, img_size, img_size, device=device)
        with torch.no_grad():
            for _ in range(warmup):
                _ = model(dummy)
            t_list = []
            for _ in range(reps):
                t0 = time.perf_counter()
                _ = model(dummy)
                t1 = time.perf_counter()
                t_list.append((t1 - t0) * 1000.0)
        torch.set_num_threads(prev_threads)
        arr = np.array(t_list)
        return {
            "batch_size": 1,
            "threads": n_threads,
            "warmup_runs": warmup,
            "repetitions": reps,
            "mean_ms": round(float(arr.mean()), 2),
            "median_ms": round(float(np.median(arr)), 2),
            "p95_ms": round(float(np.percentile(arr, 95)), 2),
        }

    default_threads = torch.get_num_threads()
    single_default = measure_single_latency(default_threads)
    single_1t = measure_single_latency(1)

    # Field vs Lab breakdown if source_manifest.json is available
    field_vs_lab = {}
    manifest_path = PROJECT_ROOT / "dataset" / "source_manifest.json"
    if manifest_path.exists():
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        type_map = {(m["class"], m["filename"]): m["image_type"] for m in manifest_data.get("images", [])}
        test_types = np.array([
            type_map.get((classes[lbl], Path(fp).name), "unknown")
            for fp, lbl in test_dataset.samples
        ])
        for subset_key in ["field", "lab"]:
            mask = test_types == subset_key
            if int(mask.sum()) > 0:
                sub_t, sub_p = all_targets[mask], all_preds[mask]
                sub_acc = float(np.mean(sub_t == sub_p) * 100.0)
                _, _, sub_wf1, _ = precision_recall_fscore_support(sub_t, sub_p, average="weighted", zero_division=0)
                _, _, sub_mf1, _ = precision_recall_fscore_support(sub_t, sub_p, average="macro", zero_division=0)
                field_vs_lab[subset_key] = {
                    "sample_count": int(mask.sum()),
                    "accuracy": round(sub_acc, 2),
                    "weighted_f1": round(float(sub_wf1), 4),
                    "macro_f1": round(float(sub_mf1), 4),
                }

    # Per-class metrics
    class_p, class_r, class_f1, class_supp = precision_recall_fscore_support(all_targets, all_preds, average=None, zero_division=0)
    per_class_results = {}
    for i, c_name in enumerate(classes):
        per_class_results[c_name] = {
            "precision": round(float(class_p[i]), 4),
            "recall": round(float(class_r[i]), 4),
            "f1_score": round(float(class_f1[i]), 4),
            "support": int(class_supp[i])
        }

    # Confusion matrix
    cm = confusion_matrix(all_targets, all_preds).tolist()

    report_dict = {
        "model_name": model_name,
        "test_accuracy": round(float(acc), 2),
        "weighted_precision": round(float(precision), 4),
        "weighted_recall": round(float(recall), 4),
        "weighted_f1_score": round(float(f1), 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1_score": round(float(macro_f1), 4),
        "avg_inference_latency_ms": single_1t["mean_ms"],
        "median_inference_latency_ms": single_1t["median_ms"],
        "p95_inference_latency_ms": single_1t["p95_ms"],
        "batched_throughput_ms": round(batched_latency, 2),
        "latency_methodology": {
            "primary_config": "batch_size=1, threads=1 (matches backend/app/main.py torch.set_num_threads(1)), warmup=20, reps=200",
            "hardware": platform.processor(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "pytorch_version": torch.__version__,
            "single_image_1_thread_serving": single_1t,
            "single_image_default_threads": single_default,
            "batched_eval": {"batch_size": batch_size, "warmup_runs": 0, "repetitions": 1, "mean_ms_per_image": round(batched_latency, 2)},
        },
        "field_vs_lab_metrics": field_vs_lab,
        "total_test_samples": len(test_dataset),
        "num_classes": num_classes,
        "classes": classes,
        "per_class_metrics": per_class_results,
        "confusion_matrix": cm
    }

    report_path = OUTPUTS_DIR / f"{model_name}_evaluation.json"
    with open(report_path, "w") as f:
        json.dump(report_dict, f, indent=2)

    print("\n" + "="*50)
    print(f"EVALUATION SUMMARY: {model_name}")
    print("="*50)
    print(f"Test Accuracy:          {acc:.2f}%")
    print(f"Weighted F1 Score:      {f1:.4f}")
    print(f"Macro F1 Score:         {macro_f1:.4f}")
    print(f"Avg CPU Latency (b=1, 1t serving): {single_1t['mean_ms']:.2f} ms (med {single_1t['median_ms']:.2f}, p95 {single_1t['p95_ms']:.2f} | {default_threads}t: {single_default['mean_ms']:.2f} ms | batched b={batch_size}: {batched_latency:.2f} ms)")
    print(f"Full Report Saved to:   {report_path.name}")
    print("="*50 + "\n")

    return report_dict

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="efficientnet_b0", choices=["efficientnet_b0", "mobilenet_v3_small"])
    args = parser.parse_args()
    evaluate_model(args.model)
