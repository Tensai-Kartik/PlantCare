"""
Model Export Script for PlantCare
Exports trained PyTorch weights and deployment metadata to backend/model_weights/.
"""

import os
import json
import shutil
from pathlib import Path
import torch

from train import build_model, NORM_MEAN, NORM_STD

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
BACKEND_WEIGHTS_DIR = PROJECT_ROOT.parent / "backend" / "model_weights"

def export_all():
    BACKEND_WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    models = ["efficientnet_b0", "mobilenet_v3_small", "resnet18"]
    model_display_names = {
        "efficientnet_b0": "EfficientNet-B0",
        "mobilenet_v3_small": "MobileNetV3-Small",
        "resnet18": "ResNet-18"
    }
    registry_meta = {
        "default_model": "efficientnet_b0",
        "models": {}
    }

    dataset_meta_path = PROJECT_ROOT / "dataset" / "dataset_metadata.json"
    dataset_name = "PlantCare Real Multi-Source (PlantDoc + DigiGreen + PlantVillage + FieldNet)"
    dataset_version = "3.2"
    if dataset_meta_path.exists():
        with open(dataset_meta_path, "r") as f:
            dmeta = json.load(f)
            dataset_name = dmeta.get("dataset_name", dataset_name)
            dataset_version = dmeta.get("dataset_version", dataset_version)

    for model_name in models:
        ckpt_path = MODELS_DIR / f"{model_name}_best.pth"
        if not ckpt_path.exists():
            print(f"Skipping {model_name}: checkpoint {ckpt_path} not found.")
            continue

        print(f"Exporting {model_name} for production backend...")
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)

        # Copy weight file to backend
        target_weight_path = BACKEND_WEIGHTS_DIR / f"{model_name}.pth"
        torch.save({
            "model_state_dict": checkpoint["model_state_dict"],
            "model_name": model_name,
            "num_classes": checkpoint["num_classes"],
            "classes": checkpoint["classes"],
            "img_size": checkpoint.get("img_size", 224),
            "norm_mean": NORM_MEAN,
            "norm_std": NORM_STD
        }, target_weight_path)

        # Load evaluation metrics if available
        eval_path = OUTPUTS_DIR / f"{model_name}_evaluation.json"
        eval_data = {}
        if eval_path.exists():
            with open(eval_path, "r") as f:
                eval_data = json.load(f)

        # Load calibration report if available
        cal_path = OUTPUTS_DIR / f"{model_name}_calibration_report.json"
        cal_data = {}
        if cal_path.exists():
            with open(cal_path, "r") as f:
                cal_data = json.load(f)

        registry_meta["models"][model_name] = {
            "id": model_name,
            "name": model_display_names.get(model_name, model_name),
            "architecture": model_name,
            "version": "2.2.0" if eval_data else "1.2.0",
            "dataset": dataset_name if eval_data else "Legacy synthetic v1 (not retrained on v3.4)",
            "dataset_version": dataset_version if eval_data else "1.0",
            "file": f"{model_name}.pth",
            "img_size": checkpoint.get("img_size", 224),
            "num_classes": checkpoint["num_classes"],
            "class_count": checkpoint["num_classes"],
            "classes": checkpoint["classes"],
            "accuracy": eval_data.get("test_accuracy"),
            "weighted_f1": eval_data.get("weighted_f1_score"),
            "macro_f1": eval_data.get("macro_f1_score"),
            "latency_ms": eval_data.get("avg_inference_latency_ms"),
            "latency_median_ms": eval_data.get("median_inference_latency_ms"),
            "latency_p95_ms": eval_data.get("p95_inference_latency_ms"),
            "temperature": cal_data.get("optimal_temperature_T", 1.0),
            "ece": cal_data.get("calibrated_ece"),
            "raw_ece": cal_data.get("raw_ece"),
            "norm_mean": NORM_MEAN,
            "norm_std": NORM_STD
        }

    meta_file = BACKEND_WEIGHTS_DIR / "model_metadata.json"
    with open(meta_file, "w") as f:
        json.dump(registry_meta, f, indent=2)

    print(f"Export completed! Metadata written to {meta_file}")

if __name__ == "__main__":
    export_all()
