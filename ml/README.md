# PlantCare Machine Learning Pipeline

This directory contains the machine learning workflows, data preparation, transfer learning models, evaluation suite, and export pipelines for the **PlantCare** AI Plant Disease Detection platform.

---

## 1. Supported Architectures & Model Registry

PlantCare employs a pluggable Model Registry supporting lightweight, CPU-friendly computer vision architectures calibrated on frozen dataset **`v3.4`** (`n = 301` multi-source test split, `torch.set_num_threads(1)`):

| Model Architecture | Parameters | Test Accuracy (`v3.4`) | Weighted F1 | Interleaved / Isolated CPU Latency (`b=1, 1t`) | Deployment Role |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **EfficientNet-B0** (`v2.2.0`) | `4.03 M` | **70.76%** (`4.16%` ECE) | **0.6970** | `37.49 ms` / `34.04 ms` | **Production Default** (`T = 1.153`) |
| **MobileNetV3-Small** (`v2.2.0`) | `1.54 M` | `63.12%` (`5.15%` ECE) | `0.6042` | `8.91 ms` / `8.50 ms` | Lightweight Edge Option (`T = 1.113`) |
| **ResNet-18** (`v1.2.0`) | `11.19 M` | *Legacy un-retrained* (`null`) | — | — | Multi-model comparison only (unloaded after pass) |

> **Preserved Candidate (`MobileNetV3-Small v3.2`):** Retained in [`ml/models/candidates/mobilenet_v3_small_v32.pth`](models/candidates/mobilenet_v3_small_v32.pth) (`65.78%` frozen test accuracy, `0.6473` wF1, `T = 1.520`, `6.27%` calibrated ECE) as an offline comparison baseline; see [`docs/MODEL_EVALUATION_SUMMARY.md`](../docs/MODEL_EVALUATION_SUMMARY.md).

---

## 2. Supported Plant & Disease Classes (21 Classes)

1. **Apple**:
   - `apple_black_rot` (*Botryosphaeria obtusa*)
   - `apple_cedar_apple_rust` (*Gymnosporangium juniperi-virginianae*)
   - `apple_healthy` (Healthy foliage)
   - `apple_scab` (*Venturia inaequalis*)
2. **Corn (Maize)**:
   - `corn_common_rust` (*Puccinia sorghi*)
   - `corn_healthy` (Healthy foliage)
   - `corn_northern_leaf_blight` (*Exserohilum turcicum*)
3. **Grape**:
   - `grape_black_rot` (*Guignardia bidwellii*)
   - `grape_esca_black_measles` (*Phaeoacremonium / Phaeomoniella*)
   - `grape_healthy` (Healthy foliage)
4. **Pepper (Bell / Chili)**:
   - `pepper_bell_bacterial_spot` (*Xanthomonas euvesicatoria*)
   - `pepper_bell_healthy` (Healthy foliage)
5. **Potato**:
   - `potato_early_blight` (*Alternaria solani*)
   - `potato_healthy` (Healthy foliage)
   - `potato_late_blight` (*Phytophthora infestans*)
6. **Tomato**:
   - `tomato_bacterial_spot` (*Xanthomonas campestris*)
   - `tomato_early_blight` (*Alternaria solani*)
   - `tomato_healthy` (Healthy foliage)
   - `tomato_late_blight` (*Phytophthora infestans*)
   - `tomato_septoria_leaf_spot` (*Septoria lycopersici*)
   - `tomato_yellow_leaf_curl_virus` (*TYLCV*)

---

## 3. Data Preprocessing & Augmentation Pipeline

- **Resolution**: Normalized to $224 \times 224 \times 3$ via bilinear resize (`transforms.Resize((224, 224))`).
- **Normalization**: Standard ImageNet mean `[0.485, 0.456, 0.406]` and standard deviation `[0.229, 0.224, 0.225]`.
- **Training Augmentation (`train.py`, `v3.4`)**:
  - `EfficientNet-B0` (`field_rrc`): `RandomResizedCrop(scale=(0.55, 1.0))`, horizontal/vertical flips, `±25°` rotation, `ColorJitter(0.22)`, `GaussianBlur(p=0.12)`, `RandomErasing(p=0.15)`
  - `MobileNetV3-Small` (`light_rrc`): `RandomResizedCrop(scale=(0.70, 1.0))`, horizontal/vertical flips, `±20°` rotation, `ColorJitter(0.20)`
- **Loss & Optimization**: `AdamW` (`lr=1e-3`, `weight_decay=2e-4`), `CosineAnnealingLR`, `inv_sqrt` class-frequency loss weights, `label_smoothing=0.05`, and composite validation selection (`0.5 * val_acc + 0.5 * val_macro_f1`).
- **Data Splitting (`v3.4`)**: Source-grouped partition across `1,988` source groups (**1,405 Train / 303 Validation / 301 Frozen Test** = `2,009` curated real photographs) with zero cross-split leakage (`ml/dataset/raw/` and `ml/dataset/processed/` kept locally, manifests tracked).

---

## 4. Explainable AI (Grad-CAM)

PlantCare generates Class Activation Maps using Gradient-weighted Class Activation Mapping (Grad-CAM) hooked directly into the final convolutional layers:
- **EfficientNet-B0**: `model.features[-1]`
- **MobileNetV3-Small**: `model.features[-1]`

Grad-CAM extracts the gradients of the target class score with respect to feature activation maps, applies global average pooling to obtain channel weights, applies ReLU, normalizes the activation map, and overlays a blended `JET` colormap onto the original leaf image.

---

## 5. ML CLI Commands

### Prepare Dataset
```bash
python ml/scripts/prepare_data.py
```

### Train Models
```bash
# Train EfficientNet-B0 (v3.4 Production Default Configuration)
python ml/scripts/train.py --model efficientnet_b0 --epochs 18 --batch-size 24 --lr 0.001 --aug-mode field_rrc --class-weighting inv_sqrt --label-smoothing 0.05

# Train MobileNetV3-Small (v3.4 Light Augmentation Configuration)
python ml/scripts/train.py --model mobilenet_v3_small --epochs 20 --batch-size 24 --lr 0.001 --aug-mode light_rrc --class-weighting inv_sqrt --label-smoothing 0.05
```

### Evaluate & Calibrate Models
```bash
python ml/scripts/evaluate.py --model efficientnet_b0
python ml/scripts/calibrate.py --model efficientnet_b0
python ml/scripts/test_robustness.py --model efficientnet_b0
python ml/scripts/evaluate_realworld.py --model efficientnet_b0
```

### Export to Backend
```bash
python ml/scripts/export_model.py
```

### Run CLI Prediction
```bash
python ml/scripts/predict.py --image path/to/leaf.jpg --model efficientnet_b0
```
