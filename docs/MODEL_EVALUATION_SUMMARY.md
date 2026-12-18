# PlantCare ML Dataset & Model Evaluation Summary (`v3.4`)

This document presents the verified dataset statistics, validation-only hyperparameter/weighting/data ablations, independent frozen test-split classification metrics (`n = 301`), calibration/ECE & Brier results, **Old (`v3.2` checkpoint) vs Retrained (`v3.4`)** comparison, per-class metrics, and 21×21 confusion matrices for PlantCare's newly retrained models (`EfficientNet-B0` and `MobileNetV3-Small`).

---

## 1–3. Dataset & Class Summary (`v3.4`)

Verified via [`ml/dataset/dataset_metadata.json`](../ml/dataset/dataset_metadata.json), [`ml/dataset/source_manifest.json`](../ml/dataset/source_manifest.json), and [`DATASET_EXPANSION_REPORT.md`](DATASET_EXPANSION_REPORT.md):

| Metric | Verified Value | Details |
| :--- | :--- | :--- |
| **Total dataset image count** | **2,009** | `1,804` field (`89.8%`) + `205` lab (`10.2%`) across `1,988` source groups (`v3.4` removed `17` newly identified `train`/`val` defects from `v3.3`) |
| **Sources & Licenses** | 9 public sources | **PlantDoc** (`1,512`), **DigiGreen** (`72`), **AppleLeaf9** (`60`), **Grapevine Portugal** (`40`), **GVLiD** (`20`), **Maize Tanzania** (`57`), **Potato Uncontrolled** (`43`) [`CC-BY-4.0`] + **PlantVillage** (`205`, `CC-BY-SA-3.0`) |
| **Training split count** | **1,405** | `~69.9%` (`46` to `131` images/class) |
| **Validation split count** | **303** | `~15.1%` (`11` to `28` images/class) |
| **Test split count** | **301** | **Frozen `v3.3` test split preserved 100% untouched** (`11` to `29` images/class; `277` field + `24` lab, SHA-256 verified identical) |
| **Number of classes** | **21** | **15 disease classes** + **6 healthy classes** (`56–183` field images per class) |
| **Cross-split leakage checks** | **0 / 0 / 0 / 0** | `0` SHA-256 overlaps, `0` PV `Leaf #` overlaps, `0` within-class/cross-class PlantDoc stem collisions, and `0` within-class `dHash <= 10` pairs across splits |

---

## 4. Reproducible Retraining Configuration (`v3.4`)

Both architectures were trained from ImageNet pretrained weights via [`ml/scripts/train.py`](../ml/scripts/train.py) (`seed = 42`, `AdamW`, `lr = 1e-3`, `weight_decay = 2e-4`, `CosineAnnealingLR`, `batch_size = 24`, `label_smoothing = 0.05`, `inv_sqrt` class-frequency loss weights `(max_c / n_c)^0.5`, composite validation selection `0.5 * val_acc + 0.5 * val_macro_f1`, early stopping `patience = 7`). The frozen test set (`n = 301`) was never read during training, early stopping, model selection, or calibration:

- **EfficientNet-B0** (`v2.2.0`): `aug_mode = field_rrc` (`RandomResizedCrop(scale=(0.55, 1.0))`, flips, `25°` rotation, `ColorJitter(0.22)`, `GaussianBlur(p=0.12)`, `RandomErasing(p=0.15)`), selected at **Epoch 17 / 18** (`val_acc = 75.91%`, `val_macro_f1 = 0.7554`).
- **MobileNetV3-Small** (`v2.2.0`): `aug_mode = light_rrc` (`RandomResizedCrop(scale=(0.70, 1.0))`, flips, `20°` rotation, `ColorJitter(0.20)`, no blur/erasing to preserve small foliar bacterial specks), selected on `val` at **Epoch 10 / 20** (`val_acc = 71.29%`, `val_macro_f1 = 0.6941`, beating `field_rrc` `69.64%` val acc on validation).

---

## 5. Model Comparison Table & Old (`v3.2` Checkpoint) vs Retrained (`v3.4`) on Frozen Test (`n = 301`)

| Metric | **EfficientNet-B0 (`v3.4` New)** *(Primary)* | *EffNet-B0 (`v3.2` Old)* | **MobileNetV3-Small (`v3.4` New)** | *MobNetV3-S (`v3.2` Old)* |
| :--- | :---: | :---: | :---: | :---: |
| **Parameters** | **4,034,449** (`4.03 M`) | `4,034,449` | **1,539,381** (`1.54 M`) | `1,539,381` |
| **Best Validation Accuracy / Macro-F1** | **75.91% / 0.7554** (`v3.4 val`) | `76.28%` (`v3.2 val`) | **71.29% / 0.6941** (`v3.4 val`) | `67.31%` (`v3.2 val`) |
| **Test Accuracy (`n = 301` Frozen)** | **70.76%** (`213 / 301`, **`+0.33 pp`**) | `70.43%` (`212 / 301`) | **63.12%** (`190 / 301`, `-2.66 pp`) | `65.78%` (`198 / 301`) |
| **Field (`277`) / Lab (`24`) Accuracy** | **68.23%** / **100.00%** | `68.59%` / `91.67%` | **60.65%** / **91.67%** | `63.54%` / `91.67%` |
| **Weighted Precision / Recall / F1** | **0.7031 / 0.7076 / 0.6970** | `0.7050 / 0.7043 / 0.6970` | **0.6291 / 0.6312 / 0.6042** | `0.6599 / 0.6578 / 0.6473` |
| **Macro Precision / Recall / F1** | **0.6980 / 0.6925 / 0.6869** | `0.6988 / 0.6946 / 0.6885` | **0.6321 / 0.6132 / 0.5939** | `0.6552 / 0.6432 / 0.6366` |
| **Weakest-5 Mean F1 (`n = 69` Support)** | **0.3884** (**`+0.0449`**) | `0.3435` | **0.2059** (`-0.0876`) | `0.2935` |
| **Optimal Temperature (`T`, Val-Fitted)** | **1.153** | `1.281` | **1.113** | `1.520` |
| **Raw → Calibrated ECE** | `8.01%` → **`4.16%`** (`−48.06%`) | `13.92%` → `8.35%` | `8.99%` → **`5.15%`** (`−42.71%`) | `14.91%` → `6.27%` |
| **Brier Score (`Raw` → `Cal`)** | `0.4269` → **`0.4197`** | `0.4323` → `0.4134` | `0.5133` → **`0.5057`** | `0.5077` → `0.4697` |
| **Isolated Eval CPU (`b=1, 1t`, `20`w/`200`r)** | `34.04 ms` (`med 32.35, p95 50.36`) | `19.71 ms` *(turbo burst)* | `8.50 ms` (`med 7.72, p95 12.99`) | `4.77 ms` *(turbo burst)* |
| **Controlled Interleaved CPU (`b=1, 1t`, `20`w/`200`r)** | **37.49 ms** (`med 38.28`) | `37.36 ms` (`med 38.25`) | **8.91 ms** (`med 9.07`) | `8.86 ms` (`med 8.83`) |
| **Multi-Thread CPU (`b=1, 10t`) / Batched (`b=16`)** | `17.58 ms` / `15.39 ms/img` | `13.68 ms` / `12.98 ms` | `7.14 ms` / `2.44 ms/img` | `5.22 ms` / `1.86 ms` |

**Primary Model Verdict:** **EfficientNet-B0 (`efficientnet_b0`, `v2.2.0`)** is the primary model (`DEFAULT_MODEL=efficientnet_b0`), improving overall test accuracy (`70.76%` vs `70.43%`), nearly halving calibrated ECE (`4.16%` vs `8.35%`), achieving `100%` on lab studio samples, and raising weakest-5 mean F1 by `+0.0449` (`0.3435 → 0.3884`) on the frozen test set. **`MobileNetV3-Small` (`v2.2.0`)** improved validation accuracy (`71.29%` vs `67.31%`), calibration (`5.15%` vs `6.27%` ECE), and non-zero `tomato_bacterial_spot` recall (`0.0000 → 0.1333` F1), though its frozen test accuracy regressed `-2.66 pp` (`65.78% → 63.12%`).

---

## 6. Per-Class Precision, Recall & F1-Score (`v3.4`, `n = 301`)

| Idx | Class Name | EffNet-B0 Precision | EffNet-B0 Recall | EffNet-B0 F1 | MobileNetV3-S Precision | MobileNetV3-S Recall | MobileNetV3-S F1 | Support |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :-: |
| 0 | `apple_black_rot` | 1.0000 | 1.0000 | 1.0000 | 0.9167 | 0.9167 | 0.9167 | 12 |
| 1 | `apple_cedar_apple_rust` | 0.7000 | 0.5000 | 0.5833 | 0.5714 | 0.2857 | 0.3810 | 14 |
| 2 | `apple_healthy` | 0.8462 | 0.7857 | 0.8148 | 0.7647 | 0.9286 | 0.8387 | 14 |
| 3 | `apple_scab` | 0.5625 | 0.6000 | 0.5806 | 0.5238 | 0.7333 | 0.6111 | 15 |
| 4 | `corn_common_rust` | 0.9412 | 0.8889 | 0.9143 | 0.8000 | 0.6667 | 0.7273 | 18 |
| 5 | `corn_healthy` | 0.9167 | 0.9167 | 0.9167 | 1.0000 | 0.9167 | 0.9565 | 12 |
| 6 | `corn_northern_leaf_blight` | 0.8750 | 0.9655 | 0.9180 | 0.6842 | 0.8966 | 0.7761 | 29 |
| 7 | `grape_black_rot` | 0.9000 | 0.7500 | 0.8182 | 0.6154 | 0.6667 | 0.6400 | 12 |
| 8 | `grape_esca_black_measles` | 1.0000 | 0.9167 | 0.9565 | 0.9167 | 0.9167 | 0.9167 | 12 |
| 9 | `grape_healthy` | 0.9231 | 1.0000 | 0.9600 | 0.6667 | 0.8333 | 0.7407 | 12 |
| 10 | `pepper_bell_bacterial_spot` | 0.4545 | 0.4545 | 0.4545 | 0.6667 | 0.1818 | 0.2857 | 11 |
| 11 | `pepper_bell_healthy` | 0.6111 | 0.9167 | 0.7333 | 0.5882 | 0.8333 | 0.6897 | 12 |
| 12 | `potato_early_blight` | 0.4444 | 0.2667 | 0.3333 | 0.2000 | 0.0667 | 0.1000 | 15 |
| 13 | `potato_healthy` | 0.7059 | 0.8571 | 0.7742 | 0.7500 | 0.8571 | 0.8000 | 14 |
| 14 | `potato_late_blight` | 0.4286 | 0.4000 | 0.4138 | 0.3333 | 0.5333 | 0.4103 | 15 |
| 15 | `tomato_bacterial_spot` | 0.3750 | 0.2308 | 0.2857 | 0.5000 | 0.0769 | 0.1333 | 13 |
| 16 | `tomato_early_blight` | 0.4545 | 0.4545 | 0.4545 | 0.1111 | 0.0909 | 0.1000 | 11 |
| 17 | `tomato_healthy` | 0.5000 | 0.2727 | 0.3529 | 1.0000 | 0.4545 | 0.6250 | 11 |
| 18 | `tomato_late_blight` | 0.7333 | 0.6875 | 0.7097 | 0.5238 | 0.6875 | 0.5946 | 16 |
| 19 | `tomato_septoria_leaf_spot` | 0.5000 | 0.7619 | 0.6038 | 0.6087 | 0.6667 | 0.6364 | 21 |
| 20 | `tomato_yellow_leaf_curl_virus` | 0.7857 | 0.9167 | 0.8462 | 0.5333 | 0.6667 | 0.5926 | 12 |

---

## 7. Confusion Matrices (21×21, Rows = True Label, Columns = Predicted Label)

### EfficientNet-B0 Confusion Matrix (`213` correct, `88` misclassified)
```text
      0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15 16 17 18 19 20
 0 [ 12  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0 ]
 1 [  0  7  0  4  1  0  0  0  0  0  0  1  1  0  0  0  0  0  0  0  0 ]
 2 [  0  1 11  1  0  0  0  0  0  0  0  1  0  0  0  0  0  0  0  0  0 ]
 3 [  0  1  2  9  0  0  0  0  0  0  1  0  1  0  0  0  0  0  0  1  0 ]
 4 [  0  0  0  0 16  0  2  0  0  0  0  0  0  0  0  0  0  0  0  0  0 ]
 5 [  0  0  0  0  0 11  0  0  0  0  0  0  0  0  0  0  0  1  0  0  0 ]
 6 [  0  1  0  0  0  0 28  0  0  0  0  0  0  0  0  0  0  0  0  0  0 ]
 7 [  0  0  0  0  0  0  0  9  0  1  0  0  0  0  0  0  0  0  0  1  1 ]
 8 [  0  0  0  0  0  0  0  0 11  0  0  0  0  0  0  1  0  0  0  0  0 ]
 9 [  0  0  0  0  0  0  0  0  0 12  0  0  0  0  0  0  0  0  0  0  0 ]
10 [  0  0  0  0  0  0  0  1  0  0  5  2  0  0  1  0  0  0  0  2  0 ]
11 [  0  0  0  0  0  0  0  0  0  0  1 11  0  0  0  0  0  0  0  0  0 ]
12 [  0  0  0  2  0  0  0  0  0  0  0  0  4  2  4  1  2  0  0  0  0 ]
13 [  0  0  0  0  0  0  0  0  0  0  0  0  0 12  1  0  0  1  0  0  0 ]
14 [  0  0  0  0  0  0  0  0  0  0  1  0  3  1  6  0  0  0  3  1  0 ]
15 [  0  0  0  0  0  0  1  0  0  0  2  0  0  0  0  3  1  0  0  5  1 ]
16 [  0  0  0  0  0  0  1  0  0  0  0  0  0  0  0  0  5  0  1  4  0 ]
17 [  0  0  0  0  0  1  0  0  0  0  0  2  0  2  1  0  0  3  0  1  1 ]
18 [  0  0  0  0  0  0  0  0  0  0  0  0  0  0  1  0  2  1 11  1  0 ]
19 [  0  0  0  0  0  0  0  0  0  0  1  0  0  0  0  3  1  0  0 16  0 ]
20 [  0  0  0  0  0  0  0  0  0  0  0  1  0  0  0  0  0  0  0  0 11 ]
```

### MobileNetV3-Small Confusion Matrix (`190` correct, `111` misclassified)
```text
      0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15 16 17 18 19 20
 0 [ 11  0  0  0  0  0  0  0  0  1  0  0  0  0  0  0  0  0  0  0  0 ]
 1 [  0  4  0  5  0  0  0  0  0  0  0  1  1  0  1  0  1  0  0  1  0 ]
 2 [  0  0 13  0  0  0  0  0  0  0  0  1  0  0  0  0  0  0  0  0  0 ]
 3 [  0  1  1 11  0  0  0  2  0  0  0  0  0  0  0  0  0  0  0  0  0 ]
 4 [  0  0  0  0 12  0  6  0  0  0  0  0  0  0  0  0  0  0  0  0  0 ]
 5 [  0  0  0  0  0 11  1  0  0  0  0  0  0  0  0  0  0  0  0  0  0 ]
 6 [  0  0  0  0  3  0 26  0  0  0  0  0  0  0  0  0  0  0  0  0  0 ]
 7 [  0  0  0  0  0  0  0  8  0  3  0  0  1  0  0  0  0  0  0  0  0 ]
 8 [  0  0  0  0  0  0  0  0 11  0  0  0  0  0  1  0  0  0  0  0  0 ]
 9 [  0  0  0  1  0  0  0  1  0 10  0  0  0  0  0  0  0  0  0  0  0 ]
10 [  1  1  0  0  0  0  1  0  0  0  2  3  0  0  1  0  0  0  0  1  1 ]
11 [  0  0  2  0  0  0  0  0  0  0  0 10  0  0  0  0  0  0  0  0  0 ]
12 [  0  1  0  2  0  0  0  0  0  0  0  0  1  2  6  0  1  0  1  0  1 ]
13 [  0  0  0  0  0  0  0  0  0  0  0  0  0 12  1  0  0  0  0  0  1 ]
14 [  0  0  1  0  0  0  0  0  0  0  0  0  0  0  8  0  1  0  4  1  0 ]
15 [  0  0  0  1  0  0  1  0  0  0  1  0  1  0  0  1  3  0  1  2  2 ]
16 [  0  0  0  1  0  0  2  0  0  0  0  0  0  0  1  0  1  0  2  3  1 ]
17 [  0  0  0  0  0  0  1  0  1  1  0  0  0  1  1  0  0  5  0  0  1 ]
18 [  0  0  0  0  0  0  0  0  0  0  0  0  0  1  3  0  1  0 11  0  0 ]
19 [  0  0  0  0  0  0  0  2  0  0  0  0  1  0  1  1  1  0  1 14  0 ]
20 [  0  0  0  0  0  0  0  0  0  0  0  2  0  0  0  0  0  0  1  1  8 ]
```

---

## 8. Calibration Reliability & Preserved `v3.2` MobileNet Candidate

Across all frozen test predictions (`n = 301`), temperature scaling on `processed/val` cuts both Expected Calibration Error (ECE) and multi-class Brier score:

- **EfficientNet-B0 (`v3.4`, `T = 1.153`) High-Confidence Calibrated Bins ([`ml/outputs/efficientnet_b0_calibration_report.json`](../ml/outputs/efficientnet_b0_calibration_report.json)):**
  - `[0.50–0.60]` (`n = 22`): accuracy `0.5909`, mean confidence `0.5597` (`gap = 0.0312`)
  - `[0.60–0.70]` (`n = 31`): accuracy `0.5806`, mean confidence `0.6596` (`gap = 0.0789`)
  - `[0.70–0.80]` (`n = 36`): accuracy `0.7778`, mean confidence `0.7535` (`gap = 0.0243`)
  - `[0.80–0.90]` (`n = 52`): accuracy `0.8269`, mean confidence `0.8638` (`gap = 0.0369`)
  - `[0.90–1.00]` (`n = 101`): accuracy `0.9307`, mean confidence `0.9481` (`gap = 0.0174`)
- **Preserved `MobileNetV3-Small v3.2` Candidate:** Archived untouched at [`ml/models/candidates/mobilenet_v3_small_v32.pth`](../ml/models/candidates/mobilenet_v3_small_v32.pth) with its evaluation & calibration JSONs in [`ml/outputs/candidates/`](../ml/outputs/candidates/) (`65.78%` frozen test accuracy, `0.6473` weighted F1, `T = 1.520`, `6.27%` calibrated ECE, Brier `0.5077 → 0.4697`) as a compact comparison baseline.

---

## 9. Production Release & Live Deployment Record (`v2.2.0` / `v3.4`)

- **GitHub `main` Release Commit:** [`40e8fbe8ce0fcfe8ac8afebd16c73c8292164cf4`](https://github.com/Tensai-Kartik/PlantCare/commit/40e8fbe8ce0fcfe8ac8afebd16c73c8292164cf4)
- **Confirmed Render Backend (`https://plantcare-yppi.onrender.com`):** Deployed `v2.2.0` / dataset `3.4` (`default_model = "efficientnet_b0"`, `T = 1.153`, `70.76%` test acc). Verified `/health` (`200`), `/api/health` (`200`), `/api/models` (`200`, `v2.2.0`), `OPTIONS /api/analyze` CORS (`200`, `access-control-allow-origin: *`), `/api/quality-check` (`200`), `/api/analyze-example/tomato_early_blight?enable_model_comparison=true` (`200`, `99.5%`, `known_high`, Grad-CAM & `AGREED` consensus), model switching (`mobilenet_v3_small` `T = 1.113`, `invalid_model_xyz` fallback), upload limits (`400` empty/corrupt, `413` >10 MB), and `3` consecutive multi-model comparison bursts with secondary `resnet18` weight unloading and **0 `502`/`503` worker crashes**.
- **Confirmed Vercel Frontend (`https://plantcare-inky.vercel.app/`):** HTTP `200` on Vite SPA HTML and assets (`/assets/index-uxeEp83k.js`, `/assets/index-CMYtXyPR.css`, `/examples/tomato_early_blight.jpg`); compiled JS bundle confirmed targeting `https://plantcare-yppi.onrender.com/api` with `v2.2.0` / `70.76%` / `T = 1.153` metadata. *(Interactive Chrome DevTools inspection remained unavailable on the verification host because Chrome remote debugging `DevToolsActivePort` was not active.)*

---

## Unresolved / Caveat Items

1. **Remaining Solanaceae Field Confusion**: While `EfficientNet-B0 (v3.4)` improved `tomato_early_blight` (`+0.1212` → `0.4545`) and `potato_late_blight` (`+0.0690` → `0.4138`), `tomato_bacterial_spot` (`0.2857` EffNet-B0; `0.1333` MobileNet) and `potato_early_blight` (`0.3333`) remain constrained by `61–70` clean training samples and lesion similarity to Septoria/Late Blight.
2. **MobileNetV3-Small Test Regression vs Validation Gain**: `MobileNetV3-Small (v3.4)` improved validation accuracy (`71.29%` vs `67.31%`), calibration ECE (`5.15%` vs `6.27%`), and `tomato_bacterial_spot` (`0.1333` vs `0.0000`), but regressed `-2.66 pp` on the frozen `301`-image test set (`63.12%` vs `65.78%`). Because test scores must never guide checkpoint selection, `EfficientNet-B0` should be used for production inference.
3. **Train-Only External Field Examples**: Validation ablations showed that adding `129` single-region field photos (`PlantCity`, `Laizer`, `Shabrina Phytopthora`) strictly to `train` shifted `train` priors away from multi-source `val` (`68.65%` vs `70.96%` `inv_sqrt` val acc), so those additions were excluded from `v3.4`.
4. **ResNet-18 legacy checkpoint & threshold validation report**: `resnet18` (`v1.2.0` synthetic) metrics remain `null`, and `threshold_validation_report.json` predates `v3.0`–`v3.4`.
