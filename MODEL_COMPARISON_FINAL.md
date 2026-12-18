# PlantCare Final Comparative Investigation (`v3.2` vs `v3.4`)

> **Executive Summary:** On the untouched frozen **`n = 301`** test split (`ml/dataset/processed/test`), identical single-process interleaved A/B benchmarking proves the reported `v3.2 → v3.4` average latency shift (`19.71 → 34.04 ms` EffNet-B0; `4.77 → 8.50 ms` MobNetV3-S) came from **Windows 11 Intel hybrid P-core/E-core single-thread scheduling and thermal state**, not model weights or preprocessing (**interleaved `threads=1`: `37.36 vs 37.49 ms` and `8.86 vs 8.91 ms`**). **`EfficientNet-B0 (v3.4)`** remains the strongest production model (`70.76%` test acc, **`4.16%` calibrated ECE**, `+0.0449` weak-5 F1 gain), while **`MobileNetV3-Small (v3.2)`** (`65.78%` test acc, `0.6473` wF1) is retained at [`ml/models/candidates/mobilenet_v3_small_v32.pth`](ml/models/candidates/mobilenet_v3_small_v32.pth) as the stronger lightweight test candidate until a superior compact model is demonstrated.

---

## 1. CPU Latency Investigation (`19.71 → 34.04 ms` & `4.77 → 8.50 ms`)

### Architectural & Pipeline Parity Verification
- **Identical Weight Topologies (`inspect_ckpt`):**
  - `efficientnet_b0`: **`4,034,449` parameters**, **`360` state_dict tensors**, `img_size = 224` across `v3.2`, `ml/models/efficientnet_b0_best.pth` (`v3.4`), and `backend/model_weights/efficientnet_b0.pth` (`0.0` tensor max diff between `ml/models` and exported `backend/model_weights`).
  - `mobilenet_v3_small`: **`1,539,381` parameters**, **`244` state_dict tensors**, `img_size = 224` across `v3.2`, `v3.4`, and `backend/model_weights`.
- **Identical Preprocessing & Benchmark Code:** [`ml/scripts/evaluate.py`](ml/scripts/evaluate.py) (`Resize(224,224) + ToTensor + ImageNet Normalize`, `torch.set_num_threads(n_threads)` matching [`backend/app/main.py`](backend/app/main.py#L13) `torch.set_num_threads(1)`, `warmup=20`, `reps=200`, `dummy = torch.randn(1, 3, 224, 224)`) was unchanged between `v3.2` and `v3.4` evaluations.

### Identical Single-Process A/B Benchmark Results (`b = 1`)
Environment: `Windows-11-10.0.26300-SP0`, `Intel64 Family 6 Model 183 Stepping 1` (hybrid P/E-core Intel CPU, `os.cpu_count = 16`, `default_threads = 10`), PyTorch `2.13.0+cpu`, `mkldnn = True`:

| Model & Threading (`b = 1`) | Sequential `v3.2` (`30`w/`300`r) | Sequential `v3.4` (`ml/models`) | Sequential `v3.4` (`prod`) | Interleaved A/B `v3.2` (`20`w/`200`r) | Interleaved A/B `v3.4` (`20`w/`200`r) | `min_ms` Range (`1t` Burst) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **EffNet-B0 (`threads = 1`)** | `36.56 ms` (`med 35.98`, `p95 49.48`) | `38.69 ms` (`med 36.15`, `p95 61.47`) | `38.81 ms` (`med 39.04`, `p95 51.28`) | **`37.36 ms`** (`med 38.25`) | **`37.49 ms`** (`med 38.28`) | **`20.53–22.26 ms`** |
| **EffNet-B0 (`threads = 10`)** | `19.41 ms` (`med 18.92`, `p95 23.06`) | `19.60 ms` (`med 19.47`, `p95 23.60`) | `19.41 ms` (`med 19.24`, `p95 23.45`) | **`19.82 ms`** (`med 19.74`) | **`19.99 ms`** (`med 19.67`) | `15.07–15.55 ms` |
| **MobNetV3-S (`threads = 1`)** | `8.94 ms` (`med 8.93`, `p95 12.77`) | `11.24 ms` (`med 11.58`, `p95 17.06`) | `13.37 ms` (`med 13.53`, `p95 16.25`) | **`8.86 ms`** (`med 8.83`) | **`8.91 ms`** (`med 9.07`) | **`4.96–7.61 ms`** |
| **MobNetV3-S (`threads = 10`)** | `7.77 ms` (`med 7.47`, `p95 10.32`) | `7.64 ms` (`med 7.26`, `p95 9.99`) | `7.45 ms` (`med 7.22`, `p95 9.65`) | **`7.68 ms`** (`med 7.27`) | **`7.59 ms`** (`med 7.18`) | `5.27–5.58 ms` |

- **Root Cause Conclusion:** Under identical interleaved A/B timing in the same process, `v3.2` and `v3.4` differ by **`0.13 ms` (`0.35%`)** on `EfficientNet-B0` and **`0.05 ms` (`0.56%`)** on `MobileNetV3-Small`. Notice `threads=10` stays tight (`19.4–20.0 ms` and `7.2–7.8 ms`) because work spans P-cores, whereas `threads=1` exhibits a **bimodal P-core turbo (`min 20.53 ms` / `4.96 ms`, matching the earlier `19.71 ms` / `4.77 ms` run) vs E-core / lower-power P-state (`med 36–39 ms` / `8.9–13.5 ms`)** shift induced by Windows 11 single-thread scheduling and CPU thermal state immediately following the 39-minute training run.

---

## 2. EfficientNet-B0 Analysis: Accuracy Gain (`+0.33 pp`) vs Macro-F1 Dip (`-0.0016`)

Comparing `EfficientNet-B0 v3.2` vs `v3.4` on the identical `n = 301` frozen test set:
- **Overall Metrics:** Accuracy improved **`70.43% → 70.76%`** (`212 → 213` correct), Weighted F1 stayed **`0.6970 → 0.6970`**, and Macro F1 shifted **`0.6885 → 0.6869`** (`-0.0016`). Field-only accuracy shifted `68.59% → 68.23%` (`-1` image) while Lab accuracy reached **`100.00%`** (`24/24`, up from `91.67%`).
- **Why Accuracy Rose While Macro-F1 Dipped:** Sample-weighted gains occurred in larger/mid-sized classes (`corn_northern_leaf_blight` `n=29: +0.0328` to `0.9180`; `corn_common_rust` `n=18: +0.0572` to `0.9143`; `potato_late_blight` `n=15: +0.0690` to `0.4138`; `apple_cedar_apple_rust` `n=14: +0.0616` to `0.5833`), plus `tomato_early_blight` (`+0.1212` to `0.4545`), `tomato_yellow_leaf_curl_virus` (`+0.0636` to `0.8462`), and `pepper_bell_bacterial_spot` (`+0.0378` to `0.4545`). Because Macro-F1 weights all 21 classes equally (`1/21`), precision losses in smaller (`n=11–15`) classes offset the accuracy gain.

### Class Gains & Losses (`12` Improved, `8` Regressed, `1` Tied)
- **Top Gainers (F1):** `tomato_early_blight` (`+0.1212`: `0.3333 → 0.4545`), `potato_late_blight` (`+0.0690`: `0.3448 → 0.4138`), `tomato_yellow_leaf_curl_virus` (`+0.0636`), `apple_cedar_apple_rust` (`+0.0616`), `corn_common_rust` (`+0.0572`), `grape_esca_black_measles` (`+0.0398`), `pepper_bell_bacterial_spot` (`+0.0378`), `corn_northern_leaf_blight` (`+0.0328`), `corn_healthy` (`+0.0278`), `potato_healthy` (`+0.0242`), `potato_early_blight` (`+0.0107`), `grape_healthy` (`+0.0035`).
- **Top Regressions (F1):** `apple_scab` (`-0.1394`), `pepper_bell_healthy` (`-0.1238`), `grape_black_rot` (`-0.1049`), `tomato_healthy` (`-0.0915`), `apple_healthy` (`-0.0741`), `tomato_septoria_leaf_spot` (`-0.0184`), `tomato_late_blight` (`-0.0176`), `tomato_bacterial_spot` (`-0.0143`).

### Deep Dive: `apple_scab` and `pepper_bell_healthy`
1. **`apple_scab` (`F1 0.7200 → 0.5806`, Precision `0.9000 → 0.5625`, Recall `0.6000 → 0.6000`):**
   - **Recall did not change (`9/15`):** Gained `2` TPs (`apple_scab/pd_0063.jpg`, `pd_0079.jpg`) and lost `2` TPs (`pd_0075.jpg` → `tomato_septoria_leaf_spot`; `pd_0091.jpg` → `apple_healthy`).
   - **Precision collapsed due to `6` net new False Positives (`1 → 7` FPs):** `v3.2` had only `1` FP (`apple_cedar_apple_rust/pd_0065.jpg`), whereas `v3.4` misclassified **`4` `apple_cedar_apple_rust` leaves** (`pd_0053`, `pd_0065`, `pd_0085`, `pd_0086`), `apple_healthy/pd_0001.jpg`, and `2` `potato_early_blight` leaves (`pd_0084`, `pd_0113`) as `apple_scab`.
2. **`pepper_bell_healthy` (`F1 0.8571 → 0.7333`, Precision `0.7500 → 0.6111`, Recall `1.0000 → 0.9167`):**
   - Lost `1` TP (`pepper_bell_healthy/pd_0030.jpg` → `pepper_bell_bacterial_spot`), while **False Positives rose `4 → 7`**: adding `apple_cedar_apple_rust/pd_0020.jpg`, `tomato_healthy/pd_0007.jpg`, and `tomato_yellow_leaf_curl_virus/pd_0002.jpg` to the existing `4` FPs (`apple_healthy/pd_0016`, `pepper_bell_bacterial_spot/pd_0047 & 0048`, `tomato_healthy/pd_0012`). Notice `pepper_bell_healthy` received a **`1.0807` `inv_sqrt` loss weight** (`n_train = 55`), which combined with `RandomResizedCrop` crops of green unspotted leaf regions increased false-positive healthy predictions.

---

## 3. MobileNetV3-Small `v3.4` Regression Analysis (`65.78% → 63.12%`)

Across **`13` deteriorating classes (`7` improved, `1` tied)**, comparing all three MobileNet checkpoints illuminates exact causes:

| Checkpoint | Augment | Loss Weight / LS | `best_ep` / `val_acc` / `val_mF1` | `test_acc` | `wF1` | `mF1` | `Weak-5 mF1` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`mob_v32` (Retained Candidate)** | `baseline` `Resize(224)` | Unweighted CE (`LS=0`) | `12 / 12` (`67.31%` / —) | **`65.78%`** | **`0.6473`** | **`0.6366`** | **`0.2935`** |
| `mob_v34_field` (Run 1) | `field_rrc` (`0.55..1.0`+blur+erase) | `inv_sqrt` CE (`LS=0.05`) | `17 / 18` (`69.64%` / `0.6822`) | `64.45%` | `0.6349` | `0.6207` | — |
| `mob_v34_light` (Deployed `v3.4`) | `light_rrc` (`0.70..1.0`, no blur/erase) | `inv_sqrt` CE (`LS=0.05`) | `10 / 20` (`71.29%` / `0.6941`) | `63.12%` | `0.6042` | `0.5939` | `0.2059` |

1. **Validation Selection Noise (`mob_v34_light` Ep-10 Spike):** `mob_v34_light` jumped abruptly from `63.70%` (Ep 9) to `71.29%` (Ep 10, mid CosineLR schedule), then immediately settled at `67.66%–69.31%` (`Ep 11..17`) before early stopping at Ep 17. Stopping on a high-LR mid-epoch spike yielded poorer test generalization (`63.12%`) than the smoother Ep-17 convergence of `mob_v34_field` (`64.45%`) or unweighted `mob_v32` (`65.78%`).
2. **`inv_sqrt` Class Weights Under Low Backbone Capacity (`1.54 M` Params):** `inv_sqrt` weights spanned `0.7002` (`corn_northern_leaf_blight`, `n=131`) to `1.1817` (`pepper_bell_bacterial_spot`, `n=46`) and `1.1009` (`tomato_healthy`, `n=53`). Instead of boosting recall on rare classes, `pepper_bell_bacterial_spot` (`0.4444 → 0.2857`, `-0.1587`), `potato_early_blight` (`0.3333 → 0.1000`, `-0.2333`), `apple_cedar_apple_rust` (`0.5833 → 0.3810`, `-0.2024`), `tomato_early_blight` (`0.2759 → 0.1000`, `-0.1759`), and `tomato_yellow_leaf_curl_virus` (`0.6923 → 0.5926`, `-0.0997`) all lost substantial precision/recall.
3. **Only Positive Weak-Class Signal & Complete `13`-Class Confusion Breakdown:** `mob_v34_light` lifted **`tomato_bacterial_spot`** off zero (`0.0000 → 0.1333`, `P=0.5000, R=0.0769`, `1/13` vs `0/13` in both `v3.2` and `v3.4_field`), plus gained in `grape_black_rot` (`+0.0400`), `corn_healthy` (`+0.0399`), `grape_esca_black_measles` (`+0.0367`), `potato_healthy` (`+0.0258`), `tomato_septoria_leaf_spot` (`+0.0241`), and `apple_healthy` (`+0.0054`) (`apple_scab` tied at `0.6111`). Across the **13 deteriorating classes**, confusion matrices show severe intra-crop & false-healthy collapse rather than random errors:
   - `potato_early_blight` (`-0.2333`, TP `4 → 1`): `potato_late_blight` errors doubled (`3 → 6`), plus `potato_healthy` (`0 → 2`).
   - `apple_cedar_apple_rust` (`-0.2023`, TP `7 → 4`): shifted into `apple_scab` (`4 → 5`).
   - `tomato_early_blight` (`-0.1759`, TP `4 → 1`): lost predictions to `tomato_septoria_leaf_spot` (`3`), `tomato_late_blight` (`0 → 2`), and `corn_northern_leaf_blight` (`1 → 2`).
   - `pepper_bell_bacterial_spot` (`-0.1587`, TP `4 → 2`): collapsed into `pepper_bell_healthy` (`2 → 3`).
   - Remaining 9 regressions: `tomato_yellow_leaf_curl_virus` (`-0.0997`, TP `9 → 8`), `apple_black_rot` (`-0.0833`, `12 → 11`, `1` `grape_healthy`), `corn_northern_leaf_blight` (`-0.0764`, TP unchanged `26`, precision hurt by `corn_common_rust` FPs `4 → 6`), `corn_common_rust` (`-0.0727`, TP `14 → 12`, `6` NLB), `pepper_bell_healthy` (`-0.0376`, TP `12 → 10`, `2` `apple_healthy`), `tomato_late_blight` (`-0.0304`, TP `10 → 11`, precision hurt by `potato_late_blight` FPs), `grape_healthy` (`-0.0212`), `tomato_healthy` (`-0.0066`), and `potato_late_blight` (`-0.0035`).

---

## 4. Calibration & Probability Quality Audit (NLL, Brier, ECE, MCE & Reliability)

Evaluated across `n = 301` frozen test samples (`raw T = 1.0` vs validation-fitted optimal `T`):

| Model (`T`) | Raw NLL → Cal NLL (`Δ`) | Raw Brier → Cal Brier (`Δ`) | Raw ECE → Cal ECE (`Δ`) | Raw MCE → Cal MCE | `MeanConf − Acc` (`Raw` → `Cal`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`eff_v32` (`1.281`)** | `1.0511 →` **`0.9596`** (`-0.0915`) | `0.4323 →` **`0.4134`** (`-0.0189`) | `0.1392 → 0.0835` (`-0.0557`) | `0.3432 → 0.1814` | `+12.72 pp → +6.98 pp` |
| **`eff_v34` (`1.153`)** | `1.0689 → 1.0420` (`-0.0269`) | `0.4269 → 0.4197` (`-0.0072`) | `0.0801 →` **`0.0416`** (`-0.0385`) | `0.1882 →` **`0.1689`** | `+8.01 pp →` **`+2.96 pp`** |
| **`mob_v32` (`1.520`)** | `1.3146 →` **`1.1241`** (`-0.1905`) | `0.5077 →` **`0.4697`** (`-0.0380`) | `0.1491 → 0.0627` (`-0.0864`) | `0.2255 → 0.2508` | `+14.91 pp → +4.56 pp` |
| `mob_v34_field` (`1.081`) | `1.2547 → 1.2363` (`-0.0184`) | `0.4709 → 0.4665` (`-0.0044`) | `0.0822 → 0.0526` (`-0.0296`) | `0.2135 → 0.1891` | `+7.85 pp → +5.11 pp` |
| **`mob_v34_light` (`1.113`)** | `1.3979 → 1.3644` (`-0.0335`) | `0.5133 → 0.5057` (`-0.0076`) | `0.0899 →` **`0.0515`** (`-0.0384`) | `0.2324 → 0.1764` | `+8.13 pp → +4.27 pp` |

### Key Conclusions on Probability Quality
1. **Temperature scaling improves ALL proper scoring rules (`NLL`, `Brier`, and `ECE`) simultaneously within every single model**, not just ECE: negative shifts in both `NLL` (`-0.0269` to `-0.1905`) and `Brier` (`-0.0044` to `-0.0380`) confirm improved full-distribution probabilistic calibration.
2. **Effect of `label_smoothing = 0.05` (`v3.4` vs `v3.2`):** On `EfficientNet-B0`, `eff_v34` achieved **half the calibrated ECE (`4.16%` vs `8.35%`)**, lower MCE (`16.89%` vs `18.14%`), lower Raw Brier (`0.4269` vs `0.4323`), and much tighter overconfidence (`+2.96 pp` vs `+6.98 pp`). Conversely, `eff_v32`'s sharper correct logits achieved slightly lower **Calibrated NLL (`0.9596` vs `1.0420`)** and **Calibrated Brier (`0.4134` vs `0.4197`)** because label smoothing injects a deliberate `0.05` uncertainty floor even on easy leaves.
3. **Reliability Diagram Comparison (`EfficientNet-B0` High-Confidence Bins `[0.50, 1.00]`):**
   - `eff_v34` (Calibrated): `[0.50-0.60]` `n=22, gap=0.031` | `[0.60-0.70]` `n=31, gap=0.079` | `[0.70-0.80]` `n=36, acc=0.778, conf=0.753, gap=0.024` | `[0.80-0.90]` `n=52, acc=0.827, conf=0.864, gap=0.037` | `[0.90-1.00]` `n=101, acc=0.931, conf=0.948, gap=0.017`.
   - `eff_v32` (Calibrated): `[0.70-0.80]` `gap=0.053`, `[0.80-0.90]` `gap=0.130`, `[0.90-1.00]` `n=139, acc=0.921, conf=0.967, gap=0.046`.
   - `eff_v34` directly aligns PlantCare's `[0.75, 1.00]` `known_high` threshold band with empirical accuracy (`82.7–93.1%`).

---

## 5. Production Configuration, Preserved Candidate & Consistency Audit

- **Production Default Decision:** Keep **`EfficientNet-B0` (`v2.2.0` / `v3.4`)** as `DEFAULT_MODEL = "efficientnet_b0"` (`70.76%` test accuracy, `4.16%` Calibrated ECE, `T = 1.153`, `+0.0449` weak-5 mean F1 improvement).
- **Retained Comparison Candidate (`MobileNetV3-Small v3.2`):** Archived permanently at [`ml/models/candidates/mobilenet_v3_small_v32.pth`](ml/models/candidates/mobilenet_v3_small_v32.pth) alongside [`ml/outputs/candidates/`](ml/outputs/candidates/) (`65.78%` test acc, `0.6473` wF1, `T = 1.520`, `1.1241` NLL, `0.4697` Brier) while preserving `v3.4` deployed weights/test split untouched until a better lightweight model (`>66%` test, `<5%` ECE) is trained and verified on validation.
- **Cross-Stack Consistency Audit (`audit_full_consistency.py`):**
  - Confirmed `0.0` tensor weight difference between `ml/models/*_best.pth` and `backend/model_weights/*.pth`.
  - Confirmed exact agreement across [`backend/model_weights/model_metadata.json`](backend/model_weights/model_metadata.json), [`backend/app/core/config.py`](backend/app/core/config.py), [`backend/app/schemas/analysis.py`](backend/app/schemas/analysis.py), [`backend/app/services/model_registry.py`](backend/app/services/model_registry.py), live `GET /api/models`, [`frontend/src/services/api.ts`](frontend/src/services/api.ts), [`frontend/src/App.tsx`](frontend/src/App.tsx), [`frontend/src/components/results/ResultView.tsx`](frontend/src/components/results/ResultView.tsx), [`README.md`](README.md), [`FINAL_READINESS_REPORT.md`](FINAL_READINESS_REPORT.md), and [`docs/MODEL_EVALUATION_SUMMARY.md`](docs/MODEL_EVALUATION_SUMMARY.md).

---

## 6. Deployment Recommendations & Future Lightweight Plan

1. **Deploy `EfficientNet-B0 (v2.2.0)` as Sole Clinical Screening Model:** Superior accuracy (`+7.64 pp` over `v3.4` MobileNet, `+0.33 pp` over `v3.2`), lowest calibration error (`4.16%` ECE), and strongest weak-class F1 (`0.3884`), with ~`20–39 ms` single-thread (`17–20 ms` multi-thread) CPU inference well inside interactive API budgets.
2. **Next Lightweight Training Cycle (Deferred):** When retraining MobileNetV3-Small, use **`aug_mode = baseline` or gentle `scale=(0.80, 1.0)`**, **remove `inv_sqrt` class weights** (`class_weighting = none` or gentle cap at `1.05` so `pepper_bell_healthy` / `pepper_bell_bacterial_spot` don't over-shift), and require checkpoint selection only in the final CosineLR decay tail (`epoch >= 0.7 * epochs`) or EMA weights to prevent Ep-10 transient spikes.
