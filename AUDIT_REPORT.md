# PlantCare Independent Dataset & Model Audit Report (`v3.1`)

> **Scope:** Historical independent audit snapshot of PlantCare `v3.0` → **`v3.1`**. Superseded by the **`v3.4`** retraining and validation release in [`FINAL_READINESS_REPORT.md`](FINAL_READINESS_REPORT.md) (built on `v3.3` with `17` additional `train`/`val` defects resolved across `2,009` real photographs while preserving the frozen `v3.3` test split `n = 301` untouched).

---

## Executive Summary

Auditing PlantCare `v3.0` (`2,081` images; `1,456` train / `313` val / `312` test) uncovered **demonstrable source-level cross-split leakage** and **27 mislabeled/wrong-crop PlantDoc images** that invalidated clean independence guarantees. All demonstrable dataset, calibration, and benchmarking flaws were fixed in **`v3.1`**:

1. **Source-Level Leakage Fixed**: Repaired PlantVillage `Leaf #` and Corn shot-number `source_group` IDs (`39` PV `Leaf #` groups, `64` Corn shot groups), normalized `1,496` PlantDoc stems, and tightened orientation-invariant perceptual clustering in [`ml/scripts/prepare_data.py`](ml/scripts/prepare_data.py) from `dHash <= 6` to **`dHash <= 10`**.
2. **Label Hygiene Fixed**: Removed **`27`** unambiguously mislabeled PlantDoc files (recorded in `excluded_mislabeled_plantdoc` of [`ml/dataset/source_manifest.json`](ml/dataset/source_manifest.json)), leaving **`2,054`** verified real images split across **`2,043`** source groups into **`1,421` train / `324` val / `309` test** (`0` SHA-256 overlaps, `0` PV `Leaf #` cross-split groups, `0` within-class `dHash <= 10` cross-split pairs).
3. **Calibration & Brier Score Verified**: Validation-fitted (`val`) `float64` NLL temperature scaling reduced test ECE on `EfficientNet-B0` (`T = 1.485`) from **`9.56%` → `6.35%`** (`−33.58%`, Brier `0.3294 → 0.3178`) and on `MobileNetV3-Small` (`T = 1.58`) from **`11.29%` → `4.07%`** (`−63.95%`, Brier `0.4281 → 0.4050`).
4. **Domain Gap Quantified**: On the `n = 309` test split (`245` field + `64` lab), `EfficientNet-B0` achieves **`76.70%`** overall accuracy (**`71.02%`** field vs **`98.44%`** lab), outperforming `MobileNetV3-Small` at **`70.23%`** overall (**`64.08%`** field vs **`93.75%`** lab).
5. **Latency Methodology Standardized**: Single-image (`batch_size = 1`) CPU benchmarks (`warmup_runs = 20`, `repetitions = 200`) now report both default `threads = 10` (`12.90 ms` EffNet-B0 / `5.27 ms` MobNetV3-S) and backend-parity `threads = 1` (`19.86 ms` EffNet-B0 / `4.86 ms` MobNetV3-S) alongside batched (`b = 16`) eval throughput.
6. **Tests & Production Build Verified**: `frontend` builds cleanly (`tsc -b && vite build`, `0` errors); `backend/test_backend.py` passes **100%** with `ENABLE_IMAGENET_VALIDATOR=true`, while **failing `[TEST 2]`** on the synthetic `Food` fixture under the default `ENABLE_IMAGENET_VALIDATOR=false`.

---

## 1. Source-Level Independence Audit & Fixes (`v3.0` → `v3.1`)

### 1.1 Findings on `v3.0` (`2,081` images, `312`-image test set)
Inspecting `ml/dataset/source_manifest.json` (`v3.0`), `spMohanty/PlantVillage-Dataset/leaf_grouping/filtered_leafmaps/*.csv`, filenames, and pairwise perceptual hashes across `train`, `val`, and `test` identified five concrete defects missed by `v3.0`'s `dHash <= 6` grouping:

1. **Missed PlantVillage `Leaf #` Groups (`26` unmapped multi-photo groups)**:
   - Because `leaf_maps` resolution sorted unmapped PV UUIDs ahead of mapped UUIDs, **`14`** `Leaf #` groups in `apple_black_rot` and **`12`** in `potato_healthy` remained unmapped in `v3.0` metadata and were split across `train`/`val`/`test`.
2. **Corn `R.S_HL` Shot-Number Copies (`3` pairs)**:
   - `corn_healthy` contained `R.S_HL` camera shot-number duplicates/derivatives sharing numeric IDs (`0607`, `0646`, `8185`) across splits.
3. **PlantDoc Cross-Split Stem Collisions & Near-Duplicates (`13` stem collisions, `8` `dHash <= 10` pairs)**:
   - `v3.0` treated every PlantDoc image as an independent singleton. Audit found **`13`** cross-split normalized stem collisions and **`8`** cross-split visual pairs within `dHash <= 10` (for example, watermarked Alamy crops `pd_0091`/`pd_0092` (`A60HXN`, `dHash = 8`), and full vs thumbnail pairs `pd_0015`/`pd_0085` (`20130802_111648.jpg`)).
4. **Mislabeled / Wrong-Crop / Wrong-Disease PlantDoc Files (`27` files)**:
   - Auditing original filenames revealed **`27`** unambiguously wrong PlantDoc labels concentrated heavily in Solanaceae blights (`15` `potato_early_blight` files named `late_blight` / `phytophthora_infestans`, `4` in `tomato_septoria_leaf_spot`, `3` in `tomato_healthy` including `basil_2binfected_2bby_2btomato_2bspotted_2bwilt_2bvirus.jpg`, plus `1` each in `pepper_bell_bacterial_spot`, `pepper_bell_healthy`, `potato_late_blight`, `tomato_early_blight`, and `tomato_late_blight`).
5. **`prepare_data.py` Grouping Threshold**:
   - `dHash <= 6` was too strict to link crops, slight resizes, or aspect-ratio edits of the same web photo in PlantDoc.

### 1.2 Fixes Applied in `v3.1`
- Removed all **`27`** mislabeled PlantDoc files from `ml/dataset/raw/` and recorded them under `excluded_mislabeled_plantdoc` in [`ml/dataset/source_manifest.json`](ml/dataset/source_manifest.json) (`2,081` → **`2,054`** images).
- Repaired `source_group` metadata to unify **`39`** PlantVillage `Leaf #` groups, **`64`** Corn shot-number groups, and **`1,496`** normalized PlantDoc stems.
- Updated [`ml/scripts/prepare_data.py`](ml/scripts/prepare_data.py) to cluster at orientation-invariant **`dHash <= 10`** (across original, H-flip, V-flip, 90°/180°/270° rotations), producing **`2,043`** source groups split **`1,421` train / `324` val / `309` test**.

### 1.3 Post-Fix Independence Verification (`v3.1`)
Verified via `scratch/audit_independence.py` and [`ml/dataset/dataset_metadata.json`](ml/dataset/dataset_metadata.json):
- `exact_sha256_train_test`: **`0`**, `exact_sha256_val_test`: **`0`**, `exact_sha256_train_val`: **`0`**
- PlantVillage unmapped files: **`0`**
- Cross-split PlantVillage `Leaf #` groups: **`0`** (all `29` multi-image `Leaf #` groups stayed strictly within single splits)
- Cross-split Corn shot groups & PlantDoc stem groups: **`0`**
- Within-class `dHash <= 10` cross-split pairs: **`0`**
- Cross-class `dHash <= 4` cross-split pairs: **`0`**
- *Remaining minor caveat*: **`6`** PlantDoc pairs share generic smartphone camera-counter filename prefixes (`IMG_xxxx`) across splits, though none fell within `dHash <= 10`. Additionally, the **`105`** pre-existing PlantVillage images (`leaf_0001.jpg`–`leaf_0005.jpg` per class retained from commit `74fc4ef`) lack original UUID filenames, so Leaf-# cross-checking against new PV images relies on perceptual hashing (`min within-class dHash = 12`, `0` pairs `<= 10`).

---

## 2. Per-Class Dataset Distribution (`v3.1`, `2,054` Images)

Counts extracted from [`ml/dataset/source_manifest.json`](ml/dataset/source_manifest.json), [`ml/dataset/dataset_metadata.json`](ml/dataset/dataset_metadata.json), and `ml/dataset/processed/`:

| Idx | Class Name | PlantDoc (Field) | DigiGreen (Field) | Existing PV (Lab) | New PV (Lab) | Total Field | Total Lab | **Total Real** | Source Groups | Split (`Train / Val / Test`) |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 0 | `apple_black_rot` | 0 | 0 | 5 | 75 | 0 | 80 | **80** | 62 | 56 / 12 / 12 |
| 1 | `apple_cedar_apple_rust` | 87 | 0 | 5 | 0 | 87 | 5 | **92** | 86 | 64 / 14 / 14 |
| 2 | `apple_healthy` | 91 | 0 | 5 | 0 | 91 | 5 | **96** | 90 | 68 / 14 / 14 |
| 3 | `apple_scab` | 92 | 0 | 5 | 0 | 92 | 5 | **97** | 95 | 67 / 15 / 15 |
| 4 | `corn_common_rust` | 115 | 0 | 5 | 0 | 115 | 5 | **120** | 105 | 73 / 29 / 18 |
| 5 | `corn_healthy` | 0 | 11 | 5 | 64 | 11 | 69 | **80** | 77 | 56 / 12 / 12 |
| 6 | `corn_northern_leaf_blight` | 184 | 3 | 5 | 0 | 187 | 5 | **192** | 186 | 134 / 29 / 29 |
| 7 | `grape_black_rot` | 63 | 0 | 5 | 12 | 63 | 17 | **80** | 76 | 56 / 12 / 12 |
| 8 | `grape_esca_black_measles` | 0 | 0 | 5 | 75 | 0 | 80 | **80** | 75 | 54 / 14 / 12 |
| 9 | `grape_healthy` | 69 | 0 | 5 | 6 | 69 | 11 | **80** | 78 | 56 / 12 / 12 |
| 10 | `pepper_bell_bacterial_spot` | 67 | 0 | 5 | 7 | 67 | 12 | **79** | 77 | 55 / 12 / 12 |
| 11 | `pepper_bell_healthy` | 60 | 1 | 5 | 13 | 61 | 18 | **79** | 79 | 55 / 12 / 12 |
| 12 | `potato_early_blight` | 101 | 8 | 5 | 0 | 109 | 5 | **114** | 111 | 80 / 17 / 17 |
| 13 | `potato_healthy` | 0 | 27 | 5 | 48 | 27 | 53 | **80** | 64 | 54 / 14 / 12 |
| 14 | `potato_late_blight` | 95 | 8 | 5 | 0 | 103 | 5 | **108** | 107 | 76 / 16 / 16 |
| 15 | `tomato_bacterial_spot` | 108 | 0 | 5 | 0 | 108 | 5 | **113** | 113 | 79 / 17 / 17 |
| 16 | `tomato_early_blight` | 77 | 1 | 5 | 0 | 78 | 5 | **83** | 83 | 59 / 12 / 12 |
| 17 | `tomato_healthy` | 60 | 11 | 5 | 1 | 71 | 6 | **77** | 77 | 53 / 12 / 12 |
| 18 | `tomato_late_blight` | 99 | 2 | 5 | 0 | 101 | 5 | **106** | 105 | 74 / 16 / 16 |
| 19 | `tomato_septoria_leaf_spot` | 133 | 0 | 5 | 0 | 133 | 5 | **138** | 138 | 96 / 21 / 21 |
| 20 | `tomato_yellow_leaf_curl_virus` | 74 | 0 | 5 | 1 | 74 | 6 | **80** | 79 | 56 / 12 / 12 |
| **Total** | **21 Classes** | **1,575** | **72** | **105** | **302** | **1,647** | **407** | **2,054** | **2,043** | **1,421 / 324 / 309** |

---

## 3. Model Comparison, Per-Class Performance, Confusion Matrices & 5 Weakest Classes (`n = 309`)

### 3.1 Overall Comparison (`ml/outputs/*_evaluation.json`)
| Metric | **EfficientNet-B0** (`4.03M` params) | **MobileNetV3-Small** (`1.54M` params) |
| :--- | :---: | :---: |
| **Best Validation Accuracy** | **75.31%** (Epoch 10 / 12) | **70.68%** (Epoch 11 / 12) |
| **Test Accuracy (`n = 309`)** | **76.70%** (`237 / 309`) | **70.23%** (`217 / 309`) |
| **Weighted Precision / Recall / F1** | **0.7653 / 0.7670 / 0.7575** | **0.7021 / 0.7023 / 0.6914** |
| **Macro Precision / Recall / F1** | **0.7727 / 0.7762 / 0.7663** | **0.7173 / 0.7106 / 0.7039** |

*Note:* Both models show moderate training-set memorization by Epoch 12 (`train_acc = 97.61%` vs `val_acc = 74.69%` for `EfficientNet-B0`; `97.19%` vs `70.68%` for `MobileNetV3-Small` in `ml/outputs/*_history.json`), motivating validation-fitted temperature scaling.

### 3.2 Complete Per-Class Precision, Recall, F1 & Support (`n = 309`)
| Idx | Class Name | EffNet-B0 P | EffNet-B0 R | EffNet-B0 F1 | MobNetV3-S P | MobNetV3-S R | MobNetV3-S F1 | Support |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :-: |
| 0 | `apple_black_rot` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 12 |
| 1 | `apple_cedar_apple_rust` | 0.8125 | 0.9286 | 0.8667 | 0.7333 | 0.7857 | 0.7586 | 14 |
| 2 | `apple_healthy` | 0.8750 | 1.0000 | 0.9333 | 0.8125 | 0.9286 | 0.8667 | 14 |
| 3 | `apple_scab` | 0.9000 | 0.6000 | 0.7200 | 0.7273 | 0.5333 | 0.6154 | 15 |
| 4 | `corn_common_rust` | 0.9444 | 0.9444 | 0.9444 | 0.8750 | 0.7778 | 0.8235 | 18 |
| 5 | `corn_healthy` | 1.0000 | 1.0000 | 1.0000 | 0.9231 | 1.0000 | 0.9600 | 12 |
| 6 | `corn_northern_leaf_blight` | 0.9643 | 0.9310 | 0.9474 | 0.8182 | 0.9310 | 0.8710 | 29 |
| 7 | `grape_black_rot` | 1.0000 | 0.8333 | 0.9091 | 0.9000 | 0.7500 | 0.8182 | 12 |
| 8 | `grape_esca_black_measles` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9167 | 0.9565 | 12 |
| 9 | `grape_healthy` | 0.9167 | 0.9167 | 0.9167 | 0.8571 | 1.0000 | 0.9231 | 12 |
| 10 | `pepper_bell_bacterial_spot` | 0.5556 | 0.8333 | 0.6667 | 0.6429 | 0.7500 | 0.6923 | 12 |
| 11 | `pepper_bell_healthy` | 0.9167 | 0.9167 | 0.9167 | 0.6875 | 0.9167 | 0.7857 | 12 |
| 12 | `potato_early_blight` | 0.3846 | 0.2941 | 0.3333 | 0.3077 | 0.2353 | 0.2667 | 17 |
| 13 | `potato_healthy` | 0.9231 | 1.0000 | 0.9600 | 0.8182 | 0.7500 | 0.7826 | 12 |
| 14 | `potato_late_blight` | 0.5217 | 0.7500 | 0.6154 | 0.4000 | 0.6250 | 0.4878 | 16 |
| 15 | `tomato_bacterial_spot` | 0.3333 | 0.1176 | 0.1739 | 0.4000 | 0.1176 | 0.1818 | 17 |
| 16 | `tomato_early_blight` | 0.5000 | 0.5000 | 0.5000 | 0.4444 | 0.3333 | 0.3810 | 12 |
| 17 | `tomato_healthy` | 0.5385 | 0.5833 | 0.5600 | 0.6667 | 0.5000 | 0.5714 | 12 |
| 18 | `tomato_late_blight` | 0.7857 | 0.6875 | 0.7333 | 0.7500 | 0.7500 | 0.7500 | 16 |
| 19 | `tomato_septoria_leaf_spot` | 0.5357 | 0.7143 | 0.6122 | 0.4000 | 0.5714 | 0.4706 | 21 |
| 20 | `tomato_yellow_leaf_curl_virus` | 0.8182 | 0.7500 | 0.7826 | 0.9000 | 0.7500 | 0.8182 | 12 |

### 3.3 Five Weakest Classes (Ranked by Test F1-Score)

| Rank | **EfficientNet-B0** (Weakest 5) | F1 (P / R, Supp) | Primary Confusion Mode (`CM` Row) | **MobileNetV3-Small** (Weakest 5) | F1 (P / R, Supp) | Primary Confusion Mode (`CM` Row) |
| :---: | :--- | :---: | :--- | :--- | :---: | :--- |
| **1** | `tomato_bacterial_spot` | **0.1739** (`0.3333 / 0.1176`, `17`) | **9/17** misclassified as `tomato_septoria_leaf_spot`, **2** as `pepper_bell_bacterial_spot`, **2** as `tomato_early_blight` | `tomato_bacterial_spot` | **0.1818** (`0.4000 / 0.1176`, `17`) | **10/17** misclassified as `tomato_septoria_leaf_spot` |
| **2** | `potato_early_blight` | **0.3333** (`0.3846 / 0.2941`, `17`) | **8/17** misclassified as `potato_late_blight`, **3** as `tomato_early_blight` | `potato_early_blight` | **0.2667** (`0.3077 / 0.2353`, `17`) | **9/17** misclassified as `potato_late_blight`, **2** as `tomato_early_blight` |
| **3** | `tomato_early_blight` | **0.5000** (`0.5000 / 0.5000`, `12`) | Split across `potato_early_blight` (`2`), `tomato_septoria_leaf_spot` (`2`), `pepper_bell_bacterial_spot` (`1`), `TYLCV` (`1`) | `tomato_early_blight` | **0.3810** (`0.4444 / 0.3333`, `12`) | Split across `tomato_septoria_leaf_spot` (`3`), `potato_early_blight` (`2`) |
| **4** | `tomato_healthy` | **0.5600** (`0.5385 / 0.5833`, `12`) | Errors spread across `grape_healthy`, `pepper_bell_bacterial_spot`, `potato_late_blight`, `tomato_bacterial_spot`, `tomato_late_blight` (`1` each) | `tomato_septoria_leaf_spot` | **0.4706** (`0.4000 / 0.5714`, `21`) | Only `12/21` recalled; confused with `pepper_bell_healthy` (`2`), `apple_scab`, `pepper_bell_bacterial_spot`, `potato_early_blight`, `potato_late_blight`, etc. |
| **5** | `tomato_septoria_leaf_spot` | **0.6122** (`0.5357 / 0.7143`, `21`) | Low precision (`15/28` predictions correct) due to absorbing `9` `tomato_bacterial_spot` + `2` `tomato_early_blight` samples | `potato_late_blight` | **0.4878** (`0.4000 / 0.6250`, `16`) | Absorbs `9` `potato_early_blight` samples (`10/25` precision), misses `2` to `potato_early_blight` & `2` to `tomato_late_blight` |

### 3.4 21×21 Confusion Matrices (`n = 309`)

#### EfficientNet-B0 (`237 / 309` correct)
```text
     0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15 16 17 18 19 20
 0 [ 12  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0 ]
 1 [  0 13  0  0  0  0  0  0  0  0  1  0  0  0  0  0  0  0  0  0  0 ]
 2 [  0  0 14  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0 ]
 3 [  0  2  1  9  0  0  0  0  0  0  3  0  0  0  0  0  0  0  0  0  0 ]
 4 [  0  0  0  0 17  0  1  0  0  0  0  0  0  0  0  0  0  0  0  0  0 ]
 5 [  0  0  0  0  0 12  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0 ]
 6 [  0  0  0  0  1  0 27  0  0  0  0  0  0  0  0  0  0  1  0  0  0 ]
 7 [  0  1  0  0  0  0  0 10  0  0  0  0  0  0  1  0  0  0  0  0  0 ]
 8 [  0  0  0  0  0  0  0  0 12  0  0  0  0  0  0  0  0  0  0  0  0 ]
 9 [  0  0  0  0  0  0  0  0  0 11  0  0  0  0  0  0  0  1  0  0  0 ]
10 [  0  0  0  0  0  0  0  0  0  0 10  1  0  0  0  0  0  0  0  1  0 ]
11 [  0  0  1  0  0  0  0  0  0  0  0 11  0  0  0  0  0  0  0  0  0 ]
12 [  0  0  0  0  0  0  0  0  0  0  0  0  5  0  8  0  3  0  1  0  0 ]
13 [  0  0  0  0  0  0  0  0  0  0  0  0  0 12  0  0  0  0  0  0  0 ]
14 [  0  0  0  0  0  0  0  0  0  0  0  0  2  1 12  0  0  0  1  0  0 ]
15 [  0  0  0  0  0  0  0  0  0  0  2  0  1  0  0  2  2  1  0  9  0 ]
16 [  0  0  0  0  0  0  0  0  0  0  1  0  2  0  0  0  6  0  0  2  1 ]
17 [  0  0  0  0  0  0  0  0  0  1  1  0  0  0  1  1  0  7  1  0  0 ]
18 [  0  0  0  1  0  0  0  0  0  0  0  0  2  0  1  0  0  1 11  0  0 ]
19 [  0  0  0  0  0  0  0  0  0  0  0  0  1  0  0  2  1  1  0 15  1 ]
20 [  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  1  0  1  0  1  9 ]
```

#### MobileNetV3-Small (`217 / 309` correct)
```text
     0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15 16 17 18 19 20
 0 [ 12  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0 ]
 1 [  0 11  0  0  0  0  0  0  0  0  1  0  1  0  0  0  0  0  0  1  0 ]
 2 [  0  0 13  0  0  0  0  0  0  0  0  0  0  0  1  0  0  0  0  0  0 ]
 3 [  0  3  2  8  0  0  0  0  0  0  1  0  1  0  0  0  0  0  0  0  0 ]
 4 [  0  0  0  0 14  0  4  0  0  0  0  0  0  0  0  0  0  0  0  0  0 ]
 5 [  0  0  0  0  0 12  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0 ]
 6 [  0  0  0  0  2  0 27  0  0  0  0  0  0  0  0  0  0  0  0  0  0 ]
 7 [  0  1  0  0  0  0  0  9  0  0  0  0  0  0  2  0  0  0  0  0  0 ]
 8 [  0  0  0  0  0  0  0  1 11  0  0  0  0  0  0  0  0  0  0  0  0 ]
 9 [  0  0  0  0  0  0  0  0  0 12  0  0  0  0  0  0  0  0  0  0  0 ]
10 [  0  0  0  0  0  0  1  0  0  0  9  1  0  0  0  0  0  0  0  1  0 ]
11 [  0  0  0  0  0  0  0  0  0  0  1 11  0  0  0  0  0  0  0  0  0 ]
12 [  0  0  0  0  0  0  0  0  0  0  0  0  4  1  9  0  2  0  0  1  0 ]
13 [  0  0  0  0  0  1  0  0  0  0  0  0  0  9  1  0  0  1  0  0  0 ]
14 [  0  0  0  1  0  0  0  0  0  0  0  0  2  1 10  0  0  0  2  0  0 ]
15 [  0  0  0  1  0  0  0  0  0  0  1  1  0  0  0  2  1  0  1 10  0 ]
16 [  0  0  0  0  0  0  1  0  0  0  0  0  2  0  1  1  4  0  0  3  0 ]
17 [  0  0  1  0  0  0  0  0  0  2  0  1  0  0  0  0  0  6  1  1  0 ]
18 [  0  0  0  0  0  0  0  0  0  0  0  0  1  0  0  1  1  1 12  0  0 ]
19 [  0  0  0  1  0  0  0  0  0  0  1  2  1  0  1  1  1  0  0 12  1 ]
20 [  0  0  0  0  0  0  0  0  0  0  0  0  1  0  0  0  0  1  0  1  9 ]
```

---

## 4. Test Set Representativeness & Field vs. Lab Performance

### 4.1 Test Split Composition (`n = 309`: `245` Field + `64` Lab)
The audited test set replaces the pre-fix `312`-image `v3.0` split with **`309`** group-independent samples (`234` PlantDoc + `11` DigiGreen = **`245` field [79.3%]** and `64` PlantVillage = **`64` lab [20.7%]**). However, the aggregate `79.3%` field ratio hides **severe per-class domain skew**:

- **Zero field representation (`2` classes)**: `apple_black_rot` (`0` field / `12` PV lab) and `grape_esca_black_measles` (`0` field / `12` PV lab) contain exclusively laboratory studio images in `test`.
- **Lab-majority classes (`2` classes)**: `corn_healthy` (`1` DigiGreen / `11` PV lab) and `potato_healthy` (`5` DigiGreen / `7` PV lab) are dominated by controlled lab backgrounds in `test`.
- **Mixed top-up classes (`4` classes)**: `pepper_bell_bacterial_spot` (`8` field / `4` lab), `pepper_bell_healthy` (`9` field / `3` lab), `grape_black_rot` (`9` field / `3` lab), and `corn_northern_leaf_blight` (`26` field / `3` lab).
- **Field-dominant classes (`13` remaining classes)**: Contain `10–21` PlantDoc/DigiGreen photos and `0–2` PlantVillage photos in `test`.

| Test Split Subset | Sample Count | EfficientNet-B0 Acc / wF1 / mF1 | MobileNetV3-Small Acc / wF1 / mF1 |
| :--- | :---: | :---: | :---: |
| **Overall Test Set (`processed/test`)** | **309** | **76.70%** / **0.7575** / **0.7663** | **70.23%** / **0.6914** / **0.7039** |
| **Field Subset (PlantDoc + DigiGreen)** | **245** | **71.02%** / **0.6993** / **0.7194** | **64.08%** / **0.6270** / **0.6227** |
| **Laboratory Subset (PlantVillage)** | **64** | **98.44%** / **0.9844** / **0.8824** | **93.75%** / **0.9461** / **0.7952** |
| **Domain Gap (`Lab − Field` Acc)** | — | **+27.42 percentage points** | **+29.67 percentage points** |

*Conclusion on Representativeness:* The `76.70%` headline accuracy overstates expected real-world accuracy by `+5.68` percentage points compared to the `71.02%` field subset, and gives artificial `1.0000` confidence on `apple_black_rot` and `grape_esca_black_measles` where zero genuine field images exist. Notice also the class-confounding background risk: `apple_black_rot` (`100%` lab), `grape_esca_black_measles` (`100%` lab), `corn_healthy` (`86.25%` lab overall), and `potato_healthy` (`66.25%` lab overall) can learn PlantVillage gray studio background shortcuts.

### 4.2 Simulated Field Stress & Perturbation Benchmarks (`EfficientNet-B0`)
- **`ml/scripts/evaluate_realworld.py` (`n = 309`)**: Clean `76.70%` → simulated stress mean **`70.23%`** (**`6.47%`** gap): Harsh Sunlight `77.02%` (`wF1 0.7643`), Partial Leaf `75.08%` (`0.7451`), Camera Shake Blur `72.17%` (`0.7188`), Low-Light Shade `68.93%` (`0.6731`), Soil Background Clutter `57.93%` (`0.5541`).
- **`ml/scripts/test_robustness.py` (`n = 50`, `10` perturbations)**: **`88.80%`** overall prediction stability (`2.37%` mean confidence drop); worst sensitivity on `brightness_up (+50%)` (`84.0%`), `rotation_90` (`84.0%`), and `crop (75%)` (`86.0%`). *(Discrepancy noted: script header docstring states `9`, while 10 perturbations execute.)*

---

## 5. Calibration Verification (`val`-Fitted Temperature → `test`, `n = 309`)

[`ml/scripts/calibrate.py`](ml/scripts/calibrate.py) fits scalar temperature $T$ on `ml/dataset/processed/val` (`n = 324`) via `float64` bounded NLL minimization (`scipy.optimize.minimize_scalar`, bounds `[0.05, 10.0]`) and evaluates 10-bin ECE and multi-class Brier score on `ml/dataset/processed/test` (`n = 309`):

| Model | `T` (Val-Fitted) | Raw ECE | Calibrated ECE | ECE Reduction | Raw Brier | Calibrated Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **EfficientNet-B0** | **1.485** | `0.0956` (`9.56%`) | **`0.0635`** (`6.35%`) | **−33.58%** | `0.3294` | **`0.3178`** |
| **MobileNetV3-Small** | **1.580** | `0.1129` (`11.29%`) | **`0.0407`** (`4.07%`) | **−63.95%** | `0.4281` | **`0.4050`** |

### 5.1 Reliability Diagrams (`10` Equal-Width Confidence Bins)

#### EfficientNet-B0 (`T = 1.485`, `n = 309`)
| Confidence Bin | Raw Count | Raw Conf | Raw Acc | Raw Gap | Cal Count | Cal Conf | Cal Acc | Cal Gap |
| :---: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `0.00 - 0.10` | 0 | 0.0500 | 0.0000 | 0.0000 | 0 | 0.0500 | 0.0000 | 0.0000 |
| `0.10 - 0.20` | 0 | 0.1500 | 0.0000 | 0.0000 | 3 | 0.1855 | 0.0000 | 0.1855 |
| `0.20 - 0.30` | 3 | 0.2568 | 0.0000 | 0.2568 | 9 | 0.2627 | 0.2222 | 0.0405 |
| `0.30 - 0.40` | 10 | 0.3562 | 0.3000 | 0.0562 | 21 | 0.3513 | 0.2381 | 0.1132 |
| `0.40 - 0.50` | 19 | 0.4571 | 0.2105 | 0.2466 | 26 | 0.4496 | 0.4615 | 0.0120 |
| `0.50 - 0.60` | 14 | 0.5529 | 0.2143 | 0.3386 | 15 | 0.5486 | 0.7333 | 0.1847 |
| `0.60 - 0.70` | 18 | 0.6574 | 0.6111 | 0.0463 | 26 | 0.6531 | 0.7308 | 0.0777 |
| `0.70 - 0.80` | 14 | 0.7401 | 0.7857 | 0.0456 | 29 | 0.7489 | 0.6897 | 0.0592 |
| `0.80 - 0.90` | 32 | 0.8548 | 0.7188 | 0.1361 | 55 | 0.8527 | 0.7818 | 0.0709 |
| `0.90 - 1.00` | 199 | 0.9796 | 0.9146 | 0.0650 | 125 | 0.9551 | 1.0000 | 0.0449 |

#### MobileNetV3-Small (`T = 1.580`, `n = 309`)
| Confidence Bin | Raw Count | Raw Conf | Raw Acc | Raw Gap | Cal Count | Cal Conf | Cal Acc | Cal Gap |
| :---: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `0.00 - 0.10` | 0 | 0.0500 | 0.0000 | 0.0000 | 0 | 0.0500 | 0.0000 | 0.0000 |
| `0.10 - 0.20` | 0 | 0.1500 | 0.0000 | 0.0000 | 5 | 0.1800 | 0.2000 | 0.0200 |
| `0.20 - 0.30` | 8 | 0.2477 | 0.1250 | 0.1227 | 23 | 0.2518 | 0.3043 | 0.0525 |
| `0.30 - 0.40` | 15 | 0.3576 | 0.4000 | 0.0424 | 24 | 0.3548 | 0.3750 | 0.0202 |
| `0.40 - 0.50` | 18 | 0.4564 | 0.2778 | 0.1786 | 31 | 0.4472 | 0.3226 | 0.1246 |
| `0.50 - 0.60` | 17 | 0.5431 | 0.2941 | 0.2490 | 32 | 0.5520 | 0.6562 | 0.1042 |
| `0.60 - 0.70` | 29 | 0.6561 | 0.5172 | 0.1388 | 24 | 0.6576 | 0.6667 | 0.0091 |
| `0.70 - 0.80` | 26 | 0.7491 | 0.5000 | 0.2491 | 36 | 0.7531 | 0.7222 | 0.0308 |
| `0.80 - 0.90` | 36 | 0.8539 | 0.6944 | 0.1595 | 39 | 0.8514 | 0.8974 | 0.0460 |
| `0.90 - 1.00` | 160 | 0.9786 | 0.9187 | 0.0599 | 95 | 0.9634 | 0.9684 | 0.0050 |

---

## 6. Dataset Licenses, Source URLs, Attribution & Imported Counts

Verified against [`ml/dataset/source_manifest.json`](ml/dataset/source_manifest.json) (`2,054` active entries):

| Source Dataset | Active Count (`v3.1`) | Exclusions | License | Citation, Source URL & Compliance Obligations |
| :--- | :---: | :---: | :--- | :--- |
| **PlantDoc** | **1,575** | `65` quality/dup (`v3.0`) + **`27`** mislabeled (`v3.1`) | **CC-BY-4.0** | Singh et al. (ACM CoDS-COMAD 2020, DOI `10.1145/3371158.3371196`), [`https://github.com/pratikkayal/PlantDoc-Dataset`](https://github.com/pratikkayal/PlantDoc-Dataset) (`LICENSE.txt`). Requires author attribution and change indication. |
| **DigiGreen (`Crop_Disease_Images`)** | **72** | `8` (`6` contradictory expert text, `2` SHA-256) | **CC-BY-4.0** | Digital Green Farmer.Chat expert-annotated smallholder photos, [`https://huggingface.co/datasets/DigiGreen/Crop_Disease_Images`](https://huggingface.co/datasets/DigiGreen/Crop_Disease_Images). Requires author attribution. |
| **PlantVillage (`spMohanty`, newly fetched)** | **302** | `2` (`dHash` dups from `304` candidates) | **CC-BY-SA-3.0** | Mohanty et al. (*Frontiers in Plant Science*, 2016, DOI `10.3389/fpls.2016.01419`), [`https://github.com/spMohanty/PlantVillage-Dataset`](https://github.com/spMohanty/PlantVillage-Dataset) & [`https://huggingface.co/datasets/mohanty/PlantVillage`](https://huggingface.co/datasets/mohanty/PlantVillage). **Requires attribution + ShareAlike (`-SA-3.0`)** if redistributed/adapted. |
| **PlantVillage (existing repo subset)** | **105** | `735` synthetic PIL files removed | **CC-BY-SA-3.0** | `leaf_0001.jpg`–`leaf_0005.jpg` per class retained from git commit `74fc4ef`. *(Gap: Original PV UUID filenames are not preserved in git metadata.)* |
| **Total Verified Corpus** | **2,054** | `735` synthetic + `27` mislabeled PlantDoc | — | Manifested per-file in [`ml/dataset/source_manifest.json`](ml/dataset/source_manifest.json); [`PlantWild`](https://github.com/uqtwei2/PlantWild) (`CC-BY-NC-ND-4.0`) screened and excluded (`-ND` + watermarks/off-subject samples). |

---

## 7. CPU Latency Measurement Methodology

Verified from `ml/scripts/evaluate.py` and `ml/outputs/*_evaluation.json`:
- **Hardware & Runtime**: `Intel64 Family 6 Model 183 Stepping 1, GenuineIntel`, `Windows-11-10.0.26300-SP0`, `16` logical CPUs, `PyTorch 2.13.0+cpu` (`CPU`, `model.eval()`, `torch.no_grad()`).
- **Primary Latency Metric (`batch_size = 1`, default PyTorch threads = `10`)**: Measured on a single `224×224` input tensor with **`20` warm-up runs** followed by **`200` repetitions**:
  - **EfficientNet-B0**: `mean = 12.90 ms`, `median = 12.56 ms`, `p95 = 16.95 ms`.
  - **MobileNetV3-Small**: `mean = 5.27 ms`, `median = 4.82 ms`, `p95 = 8.30 ms`.
- **Backend Serving Thread Parity (`batch_size = 1`, `threads = 1`, matching `torch.set_num_threads(1)` in `backend/app/main.py`)**: **`20` warm-up runs**, **`200` repetitions**:
  - **EfficientNet-B0**: `mean = 19.86 ms`, `median = 19.74 ms`, `p95 = 21.30 ms`.
  - **MobileNetV3-Small**: `mean = 4.86 ms`, `median = 4.72 ms`, `p95 = 5.91 ms`.
- **Batched Evaluation Throughput (`batch_size = 16`, `warmup_runs = 0`, `repetitions = 1`, DataLoader pass over `309` images)**:
  - **EfficientNet-B0**: `12.91 ms / image` | **MobileNetV3-Small**: `1.89 ms / image`.
- *(Comparison vs legacy `v3.0` reports: Prior `2.46 ms` MobileNetV3-Small latency came solely from amortized `batch_size = 16` DataLoader timing; true single-request backend serving latency is **`4.86 ms`**.)*

---

## 8. Backend Test Suite & Frontend Production Build Verification

### 8.1 Backend Test Suite (`backend/test_backend.py`)
1. **Default Configuration (`ENABLE_IMAGENET_VALIDATOR=false`) — FAILED (`exit code 1`)**:
   - `[TEST 1]` (`GET /health`, `/api/models` versioning): **PASSED**.
   - `[TEST 2]` (Out-of-Domain Non-Plant Guardrail): **PASSED** for synthetic `Car`, `Animal`, `Laptop`; **FAILED** on `Food` (`AssertionError: Expected Food to be classified as non-plant!`) — synthetic orange pizza RGB `(230, 140, 30)` yields `ExG > 0.05` and falls inside `yellow_ratio`, passing the heuristic fallback in `backend/app/services/plant_validator.py`; `Furniture` and `[TEST 3]`–`[TEST 9]` were aborted after assertion failure.
2. **With ImageNet Validator Enabled (`ENABLE_IMAGENET_VALIDATOR="true"`) — PASSED (`exit code 0`)**:
   - All executed test sections passed: `[TEST 1]` (health & model metadata), `[TEST 2]` (all 5 non-plant fixtures: `Car`, `Animal`, `Laptop`, `Food`, `Furniture` rejected), `[TEST 3]` (Tomato Early Blight `94.6%`, `known_high`, `T=1.485`), `[TEST 4]` (blur/dark/multi-leaf/tiny quality warnings), `[TEST 5]` (multi-model consensus `AGREED`), `[TEST 6]` (7-stage micro-timings + `T=1.485`), `[TEST 8]` (5-state decision threshold unit checks), and `[TEST 9]` (disease KB search & endpoints, `21` classes / `6` crops). *(Note: test numbering in `backend/test_backend.py` jumps from `[TEST 6]` to `[TEST 8]`.)*

### 8.2 Frontend Production Build (`frontend/`)
- `npm ci`: Installed `92` packages cleanly (`3` npm audit vulnerabilities noted: `1` moderate, `2` high).
- `npm run build` (`tsc -b && vite build`, `vite v6.4.3`): **PASSED (`exit code 0`)** in `2.92s` (`1833` modules transformed; `dist/index.html` `1.44 kB | gzip 0.81 kB`, `dist/assets/index-CMYtXyPR.css` `73.29 kB | gzip 11.70 kB`, `dist/assets/index--vi4avnl.js` `372.80 kB | gzip 99.91 kB`).

---

## 9. Unresolved Issues & Limitations

1. **Default Heuristic Non-Plant Bypass**: `ENABLE_IMAGENET_VALIDATOR` defaults to `"false"` in [`backend/app/core/config.py`](backend/app/core/config.py) to minimize startup RAM on 512 MB deployments, which allows yellow/orange non-plant foods (and similar warm-hued objects) to bypass Stage 1 spectral heuristics.
2. **Zero-Field Laboratory-Only Classes**: `apple_black_rot` (`80` lab) and `grape_esca_black_measles` (`80` lab) remain untested on real field photography.
3. **ResNet-18 Legacy Checkpoint**: `backend/model_weights/resnet18.pth` (`T=1.0`, synthetic v1) was **not** retrained on `v3.0`/`v3.1`; its evaluation/calibration metrics remain `null` in `model_metadata.json`.
4. **Threshold Validation Benchmark**: [`ml/outputs/threshold_validation_report.json`](ml/outputs/threshold_validation_report.json) reflects pre-`v3.0` synthetic OOD cohorts (`2/35` OOD recall, `28.0%` false acceptance) and has not been re-benchmarked on real non-indexed crop diseases.
5. **Pre-existing PV `leaf_0001`–`leaf_0005` UUID Provenance & PlantDoc `IMG_xxxx` Prefix Pairs**: Original PV UUIDs for `105` repo-retained lab images are unrecoverable from git (`74fc4ef`), and `6` generic smartphone camera-counter filenames (`IMG_xxxx`) appear in multiple splits (with `dHash > 10`).

---

## 10. Exact Audit & Build Commands Used

```powershell
# 1. Source-level independence & leakage audit (before and after v3.1 fixes)
python C:\Users\Kartik\.gemini\antigravity\brain\aa8788c6-a8d8-4a9c-939a-62bc4b6a7762\scratch\audit_independence.py

# 2. Rebuild source-grouped dataset splits (v3.1: dHash <= 10 + source_group IDs)
python ml/scripts/prepare_data.py

# 3. Retrain EfficientNet-B0 and MobileNetV3-Small on v3.1 splits
python ml/scripts/train.py --model efficientnet_b0 --epochs 12 --batch-size 32 --lr 0.0005
python ml/scripts/train.py --model mobilenet_v3_small --epochs 12 --batch-size 32 --lr 0.0005

# 4. Evaluate accuracy, P/R/F1, CM, field-vs-lab metrics, and CPU latency (10t & 1t)
python ml/scripts/evaluate.py --model efficientnet_b0
python ml/scripts/evaluate.py --model mobilenet_v3_small

# 5. Calibration (val-fitted float64 temperature -> test ECE & Brier score) & export
python ml/scripts/calibrate.py --model efficientnet_b0
python ml/scripts/calibrate.py --model mobilenet_v3_small
python ml/scripts/export_model.py

# 6. Robustness & simulated field stress evaluation
python ml/scripts/test_robustness.py --model efficientnet_b0
python ml/scripts/evaluate_realworld.py --model efficientnet_b0

# 7. Backend test suite (both default and full semantic guardrail mode)
cd backend; python test_backend.py
cd backend; $env:ENABLE_IMAGENET_VALIDATOR="true"; python test_backend.py

# 8. Frontend clean dependency install & production TypeScript + Vite build
cd frontend; npm ci; if ($?) { npm run build }
```
