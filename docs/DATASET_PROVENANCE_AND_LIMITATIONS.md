# PlantCare Dataset Provenance, Deduplication & Evaluation Limitations

This document records both (1) the historical forensic audit of the legacy `v2.0` synthetic splits and perceptual-hash collisions, and (2) the `v3.0` → **`v3.4`** multi-source dataset build, scientific label validation, weak-class remediation, and ECE reconciliation.

---

## 1. Perceptual-Hash Collision Verification (Legacy `v2.0` Audit)

Forensic inspection of the legacy `840`-image `ml/dataset/processed/` splits (`588` train / `126` val / `126` test) resolved whether `dHash == 0` collisions were genuine duplicates or hashing artifacts:

1. **Cross-class `dHash == 0` collisions (`168` `train↔test` pairs)** — **Hashing artifacts**:
   - Occurred between distinct crops/classes (e.g., `apple_healthy` ↔ `potato_healthy`: `114` pairs; `corn_healthy` ↔ `corn_common_rust`: `20` pairs; `apple_cedar_apple_rust` ↔ `tomato_healthy`: `3` pairs) with pixel MAD `3.99–9.64` and RGB mean differences `6.11–14.61`.
   - Caused by `compute_dhash()` downsampling to `9×8` grayscale luminance comparisons on PIL-drawn ellipses that shared identical centered geometry (`cx±r_x, cy±r_y`).
2. **Same-class `dHash == 0` collisions (`534` `train↔test` pairs)** — **Procedural template near-duplicates**:
   - Concentrated exclusively in the 6 healthy classes (`pepper_bell_healthy`: `168`, `potato_healthy`: `123`, `grape_healthy`: `109`, `tomato_healthy`: `39`, `corn_healthy`: `37`, `apple_healthy`: `28`) plus `tomato_yellow_leaf_curl_virus` (`30`).
   - Although `0` exact SHA-256 duplicates existed, every image was rendered on the exact same procedural template differing only in `N(0, 8)` noise (pixel MAD `~2.23–2.26/255`, cosine similarity `>= 0.99` for `122/126` test images), and the legacy `prepare_data.py` logged `duplicates_pruned` without removing any files.
   - Because `leaf_0006`–`leaf_0040` remained synthetic while commit `74fc4ef` replaced only `leaf_0001`–`leaf_0005` (`105` real PlantVillage images) in `raw/` without regenerating `processed/`, the legacy models scored `90.48%` / `77.78%` on synthetic templates but collapsed to **`6.67%`** / **`5.71%`** on the `105` real PlantVillage images.
3. **Genuine PlantVillage images (`105` `leaf_0001`–`leaf_0005` files)**:
   - Even across horizontal/vertical flips and 90°/180°/270° rotations, minimum within-class `dHash` distance was **`12`** (`0` duplicates).

---

## 2. `v3.2` → `v3.3` Remediation: Field-Balanced Expansion & Scientific Validation

Following the `v3.1` audit (`2,054` images; [`AUDIT_REPORT.md`](../AUDIT_REPORT.md)), the `v3.2` expansion and `v3.3` scientific validation (detailed in [`FINAL_READINESS_REPORT.md`](../FINAL_READINESS_REPORT.md)) resolved three remaining dataset and evaluation gaps:

1. **`IMG_xxxx` Cross-Split Investigation & Studio Shoot Grouping (`v3.2`)**:
   - Auditing generic `IMG_xxxx` filename prefixes across splits confirmed that most PlantDoc `IMG_`/`img_` matches were unrelated web photographs (`IMG_1762` vs `IMG_1841`, `img_0389` vs `IMG_4534`, `IMG_1526` vs `IMG_5368`), **except one studio sequence (`IMG_0014` / `IMG_0019` / `IMG_0020` / `IMG_0022`)**: visual inspection proved `potato_late_blight/pd_0023.jpg` (`IMG_0019`) and `potato_early_blight/pd_0048.jpg` (`IMG_0020`) were opposite sides of the same physical leaf, and `pd_0047.jpg` (`IMG_0014`) / `pd_0049.jpg` (`IMG_0022`) were opposite views of the companion potato leaf.
   - Removed **`4`** PlantDoc files (`pd_0115`/`pd_0116` `potatolb`, `pd_0039` cucurbit `flies.jpg`, `pd_0048` cross-class flip duplicate) and unified `pd_0047`/`pd_0049`, `pd_0033`/`pd_0061`, and `pd_0065`/`pd_0066` into shared source groups.
2. **Field Coverage Expansion Across 4 Previously Lab-Dominated Classes (`v3.2`)**:
   - Trimmed `202` excess PlantVillage (`spMohanty`) studio photos across `apple_black_rot`, `grape_esca_black_measles`, `corn_healthy`, and `potato_healthy` (retaining `20` lab photos each) and imported **`225` curated `CC-BY-4.0` field photos** (`60` AppleLeaf9 Frogeye, `40` Portugal Esca, `20` GVLiD Esca, `60` Tanzania Maize Healthy, `45` Shabrina Potato Healthy), creating `v3.2` (`2,073` images across `1,449` train / `312` val / `312` test).
3. **Scientific Validation, Individual Audit & Frozen-Split Curation (`v3.3`)**:
   - Individually audited all `225` new field photos and cross-dataset mappings against APS / university extension references: verified `AppleLeaf9 Frogeye` (`60/60`) as the foliar phase of *Botryosphaeria obtusa* (`apple_black_rot`) and `Portugal`/`GVLiD Esca` (`60/60`) as `grape_esca_black_measles`, while rejecting `3` symptomatic Tanzania Maize Healthy files and `2` white-paper-background Shabrina Potato files (`shpot_0023`, `0028`).
   - Audited PlantDoc labels and weakest-5 errors, removing `42` additional contaminated files (including `11` *Pseudomonas* bacterial speck and `9` *Clavibacter* bacterial canker files mislabeled under *Xanthomonas* `tomato_bacterial_spot`, `7` tomato leaves including `pd_0078` in `potato_early_blight`, a title slide in `potato_late_blight`, wrong-host Begonia/Dogwood/Bean images, and other distinct diseases).
   - Applied all **`47` removals in-place** on the frozen `v3.2` split boundaries without re-randomizing, yielding **`v3.3`: `2,026` verified real images (`1,821` field [89.9%] + `205` lab [10.1%]) across `2,004` source groups**, split **`1,418` train / `307` val / `301` test** (`277` field + `24` lab in `test`) with **`0` cross-split or cross-class leakage**.
4. **Retraining on Clean `v3.4` (`2,009` images, Frozen `v3.3` `test` `n = 301` Untouched)**:
   - Auditing `v3.3` `train`/`val` uncovered `17` additional defects (`2` `train`↔`val` same-leaf leaks in `pepper_bell_bacterial_spot` plus `15` wrong-host/wrong-disease/text-overlay/diagram files; `0` in `test`), yielding clean `v3.4` (`1,405` train / `303` val / `301` test).
   - Retraining both models with `RandomResizedCrop` + `inv_sqrt` class weights + `label_smoothing = 0.05` (validation-selected only) improved `EfficientNet-B0` (`70.76%` test acc, `8.35% → 4.16%` calibrated ECE, `+0.0449` weak-5 mean F1), while `MobileNetV3-Small` improved on validation (`71.29%` vs `67.31%`), calibration (`5.15%` vs `6.27%` ECE), and `tomato_bacterial_spot` (`0.0000 → 0.1333`), though showing `-2.66 pp` test accuracy (`63.12%` vs `65.78%`).

---

## 3. ECE & Brier Score Reconciliation (`v3.4`)

- **Pipeline Synchronization**: `calibrate.py` fits bounded 1D `float64` NLL temperature $T$ on `processed/val` (`n = 303`) and reports test ECE + multi-class Brier score on frozen `processed/test` (`n = 301`). `export_model.py`, `model_metadata.json`, `config.py`, `analysis.py`, `model_registry.py`, `frontend/src/services/api.ts`, `frontend/src/App.tsx`, and `ResultView.tsx` are all synchronized:
  - **EfficientNet-B0**: `T = 1.153`, `raw_ECE = 0.0801` (`8.01%`) → `calibrated_ECE = 0.0416` (`4.16%`, `−48.06%`), `Brier: 0.4269 → 0.4197`.
  - **MobileNetV3-Small**: `T = 1.113`, `raw_ECE = 0.0899` (`8.99%`) → `calibrated_ECE = 0.0515` (`5.15%`, `−42.71%`), `Brier: 0.5133 → 0.5057`.

---

## 4. Remaining Limitations

1. **Fine-Grained Solanaceae & Bacterial Confusion**: `tomato_bacterial_spot` (`0.2857` EffNet-B0 F1; `0.1333` MobileNetV3-Small F1) and `potato_early_blight` (`0.3333` EffNet-B0; `0.1000` MobileNet) remain limited by genuine visual overlap with Septoria/Late Blight and `61–70` clean training samples, despite `v3.4` gains on `tomato_early_blight` (`0.4545`) and `potato_late_blight` (`0.4138`).
2. **Legacy `ResNet-18` & Threshold Report**: `resnet18` (`v1.2.0`) was not retrained on `v3.0`–`v3.4` (metrics are `null` in `model_metadata.json`), and `threshold_validation_report.json` predates the real-dataset retrains.
3. **Default Non-Plant Validator Mode**: `ENABLE_IMAGENET_VALIDATOR` defaults to `"false"`. After tightening `ExG` to require true green dominance (`G > R` and `G > B`) with chlorotic fallback, `test_backend.py` passes **100% under default settings**, though real-world green non-plant objects require `ENABLE_IMAGENET_VALIDATOR=true` for semantic rejection.
4. **Pre-existing PV `leaf_0001`–`leaf_0005` UUID Provenance**: Original PlantVillage UUID filenames for the `105` repo-retained studio images (`5`/class) are absent from git commit `74fc4ef` (`min within-class dHash = 12` against newly fetched PV images).
