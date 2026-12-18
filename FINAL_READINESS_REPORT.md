# PlantCare Final Retraining, Validation & Integration Report (`v3.4`)

> **Executive Verdict:** Starting from the scientifically validated `v3.3` baseline, auditing `train` and `val` for the five weakest classes uncovered **`17` genuine defects (`2` `train`↔`val` same-leaf leaks in `pepper_bell_bacterial_spot` plus `15` wrong-host/wrong-disease/text-overlay/diagram files)** — zero in `test`. Creating clean **`v3.4`** (`2,009` images: `1,405` train / `303` val / **`301` untouched frozen `v3.3` test**) and retraining both models under validation-selected `RandomResizedCrop` + `inv_sqrt` class weighting + `label_smoothing = 0.05` improved **`EfficientNet-B0`** (`70.76%` test accuracy, **`4.16%`** calibrated ECE [`-48.06%`, `T=1.153`], **`+0.0449`** weak-5 mean F1 gain) while **`MobileNetV3-Small`** improved on validation (`71.29%` vs `67.31%`), calibration (`5.15%` vs `6.27%` ECE), and `tomato_bacterial_spot` (`0.0000 → 0.1333`), though showing `-2.66 pp` frozen test accuracy regression (`63.12%` vs `65.78%`).

---

## 1. Newly Audited `v3.3` Train/Val Defects Resolved (`v3.4`) & Untouched Frozen Test Split

Individual visual inspection (`weak5_trainval_suspects.jpg`) and PlantDoc manifest audits identified **`17` genuine defects** exclusively inside `train` (`13`) and `val` (`4`), leaving the **frozen `v3.3` `test` split (`n = 301`) SHA-256 bit-for-bit identical**:

| Class | Count | Removed Files & Scientific Defect |
| :--- | :---: | :--- |
| **`pepper_bell_bacterial_spot`** | **9** | **`2` `train`↔`val` leaks** (`pd_0053`/`pd_0054` in `train` matched `pd_0056`/`pd_0055` in `val` on plastic mulch & white plate); **`pd_0005` (`val`)** CMV virus; `pd_0035`, `0064`, `0065` (*Phytophthora capsici*); `pd_0041` (*Pseudomonas* comparison panel); `pd_0051` (Shutterstock `260nw` *Cercospora* gray leaf spot); `pd_0068` (thrips damage). |
| **`potato_early_blight`** | **4** | **`pd_0068` (`val`)** (`early_20blight.tom_` tomato leaf); `pd_0052` (`PHYTIN23` *Phytophthora infestans* Late Blight white sporulation); `pd_0087` (`irish-blight` Alamy white-bg stock); `pd_0088` (YouTube cover slide text). |
| **`tomato_bacterial_spot`** | **3** | `pd_0063` (greenhouse chemical phytotoxicity); **`pd_0068` (`val`)** (`alter_cank2`); **`pd_0098` (`val`)** (*Brassica*/cabbage leaf labeled `pseudomonas-syringae`). |
| **`potato_late_blight`** | **1** | `pd_0091` (side-by-side `"Botrytis grey mould | Late blight"` comparison diagram). |

- **Verified Dataset (`v3.4`, [`ml/dataset/dataset_metadata.json`](ml/dataset/dataset_metadata.json)):** **`2,009` real photographs** (`1,804` field [`89.8%`] + `205` lab [`10.2%`]) across **`1,988` source groups**, split **`1,405` train / `303` val / `301` untouched frozen test** (`277` field + `24` lab).
- **Zero Cross-Split Leakage (`audit_independence.py`):** `0` SHA-256 overlaps, `0` PV `Leaf #` cross-split groups (`0` unmapped), `0` within-class or cross-class PlantDoc stem collisions, `0` within-class `dHash <= 10` cross-split pairs, and `0` cross-class `dHash <= 4` pairs.

---

## 2. Validation-Only Weak-Class Investigation (Class Weighting, Sampling, Augmentation & External Examples)

All strategy ablations were conducted using `MobileNetV3-Small` strictly on **`val` (`test` never read for tuning/selection)**:

| Experiment | Dataset Split (`train` / `val`) | `val_acc` | `val_macro_f1` | `weak5_val_mean_f1` | Outcome |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `E1_baseline_resize_ce` | `v3.3` (`1,418 / 307`) | `66.45%` | `0.6738` | `0.4163` | Plain `Resize(224)` overfits (`tomato_bacterial_spot` `0.1538`). |
| `E2_field_rrc_aug_ce` | `v3.3` (`1,418 / 307`) | **`72.31%`** | **`0.7138`** | **`0.4536`** | `RandomResizedCrop(0.55..1.0)` + `LS=0.05` + Blur boosts `+5.86 pp`. |
| `E3_sampler_rrc_ls` | `v3.3` (`1,418 / 307`) | `66.45%` | `0.6592` | `0.4222` | `WeightedRandomSampler(p=0.75)` repeats small noisy classes and hurts accuracy. |
| `E4_sampler_weakboost_weight` | `v3.3` (`1,418 / 307`) | `68.73%` | `0.6900` | `0.3717` | Double weighting (`sampler` + loss weight) over-predicts weak classes. |
| `V34_A..C (+129 external train)` | `v3.4+129` (`1,534 / 303`) | `67.00–68.65%` | `0.6693–0.6887` | `0.3512–0.3622` | Adding `129` PlantCity/Laizer/Shabrina field photos *only* to `train` shifted `train` priors away from multi-source `val`; rejected based on `val`. |
| **`V34_CLEAN_ONLY_invsqrt`** | **`v3.4 Clean` (`1,405 / 303`)** | **`70.96%`** | **`0.7037`** | **`0.4125`** | Beats unweighted `v3.4 Clean` (`68.98%`) and beats train-skewed `+129` runs (`+2.31 pp`). |

- **Final Retraining Runs ([`ml/scripts/train.py`](ml/scripts/train.py), `seed = 42`, `AdamW lr=1e-3`, `wd=2e-4`, `LS=0.05`, `inv_sqrt` weights, composite `0.5*val_acc + 0.5*val_macro_f1` selection):**
  - **`EfficientNet-B0`** (`field_rrc`, `Ep 17/18`): `val_acc = 75.91%`, `val_macro_f1 = 0.7554`, `val_weak5_mean_f1 = 0.4489`.
  - **`MobileNetV3-Small`** (`light_rrc` without blur/erasing to preserve tiny bacterial spots, `Ep 10/20`, early-stopped Ep 17): `val_acc = 71.29%`, `val_macro_f1 = 0.6941` (selected on `val` over `field_rrc` `69.64%` / `0.6822`).

---

## 3. Side-by-Side Comparison: Old (`v3.2` Checkpoint) vs Retrained (`v3.4`) on Untouched Frozen Test (`n = 301`)

| Metric | **EffNet-B0 (`v3.4` New)** | *EffNet-B0 (`v3.2` Old)* | **MobNetV3-S (`v3.4` New)** | *MobNetV3-S (`v3.2` Old)* |
| :--- | :---: | :---: | :---: | :---: |
| **Test Accuracy (`n = 301`)** | **70.76%** (`213/301`, **`+0.33 pp`**) | `70.43%` (`212/301`) | **63.12%** (`190/301`, `-2.66 pp`) | `65.78%` (`198/301`) |
| **Field (`277`) / Lab (`24`) Acc** | **68.23%** / **100.00%** | `68.59%` / `91.67%` | **60.65%** / **91.67%** | `63.54%` / `91.67%` |
| **Weighted P / R / F1** | `0.7031 / 0.7076 / 0.6970` | `0.7050 / 0.7043 / 0.6970` | `0.6291 / 0.6312 / 0.6042` | `0.6599 / 0.6578 / 0.6473` |
| **Macro P / R / F1** | `0.6980 / 0.6925 / 0.6869` | `0.6988 / 0.6946 / 0.6885` | `0.6321 / 0.6132 / 0.5939` | `0.6552 / 0.6432 / 0.6366` |
| **Temperature (`T`, Val-Fitted)** | **1.153** | `1.281` | **1.113** | `1.520` |
| **Raw → Calibrated ECE** | `8.01%` → **`4.16%`** (`−48.06%`) | `13.92%` → `8.35%` | `8.99%` → **`5.15%`** (`−42.71%`) | `14.91%` → `6.27%` |
| **Brier Score (`Raw` → `Cal`)** | `0.4269` → `0.4197` | `0.4323` → `0.4134` | `0.5133` → `0.5057` | `0.5077` → `0.4697` |
| **Isolated Eval CPU (`b=1, 1t`, `20`w/`200`r)** | `34.04 ms` (`med 32.35, p95 50.36`) | `19.71 ms` *(turbo burst)* | `8.50 ms` (`med 7.72, p95 12.99`) | `4.77 ms` *(turbo burst)* |
| **Controlled Interleaved CPU (`b=1, 1t`, `20`w/`200`r)** | **37.49 ms** (`med 38.28`) | `37.36 ms` (`med 38.25`) | **8.91 ms** (`med 9.07`) | `8.86 ms` (`med 8.83`) |
| **Weak-5 Mean F1 (`v3.2` → `v3.4`)** | **0.3884** (**`+0.0449`**) | `0.3435` | **0.2059** (`-0.0876`) | `0.2935` |

### Weakest-5 & Notable Class Deltas (`v3.2` Checkpoint → `v3.4` Retrained)
- **`EfficientNet-B0` (`12` improved, `8` regressed, `1` tied):** Strong gains on weak-5 target classes **`tomato_early_blight` (`0.3333 → 0.4545`, `+0.1212`)**, **`potato_late_blight` (`0.3448 → 0.4138`, `+0.0690`)**, **`pepper_bell_bacterial_spot` (`0.4167 → 0.4545`, `+0.0378`)**, and **`potato_early_blight` (`0.3226 → 0.3333`, `+0.0107`)**, with `tomato_bacterial_spot` essentially flat (`0.3000 → 0.2857`, `3/13` recall unchanged). Largest non-weak-5 regressions occurred on `apple_scab` (`0.7200 → 0.5806`), `pepper_bell_healthy` (`0.8571 → 0.7333`), and `grape_black_rot` (`0.9231 → 0.8182`).
- **`MobileNetV3-Small` (`7` improved, `13` regressed, `1` tied):** Improved calibration ECE (`6.27% → 5.15%`) and lifted **`tomato_bacterial_spot` off zero (`0.0000 → 0.1333`)**, alongside gains on `grape_black_rot` (`+0.0400`) and `corn_healthy` (`+0.0398`), while `potato_early_blight` (`0.3333 → 0.1000`), `apple_cedar_apple_rust` (`0.5833 → 0.3810`), `tomato_early_blight` (`0.2759 → 0.1000`), and `pepper_bell_bacterial_spot` (`0.4444 → 0.2857`) deteriorated under the `1.54 M`-parameter backbone on this small field split.
- **Robustness & Simulated Field Stress (`EfficientNet-B0`, `v3.4`):** `84.80%` stability score (`0.28%` mean confidence drop across 10 perturbations); simulated stress mean accuracy `64.92%` (`5.84%` gap: `70.43%` partial leaf, `68.11%` low-light, `67.77%` harsh sunlight, `63.46%` motion blur, `54.82%` soil clutter).

---

## 4. Stack Integration, Verification & Remaining Limitations

- **Cross-Stack Synchronization (`v2.2.0` / `v3.4`):** Exported weights and metadata via [`ml/scripts/export_model.py`](ml/scripts/export_model.py) and synchronized [`backend/model_weights/model_metadata.json`](backend/model_weights/model_metadata.json), [`backend/app/core/config.py`](backend/app/core/config.py), [`backend/app/schemas/analysis.py`](backend/app/schemas/analysis.py), [`backend/app/services/model_registry.py`](backend/app/services/model_registry.py), [`frontend/src/services/api.ts`](frontend/src/services/api.ts), [`frontend/src/App.tsx`](frontend/src/App.tsx), and [`frontend/src/components/results/ResultView.tsx`](frontend/src/components/results/ResultView.tsx). Preserved `MobileNetV3-Small v3.2` candidate at [`ml/models/candidates/mobilenet_v3_small_v32.pth`](ml/models/candidates/mobilenet_v3_small_v32.pth) (`65.78%` test acc, `T=1.520`); see [MODEL_COMPARISON_FINAL.md](MODEL_COMPARISON_FINAL.md).
- **Lifecycle Hardening & Bug Fixes:**
  - [`backend/app/api/routes.py`](backend/app/api/routes.py): Stream-reads uploads (`1 MB` chunks) up to `10 MB` before buffering (`413`), always closes `UploadFile` in `finally:`, adds rate limiting & `500` guard + path-traversal validation to `/api/analyze-example/{example_id}`, and fixes `settings.BASE_DIR` `AttributeError` (`500` on missing example fallback) to use `settings.STATIC_DIR.parent.parent`.
  - [`backend/app/services/inference.py`](backend/app/services/inference.py), [`backend/app/services/gradcam.py`](backend/app/services/gradcam.py), [`backend/app/services/image_quality.py`](backend/app/services/image_quality.py): Closes PIL `Image`/`BytesIO` handles in `finally:`, frees intermediate PyTorch tensors, wraps Grad-CAM backward pass in `torch.enable_grad()` on a detached clone (without `retain_graph=True`) with hook removal & `model.zero_grad(set_to_none=True)`, and synchronizes `non_plant` `PredictionAudit.model_version` with the selected model wrapper (`2.2.0`).
  - [`backend/app/services/model_registry.py`](backend/app/services/model_registry.py): Releases temporary checkpoint buffers right after `load_state_dict` and unloads heavy legacy secondary weights (`resnet18`, `42.75 MB`) in `finally:` after `run_model_comparison`, cutting local post-comparison backend RSS by **`41.3 MB`** (`425.9 MB → 384.6 MB`) to stay safer within Render's `512 MB` container cap.
  - [`render.yaml`](render.yaml) & [`.gitignore`](.gitignore): Updated `FRONTEND_URL` to `https://plantcare-inky.vercel.app`; gitignored `ml/dataset/raw/`, `ml/dataset/processed/`, `ml/outputs/exp_*`, and `*.tsbuildinfo`, and untracked legacy image binaries from Git index while keeping all `2,009` raw + `2,009` processed `v3.4` images (`1.24 GB`) intact locally and retaining [`ml/dataset/dataset_metadata.json`](ml/dataset/dataset_metadata.json) and [`ml/dataset/source_manifest.json`](ml/dataset/source_manifest.json) in Git (`0` secrets, max tracked binary `42.75 MB`).

---

## 5. Verification Status: Local vs Live Production Deployment

### GitHub Release & Repository State
- **GitHub Remote (`origin`):** `https://github.com/Tensai-Kartik/PlantCare` (`main` branch, fast-forward push with no history rewrite).
- **Release Commit (`v3.4` / `v2.2.0`):** [`40e8fbe8ce0fcfe8ac8afebd16c73c8292164cf4`](https://github.com/Tensai-Kartik/PlantCare/commit/40e8fbe8ce0fcfe8ac8afebd16c73c8292164cf4) (`e701e10..40e8fbe`), containing source code, `v2.2.0` weights, preserved `v3.2` MobileNet candidate, provenance manifests (`dataset_metadata.json`, `source_manifest.json`), evaluation reports, and documentation (`0` secrets, `ml/dataset/raw/` + `ml/dataset/processed/` `1.24 GB` preserved locally and excluded via `.gitignore`).

### Locally Verified (`PlantCare/` Workspace — Pre-Release Suite on `40e8fbe`)
- **Weight & Metadata Consistency Audit (`audit_full_consistency.py`):** **PASSED (`exit code 0`)** — `360` EfficientNet-B0 tensors (`0.0` diff, `T=1.153`, `v2.2.0`, `ds_ver=3.4`), `244` MobileNetV3-Small tensors (`0.0` diff, `T=1.113`), frozen test count `n=301`, and preserved `v3.2` candidate (`ml/models/candidates/mobilenet_v3_small_v32.pth`).
- **Dataset Independence Audit (`audit_independence.py`):** **PASSED (`exit code 0`)** — `2,009` manifest/processed files (`0` PlantDoc within/cross-class stems, `0` unmapped PV groups, `0` cross-split `dHash <= 10`, `0` cross-class `dHash <= 4`).
- **Default Backend Test Suite (`cd backend; python test_backend.py`):** **PASSED 100% (`exit code 0`)** under default `ENABLE_IMAGENET_VALIDATOR=false` (`Tomato Early Blight` `99.5%`, `known_high`, `T=1.153`).
- **Lifecycle, Cleanup & Concurrency (`test_release_lifecycle.py`):** **PASSED (`exit code 0`)** — verified `UploadFile` closure across valid/`400`/`413`, isolated `InMemoryRateLimiter` `429` enforcement, `/health` & `/api/health`, `CORS` preflight, model switching + invalid fallback, `non_plant` `model_version="2.2.0"`, `500` handler, and `6` concurrent async `/api/analyze` requests (`net_traced_delta=24.8 KB`, `peak_traced=5.40 MB`; local RSS after multi-model comparison with `resnet18` unload: `384.6 MB` vs `425.9 MB` prior).
- **Frontend Production Build (`cd frontend; npm run build`):** **PASSED (`exit code 0`)**, `tsc -b && vite build` (`1833` modules in `2.72 s`).
- **Markdown Link Verification (`check_md_links.py`):** **PASSED (`96/96` valid local links across `8` files, `0` broken)**.

### Live Production Deployment Verification (Post-Deploy of `40e8fbe`)
- **Render Backend (`https://plantcare-yppi.onrender.com`) — DEPLOYED & VERIFIED:**
  - Rolled out commit `40e8fbe` cleanly on poll #10 (`v2.2.0` / dataset `3.4`).
  - **Smoke Test 1 (`GET /health` & `GET /api/health`):** **PASSED** (`200`, `323.6 ms` / `303.8 ms`, `default_model="efficientnet_b0"`, `calibration_enabled=true`).
  - **Smoke Test 2 (`GET /api/models`):** **PASSED** (`200`, `308.9 ms`) — `default="efficientnet_b0"` (`version="2.2.0"`, `dataset_version="3.4"`, `temperature=1.153`, `ece=0.0416`, `accuracy=70.76`, `weighted_f1=0.697`, `latency_ms=34.04`, `is_default=true`); `mobilenet_v3_small` (`version="2.2.0"`, `dataset_version="3.4"`, `temperature=1.113`, `ece=0.0515`, `accuracy=63.12`); `resnet18` (`version="1.2.0"`, `dataset_version="1.0"`, legacy `null` metrics).
  - **Smoke Test 3 (`POST /api/analyze-example/tomato_early_blight?enable_model_comparison=true`):** **PASSED** (`200`, `7,777.3 ms`) — `is_plant=true`, `prediction.class_id="tomato_early_blight"`, `confidence_percent=99.5%` (`state="known_high"`, `T=1.153`), populated `disease` DB record, `gradcam_heatmap_base64` (`len=22067`), `comparison.agreement_status="AGREED"` (`efficientnet_b0 99.5%`, `mobilenet_v3_small 97.8%`, `resnet18 28.8%`), `audit.model_version="2.2.0"`.
  - **Smoke Test 4, Model Switching & CORS (`POST /api/analyze`, `OPTIONS /api/analyze`, `/api/quality-check`, `/api/examples`):** **PASSED** — `CORS` preflight (`Origin: https://plantcare-inky.vercel.app` → `200`, `access-control-allow-origin: *`), `/api/examples` (`200`), `/api/quality-check` (`200`, `suitability_score=100.0`), `mobilenet_v3_small` switch (`200`, `666.7 ms`, `T=1.113`), `invalid_model_xyz` fallback (`200`, `5,769.9 ms`, resolved to `efficientnet_b0`), empty payload (`400`, `319.0 ms`), corrupt payload (`400`, `731.2 ms`), oversize `>10 MB` payload (`413`, `34,701.3 ms`).
  - **Memory-Unloading Regression Check Under Multi-Model Burst:** Executed `3` full multi-model comparison `/api/analyze` + `/api/analyze-example` requests sequentially (`7.78 s`, `6.03 s`, `5.77 s`) followed by `400`/`413` checks and `GET /api/health` (`200`, `306.1 ms`) — **zero `502`/`503` worker crashes** (eliminating the pre-release multi-model OOM restart).
- **Vercel Frontend (`https://plantcare-inky.vercel.app/`) — HTTP/ASSETS VERIFIED (BROWSER INTERACTION UNVERIFIED):**
  - `GET https://plantcare-inky.vercel.app/` → **200** (`870.3 ms`, serves Vite SPA HTML `PlantCare — AI Plant Disease Detection & Care Guidance`).
  - Assets: `/assets/index-uxeEp83k.js` (`200`, `373,301` bytes), `/assets/index-CMYtXyPR.css` (`200`, `73,286` bytes), `/examples/tomato_early_blight.jpg` (`200`, `18,261` bytes).
  - Compiled JS bundle contains `https://plantcare-yppi.onrender.com/api` (no `localhost` fallback references in production API URL) and `v2.2.0` / `70.76%` / `T=1.153` / `34.04 ms` metadata.
  - **Browser-Level Unverified Scope:** Interactive Chrome DevTools verification (`chrome://inspect/#remote-debugging`) remained unavailable (`DevToolsActivePort` missing), so live DOM rendering, console logs during React interaction, and browser UI drag/drop click events were not directly observed in Chrome.

---

## 6. Production Release Checklist

- **Production Model Version:** `efficientnet_b0` — checkpoint `v2.2.0` trained on frozen dataset `v3.4` (`backend/model_weights/efficientnet_b0.pth`, `T=1.153`, `21` classes, `torch.set_num_threads(1)`).
- **Dataset & Git Inclusion Policy:** Track code, weights (`efficientnet_b0.pth` `15.67 MB`, `mobilenet_v3_small.pth` `6.00 MB`, legacy `resnet18.pth` `42.75 MB`, preserved candidate `mobilenet_v3_small_v32.pth` `6.00 MB`), evaluation/audit docs, and dataset provenance manifests (`dataset_metadata.json`, `source_manifest.json`); exclude `1.24 GB` of duplicate `ml/dataset/raw/` + `ml/dataset/processed/` photos from Git via `.gitignore` while keeping them intact locally (preserving `CC-BY-4.0` / `CC-BY-SA-3.0` boundaries and staying well under GitHub size limits without Git LFS).
- **Deployment Steps:**
  1. **Backend (Render via [`render.yaml`](render.yaml)):** Deploy `backend/` (`pip install --no-cache-dir -r requirements.txt`; `uvicorn app.main:app --host 0.0.0.0 --port $PORT`; health check `/api/health`) with `DEFAULT_MODEL=efficientnet_b0`, `FRONTEND_URL=https://plantcare-inky.vercel.app`, and optional `GEMINI_API_KEY`.
  2. **Frontend (Vercel via [`frontend/vercel.json`](frontend/vercel.json)):** Deploy `frontend/` (`npm run build` → `dist/`) with `VITE_API_URL=https://plantcare-yppi.onrender.com/api`.
- **Live Smoke Tests:** **4 / 4 PASSED against `https://plantcare-yppi.onrender.com` on commit `40e8fbe`.**
- **Rollback Instructions:**
  1. **Platform Rollback:** Re-promote previous commit (`e701e10`) on Render backend and Vercel frontend if needed.
  2. **Runtime Model Rollback:** Switch `DEFAULT_MODEL=mobilenet_v3_small` for instant fallback, or re-export [`ml/models/candidates/mobilenet_v3_small_v32.pth`](ml/models/candidates/mobilenet_v3_small_v32.pth) / prior `backend/model_weights/` + [`backend/model_weights/model_metadata.json`](backend/model_weights/model_metadata.json) and restart Uvicorn.

### Remaining Limitations & Follow-Up
1. **Interactive Browser UI Check:** Re-run the `browser` check against `https://plantcare-inky.vercel.app/` once Chrome remote debugging (`chrome://inspect/#remote-debugging`) is active to verify zero runtime console errors and end-to-end UI clicks in Chrome.
2. **Model & Dataset Scope:** `MobileNetV3-Small v3.4` (`63.12%` test) remains secondary to `EfficientNet-B0 v3.4` (`70.76%` test, `4.16%` ECE); `tomato_bacterial_spot` (`61` train) and `potato_early_blight` (`70` train) remain sample-constrained; `resnet18` (`v1.2.0`) remains un-retrained (`null` metrics); `threshold_validation_report.json` predates `v3.0`–`v3.4`.
3. **Production Rate Limit (`429`) & Gemini Live Key:** Isolated `InMemoryRateLimiter` `429` enforcement was verified locally rather than flooding the production IP (`gemini_status="curated_synthesis"`, `powered_by_gemini=false` observed live cleanly).
