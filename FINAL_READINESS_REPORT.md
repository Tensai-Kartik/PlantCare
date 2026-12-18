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

### Locally Verified (`PlantCare/` Workspace — Post-Final Edit)
- **Weight & Metadata Consistency Audit (`audit_full_consistency.py`):** Verified `360` EfficientNet-B0 tensors (`0.0` diff, `T=1.153`, `v2.2.0`, `ds_ver=3.4`), `244` MobileNetV3-Small tensors (`0.0` diff, `T=1.113`), frozen test count `n=301`, and preserved `v3.2` candidate (`ml/models/candidates/mobilenet_v3_small_v32.pth`).
- **Default Backend Test Suite (`cd backend; python test_backend.py`):** **PASSED 100% (`exit code 0`)** under default `ENABLE_IMAGENET_VALIDATOR=false`.
- **Lifecycle, Error Handling, Switching & Concurrency (`test_release_lifecycle.py`):** Verified `UploadFile` closure on valid/`400`/`413` uploads, isolated `InMemoryRateLimiter` `429` enforcement, `/health` & `/api/health`, `CORS` preflight, model switching (`efficientnet_b0`, `mobilenet_v3_small`, `resnet18`, invalid fallback), `/api/examples`, `/api/analyze-example/{id}` (`200` + `404`), `non_plant` `model_version="2.2.0"`, simulated `500` recovery, and `6` concurrent async `/api/analyze` calls with Grad-CAM + comparison (`net_traced_delta < 25 KB`, `5.40 MB` peak traced memory).
- **Frontend Production Build (`cd frontend; npm run build`):** **PASSED (`exit code 0`)**, `tsc -b && vite build` (`1833` modules, `dist/index.html` + hashed JS/CSS).
- **Markdown Link Verification (`check_md_links.py`):** **PASSED (`92/92` valid local links across `8` markdown files, `0` broken)**.

### Live Production Deployment Verification (Confirmed URLs — Blockers Identified)
- **Confirmed URLs Probed:**
  - Backend (Render): `https://plantcare-yppi.onrender.com`
  - Frontend (Vercel): `https://plantcare-inky.vercel.app/`
- **Render Backend Probe Results (`probe_live_backend.py` & `probe_live_fast.py`):**
  - **Reachability, CORS & Validation:** `GET /health` (`200`, `27.96 s` cold start / `1.07 s` warm), `GET /api/health` (`200`, `316–596 ms`), `GET /api/examples` (`200`, `323.8 ms`), `OPTIONS /api/analyze` (`Origin: https://plantcare-inky.vercel.app` → `200`, `access-control-allow-origin: *`), `POST /api/quality-check` (`200`, `561.4 ms`), `POST /api/analyze` error handlers (`400` empty `1.42 s`, `400` corrupt `1.76 s`, `413` >10 MB `33.15–73.02 s`), isolated `mobilenet_v3_small` (`200`, `1.94 s`), and isolated invalid model fallback (`200`, fell back to `efficientnet_b0`, `3.06 s`).
  - **Blocker 1 — Stale Deployed Version (`v1.2.0`, Failed Smoke Tests #2 & #3):** Live `GET /api/models` still returns **`version="1.2.0"`, `dataset_version="2.0"`, `temperature=1.15`, `accuracy=90.48`** (legacy synthetic checkpoint) rather than **`v2.2.0` / `v3.4` (`T=1.153`, `70.76%`)**. Consequently, Smoke Test #3 (`POST /api/analyze-example/tomato_early_blight`) returned `200` but **misclassified Tomato Early Blight as `potato_late_blight` (`17.1%`, `plant_unsupported_condition`)** (`v2.2.0` locally predicts Tomato Early Blight at `99.5%`, `known_high`).
  - **Blocker 2 — Transient `502` / `503` Worker Crash Under Multi-Model Burst:** In `probe_live_backend.py`, calling `/api/analyze-example/tomato_early_blight?enable_model_comparison=true` loaded all 3 checkpoints simultaneously (`425.9 MB` local RSS → exceeds Render's `512 MB` Free Tier headroom), triggering **`502` on request #10** (`analyze_invalid_fallback`) followed by **`503` on #11–12** during Render container restart. *(Fixed locally via `unload()` in `model_registry.py`, reducing local post-comparison RSS to `384.6 MB`, pending redeploy.)*
- **Vercel Frontend Browser Check (`https://plantcare-inky.vercel.app/`):**
  - **Blocker 3 — Chrome DevTools Blocked:** Browser automation could not attach to inspect `https://plantcare-inky.vercel.app/` (`DevToolsActivePort` missing; Chrome remote debugging inactive at `chrome://inspect/#remote-debugging`). Live React/Vite delivery, console logs, network requests to `plantcare-yppi.onrender.com`, UI upload/example workflow, and model switching remain unverified in a live browser.
- **GitHub Release & Push Status:** **NOT PUSHED (`origin/main` unchanged).** Push was withheld per release gate because live endpoints are still running stale `v1.2.0`, hit a `502/503` worker restart before the `model_registry.py` RSS fix was deployed, and live browser verification of Vercel is blocked.

---

## 6. Production Release Checklist

- **Production Model Version:** `efficientnet_b0` — checkpoint `v2.2.0` trained on frozen dataset `v3.4` (`backend/model_weights/efficientnet_b0.pth`, `T=1.153`, `21` classes, `torch.set_num_threads(1)`).
- **Dataset & Git Inclusion Policy:** Track code, weights (`efficientnet_b0.pth` `15.67 MB`, `mobilenet_v3_small.pth` `6.00 MB`, legacy `resnet18.pth` `42.75 MB`, preserved candidate `mobilenet_v3_small_v32.pth` `6.00 MB`), evaluation/audit docs, and dataset provenance manifests (`dataset_metadata.json`, `source_manifest.json`); exclude `1.24 GB` of duplicate `ml/dataset/raw/` + `ml/dataset/processed/` photos from Git via `.gitignore` while keeping them intact locally (preserving `CC-BY-4.0` / `CC-BY-SA-3.0` boundaries and staying well under GitHub size limits without Git LFS).
- **Deployment Steps:**
  1. **Backend (Render via [`render.yaml`](render.yaml)):** Deploy `backend/` (`pip install --no-cache-dir -r requirements.txt`; `uvicorn app.main:app --host 0.0.0.0 --port $PORT`; health check `/api/health`) with `DEFAULT_MODEL=efficientnet_b0`, `FRONTEND_URL=https://plantcare-inky.vercel.app`, and optional `GEMINI_API_KEY`.
  2. **Frontend (Vercel via [`frontend/vercel.json`](frontend/vercel.json)):** Deploy `frontend/` (`npm run build` → `dist/`) with `VITE_API_URL=https://plantcare-yppi.onrender.com/api`.
- **Live Smoke Tests:**
  1. `GET https://plantcare-yppi.onrender.com/api/health` → `200`, `default_model="efficientnet_b0"`, `calibration_enabled=true`.
  2. `GET https://plantcare-yppi.onrender.com/api/models` → lists `efficientnet_b0` (`version="2.2.0"`, `dataset_version="3.4"`, `temperature=1.153`) with `is_default=true`.
  3. `POST https://plantcare-yppi.onrender.com/api/analyze-example/tomato_early_blight` → `200`, `is_plant=true`, `prediction.class_id="tomato_early_blight"`, non-empty `gradcam_heatmap_base64`, `disease` object populated.
  4. `POST https://plantcare-yppi.onrender.com/api/analyze` → `400` on empty/corrupt bytes, `413` above `10 MB`, `200` on a leaf photo.
- **Rollback Instructions:**
  1. **Platform Rollback:** Re-promote the previous healthy Render backend deploy and Vercel frontend deployment.
  2. **Runtime Model Rollback:** Switch `DEFAULT_MODEL=mobilenet_v3_small` for instant fallback, or re-export [`ml/models/candidates/mobilenet_v3_small_v32.pth`](ml/models/candidates/mobilenet_v3_small_v32.pth) / prior commit `backend/model_weights/` + [`backend/model_weights/model_metadata.json`](backend/model_weights/model_metadata.json) and restart Uvicorn.

### Remaining Limitations & Actions Required to Push
1. **Deploy-Push Sequencing:** Review & commit the clean local `v3.4 / v2.2.0` changes and push to `origin/main` so Render auto-deploys `v2.2.0` weights + the `model_registry.py` memory fix (replacing stale live `v1.2.0`), OR confirm whether you want `main` pushed first to trigger Render/Vercel redeployment.
2. **Browser Verification:** Enable Chrome remote debugging (`chrome://inspect/#remote-debugging`) to verify `https://plantcare-inky.vercel.app/` end-to-end after deployment.
3. **Model & Benchmark Scope:** `MobileNetV3-Small v3.4` (`63.12%` test) remains secondary to `EfficientNet-B0 v3.4` (`70.76%` test, `4.16%` ECE); `tomato_bacterial_spot` (`61` train) and `potato_early_blight` (`70` train) remain sample-constrained; `resnet18` (`v1.2.0`) remains un-retrained; `threshold_validation_report.json` predates `v3.0`–`v3.4`; live `429` tripping was not stress-triggered against the production IP (verified locally on isolated limiter).
