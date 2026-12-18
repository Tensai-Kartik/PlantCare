<div align="center">

# 🌿 PlantCare

### AI Plant Pathology Screening, Confidence Calibration & Care Guidance Platform

*A full-stack FastAPI + PyTorch + React computer vision platform combining transfer-learned leaf disease classifiers, post-hoc temperature scaling, Grad-CAM visual saliency, multi-signal botanical quality guardrails, and Gemini/offline care synthesis.*

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB.svg?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688.svg?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C.svg?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![React](https://img.shields.io/badge/React-19-61DAFB.svg?style=for-the-badge&logo=react&logoColor=black)](https://react.dev/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.7+-3178C6.svg?style=for-the-badge&logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![TailwindCSS](https://img.shields.io/badge/TailwindCSS-v4-06B6D4.svg?style=for-the-badge&logo=tailwindcss&logoColor=white)](https://tailwindcss.com/)

</div>

---

## 📋 Project Overview

PlantCare is an end-to-end plant leaf screening application covering **21 botanical conditions** (**15 diseases + 6 healthy classes**) across **6 crops** (Apple, Corn, Grape, Bell Pepper, Potato, and Tomato). It pairs PyTorch image classification (`EfficientNet-B0` primary, `MobileNetV3-Small` lightweight, plus registered `ResNet-18`) with heuristic uncertainty categorization, Grad-CAM visual heatmaps, a local 21-condition pathology database (`backend/data/diseases.json`), and optional Google Gemini multimodal explanation synthesis.

> [!NOTE]
> **Dataset & Retraining Update (`v3.4`):** Starting from `v3.3`, auditing `train`/`val` for the weakest classes uncovered `17` additional defects (`2` `train`↔`val` same-leaf leaks in `pepper_bell_bacterial_spot` and `15` wrong-host/wrong-disease/text-overlay/diagram files; `0` in `test`). Clean **`v3.4`** (`2,009` real images = `1,804` field [`89.8%`] + `205` lab [`10.2%`] across `1,988` source groups; `1,405` train / `303` val / `301` untouched frozen `v3.3` test) was used to retrain both models from scratch (`RandomResizedCrop` + `inv_sqrt` class weights + `label_smoothing=0.05`, validation-selected only). **`EfficientNet-B0` (`v2.2.0`)** reached `70.76%` test accuracy, cut calibrated ECE nearly in half (`8.35% → 4.16%`), and lifted weakest-5 mean F1 by `+0.0449`. See [`MODEL_COMPARISON_FINAL.md`](MODEL_COMPARISON_FINAL.md), [`FINAL_READINESS_REPORT.md`](FINAL_READINESS_REPORT.md), [`docs/MODEL_EVALUATION_SUMMARY.md`](docs/MODEL_EVALUATION_SUMMARY.md), [`docs/DATASET_EXPANSION_REPORT.md`](docs/DATASET_EXPANSION_REPORT.md), and [`AUDIT_REPORT.md`](AUDIT_REPORT.md).

---

## 🌟 Core Features

- **5-State Heuristic Decision Routing**: Categorizes each inference into `known_high`, `known_moderate`, `plant_uncertain`, `plant_unsupported_condition`, or `non_plant` using calibrated confidence, Shannon entropy, and Top-1/Top-2 probability margin.
- **Post-Hoc Temperature Scaling**: Applies logit temperature scaling in inference (`T=1.153` for EfficientNet-B0, `T=1.113` for MobileNetV3-Small, calibrated on `processed/val` via `float64` NLL optimization) to temper raw softmax probabilities.
- **Multi-Signal Botanical & Image Quality Guardrails**: Evaluates optical quality (Laplacian blur variance, brightness, contrast), Excess Green spectral index ($\text{ExG} = 2G - R - B$), HSV masks, and multi-leaf contour clustering before classification; an optional ImageNet-1K MobileNetV3 semantic filter can be enabled via `ENABLE_IMAGENET_VALIDATOR=true` (disabled by default).
- **Grad-CAM Visual Attention**: Generates gradient-weighted class activation heatmaps (`JET` colormap overlay) from the final convolutional block (`features[-1]` / `layer4[-1]`).
- **Multi-Model Consensus Mode**: Compares predictions across registered models (`AGREED` vs `DISAGREED`) with probability deltas (`POST /api/compare-models` and optional comparison inside `POST /api/analyze`).
- **7-Stage Latency Profiling & Audit Trail**: Records `image_validation_ms`, `preprocessing_ms`, `model_inference_ms`, `gradcam_ms`, `disease_metadata_lookup_ms`, `gemini_ms`, and `total_request_ms` alongside request IDs and thresholds.
- **Resilient Hybrid Explanations & Clinical Knowledge Base**: Uses Google Gemini AI (with SHA-256 response caching and sliding-window rate throttling) when a valid `GEMINI_API_KEY` is configured, falling back automatically to curated local pathology profiles in [`backend/data/diseases.json`](backend/data/diseases.json).

---

## 🏗️ System Architecture & Inference Pipeline

```mermaid
flowchart TD
    A["Image Upload / Camera Capture"] --> B["Stage 1: Botanical & Quality Validation"]

    subgraph Guardrail ["Botanical & Optical Guardrails"]
        B --> B1["Resolution, Blur, Brightness, Contrast"]
        B1 --> B2["Spectral ExG & HSV Foliage Masks"]
        B2 --> B3["Multi-Leaf Contour Clustering"]
        B3 --> B4["Optional ImageNet-1K Classifier (ENABLE_IMAGENET_VALIDATOR)"]
    end

    B4 -->|"is_plant = false"| C["State 5: non_plant (Classification Halted)"]
    B4 -->|"is_plant = true"| D["Stage 2: Preprocessing (224x224 ImageNet Normalized)"]

    subgraph Models ["Model Registry & Temperature Scaling"]
        D --> E1["EfficientNet-B0 (Default, T=1.153)"]
        D --> E2["MobileNetV3-Small (Edge, T=1.113)"]
        E1 --> F["Softmax Calibration + Entropy & Top-Margin"]
        E2 --> F
    end

    subgraph Decision ["Heuristic 5-State Categorization"]
        F --> H1["known_high: P >= 0.75, H < 1.80, Margin >= 0.15"]
        F --> H2["known_moderate: 0.45 <= P < 0.75"]
        F --> H3["plant_uncertain: H >= 1.80 or Margin < 0.15 or P < 0.45"]
        F --> H4["plant_unsupported_condition: H >= 2.45 or (P < 0.30, Margin < 0.08)"]
    end

    H1 & H2 & H3 --> I["Stage 3: Grad-CAM Saliency Overlay"]
    I --> J["Stage 4: Disease Lookup + Gemini / Offline Fallback"]
    J --> K["Stage 5: JSON Response + Audit & Micro-Timings"]
    H4 --> K
    C --> K
```

---

## 📊 Heuristic 5-State Prediction Categories & Thresholds

Thresholds in [`backend/app/core/config.py`](backend/app/core/config.py) and [`backend/app/services/calibration.py`](backend/app/services/calibration.py) are **provisional heuristic engineering categories**, not mathematically proven density-based out-of-distribution (OOD) detectors.

| Prediction State | Heuristic Decision Criteria | System Behavior | Observed Validation Accuracy / Guardrail Performance |
| :--- | :--- | :--- | :--- |
| **`known_high`** | $P_{\text{cal}} \ge 0.75$, $H(p) < 1.80$, $\Delta \ge 0.15$ | Full diagnosis, Grad-CAM heatmap, and care guide | `92.08%` accuracy on `[0.75, 1.00]` bin (`n=101`) |
| **`known_moderate`** | $0.45 \le P_{\text{cal}} < 0.75$, $H(p) < 1.80$, $\Delta \ge 0.15$ | Candidate matches drawer + symptom verification prompt | `51.92%` accuracy on `[0.45, 0.75)` bin (`n=52`) |
| **`plant_uncertain`** | $H(p) \ge 1.80$ **or** $\Delta < 0.15$ **or** $P_{\text{cal}} < 0.45$ | Inconclusive notice + photo retake tips | `23.08%` accuracy on `[0.00, 0.45)` bin (`n=13`); `0.275` recall on ambiguous cohort (`n=40`) |
| **`plant_unsupported_condition`** | $H(p) \ge 2.45$ **or** ($P_{\text{cal}} < 0.30$ and $\Delta < 0.08$) | Flags unindexed plant condition + general care advice | `0.0571` recall (`2/35`) and `0.2222` precision on synthetic OOD cohort (`n=35`) |
| **`non_plant`** | Botanical presence validator returns `is_plant = false` | Halts disease prediction; returns detected subject feedback | `1.0000` recall (`40/40`) on synthetic non-plant drawings; `2.38%` false rejection (`3/90` diseases, `6/35` OOD) |

> **Validation Limitations ([`ml/outputs/threshold_validation_report.json`](ml/outputs/threshold_validation_report.json)):** These threshold validation metrics were benchmarked prior to the `v3.0`–`v3.2` real-dataset retrains on synthetic OOD plant textures, synthetic non-plant drawings, and simulated degradations—not diverse real-world agricultural photography. In that benchmark, the overall false acceptance rate across ambiguous/OOD plant inputs was **`28.0%`**, and `33/35` synthetic unsupported plant conditions were not routed to `plant_unsupported_condition`.

### Non-Plant Rejection Coverage
Non-plant guardrail claims are scoped strictly to what has been tested in the repository:
- [`backend/test_backend.py`](backend/test_backend.py) verifies rejection on **5 synthetic PIL-drawn objects** (car, animal, laptop, food, furniture) and passes **100% under default configuration (`ENABLE_IMAGENET_VALIDATOR=false`)** after updating [`backend/app/services/plant_validator.py`](backend/app/services/plant_validator.py) so Excess Green (`ExG`) requires true green channel dominance (`G > R` and `G > B`) with chlorotic-leaf fallback (`yellow >= 0.22 & green >= 0.01 & foliage >= 0.40`). It also passes 100% when `ENABLE_IMAGENET_VALIDATOR=true`.
- [`ml/scripts/validate_thresholds.py`](ml/scripts/validate_thresholds.py) verified **`40/40` (`100%` recall, `81.63%` precision)** rejection on **synthetic PIL-drawn non-plant benchmarks**, while also rejecting `3/90` in-distribution disease images and `6/35` synthetic OOD plant images as `non_plant`.
- With `ENABLE_IMAGENET_VALIDATOR` defaulting to `"false"`, non-plant detection relies on color/ExG/contour heuristics rather than ImageNet semantic classification. Universal rejection on arbitrary real-world non-plant photos has not been benchmarked.

---

## 🧪 Dataset, Model Benchmarks & Calibration

> **Full Reports:** Complete readiness findings, dataset source tables, 21-class precision/recall/F1 metrics, reliability bins, and full 21×21 confusion matrices are in [`FINAL_READINESS_REPORT.md`](FINAL_READINESS_REPORT.md), [`docs/MODEL_EVALUATION_SUMMARY.md`](docs/MODEL_EVALUATION_SUMMARY.md), [`docs/DATASET_EXPANSION_REPORT.md`](docs/DATASET_EXPANSION_REPORT.md), and [`AUDIT_REPORT.md`](AUDIT_REPORT.md).

### 1. Dataset Provenance & Source-Grouped Split Summary (`v3.4`)
| Partition | Count | Share | Per-Class Range | Verified Composition & Leakage Checks |
| :--- | :---: | :---: | :---: | :--- |
| **`ml/dataset/raw/`** | **2,009** | 100% | 68–188 | `1,512` PlantDoc + `72` DigiGreen + `60` AppleLeaf9 + `40` Portugal Esca + `20` GVLiD Esca + `57` Maize TZ + `43` Potato ID (`1,804` field [`89.8%`]) + `205` PlantVillage (`CC-BY-SA-3.0`, lab); `47` `v3.3` + `17` `v3.4` exclusions applied |
| **`ml/dataset/processed/train/`** | **1,405** | 69.9% | 46–131 | Source-grouped split (`1,988` total source groups across 21 classes) |
| **`ml/dataset/processed/val/`** | **303** | 15.1% | 11–28 | Held-out validation split (`0` shared source groups with train/test) |
| **`ml/dataset/processed/test/`** | **301** | 15.0% | 11–29 | Untouched frozen `v3.3` test split (`277` field + `24` lab; `0` SHA-256 overlap, `0` cross-split stems, `0` within-class `dHash <= 10` pairs) |

- **Classes (`21` total)**: **15 disease classes** + **6 healthy classes** across Apple, Corn, Grape, Bell Pepper, Potato, and Tomato (`56–183` field photos/class).
- **Augmentation & Rebalancing**: On-the-fly `RandomResizedCrop`, flips, rotation, and `ColorJitter` (plus `GaussianBlur` & `RandomErasing` for `EfficientNet-B0`) alongside `inv_sqrt` class-frequency loss weights and `label_smoothing = 0.05` are applied during training only in [`ml/scripts/train.py`](ml/scripts/train.py), strictly after source-grouped splitting.

### 2. Model Comparison (Evaluated on Untouched Frozen `test`, `n = 301`)
| Metric | **EfficientNet-B0 (`v3.4` New)** *(Primary / Default)* | **MobileNetV3-Small (`v3.4` New)** *(Edge)* | **ResNet-18** *(Legacy Registered)* |
| :--- | :---: | :---: | :---: |
| **Parameters** | **4,034,449** (`4.03 M`) | **1,539,381** (`1.54 M`) | — |
| **Best Validation Accuracy / Macro-F1** | **75.91% / 0.7554** (Ep 17 / 18) | **71.29% / 0.6941** (Ep 10 / 20) | *Legacy v1 only* |
| **Test Accuracy (`processed/test`)** | **70.76%** (`213 / 301`, *vs `v3.2` `70.43%`*) | **63.12%** (`190 / 301`, *vs `v3.2` `65.78%`*) | *Not retrained on v3.4* (`null`) |
| **Field / Lab Test Accuracy (`277` / `24`)** | **68.23%** field / **100.00%** lab | **60.65%** field / **91.67%** lab | *Not evaluated* |
| **Weighted Precision / Recall / F1** | **0.7031** / **0.7076** / **0.6970** | **0.6291** / **0.6312** / **0.6042** | *Not evaluated* |
| **Macro Precision / Recall / F1** | **0.6980** / **0.6925** / **0.6869** | **0.6321** / **0.6132** / **0.5939** | *Not evaluated* |
| **Isolated Eval CPU Latency (`b=1, threads=1`, `20`w/`200`r)** | **34.04 ms** (`med 32.35`, `p95 50.36`) | **8.50 ms** (`med 7.72`, `p95 12.99`) | *Not evaluated* |
| **Controlled Interleaved CPU (`b=1, threads=1`, `20`w/`200`r)** | **37.49 ms** (`med 38.28`, *vs `v3.2` `37.36 ms`*) | **8.91 ms** (`med 9.07`, *vs `v3.2` `8.86 ms`*) | *Not evaluated* |

- **Primary Model**: **EfficientNet-B0** (`DEFAULT_MODEL=efficientnet_b0`, `v2.2.0`) is the default production model, outperforming `MobileNetV3-Small` by **+7.64 percentage points** overall test accuracy (`+7.58 pp` on field test photos), **+0.0928** weighted F1, and **+0.0930** macro F1, while beating the prior `v3.2` checkpoint by `+0.33 pp` test accuracy and `+0.0449` weakest-5 mean F1.

### 3. Reconciled Temperature Scaling, ECE & Brier Score
[`ml/scripts/calibrate.py`](ml/scripts/calibrate.py) (`float64` bounded 1D NLL optimization on `processed/val`) and [`ml/scripts/export_model.py`](ml/scripts/export_model.py) synchronize calibrated temperatures and ECE values directly into [`backend/model_weights/model_metadata.json`](backend/model_weights/model_metadata.json):

| Model | Optimal Temperature (`T`) | Raw Softmax ECE | Calibrated Softmax ECE | ECE Reduction | Brier Score (`Raw` → `Cal`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **EfficientNet-B0 (`v3.4`)** | **1.153** | `0.0801` (`8.01%`) | **0.0416** (`4.16%`) | **−48.06%** | `0.4269` → **`0.4197`** |
| **MobileNetV3-Small (`v3.4`)** | **1.113** | `0.0899` (`8.99%`) | **0.0515** (`5.15%`) | **−42.71%** | `0.5133` → **`0.5057`** |
| **ResNet-18** | `1.0` *(uncalibrated legacy)* | *Unverified* | *Unverified (`null`)* | — | — |

### 4. Robustness Under 10 Controlled Visual Perturbations
Benchmarked via [`ml/scripts/test_robustness.py`](ml/scripts/test_robustness.py) on `50` samples from `processed/test`:
- **Overall Stability Score**: **84.80%** | **Mean Confidence Drop**: **0.28%**
- **10 Perturbations**: JPEG Compression `Q=30` (`94.0%`), Gaussian Blur `r=1.2` (`92.0%`), Rotation 15° (`88.0%`), Gaussian Sensor Noise `std=18` (`88.0%`), High Contrast +60% (`86.0%`), Brightness +50% (`84.0%`), Brightness -40% (`80.0%`), Low Contrast -50% (`80.0%`), Scale Crop 75% (`80.0%`), Rotation 90° (`76.0%`).

### 5. Simulated Field Stress Evaluation
Benchmarked via [`ml/scripts/evaluate_realworld.py`](ml/scripts/evaluate_realworld.py) across `processed/test` (`301` samples):
- **Standard Clean Test Accuracy**: **70.76%** | **Mean Across 5 Stress Scenarios**: **64.92%** (**5.84%** degradation gap)
- **Breakdown**: Partial Leaf (`70.43%`), Low-Light Shade (`68.11%`), Harsh Sunlight (`67.77%`), Camera Shake Blur (`63.46%`), Soil Background Clutter (`54.82%`).

---

## 🛠️ Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **ML & Computer Vision** | PyTorch (`>=2.0.0`), TorchVision (`>=0.15.0`), EfficientNet-B0, MobileNetV3-Small, ResNet-18, OpenCV (`opencv-python-headless`), Pillow, NumPy, scikit-learn |
| **Backend API** | FastAPI (`>=0.110.0`), Uvicorn, Pydantic v2 (`>=2.6.0`), `google-generativeai` (optional LLM vision/text), in-memory sliding-window rate limiter & semaphore |
| **Frontend Web App** | React 19, TypeScript (`~5.7.2`), Vite (`^6.1.0`), Tailwind CSS v4 (`@tailwindcss/vite`), Framer Motion, Lucide React |
| **Deployment** | Render (`render.yaml` for Python FastAPI backend), Vercel (`frontend/vercel.json` SPA rewrites for React frontend) |

---

## 📸 Screenshots & Built-in Sample Inputs

> Full rendered UI screenshots are not currently committed to the repository. The frontend ([`frontend/src/pages/`](frontend/src/pages/)) implements `Dashboard`, `AnalyzePlant` (upload/camera capture, Clean vs Grad-CAM heatmap toggle, 5-state diagnostic cards, and audit drawer), `KnowledgeBase`, `CommonDiseases`, `TreatmentGuide`, and `TipsPrevention`.

Below are the 6 built-in PlantVillage sample leaves from `backend/static/examples/` available for 1-click evaluation via `POST /api/analyze-example/{id}`:

| Tomato Early Blight | Potato Late Blight | Apple Scab | Grape Black Rot | Pepper Bacterial Spot | Tomato Healthy |
| :---: | :---: | :---: | :---: | :---: | :---: |
| ![Tomato Early Blight](backend/static/examples/tomato_early_blight.jpg) | ![Potato Late Blight](backend/static/examples/potato_late_blight.jpg) | ![Apple Scab](backend/static/examples/apple_scab.jpg) | ![Grape Black Rot](backend/static/examples/grape_black_rot.jpg) | ![Pepper Bacterial Spot](backend/static/examples/pepper_bell_bacterial_spot.jpg) | ![Tomato Healthy](backend/static/examples/tomato_healthy.jpg) |

---

## 🌾 Supported Crops & Pathologies (21 Classes)

<details>
<summary><b>Click to expand all 21 supported classes (15 diseases + 6 healthy)</b></summary>
<br/>

1. **Apple**: `apple_scab`, `apple_black_rot`, `apple_cedar_apple_rust`, `apple_healthy`
2. **Corn (Maize)**: `corn_common_rust`, `corn_northern_leaf_blight`, `corn_healthy`
3. **Grape**: `grape_black_rot`, `grape_esca_black_measles`, `grape_healthy`
4. **Bell Pepper**: `pepper_bell_bacterial_spot`, `pepper_bell_healthy`
5. **Potato**: `potato_early_blight`, `potato_late_blight`, `potato_healthy`
6. **Tomato**: `tomato_bacterial_spot`, `tomato_early_blight`, `tomato_late_blight`, `tomato_septoria_leaf_spot`, `tomato_yellow_leaf_curl_virus`, `tomato_healthy`

</details>

---

## 📁 Repository Structure

```text
PlantCare/
├── backend/
│   ├── app/
│   │   ├── api/routes.py                  # REST endpoints (/api/* and root /health)
│   │   ├── core/                          # config.py, rate_limiter.py
│   │   ├── schemas/                       # analysis.py, disease.py
│   │   ├── services/                      # calibration, gradcam, inference, model_registry, plant_validator, gemini
│   │   └── main.py                        # FastAPI entrypoint
│   ├── data/diseases.json                 # Curated 21-condition pathology database
│   ├── model_weights/                     # Exported .pth weights + model_metadata.json
│   ├── static/examples/                   # Built-in PlantVillage sample leaves
│   ├── .env.example
│   ├── test_backend.py                    # Backend & 5-state integration test suite
│   └── requirements.txt
├── docs/
│   ├── DATASET_EXPANSION_REPORT.md        # Source attribution, licenses, exclusions & field coverage gaps
│   ├── DATASET_PROVENANCE_AND_LIMITATIONS.md  # Forensic provenance, leakage & ECE audit
│   ├── MODEL_EVALUATION_SUMMARY.md        # Complete metrics, per-class scores & confusion matrices
│   └── PREPROCESSING_PIPELINE.md          # Training-serving preprocessing parity docs
├── frontend/
│   ├── public/examples/                   # Static example thumbnails
│   ├── src/                               # React 19 + TypeScript pages & components
│   ├── .env.example
│   ├── package.json
│   └── vercel.json
├── ml/
│   ├── dataset/                           # raw/, processed/{train,val,test}, dataset_metadata.json
│   ├── models/                            # Training checkpoints (*_best.pth)
│   ├── outputs/                           # Evaluation, calibration, robustness & threshold JSONs
│   └── scripts/                           # prepare_data.py, train.py, evaluate.py, calibrate.py, export_model.py, etc.
├── render.yaml                            # Render backend deployment blueprint
├── AUDIT_REPORT.md                        # Independent v3.1 audit report
├── FINAL_READINESS_REPORT.md              # Final v3.4 retraining, validation & integration report
├── MODEL_COMPARISON_FINAL.md              # Comparative v3.2 vs v3.4 latency, F1 & calibration audit
└── README.md
```

---

## 🚀 Setup & Local Development

### Prerequisites
- **Python**: `3.10+`
- **Node.js**: `18+` (`npm`)

### 1. Backend Setup
```bash
cd backend
pip install -r requirements.txt
cp .env.example .env          # Optional: add GEMINI_API_KEY; empty uses local fallback
python test_backend.py   # Full test suite passes 100% under default config (or with ENABLE_IMAGENET_VALIDATOR=true)
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
- Swagger UI: `http://127.0.0.1:8000/docs`
- Health Check: `http://127.0.0.1:8000/api/health` (also mounted at `/health`)

### 2. Frontend Setup
```bash
cd frontend
npm install
cp .env.example .env          # Defaults to VITE_API_URL=http://localhost:8000/api
npm run dev
```
- Web UI: `http://localhost:5173/`

### 3. ML Evaluation Scripts (Optional)
Run from the repository root (`PlantCare/`):
```bash
python ml/scripts/evaluate.py --model efficientnet_b0
python ml/scripts/calibrate.py --model efficientnet_b0
python ml/scripts/test_robustness.py --model efficientnet_b0
python ml/scripts/evaluate_realworld.py --model efficientnet_b0
python ml/scripts/validate_thresholds.py
```

---

## 📡 REST API Reference

Routes are mounted under `/api` (and also at root so `/health` works directly for load balancers):

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET`/`HEAD` | `/api/health` | Service status, active default model, calibration & Gemini flags |
| `GET` | `/api/models` | List registered models and metadata |
| `POST` | `/api/quality-check` | Optical quality & botanical presence assessment |
| `POST` | `/api/analyze` | Full inference (5-state routing, Grad-CAM, optional consensus, audit) |
| `POST` | `/api/compare-models` | Side-by-side multi-model consensus verification |
| `GET` | `/api/examples` | List curated built-in sample leaves |
| `POST` | `/api/analyze-example/{example_id}` | Run analysis on a built-in example leaf |
| `GET` | `/api/diseases` | Search and filter the 21-condition knowledge base |
| `GET` | `/api/diseases/{disease_id}` | Retrieve symptoms, treatments, and prevention steps |

---

## 🚢 Deployment & Release Checklist

- **Backend (Render via [`render.yaml`](render.yaml))**: Root directory `backend`, build command `pip install --no-cache-dir -r requirements.txt`, start command `uvicorn app.main:app --host 0.0.0.0 --port $PORT`, health check `/api/health`. Configure `DEFAULT_MODEL=efficientnet_b0`, `FRONTEND_URL`, and optionally `GEMINI_API_KEY`.
- **Frontend (Vercel via [`frontend/vercel.json`](frontend/vercel.json))**: Root directory `frontend`, build command `npm run build`, output directory `dist`. Set `VITE_API_URL` to your deployed backend `/api` URL.

### Production Release Checklist (`v2.2.0` / Dataset `v3.4`)
- **Pinned Production Artifacts**:
  - **Default Model**: `efficientnet_b0` (`v2.2.0`, dataset `v3.4`, `backend/model_weights/efficientnet_b0.pth` matching `ml/models/efficientnet_b0_best.pth`, `T=1.153`, `70.76%` test accuracy, `4.16%` calibrated ECE).
  - **Preserved Candidate**: `MobileNetV3-Small v3.2` preserved in [`ml/models/candidates/mobilenet_v3_small_v32.pth`](ml/models/candidates/mobilenet_v3_small_v32.pth) (`65.78%` test accuracy, `T=1.520`); live runtime comparison slot uses `mobilenet_v3_small` `v2.2.0` (`63.12%` test accuracy, `T=1.113`). See [MODEL_COMPARISON_FINAL.md](MODEL_COMPARISON_FINAL.md).
- **Pre-Deploy Gates (Local Verified)**:
  1. `cd backend && python test_backend.py` (default config) and API lifecycle/concurrency checks.
  2. `cd frontend && npm run build` (`tsc -b && vite build`).
  3. Cross-check weight SHA/tensor parity and markdown links (`MODEL_EVALUATION_SUMMARY.md`, `FINAL_READINESS_REPORT.md`).
- **Post-Deploy Smoke Tests**:
  1. `GET /api/health` returns `status="healthy"`, `default_model="efficientnet_b0"`, `calibration_enabled=true`.
  2. `GET /api/models` lists `efficientnet_b0` (`version="2.2.0"`, `dataset_version="3.4"`, `temperature=1.153`) as default.
  3. `POST /api/analyze-example/tomato_early_blight` returns `is_plant=true`, calibrated confidence, non-null `gradcam_heatmap_base64`, and populated `disease` metadata.
  4. `POST /api/analyze` returns `400` on empty/corrupt upload and `413` on payloads above `10 MB`.
- **Rollback Plan**:
  1. **Service-level**: Roll back the active Render/Vercel deployment to the previous healthy release tag/build.
  2. **Model-level**: Set `DEFAULT_MODEL=mobilenet_v3_small` in environment config for immediate runtime fallback, or restore previous `backend/model_weights/*.pth` + [`backend/model_weights/model_metadata.json`](backend/model_weights/model_metadata.json) from git history / `ml/models/candidates/` and restart Uvicorn.

---

## 🔒 Privacy, Cleanup Lifecycle & Agricultural Disclaimer

- **In-Memory Image Lifecycle & Deterministic Cleanup**: Uploaded payloads are stream-read in bounded chunks (`1 MB`) up to `MAX_FILE_SIZE_BYTES` (`10 MB`, returning HTTP `413` early on overflow), validated via PIL (`HTTP 400` on empty/corrupt files), and processed strictly in memory without writing temporary image files to disk. Every upload route closes the `UploadFile` handle in `finally:`, inference and quality checks release PIL buffers and intermediate PyTorch tensors (`del input_tensor, logits, raw_probs, ...`) in `finally:`, and Grad-CAM executes on a detached gradient input inside `torch.enable_grad()` with guaranteed hook removal, buffer clearing, and `model.zero_grad(set_to_none=True)`. Rate limiting (`60 req/min/IP` sliding window) and `MAX_CONCURRENT_INFERENCES=4` (`torch.set_num_threads(1)`) protect CPU stability.
- **External API Data**: When `GEMINI_API_KEY` is configured and `GEMINI_VISION_MODE` is enabled, uploaded image bytes are sent to Google's Gemini API for multimodal verification. With no key set, PlantCare runs locally with curated knowledge-base fallback explanations.
- **Agricultural Disclaimer**: PlantCare is a screening and educational decision-support tool, not a replacement for laboratory diagnostics or certified agronomists.

---

## ⚠️ Known Limitations

1. **Solanaceae Blight & Bacterial Confusion**: Even after `v3.4` retraining lifted `tomato_early_blight` (`0.4545` F1) and `potato_late_blight` (`0.4138` F1), `tomato_bacterial_spot` (`0.2857` `EfficientNet-B0`; `0.1333` `MobileNetV3-Small`) and `potato_early_blight` (`0.3333`) remain constrained by `61–70` clean training samples and visual lesion overlap.
2. **MobileNetV3-Small Test Regression**: While `v3.4` retraining improved MobileNetV3-Small validation accuracy (`71.29%` vs `67.31%`), calibration ECE (`5.15%` vs `6.27%`), and lifted `tomato_bacterial_spot` off zero (`0.1333` vs `0.0000`), frozen test accuracy dropped `-2.66 pp` (`63.12%` vs `65.78%`). `EfficientNet-B0` (`70.76%`) should be used for production inference while [`ml/models/candidates/mobilenet_v3_small_v32.pth`](ml/models/candidates/mobilenet_v3_small_v32.pth) stays preserved as a comparison baseline.
3. **Heuristic Uncertainty & OOD Boundaries**: `threshold_validation_report.json` predates `v3.0`–`v3.4` retrains (`2/35` synthetic OOD recall).
4. **Default Non-Plant Validator Mode**: `ENABLE_IMAGENET_VALIDATOR` defaults to `"false"`; `test_backend.py` passes 100%, though real-world green non-plant objects require `ENABLE_IMAGENET_VALIDATOR=true` for semantic rejection.
5. **Legacy ResNet-18 Checkpoint**: `resnet18` was not retrained on `v3.0`–`v3.4` (`accuracy`, `weighted_f1`, and `ece` are `null`).
