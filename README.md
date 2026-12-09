# MEDVISION AI — Unified Multimodal AI Radiologist

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-19-61DAFB.svg?logo=react&logoColor=black)](https://react.dev/)
[![Vite](https://img.shields.io/badge/Vite-8-646CFF.svg?logo=vite&logoColor=white)](https://vitejs.dev/)
[![Three.js](https://img.shields.io/badge/Three.js-WebGL-black.svg?logo=threedotjs)](https://threejs.org/)
[![Tailwind](https://img.shields.io/badge/Tailwind-4-06B6D4.svg?logo=tailwindcss&logoColor=white)](https://tailwindcss.com/)
[![Git LFS](https://img.shields.io/badge/Git%20LFS-required-orange.svg)](https://git-lfs.github.com/)
[![Use](https://img.shields.io/badge/Use-Research%20%26%20Education%20only-red.svg)](#-disclaimer)

**One platform, three imaging modalities.** MEDVISION AI routes an uploaded **X-ray**, **CT** or **brain MRI** to the right specialist deep-learning model, explains the decision with **multi-layer Grad-CAM** heatmaps, shows results in an interactive **3D / WebGL** interface, and exports a **PDF diagnostic report**. A built-in **AI assistant** explains findings in plain language.

---
## 👨‍💻 Author

- **Name**: Padam Srishank
- **Email**: [srishank.padam25@gmail.com](mailto:srishank.padam25@gmail.com)
- **GitHub**: [@Srishank-Padam](https://github.com/Srishank-Padam)

---

## ✨ Highlights

| | Feature | Details |
|---|---|---|
| 🧭 | **Automatic anatomy routing** | Lightweight routers decide Chest vs. Musculoskeletal (X-ray) and Chest vs. Brain (CT) before any disease model runs. Low-confidence routes raise a warning instead of failing silently. |
| 🩺 | **Specialist models** | Pneumonia ensemble, MURA abnormality, COVID-19 chest CT, RSNA intracranial hemorrhage, brain-tumor screening, dementia staging. |
| 🔗 | **Clinical cascade for MRI** | Stage 1 screens for tumor. Only if the brain is tumor-free does Stage 2 assess dementia severity, so mass effect can't confound atrophy assessment. |
| 🔥 | **Explainable AI** | Grad-CAM for X-ray; multi-layer / gradient-fused CAM for CT and MRI. Original / overlay / side-by-side views with an opacity slider. |
| 🧊 | **3D anatomical viewer** | React Three Fiber scenes with custom hologram shaders (brain, lungs, skeleton) and scan-beam effects. |
| 📄 | **PDF reports** | A4 diagnostic report (ReportLab) with prediction summary, confidence, model details, original scan and heatmap. |
| 💬 | **AI assistant** | Plain-language explanations of the current scan. Uses Google Gemini when a key is configured and falls back to a built-in clinical knowledge engine otherwise. |
| 🛡️ | **Safe by design** | File-type / size / integrity validation, structured error handling, disclaimers on every response. |

---

## 🏛️ System Architecture

```
                                  FastAPI Unified Backend (Port 8000)
                                                    │
                 ┌──────────────────────────────────┼──────────────────────────────────┐
                 ▼                                  ▼                                  ▼
           X-Ray Service                      CT Service                         MRI Service
         (xray_service.py)                 (ct_service.py)                    (mri_service.py)
                 │                                  │                                  │
           X-Ray Router                     CT Anatomy Router                Brain Tumor Screener
         (EfficientNet-B0)                  (EfficientNet-B0)                    (5-Layer CNN)
          ┌──────┴──────┐                    ┌──────┴──────┐                    ┌──────┴──────┐
          ▼             ▼                    ▼             ▼                    ▼             ▼
        CHEST         MURA                 CHEST         BRAIN                TUMOR        NO TUMOR
      Pneumonia     Abnormal             COVID-19     Hemorrhage             Detected         │
      Ensemble    (EffNet-B3)           (EffNet-B0)  (ResNeXt-101)              │             ▼
     (V2S+B3+B7)        │                    │             │                 Bypassed      Reflex
          │             │                    │             │                              Dementia
          └──────┬──────┘                    └──────┬──────┘                            (EffNetV2-S)
                 ▼                                  ▼                                         │
          Grad-CAM Heatmap                    Multi-Layer CAM                           Multi-Layer CAM
```

**How a request flows**

1. The frontend uploads the scan to `POST /predict/{xray|ct|mri}`.
2. The route validates the file, converts it to a PIL image and calls a thread-safe, lazily-loaded singleton service.
3. The service routes the image (or honours an explicit `subtype` override), runs the specialist, and builds the explainability overlay.
4. A normalized `PredictionResponse` (prediction, probabilities, confidence, threshold, base64 original and Grad-CAM images, warnings, disclaimer) goes back to the UI.
5. The UI renders results and can request `POST /report/pdf` or ask the assistant about the scan.

---

## 🗂️ Repository Structure

```text
AI_radiologist/
├── backend/                       # Unified FastAPI service
│   ├── app/
│   │   ├── main.py                # App factory, CORS, routers, /predict/{modality}
│   │   ├── core/                  # config.py (settings, device), errors.py
│   │   ├── api/routes/            # health, modalities, xray, ct, mri, report, assistant
│   │   ├── services/              # xray_service, ct_service, mri_service, pdf_service, assistant_service
│   │   ├── schemas/               # Pydantic models (prediction, report, assistant)
│   │   └── utils/                 # file_validation.py, image_utils.py
│   ├── tests/                     # Unit, mocked-adapter, PDF, assistant and real-inference smoke tests
│   ├── requirements.txt
│   └── .env.example
│
├── frontend/                      # React 19 + Vite 8 + Tailwind 4 + Three.js
│   ├── src/
│   │   ├── pages/                 # Home, ScanSelection, Upload, Results
│   │   ├── components/
│   │   │   ├── three/             # 3D viewers + hologram shaders (brain, lung, skeleton, scenes)
│   │   │   ├── results/           # ResultCard, ScanViewer, ProbabilityBars, ModelDetails, Disclaimer
│   │   │   ├── assistant/         # AIAssistantWidget (chat)
│   │   │   ├── upload/ layout/ analysis/ spline/
│   │   ├── hooks/useAnalysis.js   # Step state machine: home → select → upload → results
│   │   └── services/api.js        # Backend client (VITE_API_BASE_URL)
│   └── public/                    # Pre-rendered rotation frames (brain, lung, skeleton)
│
├── router/                        # X-ray anatomy router (EfficientNet-B0): model + training script + weights
├── Pneumonia_Detection/           # Chest X-ray pneumonia: training, ensemble pipeline, outputs
├── Foreign_Object_Detection/      # MURA musculoskeletal abnormality + Grad-CAM
├── CT_Router/                     # CT router + chest expert + brain (RSNA) expert + Tkinter GUI
├── MRI_Router/                    # Tumor screener + dementia staging cascade + Tkinter GUI
│   ├── brain-_tumor_detection/
│   └── dementia_mri_project/
│
├── pipeline.py                    # X-ray router → specialist → Grad-CAM orchestration (also a CLI)
├── requirements.txt               # Core ML dependencies
└── .gitattributes                 # Git LFS rules for model weights
```

---

## 🚀 Getting Started

### Prerequisites

| Tool | Version | Notes |
|---|---|---|
| Python | 3.10+ | |
| Node.js | 18+ | For the frontend |
| Git + **Git LFS** | latest | **Required**: model weights (`*.pth`, `*.pt`, `*.h5`) are stored in LFS |
| GPU (optional) | CUDA | The backend runs on CPU; set `DEVICE=cuda` to force GPU |

### 1. Clone and pull the model weights

```bash
git lfs install
git clone https://github.com/Srishank-Padam/AI_radiologist.git
cd AI_radiologist
git lfs pull          # without this, weight files are tiny pointer stubs and inference fails
```

### 2. Backend

```bash
# (recommended) create a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
pip install -r backend/requirements.txt
pip install timm                    # used by the CT experts

cp backend/.env.example backend/.env   # optional; edit as needed (see Configuration)

python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

Interactive API docs: <http://127.0.0.1:8000/docs>

> Run uvicorn from the **repository root**: the services add the root to `sys.path` to import `pipeline.py`, `CT_Router`, and `MRI_Router`.
> Models load lazily on the first request to each modality, so the first call is slower.

### 3. Frontend

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open <http://localhost:5173>. The frontend reads the API address from `frontend/.env`:

```env
VITE_API_BASE_URL=http://127.0.0.1:8000
```

Other scripts: `npm run build` (production bundle) · `npm run preview` · `npm run lint` (oxlint).

---

## 🖥️ Using the Web App

1. **Home**: overview with the 3D hero scene.
2. **Select modality**: X-ray, CT or MRI (each with its own 3D scene).
3. **Upload**: drag & drop a scan or pick a built-in sample preset. Accepted: PNG, JPG/JPEG, BMP, WebP, TIFF, and DICOM (`.dcm`) for CT. Max **50 MB** by default.
4. **Results**:
   - predicted class, confidence and decision threshold
   - per-class probability bars
   - original vs. Grad-CAM (side-by-side or overlay with opacity slider)
   - model details, routing decision and any warnings
   - **Export PDF report** and **JSON** download
5. **AI assistant**: a floating chat widget that explains the current result in everyday language.

The last analysis is kept in `sessionStorage`, so a page refresh doesn't lose your result.

---

## 🧪 Running Modules Standalone

Every model family can be used without the web stack.

<details>
<summary><b>X-ray: router + specialist + Grad-CAM (<code>pipeline.py</code>)</b></summary>

`pipeline.py` at the repo root runs the full X-ray flow (router → Pneumonia ensemble or MURA → Grad-CAM → combined report image). Outputs go to `pipeline_outputs/` (git-ignored). See the header of the file for CLI options.

Individual pieces:

```bash
python Pneumonia_Detection/test_pneumonia.py        # inference + evaluation + Grad-CAM
python Foreign_Object_Detection/test.py              # MURA inference
python Foreign_Object_Detection/MURA_EfficientNetB3_GradCAM.py
python router/train_router.py                        # retrain the X-ray router
python Pneumonia_Detection/train_pneumonia.py        # retrain a pneumonia model
```
</details>

<details>
<summary><b>CT: router + chest/brain experts (<code>CT_Router/</code>)</b></summary>

```bash
cd CT_Router
python gui_predict.py                                  # Tkinter dark-theme GUI
python predict.py --cli --image test_brain.png         # CLI, multi-layer Grad-CAM
python predict.py --cli --image test_chest.png
python predict.py --cli --image test_brain.png --single-layer   # single-layer CAM
python predict.py --cli --image test_brain.png --no-gradcam     # fastest
```

Each run writes `prediction.json`, a fused Grad-CAM overlay and a layer-by-layer grid under `predictions/<scan>_<hash>/`. Samples: `test_brain.png`, `test_chest.png`, `samples/user_brain_lesion.png`.
</details>

<details>
<summary><b>MRI: tumor → dementia cascade (<code>MRI_Router/</code>)</b></summary>

```bash
cd MRI_Router
python predict.py                                     # GUI
python predict.py --cli --image "with dementia.jpeg"  # CLI cascade
```

Dementia pipeline (audit → leakage-free grouped split → train → single-shot test evaluation → calibration → uncertainty → Grad-CAM → report):

```bash
cd MRI_Router/dementia_mri_project
python -m src.run_pipeline --stage audit split
python -m src.run_pipeline --stage train evaluate gradcam report package
```

The training refuses to start without a passed leakage check, and the test set is evaluated only once per checkpoint.

Brain-tumor model (original Keras project, includes a Streamlit dashboard):

```bash
cd MRI_Router/brain-_tumor_detection
streamlit run app.py
python predict.py --image "yes/Y1.jpg" --gradcam
python train.py --epochs 25 --batch-size 32
```
</details>

---

## ⚙️ Configuration

**Backend**: environment variables (`backend/.env`):

| Variable | Default | Description |
|---|---|---|
| `HOST` / `PORT` | `127.0.0.1` / `8000` | Server bind address |
| `DEVICE` | auto (`cuda` if available, else `cpu`) | Force `cpu` or `cuda` |
| `CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000` | Comma-separated allowed origins |
| `MAX_UPLOAD_SIZE_MB` | `50` | Upload size cap |
| `GEMINI_API_KEY` | *(empty)* | Optional. Enables Gemini-powered assistant replies |
| `GEMINI_MODEL` | `gemini-1.5-flash` | Gemini model used by the assistant |

**Frontend**: `frontend/.env`:

| Variable | Default | Description |
|---|---|---|
| `VITE_API_BASE_URL` | `http://127.0.0.1:8000` | Backend base URL |

> Never commit a real `GEMINI_API_KEY`. Keep it in your local `.env`.

---

## ✅ Testing

```bash
# Unit + mocked-adapter + PDF + assistant tests (no model weights needed for the mocked ones)
python backend/tests/run_tests.py

# Real-inference smoke tests on repository sample scans (needs LFS weights)
python backend/tests/run_tests.py --smoke
```

Coverage includes health / capability endpoints, upload validation (bad extension, empty file, corrupted image, unsupported modality), mocked X-ray / CT / MRI adapters, PDF generation (with and without Grad-CAM) and the assistant. Sample generated reports are stored in `backend/tests/generated_reports/`.

`pytest` also works, since the tests are plain functions.

---

## 📜 Disclaimer

*This application is developed strictly for research, educational and benchmarking purposes. It does not provide a medical diagnosis and must not replace evaluation by a licensed healthcare professional. Do not use it to make clinical decisions.*
