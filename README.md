# OcuScan | Clinical AI Diagnostic Workstation

[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?logo=fastapi)](https://fastapi.tiangolo.com/)
[![PyTorch](https://img.shields.io/badge/AI-PyTorch%20%7C%20EfficientNet--B4-EE4C2C?logo=pytorch)](https://pytorch.org/)
[![React](https://img.shields.io/badge/Frontend-React%2019-61DAFB?logo=react)](https://react.dev/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![Compliance](https://img.shields.io/badge/Clinical-ETDRS%20%7C%20KWB%20%7C%20ISNT-10B981)](#clinical-references)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**OcuScan** is an AI-powered ophthalmic and systemic clinical screening workstation. By analyzing bilateral non-mydriatic fundus images alongside patient electronic health records (EHR), OcuScan screens for **5 major ocular and systemic pathologies in under 60 seconds**.

---

## Key Capabilities & Disease Coverage

| Condition | Diagnostic Standard | Key Quantified Biomarkers |
| :--- | :--- | :--- |
| **Diabetic Retinopathy (DR)** | ETDRS 5-Stage Scale (Grades 0–4) | Microaneurysms, Hemorrhages, Hard Exudates, Cotton Wool Spots |
| **Glaucoma Suspect** | Optic Nerve Head Morphometry | Cup-to-Disc Ratio (CDR), Vertical CDR, Quadrant ISNT Rule Compliance |
| **Hypertensive Retinopathy** | Keith-Wagener-Barker (KWB I–IV) | Arteriole-to-Venule Ratio (AVR), Arteriolar Attenuation, AV Nicking |
| **Cardiovascular Risk** | EfficientNet-B4 Neural Fusion | 10-Year Microvascular CVD Stress Index (**AUC: 0.907**) |
| **Chronic Kidney Disease** | Retinal Microangiopathy | Microvascular Rarefaction & Structural Complexity (**AUC: 0.865**) |

---

## Architectural Highlights

- **Multimodal Neural Fusion**: Fuses bilateral (OD + OS) retinal feature embeddings with tabular clinical covariates (age, sex, systolic/diastolic blood pressure, BMI, diabetes, and smoking status).
- **Vascular Morphometrics Suite**:
  - **Minkowski-Bouligand Fractal Dimension ($D_f$)**: Quantifies retinal vascular branching complexity via box-counting algorithm.
  - **Arc-to-Chord Vessel Tortuosity**: Measures vascular elongation and hydrostatic hemodynamic stress.
  - **Bifurcation Geometry**: Verifies biofluidic compliance according to Murray’s minimum work law ($d_0^3 = d_1^3 + d_2^3$).
- **Interactive Multi-Layer Clinical Viewer**: Allows clinicians to inspect segmented vessels, optic disc/cup contours, segmented lesions, and task-specific **GradCAM** attention maps.
- **One-Click Clinical Dossier Export**: Formatted printable PDF diagnostic report complete with patient demographics, biomarker matrix, and physician sign-off block.

---

## Project Structure

```
ocuscan/
├── docker-compose.yml                # Multi-container orchestration (Backend + Frontend)
├── run_all.bat                       # Windows one-click launcher (local dev)
├── backend/
│   ├── Dockerfile                    # Python 3.11 + PyTorch CPU + FastAPI image
│   ├── requirements.txt              # Python dependencies
│   ├── api/
│   │   └── main.py                   # FastAPI server & pipeline orchestrator
│   ├── database/
│   │   └── db.py                     # SQLite clinical history & auto-seeding
│   ├── diagnosis/
│   │   ├── dr_grader.py              # ETDRS Diabetic Retinopathy grader
│   │   ├── glaucoma_assessor.py      # CDR & ISNT glaucoma evaluator
│   │   └── hypertensive_grader.py    # Keith-Wagener-Barker hypertension grader
│   ├── model/
│   │   ├── model_config.json         # EfficientNet-B4 metadata & AUC benchmarks
│   │   └── ocuscan_best.pth          # PyTorch trained model weights
│   ├── morphometrics/
│   │   ├── bifurcation.py            # Branching geometry & Murray's Law
│   │   ├── fractal_analysis.py       # Box-counting fractal dimension
│   │   └── tortuosity.py             # Arc-to-chord curvature index
│   ├── segmentation/
│   │   ├── lesion_detector.py        # Microaneurysms, HEs, Exudates, CWS
│   │   ├── optic_disc_segmentor.py   # Cup & disc segmentation (CDR)
│   │   ├── preprocessing.py          # FOV circular masking & CLAHE enhancement
│   │   └── vessel_segmentor.py       # Attention U-Net / Frangi vessel filter
│   └── utils/
│       ├── image_validator.py        # Pre-screening quality & contrast validator
│       └── predictor.py              # Multimodal inference & GradCAM generator
└── frontend/
    └── ocuscan-app/                  # React 19 Clinical Workstation Dashboard
        ├── Dockerfile                # Multi-stage Node 20 build + Nginx server
        ├── nginx.conf                # Nginx reverse proxy & SPA routing config
        ├── public/samples/           # Pitch demo retinal fundus cases
        └── src/
            ├── components/           # ClinicalNavbar & UI components
            ├── services/             # Backend API client
            └── pages/                # Landing, Capture, Analysing, Results, History
```

---

## Getting Started (For Teammates)

### 1. Clone the Repository

Open a terminal (PowerShell, Command Prompt, or Mac/Linux Terminal) and run:

```bash
git clone https://github.com/KishoreKalkin7/ocuscan.git
cd ocuscan
```

---

### Option A: Run with Docker (Recommended — No Python/Node Setup Needed)

This project includes a complete Docker setup (`docker-compose.yml`, `backend/Dockerfile`, and `frontend/ocuscan-app/Dockerfile`). Using Docker is the easiest way to run OcuScan because it automatically installs Python, PyTorch, OpenCV, Node.js, and Nginx inside isolated containers so everything works identically on any laptop.

#### Step 1: Install & Start Docker Desktop
1. Download and install **Docker Desktop** from [docker.com/products/docker-desktop](https://www.docker.com/products/docker-desktop/).
2. Open **Docker Desktop** and wait until the bottom-left status indicator says **Engine running** (green).
   - *Windows note:* If Docker asks you to enable WSL 2, follow its prompt and restart your PC if requested.

#### Step 2: Build & Run the Containers
From the root `ocuscan/` folder, run:

```bash
docker compose up --build
```

> **Note:** The first build takes a few minutes because it downloads the base images, PyTorch (CPU), and npm packages. Subsequent starts will be much faster.
>
> To run in the background instead of keeping the terminal occupied, add `-d`:
> ```bash
> docker compose up -d --build
> ```

#### Step 3: Open the App
Once both containers are running:
- **Frontend (OcuScan Workstation):** `http://localhost:3000`
- **Backend API & Swagger Docs:** `http://127.0.0.1:8000/docs`

> **How Docker connects everything:**
> - The `backend` container runs FastAPI on port `8000` and saves the SQLite database to `./backend/database/ocuscan.db` via a mounted volume (so your patient history persists even if you restart the container).
> - The `frontend` container builds the React app and serves it via Nginx on port `3000`, automatically proxying `/api/`, `/predict`, and `/validate-image` requests to the backend container.

#### Useful Docker Commands
- **Stop the app:** Press `Ctrl + C` (or run `docker compose down` if running in background with `-d`).
- **Start again later (without rebuilding):** `docker compose up`
- **Rebuild after pulling new code from GitHub:** `docker compose up --build`
- **View live logs (when running with `-d`):** `docker compose logs -f`

---

### Option B: Run Locally Without Docker (Manual Setup)

If you prefer running Python and Node.js directly on your machine:

**Prerequisites:**
- **Python 3.11+**
- **Node.js 18+ / 20+**

#### 1. First-Time Backend Setup (FastAPI)
```bash
cd backend

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# On Windows (CMD):
venv\Scripts\activate.bat
# On macOS / Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Start API server
uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```
Backend will be live at `http://127.0.0.1:8000` (Swagger docs at `http://127.0.0.1:8000/docs`).

#### 2. First-Time Frontend Setup (React)
Open a second terminal:
```bash
cd frontend/ocuscan-app
npm install
npm start
```
Frontend will be live at `http://localhost:3000`.

#### Windows One-Click Launch (After First-Time Setup)
Once `backend/venv` and `frontend/ocuscan-app/node_modules` are installed, Windows users can simply double-click `run_all.bat` in the project root to start both servers at once.

---

## Running the Tests

```bash
# Backend (from backend/)
pip install pytest httpx
pytest -q tests

# Frontend (from frontend/ocuscan-app/)
CI=true npm test
```

The backend tests use the bundled sample images. The "DR" samples are the healthy photo with lesions painted on, so the difference between the two pairs gives exact lesion positions for checking the detector.

## Clinical Logic Notes

- **DR grading** follows the International Clinical DR (ICDR) scale from detected lesion types. Proliferative DR, venous beading, IRMA and macular oedema are not detected, so the tool never reports grade 4, and severe NPDR uses a single-photo approximation of the 4-2-1 rule.
- **Glaucoma** output is limited to "glaucoma suspect" screening from the measured vertical cup-to-disc ratio. If the optic disc cannot be measured, the result is "Not assessable", not "Normal".
- **ICD-10 codes** are suggestions. Diabetic retinopathy codes (E10/E11.3x) are only given when the patient is recorded as diabetic and the diabetes type is known.
- **No confidence percentages** are shown for the rule-based grades: none of them comes from a calibrated model.
- Lesion, optic disc and image-quality checks are classical image processing. They should be replaced by trained, validated models before any clinical use.

---

## Pitch Presentation Shortcuts

The application includes built-in quick presets designed for live medical presentations:
- **Instant Pitch Demo Button**: Located on the landing page and navigation bar; preloads verified bilateral scans and EHR data.
- **Interactive Layer Inspection**: Toggle between raw scan, vessel segmentation, optic disc contour, multi-lesion highlights, and GradCAM attention heatmaps.
- **One-Click Medical Dossier Export**: Generate and print an official clinical A4 screening report with ICD-10 diagnostic coding.

---

## Clinical References
- *Early Treatment Diabetic Retinopathy Study (ETDRS) Report No. 10.* Ophthalmology. 1991.
- *Keith NM, Wagener HP, Barker NW. Some different types of essential hypertension: their course and prognosis.* Am J Med Sci. 1939.
- *Jonas JB, et al. Optic disc and neuroretinal rim in glaucoma.* Br J Ophthalmol. 1988.
- *Knudtson MD, et al. Revised formulas for summarizing retinal vessel diameters.* Curr Eye Res. 2003.
