# OcuScan | Retinal AI Screening Research Prototype

> **Research use only.** OcuScan is a student research prototype, not a medical device. It is not cleared or approved by the FDA or any other regulator, has not been clinically validated, and must not be used for diagnosis or treatment decisions.

[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?logo=fastapi)](https://fastapi.tiangolo.com/)
[![PyTorch](https://img.shields.io/badge/AI-PyTorch%20%7C%20EfficientNet--B4-EE4C2C?logo=pytorch)](https://pytorch.org/)
[![React](https://img.shields.io/badge/Frontend-React%2019-61DAFB?logo=react)](https://react.dev/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![Status](https://img.shields.io/badge/Status-Research%20prototype-F59E0B)](#clinical-logic-notes)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**OcuScan** analyses colour fundus photos of both eyes (PNG or JPEG; DICOM is not supported), together with a few patient details, and produces research screening outputs for diabetic retinopathy, glaucoma suspect, hypertensive retinopathy signs and cardio-renal risk factors.

---

## Key Capabilities & Disease Coverage

| Condition | Diagnostic Standard | Key Quantified Biomarkers |
| :--- | :--- | :--- |
| **Diabetic Retinopathy (DR)** | International Clinical DR scale (ICDR, grades 0–3 detectable) | Microaneurysms, Hemorrhages, Hard Exudates, Cotton Wool Spots |
| **Glaucoma Suspect** | Optic Nerve Head Morphometry | Cup-to-Disc Ratio (CDR), Vertical CDR, Quadrant ISNT Rule Compliance |
| **Hypertensive Retinopathy** | Partial Keith-Wagener-Barker signs | Measured artery/vein ratio (AVR), haemorrhage/exudate pattern; AV nicking and papilloedema not assessed |
| **Cardiovascular Risk** | Rule-based risk-factor burden + dual-eye network research output | Recorded risk factors (age, sex, BP, diabetes, smoking, family history, BMI, retinopathy); network output is uncalibrated |
| **Chronic Kidney Disease** | Rule-based risk-factor burden + dual-eye network research output | Recorded risk factors (age, BP, diabetes, smoking, BMI, retinopathy); network output is uncalibrated |

---

## Architectural Highlights

- **Dual-Eye Neural Network**: EfficientNet-B4 encoder shared by both eyes (OD + OS), fused with **age and sex only** (the network's metadata branch has two inputs). Blood pressure, BMI, diabetes, smoking and family history are *not* network inputs; they feed the separate, rule-based risk-factor burden index.
- **Vascular Morphometrics Suite**:
  - **Minkowski-Bouligand Fractal Dimension ($D_f$)**: Quantifies retinal vascular branching complexity via box-counting algorithm.
  - **Arc-to-Chord Vessel Tortuosity**: Measures vascular elongation and hydrostatic hemodynamic stress.
  - **Bifurcation Geometry**: Verifies biofluidic compliance according to Murray’s minimum work law ($d_0^3 = d_1^3 + d_2^3$).
- **Interactive Multi-Layer Clinical Viewer**: Allows clinicians to inspect segmented vessels, optic disc/cup contours, segmented lesions, and **GradCAM** heatmaps for the heart and kidney outputs of each eye (computed with the patient's real other eye, age and sex).
- **Printable report**: print or save as PDF from the browser, with the research-use statement on every page.

---

## Project Structure

```
ocuscan/
├── docker-compose.yml                # Multi-container orchestration (Backend + Frontend)
├── run_all.bat                       # Windows one-click launcher (local dev)
├── backend/
│   ├── Dockerfile                    # Python 3.13 + PyTorch CPU + FastAPI image
│   ├── requirements.txt              # Pinned Python dependencies
│   ├── requirements-dev.txt          # + pytest, httpx
│   ├── api/
│   │   ├── main.py                   # FastAPI server & pipeline orchestrator
│   │   └── jobs.py                   # Scan worker pool, queue & progress
│   ├── database/
│   │   ├── db.py                     # SQLite report history (demo records flagged)
│   │   └── demo_images.json          # Hashes of the bundled sample photos
│   ├── diagnosis/
│   │   ├── dr_grader.py              # ICDR diabetic retinopathy grader
│   │   ├── glaucoma_assessor.py      # CDR & ISNT glaucoma evaluator
│   │   └── hypertensive_grader.py    # Keith-Wagener-Barker hypertension grader
│   ├── model/
│   │   ├── model_config.json         # Training input size, preprocessing, reported (unverified) AUCs
│   │   ├── ocuscan_best.pth          # Dual-eye network weights
│   │   ├── vessel_unet.pth           # Vessel U-Net, trained on FIVES
│   │   └── disc_cup_unet.pth         # Optic disc/cup U-Net, trained on PAPILA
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
        ├── public/samples/           # Demo fundus photos (scans of these are saved as demo records)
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

The model weights (`backend/model/*.pth`, about 95 MB) are currently plain git files. Moving them to [Git LFS](https://git-lfs.com) is recommended; see "Model weights and Git LFS" below. Once they are in LFS, a clone needs `git lfs pull`, and the backend refuses to start with a clear message if it finds LFS pointer files instead of weights.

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
- **Python 3.12 or 3.13** (the pinned packages need 3.12+)
- **Node.js 20+**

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

# Install the pinned dependencies (the extra index gives a smaller CPU-only PyTorch)
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

# Start API server
uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```
Backend will be live at `http://127.0.0.1:8000` (Swagger docs at `http://127.0.0.1:8000/docs`).

#### 2. First-Time Frontend Setup (React)
Open a second terminal:
```bash
cd frontend/ocuscan-app
npm ci      # installs the exact versions in package-lock.json
npm start
```
Frontend will be live at `http://localhost:3000`.

#### Windows One-Click Launch (After First-Time Setup)
Once `backend/venv` and `frontend/ocuscan-app/node_modules` are installed, Windows users can simply double-click `run_all.bat` in the project root to start both servers at once.

---

## Running the Tests

```bash
# Backend (from backend/)
pip install -r requirements-dev.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m pytest -q tests

# Frontend (from frontend/ocuscan-app/)
CI=true npm test
```

GitHub Actions (`.github/workflows/ci.yml`) runs both test suites and the frontend build on every push and pull request.

### Model weights and Git LFS

To store the weights with Git LFS (Git for Windows includes it), run once from the repository root and push:

```bash
git lfs install
git lfs track "*.pth"
git rm --cached backend/model/*.pth
git add .gitattributes backend/model/*.pth
git commit -m "Store model weights with Git LFS"
git push
```

This keeps new versions of the weights out of normal git history. The 79 MB file already in past commits stays there unless the history is rewritten (`git lfs migrate import --include="*.pth" --everything`, which needs a force-push and every collaborator to re-clone).

The backend tests use the bundled sample images. The "DR" samples are the healthy photo with lesions painted on, so the difference between the two pairs gives exact lesion positions for checking the detector.

## Clinical Logic Notes

- **DR grading** follows the International Clinical DR (ICDR) scale from detected lesion types. Proliferative DR, venous beading, IRMA and macular oedema are not detected, so the tool never reports grade 4, and severe NPDR uses a single-photo approximation of the 4-2-1 rule.
- **Glaucoma** output is limited to "glaucoma suspect" screening from the measured vertical cup-to-disc ratio. If the optic disc cannot be measured, the result is "Not assessable", not "Normal".
- **ICD-10 codes** are suggestions. Diabetic retinopathy codes (E10/E11.3x) are only given when the patient is recorded as diabetic and the diabetes type is known.
- **No confidence percentages** are shown for the rule-based grades: none of them comes from a calibrated model.
- Lesion, optic disc and image-quality checks are classical image processing. They should be replaced by trained, validated models before any clinical use.
- **Systemic risk** has two separate parts. The displayed 0-100 score is a *risk-factor burden index*: a transparent, rule-based count of recorded risk factors, with each factor listed. It is not a 10-year risk. The neural network's raw output is shown next to it as an uncalibrated research output and does not affect triage.
- **Model metrics are unverified.** The AUCs in `model_config.json` (heart 0.907, kidney 0.865) came with the weights; the training data, label definitions and evaluation split are not in this repo. Measure them on your own labelled data with `python tools/evaluate_model.py labels.csv` (see the script's header for the CSV format).
- The network runs at its training resolution (256 px, read from `model_config.json`).

- **Both eyes are analysed.** Each eye gets its own segmentation, lesion count, disc measurement, artery/vein ratio and grades (`per_eye` in the API response). The patient-level result follows the worse eye, as the ICDR scale specifies, and ICD-10 codes carry the eye digit (1 right, 2 left, 3 both). The report warns if a photo looks like the other eye (optic disc on the wrong side) or if the same eye was uploaded twice.
- **Artery-to-vein ratio (AVR)** is measured, not estimated from tortuosity. Vessels are sampled where they cross circles 0.5-1 disc diameters from the disc edge ("zone B"). Each vessel's width is read from the photo's brightness profile, arteries and veins are told apart by colour and width, and the revised Knudtson formulas give CRAE, CRVE and AVR. It is classical and unvalidated, so it reports how many vessels it used and withholds the ratio when there are too few. Papilloedema and AV nicking are not detected, and the report says so.
- **Units.** Sizes are given in micrometres or millimetres using the camera's field of view (default 45°, about 288 µm of retina per degree). Set `OCUSCAN_CAMERA_FOV_DEG` if your camera differs (e.g. 30 for a 30° camera). This scale is approximate (±10-15%, depending on the eye's refraction).
- **No hidden defaults.** A value that could not be measured is reported as "Not measurable", and the reason appears in the report's warnings.

## Trained Segmentation Models

Trained weights for vessels and for the optic disc and cup ship in `backend/model/`, and the app uses them automatically. If they are removed, it falls back to the classical methods (Frangi filter for vessels, image processing for the disc and cup). `/health` and every report say which method ran.

| File | Trained with | Data | Licence |
| :--- | :--- | :--- | :--- |
| `vessel_unet.pth` + `.json` | `tools/train_vessel_unet.py` | [FIVES](https://doi.org/10.1038/s41597-022-01564-3): 800 photos with vessel masks | CC BY 4.0 |
| `disc_cup_unet.pth` + `.json` | `tools/train_disc_cup.py` | [PAPILA](https://doi.org/10.1038/s41597-022-01388-1): 488 photos with disc/cup contours from two experts | GPL-3.0+ (check before commercial use) |

### Held-out test results

These scores are on photos the models never saw, measured through the same code the app uses.

**Vessels.** Tested on the 200 FIVES test photos.

| Measure | Frangi (old) | Trained U-Net |
| :--- | :--- | :--- |
| Dice | 0.29 | **0.82** |
| Sensitivity | 0.18 | **0.80** |
| Specificity | 0.995 | 0.984 |
| AUC | 0.84 | **0.98** |

**Optic disc and cup.** Tested on 98 PAPILA photos from 49 patients; no patient appears in both the training and test sets.

| Measure | Classical (old) | Trained U-Net |
| :--- | :--- | :--- |
| Disc found | 72% | **95%** |
| Disc Dice | 0.75 | **0.94** |
| Cup Dice | 0.40 | **0.75** |
| Vertical cup/disc ratio error vs expert | 0.256 | **0.065** (the two experts differ by 0.037) |

**Glaucoma screen.** Tested on the same 98 photos against the clinical diagnosis.

| Measure | Classical (old) | Trained U-Net |
| :--- | :--- | :--- |
| AUC | 0.53 | **0.85** (expert outlines reach 0.91) |
| Sensitivity at the refer threshold | 0.47 | **0.68** |
| Specificity at the refer threshold | 0.64 | **0.93** |

The refer thresholds for the trained model (VCDR 0.50 refer, 0.45 borderline) were chosen on training patients only and are stored in `disc_cup_unet.json`. PAPILA is a single-centre Spanish dataset of 30° disc-centred photos, so these numbers may not carry over to other cameras or populations.

The artery/vein ratio has **not** been validated against graded data. The RAV dataset could do this, but its licence is non-commercial. Reports mark the ratio as "limited" quality.

### Retraining

```bash
cd backend
python tools/train_vessel_unet.py --fives /path/to/FIVES --iters 3000
python tools/train_disc_cup.py --papila /path/to/PAPILA --iters 1500
python -m tools.evaluate_glaucoma_papila --papila /path/to/PAPILA
```

Each script tests on the dataset's held-out split and compares against the classical method. The scores are saved in the `.json` file beside the weights. On a CPU, expect 20-40 minutes per model; a Kaggle GPU notebook takes a few minutes.

---

## Interface

- **Type:** Optician Sans (drawn from optician eye charts) for headings and Atkinson Hyperlegible Next (designed for low-vision readers) for text. Both are bundled with the app, so it makes no font requests to Google.
- **Retinal viewer:** the home page and the report share one viewer. Choose a layer on the filter wheel (lesions, vessels, arteries and veins, optic disc, heatmaps), then move the lens across the photo, or switch to the whole image. On the report, each finding has a button that shows its evidence on the image.
- **Colour means status only:** green for pass, gold for monitor, red for refer.

## Heart and Kidney Risk

The report's heart and kidney results come from published, validated scores calculated from the patient form. They do not use the photos.

| Result | Method | Inputs | Output |
| :--- | :--- | :--- | :--- |
| Heart attack or stroke | WHO 2019 cardiovascular risk model (Kaptoge et al., *Lancet Global Health* 2019), recalibrated for South Asia | Age 40-80, sex, systolic BP, current smoking, and either BMI (non-laboratory model) or total cholesterol plus diabetes (laboratory model) | 10-year risk in %, in the WHO chart bands |
| Chronic kidney disease | SCORED questionnaire (Bang et al., *Arch Intern Med* 2007) | Age, sex, anaemia, high blood pressure, diabetes, heart attack or stroke, heart failure, leg circulation disease, protein in urine | Points out of 12; 4 or more means about a 1 in 5 chance of CKD and calls for an eGFR blood test |

- The WHO model is ported from the MIT-licensed R package WHORiskCalculator. It matches the WHO working group's Stata reference results to within 1e-9 on all 200 test cases (`tests/test_systemic_risk.py`).
- To use another region or country, set `OCUSCAN_WHO_REGION` (for example `western_europe`) or `OCUSCAN_WHO_COUNTRY` (ISO3 code, for example `IND`).
- Answers left as "not known" score zero in SCORED, as the questionnaire specifies. The report shows how high the score could go if they apply.
- The dual-eye neural network's heart and kidney outputs are still shown, labelled uncalibrated. They do not affect the result or triage until the network is validated on data with real heart and kidney outcomes.

### Training the photo-based heart and kidney models

`tools/train_systemic.py` trains and validates retinal models on data with real outcomes. For every target it fits a clinical-only model and a clinical-plus-retina model under the same patient-level cross-validation. It then reports both AUCs with 95% intervals, the AUC gain, calibration, and a permutation test of whether the photos add anything. The app loads a model from `backend/model/systemic/` only if it passed that test. None do yet, because no dataset with heart or kidney outcomes has been run.

```bash
cd backend
python -m tools.train_systemic --mbrset /path/to/mbrset --out runs/mbrset --save
python -m tools.train_systemic --manifest ukb.csv --targets incident_cvd,ckd \
    --clinical age,sex,smoking,systemic_hypertension,obesity --out runs/ukb --save
```

Copy the `model_<target>.joblib` files that pass into `backend/model/systemic/`.

| Dataset | What it has | Access |
| :--- | :--- | :--- |
| [mBRSET](https://physionet.org/content/mbrset/) | 5,164 handheld-camera photos of 1,291 people with diabetes, with self-reported heart attack (98), kidney disease (46), vascular disease and hypertension | Free. Needs a PhysioNet credentialed account, the CITI "Data or Specimens Only Research" course and the data use agreement |
| [UK Biobank](https://www.ukbiobank.ac.uk/) | Retinal photos of about 85,000 people with years of follow-up for heart attack, stroke and kidney disease | Application approved by UK Biobank. The student fee is £500 + VAT; the application must come from a student and their supervisor |

mBRSET is small for heart and kidney outcomes, so expect wide intervals; it is a first real test. UK Biobank is where published retinal heart-risk models were validated.

**First real run (China-Fundus-CIMT, all 2,903 patients, carotid wall thickening as the heart marker):** age and sex alone gave AUC 0.853. With the photos added it was 0.849, a gain of -0.004 (95% CI -0.007 to -0.001; permutation p = 0.395). The photos did not add to age and sex, so no photo model is shipped. Details are in `docs/validation/china_fundus_cimt.md`. No open dataset pairs fundus photos with kidney results; AI-READI (free, approval needed) has creatinine and urine albumin.

## Server Behaviour

- **Scans never block the server.** Each scan runs on a fixed pool of worker threads, so health checks, the History page and progress polls stay responsive while scans run. `OCUSCAN_SCAN_WORKERS` (default 2) scans run at once; up to `OCUSCAN_MAX_PENDING_SCANS` (default 16) can be queued or running, after which the server answers HTTP 503 "Server busy".
- **Real progress.** The app uses `POST /analyses`, which returns a job id, and polls `GET /analyses/{job_id}`. The response lists each step as the server reaches it (quality check, each eye's vessels/disc/lesions/measurements, risk model, report). `POST /predict` still exists and waits for the whole result.
- **Refresh-safe.** The images, form, running job and finished report are kept in the browser's IndexedDB, so a page refresh resumes where it was.

## Demo Data

- The **Demo case** button, the **sample photos** on the capture page and the **demo profiles** on the patient form all mark the scan as a demo. The server also recognises the bundled sample photos by their SHA-256 hash.
- Demo records are hidden on the History page and never counted in its statistics. Tick **Show demo records** to see them.
- The database starts empty. To add the three example records for a presentation, start the backend with `OCUSCAN_SEED_DEMO=1`; they are flagged as demo records too.

---

## Clinical References
- *Early Treatment Diabetic Retinopathy Study (ETDRS) Report No. 10.* Ophthalmology. 1991.
- *Keith NM, Wagener HP, Barker NW. Some different types of essential hypertension: their course and prognosis.* Am J Med Sci. 1939.
- *Jonas JB, et al. Optic disc and neuroretinal rim in glaucoma.* Br J Ophthalmol. 1988.
- *Knudtson MD, et al. Revised formulas for summarizing retinal vessel diameters.* Curr Eye Res. 2003.
