# CareLine — Neural OPD Triage, Role-Based Clinical Portal & Live Queue System (HC-01)

> **Hackathon Notice:** Built for **ZENITH ’26 (HC-01 — OPD Triage Assistant for an Overloaded Government Hospital)** using synthetic data only. Clinician-assisting decision-support prototype—not for clinical use.

## Key Capabilities & Evaluated Performance

- **Hybrid Multilingual Cross-Modal AI + Safety Rules (`FULL_CODE/triage_core/`):**
  - Encodes English, Hinglish, and Devanagari chief complaints using an offline Multilingual Transformer (`paraphrase-multilingual-MiniLM-L12-v2`) combined with `CrossModalTriageNet` + `HistGradientBoostingClassifier` + Section-8 physiological escalation rules.
  - Automatically repairs dirty vitals (`BP 0/0`, swapped `SBP/DBP`, Fahrenheit-in-Celsius `96°F → 35.6°C`) and flags cross-modal text-vs-physiology mismatches (`"pet mein gas"` hiding cardiac risk).
  - Temporal validation (`Aug 23 – Aug 29`): **Primary Score `0.8868`**, **Emergency Recall `93.95%` (`202/215`)**, **Normalised Safety `0.9048`**, **Department Accuracy `95.88%`**, **ABSTAIN Rate `3.42%`**, and **Emergency Wait Drop `-99.2%`** (`36.09 min → 0.29 min` across `30,327` arrivals).
- **CareLine 3-Role Web Portal (`FULL_CODE/app.py`):**
  - **Game-Style Intro Splash (`CareLine`)** → **3-Role Login Portal (`Doctor`, `Nurse`, `Patient`)**.
  - **Doctor Portal:** Strictly scoped to **only** patients allotted to or treated by the logged-in doctor, with vitals rectification (`evaluate.py` penalty execution), clinician overrides, and diagnostic review.
  - **Nurse Triage Station:** Full 9-section vertical OPD dashboard (real-time critical alerts with two-tone Ambulance Hi-Lo Siren, 2 First-Contact screening desks, priority waiting queue, 18 specialists across 13 departments, intake + history lookup, queue simulation, override & rectification logs).
  - **Patient Health Portal:** Strictly scoped to the logged-in patient's OPD token and **collapsed-by-default** accordions for **Lab Reports**, **Diagnostic Scans**, **X-Rays**, **ECGs**, and **Past Consultations**.
- **Live SQLite (WAL) + Multi-Sheet Excel Workbook (`FULL_CODE/triage_core/db.py`):**
  - Syncs 12 normalized tables live to `models/kavach_opd_database.xlsx`, viewable directly in-browser at `/excel`.

## Repository Structure

```text
├── README.md
├── .gitignore
├── submission/
│   └── H1_predictions.csv
└── FULL_CODE/
    ├── requirements.txt
    ├── Procfile
    ├── train.py
    ├── predict.py
    ├── app.py
    ├── triage_core/
    │   ├── __init__.py
    │   ├── rules.py
    │   ├── text_meds.py
    │   ├── neural.py
    │   ├── decision.py
    │   ├── queue_sim.py
    │   ├── pipeline.py
    │   └── db.py
    └── tests/
        └── test_careline.py
```

## How Evaluators Can Run the Code & Web Interface

### A. Quick UI Launch (Works Immediately After Cloning — No Training Data Required)

`FULL_CODE/app.py` automatically seeds a realistic demo hospital cohort and runs the Section-8 + clinical rules standalone fallback engine if pre-trained `models/` or `data/` folders are absent:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r FULL_CODE/requirements.txt

python FULL_CODE/app.py
```

Then open **`http://127.0.0.1:8000`** in any browser (and **`http://127.0.0.1:8000/excel`** for the live Excel workbook viewer).

**Demo Accounts in the UI** *(synthetic prototype records only; PIN: `careline`)*:
| Role | ID | Sample Account | What to Expect |
| :--- | :--- | :--- | :--- |
| **Doctor** | `DOC-03` / `DOC-16` | Dr. K. Reddy / Dr. B. Chatterjee | Strictly scoped to only patients treated/assigned to that doctor |
| **Nurse** | `NUR-01` | Nurse Ananya Menon | Full 9-section triage queue, intake, alerts & ambulance siren |
| **Patient** | `PAT-1001` / `PAT-1002` | Ramesh Sharma / Priya Nair | Own OPD token + collapsed Lab, Scan, X-Ray, ECG & History cards |

### B. Full Neural Training & `submission/H1_predictions.csv` Reproduction

Place the HC-01 dataset CSVs inside `data/` at the repository root, then run:

```bash
python FULL_CODE/train.py
python FULL_CODE/predict.py
python FULL_CODE/app.py
```

### C. Run Automated Tests

```bash
python -m unittest discover -s FULL_CODE/tests -v
```
