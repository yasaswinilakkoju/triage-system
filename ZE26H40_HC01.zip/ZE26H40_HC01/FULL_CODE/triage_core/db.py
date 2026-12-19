"""SQLite + Live Multi-Sheet Excel (.xlsx) Database Layer with Longitudinal Patient History."""
from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Iterator

import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
import pandas as pd


def get_db_path(repo_root: str) -> str:
    return os.environ.get("KAVACH_DB_PATH", os.path.join(repo_root, "models", "kavach_opd.db"))


def get_excel_path(repo_root: str) -> str:
    return os.environ.get("KAVACH_EXCEL_PATH", os.path.join(repo_root, "models", "kavach_opd_database.xlsx"))


@contextmanager
def get_conn(db_path: str) -> Iterator[sqlite3.Connection]:
    os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=15.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


HOSPITAL_DOCTORS_SEED = [
    ("DOC-01", "Dr. A. Verma", "OPD Triage Desk 1", "First-Contact Triage", 1, "On Duty"),
    ("DOC-02", "Dr. S. Rao", "OPD Triage Desk 2", "First-Contact Triage", 1, "On Duty"),
    ("DOC-03", "Dr. K. Reddy", "Emergency/Casualty", "Emergency Medicine", 1, "On Duty"),
    ("DOC-04", "Dr. N. Kulkarni", "Emergency/Casualty", "Trauma & Resuscitation", 1, "On Duty"),
    ("DOC-05", "Dr. M. Sharma", "General Medicine", "Internal Medicine", 1, "On Duty"),
    ("DOC-06", "Dr. P. Nair", "General Medicine", "Internal Medicine", 1, "On Duty"),
    ("DOC-07", "Dr. R. Iyer", "Paediatrics", "Paediatrics", 1, "On Duty"),
    ("DOC-08", "Dr. A. Deshmukh", "Obstetrics & Gynaecology", "OB-GYN", 1, "On Duty"),
    ("DOC-09", "Dr. V. Joshi", "General Surgery", "General Surgery", 1, "On Duty"),
    ("DOC-10", "Dr. S. Patel", "Orthopaedics", "Orthopaedics", 1, "On Duty"),
    ("DOC-11", "Dr. R. Menon", "ENT", "Otolaryngology", 1, "On Duty"),
    ("DOC-12", "Dr. D. Bose", "Ophthalmology", "Ophthalmology", 1, "On Duty"),
    ("DOC-13", "Dr. T. Kaur", "Dermatology", "Dermatology", 0, "On Leave"),
    ("DOC-14", "Dr. H. Gupta", "Psychiatry", "Psychiatry", 1, "On Duty"),
    ("DOC-15", "Dr. L. Krishnan", "Dental", "Dental Surgery", 1, "On Duty"),
    ("DOC-16", "Dr. B. Chatterjee", "Cardiology", "Cardiology", 1, "On Duty"),
    ("DOC-17", "Dr. F. Khan", "Pulmonology/Chest & TB", "Pulmonology", 1, "On Duty"),
    ("DOC-18", "Dr. G. Singh", "General Medicine", "Internal Medicine", 0, "Off-Duty"),
]

# Longitudinal multi-visit records for repeat patients
PATIENT_HISTORY_SEED = [
    ("PAT-1001", "2026-05-14", "2", "Emergency/Casualty", "RF_CHEST_PAIN_CARDIAC", "Unstable angina / Old MI (angioplasty 2023)", "CAD; T2DM; HTN", "aspirin 75; clopidogrel 75; atorvastatin 20; metformin 500 BD", "BP 168/98, HR 104, SpO2 95%"),
    ("PAT-1001", "2026-07-02", "3", "Cardiology", "", "Exertional dyspnoea & pedal oedema", "CAD; T2DM; HTN", "furosemide 40; telmisartan 40; aspirin 75", "BP 152/90, HR 92, SpO2 96%"),
    ("PAT-1001", "2026-08-11", "2", "Emergency/Casualty", "RF_HYPOGLYCAEMIA", "Insulin-induced sweating & giddiness", "CAD; T2DM; HTN", "insulin 20 units; Glucochand 500; Amlochand 5", "BP 140/84, HR 108, SpO2 97%"),
    ("PAT-1002", "2026-06-20", "3", "Obstetrics & Gynaecology", "", "Gestational hypertension (24 wks)", "pregnancy HTN; anaemia", "IFA tablets; labetalol 100", "BP 148/96, HR 94, SpO2 98%"),
    ("PAT-1002", "2026-08-05", "2", "Emergency/Casualty", "RF_ECLAMPSIA_SIGNS", "Severe headache & blurred vision (30 wks)", "pre-eclampsia risk; anaemia", "labetalol 100; calcium; IFA tablets", "BP 164/112, HR 102, SpO2 98%"),
    ("PAT-1003", "2026-04-10", "2", "Emergency/Casualty", "RF_SEIZURE", "Febrile convulsion episode", "febrile seizure history", "paracetamol", "Temp 39.6C, HR 148, SpO2 97%"),
    ("PAT-1003", "2026-07-19", "3", "Paediatrics", "", "Acute wheeze / reactive airway", "childhood wheeze; febrile seizure history", "salbutamol nebuliser", "HR 132, SpO2 94%"),
    ("PAT-1004", "2026-06-05", "3", "Pulmonology/Chest & TB", "", "COPD exacerbation", "COPD; chronic smoker", "tiotropium inhaler; budesonide inhaler", "HR 106, SpO2 91%"),
    ("PAT-1004", "2026-08-01", "2", "Emergency/Casualty", "RF_RESP_DISTRESS", "Acute bronchospasm & hypoxia", "COPD; chronic smoker", "salbutamol inhaler; budesonide inhaler", "HR 122, SpO2 88%"),
    ("PAT-1005", "2026-07-15", "2", "Emergency/Casualty", "RF_STROKE_SIGNS", "Transient ischemic attack (slurred speech)", "HTN; old TIA", "aspirin 75; amlodipine 5mg OD", "BP 174/100, HR 88, SpO2 98%"),
    ("PAT-1005", "2026-08-18", "4", "General Medicine", "", "Hypertension & stroke follow-up", "HTN; old TIA", "aspirin 75; amlodipine 5mg OD; atorvastatin 20", "BP 146/90, HR 82, SpO2 98%"),
]

NURSING_STAFF_SEED = [
    ("NUR-01", "Nurse Ananya Menon", "Triage Station A", "Senior Triage Nurse", 1, "On Duty"),
    ("NUR-02", "Nurse Rohit Verma", "Emergency & Resuscitation Bay", "Critical Care Nurse", 1, "On Duty"),
]

PATIENT_NAMES_MAP = {
    "PAT-1001": ("Ramesh Sharma", 64, "M"),
    "PAT-1002": ("Priya Nair", 27, "F"),
    "PAT-1003": ("Aarav Mehta", 5, "M"),
    "PAT-1004": ("Suresh Babu", 58, "M"),
    "PAT-1005": ("Lakshmi Devi", 61, "F"),
}

# Realistic diagnostic reports across LAB, SCAN, XRAY, ECG for patient & doctor views
PATIENT_DIAGNOSTIC_REPORTS_SEED = [
    # PAT-1001 (Cardiac + T2DM + HTN)
    ("REP-1001", "PAT-1001", "2026-08-11", "ECG", "12-Lead Resting ECG (Emergency)", "CRITICAL", "Dr. K. Reddy",
     "Sinus tachycardia (108 bpm) with 1.5mm ST-segment depression in V4-V6; T-wave inversion in leads I, aVL.",
     json.dumps({
         "heart_rate": "108 bpm", "rhythm": "Sinus Tachycardia", "pr_interval": "168 ms",
         "qrs_duration": "96 ms", "qtc": "462 ms (Borderline Prolonged)",
         "axis": "Left Axis Deviation (-15°)",
         "findings": ["ST depression 1.5mm in lateral precordial leads (V4-V6)", "T-wave inversion in I, aVL", "No acute ST elevation; advise serial Troponin-I"],
         "waveform_mode": "st_depression"
     })),
    ("REP-1002", "PAT-1001", "2026-08-11", "LAB", "Cardiac Biomarkers & Metabolic Panel", "CRITICAL", "Dr. K. Reddy",
     "Random Blood Glucose 54 mg/dL (Hypoglycaemia); Troponin-I elevated (0.18 ng/mL); HbA1c 8.4%.",
     json.dumps({
         "items": [
             {"test": "Troponin-I (High Sensitivity)", "value": "0.18", "unit": "ng/mL", "range": "< 0.04", "flag": "CRITICAL"},
             {"test": "Random Blood Glucose", "value": "54", "unit": "mg/dL", "range": "70 - 140", "flag": "CRITICAL"},
             {"test": "HbA1c", "value": "8.4", "unit": "%", "range": "4.0 - 5.6", "flag": "HIGH"},
             {"test": "LDL Cholesterol", "value": "138", "unit": "mg/dL", "range": "< 100", "flag": "HIGH"},
             {"test": "Serum Creatinine", "value": "1.2", "unit": "mg/dL", "range": "0.7 - 1.3", "flag": "NORMAL"},
             {"test": "Serum Potassium", "value": "4.3", "unit": "mEq/L", "range": "3.5 - 5.1", "flag": "NORMAL"}
         ]
     })),
    ("REP-1003", "PAT-1001", "2026-07-02", "SCAN", "2D Transthoracic Echocardiogram", "ABNORMAL", "Dr. B. Chatterjee",
     "Mild LV systolic dysfunction (LVEF 44%) with anterior wall hypokinesia; Grade II diastolic dysfunction.",
     json.dumps({
         "modality": "2D Echocardiography + Doppler", "lvef": "44% (Mildly Reduced)",
         "dimensions": "LVIDd 53 mm, IVSd 11 mm, LA 39 mm",
         "valves": "Mild Mitral Regurgitation; Trace TR (RVSP 34 mmHg)",
         "impression": "Regional wall motion abnormality in LAD territory consistent with prior ischaemic heart disease. No pericardial effusion."
     })),
    ("REP-1004", "PAT-1001", "2026-05-14", "XRAY", "Chest X-Ray (PA View)", "ABNORMAL", "Dr. K. Reddy",
     "Borderline cardiomegaly (CTR 0.54) with mild perihilar vascular congestion; no pneumothorax.",
     json.dumps({
         "view": "PA Erect", "ctr": "0.54 (Mild Cardiomegaly)",
         "lung_fields": "Mild bilateral perihilar congestion; no focal lobar consolidation.",
         "angles": "Both costophrenic angles sharp.",
         "bones": "Intact thoracic cage; sternotomy absent.",
         "xray_mode": "cardiomegaly"
     })),
    ("REP-1005", "PAT-1001", "2026-05-14", "LAB", "Complete Blood Count & Renal Function", "NORMAL", "Dr. B. Chatterjee",
     "Hb 13.4 g/dL, WBC 8,200/uL, Platelets 2.45 L/uL; electrolytes within reference limits.",
     json.dumps({
         "items": [
             {"test": "Haemoglobin", "value": "13.4", "unit": "g/dL", "range": "13.0 - 17.0", "flag": "NORMAL"},
             {"test": "Total WBC Count", "value": "8,200", "unit": "/uL", "range": "4,000 - 11,000", "flag": "NORMAL"},
             {"test": "Platelet Count", "value": "2.45", "unit": "Lakh/uL", "range": "1.5 - 4.5", "flag": "NORMAL"},
             {"test": "Serum Sodium", "value": "138", "unit": "mEq/L", "range": "136 - 145", "flag": "NORMAL"}
         ]
     })),

    # PAT-1002 (Pregnancy + Gestational HTN / Pre-eclampsia risk)
    ("REP-1006", "PAT-1002", "2026-08-05", "LAB", "Pre-Eclampsia & Anaemia Panel", "CRITICAL", "Dr. A. Deshmukh",
     "Urine Protein 2+ (Spot PCR 0.48); Haemoglobin 9.4 g/dL (Moderate Anaemia); Platelets 1.38 L/uL.",
     json.dumps({
         "items": [
             {"test": "Urine Dipstick Protein", "value": "2+ (100 mg/dL)", "unit": "", "range": "Negative", "flag": "CRITICAL"},
             {"test": "Haemoglobin", "value": "9.4", "unit": "g/dL", "range": "11.0 - 15.0", "flag": "LOW"},
             {"test": "Platelet Count", "value": "1.38", "unit": "Lakh/uL", "range": "1.5 - 4.5", "flag": "LOW"},
             {"test": "SGOT (AST)", "value": "48", "unit": "U/L", "range": "5 - 35", "flag": "HIGH"},
             {"test": "Serum Uric Acid", "value": "6.7", "unit": "mg/dL", "range": "2.4 - 6.0", "flag": "HIGH"}
         ]
     })),
    ("REP-1007", "PAT-1002", "2026-08-05", "SCAN", "Obstetric Ultrasound & Uterine Doppler (30 wks)", "ABNORMAL", "Dr. A. Deshmukh",
     "Single live intrauterine foetus (30w 2d); elevated uterine artery pulsatility index (PI 1.52).",
     json.dumps({
         "modality": "Obstetric USG + Colour Doppler", "efw": "1,410 g (18th centile)",
         "afi": "11.2 cm (Adequate)", "placenta": "Anterior upper segment, Grade II",
         "impression": "Normal interval growth; raised bilateral uterine artery PI warrants close BP & pre-eclampsia surveillance."
     })),
    ("REP-1008", "PAT-1002", "2026-06-20", "ECG", "Resting 12-Lead ECG (Antenatal Baseline)", "NORMAL", "Dr. A. Deshmukh",
     "Normal sinus rhythm (92 bpm); normal axis and no acute ST-T changes.",
     json.dumps({
         "heart_rate": "92 bpm", "rhythm": "Normal Sinus Rhythm", "pr_interval": "148 ms",
         "qrs_duration": "82 ms", "qtc": "418 ms (Normal)", "axis": "Normal Axis (+45°)",
         "findings": ["Normal sinus rhythm", "No ST elevation or depression", "No chamber enlargement"],
         "waveform_mode": "normal"
     })),
    ("REP-1009", "PAT-1002", "2026-06-20", "XRAY", "Prior Dental/Orthopaedic Shielded Screening Note (Chest X-Ray Deferred)", "NORMAL", "Dr. A. Deshmukh",
     "Chest radiograph deferred due to pregnancy; previous pre-conception CXR clear.",
     json.dumps({
         "view": "Pre-conception PA Chest Reference", "ctr": "0.46 (Normal)",
         "lung_fields": "Both lung fields clear; no active parenchymal lesion.",
         "angles": "Clear bilateral CP angles.",
         "bones": "Normal bony thorax.",
         "xray_mode": "clear"
     })),

    # PAT-1003 (Paediatric febrile seizure + wheeze)
    ("REP-1010", "PAT-1003", "2026-07-19", "XRAY", "Chest X-Ray (AP Paediatric View)", "ABNORMAL", "Dr. R. Iyer",
     "Mild bilateral hyperinflation with peribronchial cuffing; no focal consolidation.",
     json.dumps({
         "view": "AP Paediatric Chest", "ctr": "0.48 (Normal for age)",
         "lung_fields": "Bilateral mild hyperinflation with peribronchial thickening consistent with reactive airway disease.",
         "angles": "Costophrenic angles clear.", "bones": "Normal clavicles and ribs.", "xray_mode": "hyperinflation"
     })),
    ("REP-1011", "PAT-1003", "2026-04-10", "LAB", "Paediatric Febrile Seizure Workup", "ABNORMAL", "Dr. K. Reddy",
     "CRP 24 mg/L (Mildly Elevated); WBC 13,200/uL; Serum Sodium 137 mEq/L; Glucose 94 mg/dL.",
     json.dumps({
         "items": [
             {"test": "C-Reactive Protein (CRP)", "value": "24", "unit": "mg/L", "range": "< 5", "flag": "HIGH"},
             {"test": "WBC Count", "value": "13,200", "unit": "/uL", "range": "5,000 - 15,000", "flag": "NORMAL"},
             {"test": "Blood Glucose", "value": "94", "unit": "mg/dL", "range": "70 - 110", "flag": "NORMAL"}
         ]
     })),
    ("REP-1012", "PAT-1003", "2026-04-10", "SCAN", "Paediatric Neuro Observation / Cranial Screening", "NORMAL", "Dr. R. Iyer",
     "No acute intracranial pathology; simple febrile seizure workup unremarkable.",
     json.dumps({
         "modality": "Clinical Neuro / Ultrasound Screening", "lvef": "N/A",
         "impression": "Normal midline structures; no focal neurological deficit post-ictal recovery."
     })),
    ("REP-1013", "PAT-1003", "2026-07-19", "ECG", "Paediatric Rhythm Strip", "NORMAL", "Dr. R. Iyer",
     "Sinus tachycardia (132 bpm) secondary to fever/bronchospasm; normal intervals.",
     json.dumps({
         "heart_rate": "132 bpm", "rhythm": "Sinus Tachycardia", "pr_interval": "124 ms",
         "qrs_duration": "72 ms", "qtc": "408 ms (Normal)", "axis": "Normal Paediatric Axis",
         "findings": ["Regular rhythm, fever-appropriate rate", "No arrhythmia"], "waveform_mode": "normal"
     })),

    # PAT-1004 (COPD + Bronchospasm)
    ("REP-1014", "PAT-1004", "2026-08-01", "XRAY", "Chest X-Ray (COPD Hyperinflation)", "ABNORMAL", "Dr. F. Khan",
     "Hyperinflated lung fields with flattened hemidiaphragms; prominent pulmonary markings.",
     json.dumps({
         "view": "PA Erect", "ctr": "0.47 (Tubular Heart)",
         "lung_fields": "Bilateral hyperlucency and flattened diaphragms consistent with COPD.",
         "angles": "Clear CP angles; no pleural effusion.", "bones": "Intact.", "xray_mode": "hyperinflation"
     })),
    ("REP-1015", "PAT-1004", "2026-08-01", "LAB", "Arterial Blood Gas (ABG) & CBC", "CRITICAL", "Dr. K. Reddy",
     "PaO2 58 mmHg (Hypoxaemia), PaCO2 51 mmHg (Compensated respiratory acidosis), Polycythaemia Hb 16.9 g/dL.",
     json.dumps({
         "items": [
             {"test": "Arterial pH", "value": "7.34", "unit": "", "range": "7.35 - 7.45", "flag": "LOW"},
             {"test": "PaCO2", "value": "51", "unit": "mmHg", "range": "35 - 45", "flag": "HIGH"},
             {"test": "PaO2", "value": "58", "unit": "mmHg", "range": "80 - 100", "flag": "CRITICAL"},
             {"test": "Haemoglobin", "value": "16.9", "unit": "g/dL", "range": "13.0 - 17.0", "flag": "NORMAL"}
         ]
     })),
    ("REP-1016", "PAT-1004", "2026-06-05", "SCAN", "HRCT Thorax (Baseline Emphysema)", "ABNORMAL", "Dr. F. Khan",
     "Centrilobular emphysematous changes in upper lobes with bronchial wall thickening.",
     json.dumps({
         "modality": "HRCT Thorax", "impression": "Moderate centrilobular emphysema; no suspicious pulmonary nodule or consolidation."
     })),
    ("REP-1017", "PAT-1004", "2026-08-01", "ECG", "12-Lead ECG (COPD)", "ABNORMAL", "Dr. F. Khan",
     "Sinus tachycardia (120 bpm), P-pulmonale in lead II, right axis trend.",
     json.dumps({
         "heart_rate": "120 bpm", "rhythm": "Sinus Tachycardia", "pr_interval": "152 ms",
         "qrs_duration": "88 ms", "qtc": "430 ms", "axis": "Rightward Axis (+105°)",
         "findings": ["Peaked P waves in II, III (P-pulmonale)", "No acute ischaemic ST elevation"], "waveform_mode": "normal"
     })),

    # PAT-1005 (HTN + TIA)
    ("REP-1018", "PAT-1005", "2026-07-15", "SCAN", "CT Brain (Plain) & Carotid Doppler", "ABNORMAL", "Dr. K. Reddy",
     "No acute intracranial haemorrhage; small old lacunar infarct in left corona radiata.",
     json.dumps({
         "modality": "NCCT Brain + Carotid Doppler", "impression": "Old chronic lacunar infarct; mild 35% plaque in left ICA; no acute bleed."
     })),
    ("REP-1019", "PAT-1005", "2026-07-15", "ECG", "12-Lead Resting ECG", "ABNORMAL", "Dr. M. Sharma",
     "Normal sinus rhythm (86 bpm) with LVH voltage criteria.",
     json.dumps({
         "heart_rate": "86 bpm", "rhythm": "Normal Sinus Rhythm", "pr_interval": "160 ms",
         "qrs_duration": "90 ms", "qtc": "425 ms", "axis": "Normal",
         "findings": ["Left ventricular hypertrophy voltage criteria", "No atrial fibrillation detected"], "waveform_mode": "normal"
     })),
    ("REP-1020", "PAT-1005", "2026-08-18", "LAB", "Lipid Profile & Fasting Glucose", "ABNORMAL", "Dr. M. Sharma",
     "Total Cholesterol 218 mg/dL, Triglycerides 182 mg/dL; Renal function normal.",
     json.dumps({
         "items": [
             {"test": "Total Cholesterol", "value": "218", "unit": "mg/dL", "range": "< 200", "flag": "HIGH"},
             {"test": "Triglycerides", "value": "182", "unit": "mg/dL", "range": "< 150", "flag": "HIGH"},
             {"test": "Fasting Glucose", "value": "104", "unit": "mg/dL", "range": "70 - 100", "flag": "HIGH"}
         ]
     })),
    ("REP-1021", "PAT-1005", "2026-08-18", "XRAY", "Chest X-Ray (Routine Hypertension Workup)", "NORMAL", "Dr. M. Sharma",
     "Clear lung fields; unfolded aortic knuckle consistent with hypertension.",
     json.dumps({
         "view": "PA Erect", "ctr": "0.50 (Upper Normal)", "lung_fields": "Clear bilaterally.",
         "angles": "Sharp bilateral CP angles.", "bones": "Intact.", "xray_mode": "clear"
     })),
]

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS patient_medical_history (
    record_id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id TEXT NOT NULL,
    visit_date TEXT NOT NULL,
    past_triage_level TEXT NOT NULL,
    past_department TEXT NOT NULL,
    past_red_flags TEXT NOT NULL,
    diagnosis_summary TEXT NOT NULL,
    chronic_conditions TEXT NOT NULL,
    prescribed_medications TEXT NOT NULL,
    recorded_vitals TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS patient_diagnostic_reports (
    report_id TEXT PRIMARY KEY,
    patient_id TEXT NOT NULL,
    report_date TEXT NOT NULL,
    report_type TEXT NOT NULL CHECK (report_type IN ('LAB', 'SCAN', 'XRAY', 'ECG')),
    title TEXT NOT NULL,
    status TEXT NOT NULL,
    ordered_by TEXT NOT NULL,
    summary TEXT NOT NULL,
    details_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS hospital_doctors (
    doctor_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    department TEXT NOT NULL,
    specialty TEXT NOT NULL,
    available_today INTEGER NOT NULL,
    shift_status TEXT NOT NULL,
    allotted_patients INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS nursing_staff (
    nurse_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    station TEXT NOT NULL,
    role_title TEXT NOT NULL,
    on_duty INTEGER NOT NULL,
    shift_status TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS departments (
    department TEXT PRIMARY KEY,
    typical_complaints TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS red_flag_codes (
    code TEXT PRIMARY KEY,
    definition TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS patients_intake (
    visit_id TEXT PRIMARY KEY,
    patient_id TEXT NOT NULL DEFAULT '',
    arrival_ts TEXT NOT NULL,
    age_years INTEGER NOT NULL,
    age_months REAL,
    sex TEXT NOT NULL,
    pregnant TEXT,
    arrival_mode TEXT NOT NULL,
    bp_systolic REAL,
    bp_diastolic REAL,
    pulse_bpm REAL,
    temp_c REAL,
    spo2_pct REAL,
    chief_complaint TEXT,
    known_conditions TEXT,
    current_medications TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS triage_assessments (
    visit_id TEXT PRIMARY KEY,
    patient_id TEXT NOT NULL DEFAULT '',
    triage_level TEXT NOT NULL,
    department TEXT NOT NULL,
    allotted_doctor TEXT NOT NULL DEFAULT '',
    red_flags TEXT NOT NULL,
    confidence REAL NOT NULL,
    decision_source TEXT NOT NULL,
    level_reasons_json TEXT NOT NULL,
    cleaned_vitals_json TEXT NOT NULL,
    vital_anomalies_json TEXT NOT NULL,
    silent_risk_alert INTEGER NOT NULL DEFAULT 0,
    past_history_used INTEGER NOT NULL DEFAULT 0,
    assessed_at TEXT NOT NULL,
    FOREIGN KEY (visit_id) REFERENCES patients_intake(visit_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS opd_queue (
    token_no INTEGER PRIMARY KEY AUTOINCREMENT,
    visit_id TEXT UNIQUE NOT NULL,
    patient_id TEXT NOT NULL DEFAULT '',
    triage_level TEXT NOT NULL,
    department TEXT NOT NULL,
    allotted_doctor TEXT NOT NULL DEFAULT '',
    desk_doctor TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL CHECK (status IN ('WAITING', 'SERVING', 'DISPATCHED', 'COMPLETED')),
    doctor_slot INTEGER,
    wait_min INTEGER NOT NULL DEFAULT 0,
    comfort_priority INTEGER NOT NULL DEFAULT 0,
    recheck_due INTEGER NOT NULL DEFAULT 0,
    red_flags_json TEXT NOT NULL DEFAULT '[]',
    enqueued_at TEXT NOT NULL,
    served_at TEXT
);

CREATE TABLE IF NOT EXISTS clinical_alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    token_no INTEGER,
    visit_id TEXT NOT NULL,
    severity TEXT NOT NULL,
    message TEXT NOT NULL,
    acknowledged INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS clinician_overrides (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    visit_id TEXT NOT NULL,
    token_no INTEGER,
    ai_level TEXT NOT NULL,
    nurse_level TEXT NOT NULL,
    action TEXT NOT NULL,
    reason TEXT NOT NULL,
    penalty_cost REAL NOT NULL DEFAULT 0.0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS data_rectifications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    visit_id TEXT NOT NULL,
    token_no INTEGER,
    old_level TEXT NOT NULL,
    new_level TEXT NOT NULL,
    changed_fields TEXT NOT NULL,
    penalty_executed REAL NOT NULL,
    penalty_reason TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""

ALL_TABLES = [
    "patient_medical_history",
    "patient_diagnostic_reports",
    "hospital_doctors",
    "nursing_staff",
    "patients_intake",
    "triage_assessments",
    "opd_queue",
    "clinical_alerts",
    "clinician_overrides",
    "data_rectifications",
    "departments",
    "red_flag_codes",
]


def compute_evaluate_penalty(old_lvl: str, new_lvl: str) -> tuple[float, str]:
    if old_lvl == "ABSTAIN":
        if new_lvl in ("1", "2", "ABSTAIN"):
            return 0.0, "ABSTAIN on emergency/unassessable (cost 0.0)"
        return 1.5, "ABSTAIN nurse-time penalty (1.5)"
    if new_lvl == "ABSTAIN":
        return 0.0, "Rectified to unassessable ABSTAIN (cost 0.0)"
    t = int(new_lvl)
    p = int(old_lvl)
    if t <= 2:
        if p <= 2:
            return 0.0, "Both emergency tier (cost 0.0)"
        return 20.0, f"Missed emergency penalty executed: old L{p} -> rectified L{t} (cost 20.0)"
    if p > t:
        c = 2.0 * (p - t)
        return c, f"Under-triage penalty: 2 x ({p} - {t}) = {c:.1f}"
    if p < t:
        c = min(4.0, 1.0 * (t - p))
        return c, f"Over-triage penalty: min(4, {t} - {p}) = {c:.1f}"
    return 0.0, "Exact level match after rectification (cost 0.0)"


def _priority_key_row(row: dict[str, Any]) -> tuple[int, float, int]:
    lvl = str(row["triage_level"])
    eff = 2 if lvl == "ABSTAIN" else int(lvl)
    if eff == 1:
        return (0, -float(row["wait_min"]), int(row["token_no"]))
    if eff == 2:
        return (1, -float(row["wait_min"]), int(row["token_no"]))
    score = float(eff) - (float(row["wait_min"]) / 35.0) - (0.35 if row["comfort_priority"] else 0.0)
    return (2, score, int(row["token_no"]))


def _pick_dept_doctor(conn: sqlite3.Connection, dept: str) -> str:
    if not dept or dept == "Nurse Desk":
        return "Triage Nurse Bay"
    row = conn.execute(
        "SELECT name FROM hospital_doctors WHERE department = ? AND available_today = 1 ORDER BY allotted_patients ASC LIMIT 1",
        (dept,),
    ).fetchone()
    if row:
        return str(row["name"])
    fallback = conn.execute(
        "SELECT name FROM hospital_doctors WHERE department = 'General Medicine' AND available_today = 1 ORDER BY allotted_patients ASC LIMIT 1"
    ).fetchone()
    return f"{fallback['name']} (On-Call Cover)" if fallback else "On-Call Senior Resident"


def sync_excel_database(db_path: str, excel_path: str) -> str:
    """Write every database table as a styled sheet in a live .xlsx Excel workbook."""
    os.makedirs(os.path.dirname(excel_path) or ".", exist_ok=True)
    wb = openpyxl.Workbook()
    # Remove default blank sheet after adding real sheets
    default_ws = wb.active

    hdr_fill = PatternFill(start_color="0F172A", end_color="0F172A", fill_type="solid")
    hdr_font = Font(color="FFFFFF", bold=True, size=10)
    body_font = Font(size=10)

    with get_conn(db_path) as conn:
        for tname in ALL_TABLES:
            ws = wb.create_sheet(title=tname[:31])
            ws.freeze_panes = "A2"
            cols = [r[1] for r in conn.execute(f"PRAGMA table_info({tname})").fetchall()]
            rows = conn.execute(f"SELECT * FROM {tname}").fetchall()

            ws.append(cols)
            for col_idx in range(1, len(cols) + 1):
                cell = ws.cell(row=1, column=col_idx)
                cell.fill = hdr_fill
                cell.font = hdr_font
                cell.alignment = Alignment(horizontal="left", vertical="center")

            for r in rows:
                ws.append([r[c] for c in cols])

            for r_idx in range(2, ws.max_row + 1):
                for c_idx in range(1, len(cols) + 1):
                    ws.cell(row=r_idx, column=c_idx).font = body_font

            for c_idx, col_name in enumerate(cols, start=1):
                max_len = len(str(col_name))
                for r_idx in range(2, min(ws.max_row + 1, 60)):
                    val = ws.cell(row=r_idx, column=c_idx).value
                    if val is not None:
                        max_len = max(max_len, len(str(val)))
                ws.column_dimensions[get_column_letter(c_idx)].width = min(max(max_len + 3, 12), 46)

    wb.remove(default_ws)
    wb.save(excel_path)
    return excel_path


def init_and_seed_db(db_path: str, repo_root: str) -> None:
    data_dir = os.path.join(repo_root, "data")
    sub_path = os.path.join(repo_root, "submission", "H1_predictions.csv")
    excel_path = get_excel_path(repo_root)

    with get_conn(db_path) as conn:
        existing_tables = {
            r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if "patients_intake" in existing_tables:
            cols = {r[1] for r in conn.execute("PRAGMA table_info(patients_intake)").fetchall()}
            if "patient_id" not in cols:
                conn.executescript(
                    "DROP TABLE IF EXISTS clinician_overrides; DROP TABLE IF EXISTS data_rectifications; "
                    "DROP TABLE IF EXISTS clinical_alerts; DROP TABLE IF EXISTS opd_queue; "
                    "DROP TABLE IF EXISTS triage_assessments; DROP TABLE IF EXISTS patients_intake;"
                )

        conn.executescript(SCHEMA_SQL)

        if conn.execute("SELECT COUNT(*) FROM patient_medical_history").fetchone()[0] == 0:
            conn.executemany(
                """INSERT INTO patient_medical_history
                   (patient_id, visit_date, past_triage_level, past_department, past_red_flags,
                    diagnosis_summary, chronic_conditions, prescribed_medications, recorded_vitals)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                PATIENT_HISTORY_SEED,
            )

        if conn.execute("SELECT COUNT(*) FROM patient_diagnostic_reports").fetchone()[0] == 0:
            conn.executemany(
                """INSERT OR IGNORE INTO patient_diagnostic_reports
                   (report_id, patient_id, report_date, report_type, title, status, ordered_by, summary, details_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                PATIENT_DIAGNOSTIC_REPORTS_SEED,
            )

        if conn.execute("SELECT COUNT(*) FROM hospital_doctors").fetchone()[0] == 0:
            conn.executemany(
                "INSERT OR IGNORE INTO hospital_doctors(doctor_id, name, department, specialty, available_today, shift_status, allotted_patients) VALUES (?, ?, ?, ?, ?, ?, 0)",
                HOSPITAL_DOCTORS_SEED,
            )

        if conn.execute("SELECT COUNT(*) FROM nursing_staff").fetchone()[0] == 0:
            conn.executemany(
                "INSERT OR IGNORE INTO nursing_staff(nurse_id, name, station, role_title, on_duty, shift_status) VALUES (?, ?, ?, ?, ?, ?)",
                NURSING_STAFF_SEED,
            )

        if conn.execute("SELECT COUNT(*) FROM departments").fetchone()[0] == 0:
            dept_csv = os.path.join(data_dir, "departments.csv")
            if os.path.exists(dept_csv):
                df_d = pd.read_csv(dept_csv)
                conn.executemany(
                    "INSERT OR IGNORE INTO departments(department, typical_complaints) VALUES (?, ?)",
                    [(str(r["department"]), str(r["typical_complaints"])) for _, r in df_d.iterrows()],
                )
            else:
                default_depts = [
                    ("General Medicine", "fever, weakness, headache, cough, abdominal discomfort"),
                    ("Paediatrics", "child fever, paediatric wheeze, poor feeding"),
                    ("Obstetrics & Gynaecology", "pregnancy headache, bleeding, labour, pedal oedema"),
                    ("General Surgery", "acute abdomen, wound, swelling, hernia"),
                    ("Orthopaedics", "fracture, joint pain, backache, fall trauma"),
                    ("ENT", "ear pain, sore throat, vertigo, epistaxis"),
                    ("Ophthalmology", "red eye, sudden vision loss, ocular trauma"),
                    ("Dermatology", "rash, itching, urticaria, skin lesion"),
                    ("Psychiatry", "agitation, anxiety, suicidal ideation, insomnia"),
                    ("Dental", "toothache, dental abscess, jaw swelling"),
                    ("Cardiology", "chest pain, palpitations, exertional dyspnoea"),
                    ("Pulmonology/Chest & TB", "breathlessness, chronic cough, haemoptysis"),
                    ("Emergency/Casualty", "shock, hypoxia, chest ischaemia, eclampsia, sepsis, trauma"),
                ]
                conn.executemany("INSERT OR IGNORE INTO departments(department, typical_complaints) VALUES (?, ?)", default_depts)

        if conn.execute("SELECT COUNT(*) FROM red_flag_codes").fetchone()[0] == 0:
            rf_csv = os.path.join(data_dir, "red_flag_codes.csv")
            if os.path.exists(rf_csv):
                df_rf = pd.read_csv(rf_csv)
                conn.executemany(
                    "INSERT OR IGNORE INTO red_flag_codes(code, definition) VALUES (?, ?)",
                    [(str(r["code"]), str(r["definition"])) for _, r in df_rf.iterrows()],
                )

        # Ensure treated/completed records exist across doctors so every doctor portal has treated history
        completed_cnt = conn.execute("SELECT COUNT(*) FROM opd_queue WHERE status IN ('COMPLETED', 'DISPATCHED')").fetchone()[0]
        if conn.execute("SELECT COUNT(*) FROM opd_queue").fetchone()[0] == 0 or completed_cnt == 0:
            conn.execute("DELETE FROM clinical_alerts")
            conn.execute("DELETE FROM opd_queue")
            seed_queue_from_files(conn, data_dir, sub_path)

    sync_excel_database(db_path, excel_path)


def _seed_builtin_demo_queue(conn: sqlite3.Connection) -> None:
    """Seed realistic OPD visits when external competition CSVs are absent (e.g. fresh GitHub clone)."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn.execute("UPDATE hospital_doctors SET allotted_patients = 0")
    demo_rows = [
        (125, "DEMO-V125", "PAT-2010", 62, "M", None, "brought by family", 178, 102, 112, 37.1, 93, "chest heaviness on exertion", "CAD; HTN", "aspirin 75", "2", "Cardiology", "RF_CHEST_PAIN_CARDIAC", "COMPLETED", None, "Dr. A. Verma (Desk 1)", 0),
        (126, "DEMO-V126", "PAT-2011", 28, "F", "Y", "walk-in", 162, 108, 100, 37.0, 98, "pregnancy headache and blurred vision", "gestational HTN", "labetalol 100", "2", "Emergency/Casualty", "RF_ECLAMPSIA_SIGNS", "COMPLETED", None, "Dr. S. Rao (Desk 2)", 0),
        (127, "DEMO-V127", "PAT-2012", 41, "M", None, "walk-in", 124, 78, 82, 38.1, 98, "seasonal fever and body ache", "", "paracetamol", "4", "General Medicine", "", "COMPLETED", None, "Dr. A. Verma (Desk 1)", 0),
        (128, "DEMO-V128", "PAT-2013", 55, "M", None, "brought by family", 136, 86, 118, 37.2, 89, "acute shortness of breath and wheeze", "COPD", "salbutamol", "2", "Pulmonology/Chest & TB", "RF_RESP_DISTRESS", "COMPLETED", None, "Dr. S. Rao (Desk 2)", 0),
        (131, "DEMO-V131", "PAT-1001", 64, "M", None, "brought by family", 148, 92, 106, 37.0, 96, "pet mein halka gas aur ghabrahat lag rahi hai", "CAD; T2DM; HTN", "aspirin 75; metformin 500", "2", "Emergency/Casualty", "RF_CHEST_PAIN_CARDIAC", "SERVING", 1, "Dr. A. Verma (Desk 1)", 4),
        (132, "DEMO-V132", "PAT-1002", 27, "F", "Y", "walk-in", 144, 94, 96, 37.1, 98, "halka sar dard aur aankhon ke aage dhundhla", "pregnancy HTN", "labetalol 100", "2", "Obstetrics & Gynaecology", "RF_ECLAMPSIA_SIGNS", "SERVING", 2, "Dr. S. Rao (Desk 2)", 6),
        (133, "DEMO-V133", "PAT-1003", 5, "M", None, "brought by family", None, None, 134, 39.2, 93, "high fever and fast breathing since morning", "febrile seizure", "paracetamol", "2", "Paediatrics", "RF_CHILD_DANGER_SIGNS", "WAITING", None, "", 8),
        (134, "DEMO-V134", "PAT-1004", 58, "M", None, "ambulance-referred", 138, 88, 126, 37.3, 83, "severe breathlessness unable to lie flat", "COPD", "tiotropium inhaler", "1", "Emergency/Casualty", "RF_RESP_DISTRESS", "WAITING", None, "", 3),
        (135, "DEMO-V135", "PAT-1005", 61, "F", None, "walk-in", 164, 96, 86, 36.9, 98, "mild dizziness and headache", "HTN; old TIA", "amlodipine 5mg", "3", "General Medicine", "", "WAITING", None, "", 32),
        (136, "DEMO-V136", "PAT-2006", 24, "M", None, "walk-in", 0, 0, 88, 99.8, 98, "right forearm pain after fall", "", "", "3", "Orthopaedics", "", "WAITING", None, "", 14),
    ]
    for tok, vid, pid, age, sex, preg, mode, sbp, dbp, hr, tc, spo2, cc, cond, meds, lvl, dept, rfs, st, slot, desk_doc, wait_m in demo_rows:
        allotted = _pick_dept_doctor(conn, dept)
        conn.execute("UPDATE hospital_doctors SET allotted_patients = allotted_patients + 1 WHERE name = ?", (allotted.split(" (")[0],))
        if slot in (1, 2):
            conn.execute("UPDATE hospital_doctors SET allotted_patients = allotted_patients + 1 WHERE doctor_id = ?", (f"DOC-0{slot}",))
        conn.execute(
            """INSERT OR IGNORE INTO patients_intake
               (visit_id, patient_id, arrival_ts, age_years, age_months, sex, pregnant, arrival_mode,
                bp_systolic, bp_diastolic, pulse_bpm, temp_c, spo2_pct, chief_complaint, known_conditions, current_medications, created_at)
               VALUES (?, ?, '2026-09-01T09:05:00', ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (vid, pid, age, sex, preg, mode, sbp, dbp, hr, tc, spo2, cc, cond, meds, now_str),
        )
        conn.execute(
            """INSERT OR IGNORE INTO triage_assessments
               (visit_id, patient_id, triage_level, department, allotted_doctor, red_flags, confidence, decision_source,
                level_reasons_json, cleaned_vitals_json, vital_anomalies_json, silent_risk_alert, past_history_used, assessed_at)
               VALUES (?, ?, ?, ?, ?, ?, 0.88, 'Standalone Clinical Pipeline', ?, ?, '[]', 0, 1, ?)""",
            (vid, pid, lvl, dept, allotted, rfs, json.dumps([f"Level {lvl} routed to {dept} ({allotted})."]),
             json.dumps({"sbp": sbp, "dbp": dbp, "hr": hr, "temp_c": tc, "spo2_pct": spo2}), now_str),
        )
        recheck = 1 if (lvl == "3" and wait_m >= 30 and st == "WAITING") else 0
        comfort = 1 if (age >= 70 or age < 2 or preg == "Y") else 0
        rf_list = [x for x in rfs.split(";") if x]
        conn.execute(
            """INSERT OR IGNORE INTO opd_queue
               (token_no, visit_id, patient_id, triage_level, department, allotted_doctor, desk_doctor, status, doctor_slot,
                wait_min, comfort_priority, recheck_due, red_flags_json, enqueued_at, served_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (tok, vid, pid, lvl, dept, allotted, desk_doc, st, slot, wait_m, comfort, recheck, json.dumps(rf_list), now_str, now_str if st == "SERVING" else None),
        )
        if st == "WAITING":
            if recheck:
                conn.execute("INSERT INTO clinical_alerts (token_no, visit_id, severity, message, acknowledged, created_at) VALUES (?, ?, 'WARN', ?, 0, ?)",
                             (tok, vid, f"Token #{tok} (Level 3) waited {wait_m}m — vitals re-check due", now_str))
            elif lvl in ("1", "2"):
                conn.execute("INSERT INTO clinical_alerts (token_no, visit_id, severity, message, acknowledged, created_at) VALUES (?, ?, 'CRITICAL', ?, 0, ?)",
                             (tok, vid, f"AMBULANCE SIREN · Token #{tok} (Level {lvl}) · {dept} · {allotted}", now_str))


def seed_queue_from_files(conn: sqlite3.Connection, data_dir: str, sub_path: str) -> None:
    arr_csv = os.path.join(data_dir, "arrival_log.csv")
    test_csv = os.path.join(data_dir, "intake_test.csv")
    if not (os.path.exists(arr_csv) and os.path.exists(test_csv) and os.path.exists(sub_path)):
        _seed_builtin_demo_queue(conn)
        return

    arr = pd.read_csv(arr_csv)
    test_df = pd.read_csv(test_csv)
    sub_df = pd.read_csv(sub_path)
    arr_cols = [c for c in arr.columns if c != "arrival_ts"]
    m = arr[arr_cols].merge(test_df, on="visit_id", how="inner").merge(sub_df, on="visit_id", how="inner")
    if len(m) == 0:
        return

    conn.execute("UPDATE hospital_doctors SET allotted_patients = 0")
    day = m["opd_date"].iloc[0]
    day_df = m[m["opd_date"] == day].sort_values("token_no").iloc[116:144].reset_index(drop=True)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    repeat_pids = ["PAT-1001", "PAT-1002", "PAT-1003", "PAT-1004", "PAT-1005"]

    for idx, (_, r) in enumerate(day_df.iterrows()):
        is_hist_completed = idx < 14
        rel_idx = idx if is_hist_completed else (idx - 14)
        vid = str(r["visit_id"])
        pid = (f"PAT-20{10 + idx:02d}") if is_hist_completed else (repeat_pids[rel_idx] if rel_idx < len(repeat_pids) else f"PAT-{2000 + rel_idx}")
        lvl = str(r["triage_level"])
        tok = int(r["token_no"])
        dept = str(r["department"]) if pd.notna(r["department"]) and str(r["department"]).strip() else "Nurse Desk"
        wait_m = 0 if is_hist_completed else max(2, (14 - rel_idx) * 3)
        comfort = 1 if (float(r["age_years"]) < 2 or float(r["age_years"]) >= 70 or str(r.get("pregnant", "")) == "Y") else 0
        rfs = [f for f in str(r.get("red_flags", "")).split(";") if f and f != "nan"]
        recheck = 0 if is_hist_completed else (1 if (lvl == "3" and wait_m >= 30) else 0)
        allotted_doc = _pick_dept_doctor(conn, dept)
        conn.execute("UPDATE hospital_doctors SET allotted_patients = allotted_patients + 1 WHERE name = ?", (allotted_doc.split(" (")[0],))

        conn.execute(
            """INSERT OR IGNORE INTO patients_intake
               (visit_id, patient_id, arrival_ts, age_years, age_months, sex, pregnant, arrival_mode,
                bp_systolic, bp_diastolic, pulse_bpm, temp_c, spo2_pct,
                chief_complaint, known_conditions, current_medications, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                vid, pid, str(r["arrival_ts"]), int(r["age_years"]),
                None if pd.isna(r["age_months"]) else float(r["age_months"]),
                str(r["sex"]),
                None if pd.isna(r["pregnant"]) else str(r["pregnant"]),
                str(r["arrival_mode"]),
                None if pd.isna(r["bp_systolic"]) else float(r["bp_systolic"]),
                None if pd.isna(r["bp_diastolic"]) else float(r["bp_diastolic"]),
                None if pd.isna(r["pulse_bpm"]) else float(r["pulse_bpm"]),
                None if pd.isna(r["temp_c"]) else float(r["temp_c"]),
                None if pd.isna(r["spo2_pct"]) else float(r["spo2_pct"]),
                None if pd.isna(r["chief_complaint"]) else str(r["chief_complaint"]),
                None if pd.isna(r["known_conditions"]) else str(r["known_conditions"]),
                None if pd.isna(r["current_medications"]) else str(r["current_medications"]),
                now_str,
            ),
        )

        reasons = [f"Pre-assessed Level {lvl} routed to {dept} ({allotted_doc})."] if lvl != "ABSTAIN" else ["Unassessable intake routed to Triage Nurse Bay."]
        conn.execute(
            """INSERT OR IGNORE INTO triage_assessments
               (visit_id, patient_id, triage_level, department, allotted_doctor, red_flags, confidence, decision_source,
                level_reasons_json, cleaned_vitals_json, vital_anomalies_json, silent_risk_alert, past_history_used, assessed_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                vid, pid, lvl, dept, allotted_doc, ";".join(rfs),
                float(r.get("confidence", 0.75)) if pd.notna(r.get("confidence")) else 0.75,
                "Batch Pipeline", json.dumps(reasons),
                json.dumps({
                    "sbp": None if pd.isna(r["bp_systolic"]) else float(r["bp_systolic"]),
                    "dbp": None if pd.isna(r["bp_diastolic"]) else float(r["bp_diastolic"]),
                    "hr": None if pd.isna(r["pulse_bpm"]) else float(r["pulse_bpm"]),
                    "temp_c": None if pd.isna(r["temp_c"]) else float(r["temp_c"]),
                    "spo2_pct": None if pd.isna(r["spo2_pct"]) else float(r["spo2_pct"]),
                }),
                json.dumps([]), 0, (0 if is_hist_completed else (1 if rel_idx < len(repeat_pids) else 0)), now_str,
            ),
        )

        if is_hist_completed:
            status = "COMPLETED"
            doc_slot = None
            desk_doc = "Dr. A. Verma (Desk 1)" if (idx % 2 == 0) else "Dr. S. Rao (Desk 2)"
            conn.execute("UPDATE hospital_doctors SET allotted_patients = allotted_patients + 1 WHERE doctor_id = ?", ("DOC-01" if idx % 2 == 0 else "DOC-02",))
        else:
            status = "SERVING" if rel_idx in (0, 1) else "WAITING"
            doc_slot = (rel_idx + 1) if rel_idx in (0, 1) else None
            desk_doc = "Dr. A. Verma (Desk 1)" if doc_slot == 1 else ("Dr. S. Rao (Desk 2)" if doc_slot == 2 else "")
            if doc_slot in (1, 2):
                conn.execute("UPDATE hospital_doctors SET allotted_patients = allotted_patients + 1 WHERE doctor_id = ?", (f"DOC-0{doc_slot}",))

        conn.execute(
            """INSERT OR IGNORE INTO opd_queue
               (token_no, visit_id, patient_id, triage_level, department, allotted_doctor, desk_doctor, status, doctor_slot,
                wait_min, comfort_priority, recheck_due, red_flags_json, enqueued_at, served_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                tok, vid, pid, lvl, dept, allotted_doc, desk_doc, status, doc_slot,
                wait_m, comfort, recheck, json.dumps(rfs), now_str,
                now_str if status == "SERVING" else None,
            ),
        )

        if status == "WAITING":
            if recheck:
                conn.execute(
                    "INSERT INTO clinical_alerts (token_no, visit_id, severity, message, acknowledged, created_at) VALUES (?, ?, 'WARN', ?, 0, ?)",
                    (tok, vid, f"Token #{tok} (Level 3) waited {wait_m}m — vitals re-check due", now_str),
                )
            elif lvl in ("1", "2"):
                conn.execute(
                    "INSERT INTO clinical_alerts (token_no, visit_id, severity, message, acknowledged, created_at) VALUES (?, ?, 'CRITICAL', ?, 0, ?)",
                    (tok, vid, f"AMBULANCE SIREN · Token #{tok} (Level {lvl}) · {dept} · {allotted_doc}", now_str),
                )


def fetch_patient_history_db(db_path: str, patient_id: str, exclude_visit_id: str | None = None) -> list[dict[str, Any]]:
    """Fetch all longitudinal medical records + prior assessed visits for a patient_id."""
    if not patient_id or not patient_id.strip():
        return []
    pid = patient_id.strip()
    records: list[dict[str, Any]] = []
    with get_conn(db_path) as conn:
        hist_rows = conn.execute(
            "SELECT * FROM patient_medical_history WHERE patient_id = ? ORDER BY visit_date DESC, record_id DESC",
            (pid,),
        ).fetchall()
        for h in hist_rows:
            records.append({
                "source": "Historical Medical Record",
                "visit_date": h["visit_date"],
                "triage_level": h["past_triage_level"],
                "department": h["past_department"],
                "red_flags": h["past_red_flags"],
                "summary": h["diagnosis_summary"],
                "chronic_conditions": h["chronic_conditions"],
                "medications": h["prescribed_medications"],
                "vitals": h["recorded_vitals"],
            })

        # Also pull any earlier OPD triage assessments saved under this patient_id
        q_sql = """
            SELECT ta.visit_id, ta.triage_level, ta.department, ta.red_flags, ta.assessed_at,
                   pi.chief_complaint, pi.known_conditions, pi.current_medications, ta.cleaned_vitals_json
            FROM triage_assessments ta
            JOIN patients_intake pi ON pi.visit_id = ta.visit_id
            WHERE ta.patient_id = ?
        """
        params: list[Any] = [pid]
        if exclude_visit_id:
            q_sql += " AND ta.visit_id != ?"
            params.append(exclude_visit_id)
        q_sql += " ORDER BY ta.assessed_at DESC"
        for a in conn.execute(q_sql, params).fetchall():
            records.append({
                "source": f"Prior OPD Visit ({a['visit_id']})",
                "visit_date": str(a["assessed_at"])[:10],
                "triage_level": a["triage_level"],
                "department": a["department"],
                "red_flags": a["red_flags"],
                "summary": a["chief_complaint"] or "Prior OPD visit",
                "chronic_conditions": a["known_conditions"] or "",
                "medications": a["current_medications"] or "",
                "vitals": a["cleaned_vitals_json"],
            })
    return records


def fetch_queue_snapshot(db_path: str) -> dict[str, Any]:
    with get_conn(db_path) as conn:
        serving_rows = conn.execute(
            "SELECT * FROM opd_queue WHERE status = 'SERVING' ORDER BY doctor_slot ASC"
        ).fetchall()
        doctors: list[dict[str, Any] | None] = [None, None]
        for r in serving_rows:
            slot = int(r["doctor_slot"] or 1)
            if slot in (1, 2):
                doctors[slot - 1] = {
                    "token_no": int(r["token_no"]),
                    "visit_id": r["visit_id"],
                    "patient_id": r["patient_id"],
                    "triage_level": r["triage_level"],
                    "department": r["department"],
                    "allotted_doctor": r["allotted_doctor"],
                    "desk_doctor": r["desk_doctor"] or f"Desk {slot}",
                    "wait_min": int(r["wait_min"]),
                    "comfort": bool(r["comfort_priority"]),
                    "recheck_due": bool(r["recheck_due"]),
                    "red_flags": json.loads(r["red_flags_json"]),
                }

        wait_rows = [dict(r) for r in conn.execute("SELECT * FROM opd_queue WHERE status = 'WAITING'").fetchall()]
        wait_rows.sort(key=_priority_key_row)
        waiting = [
            {
                "token_no": int(r["token_no"]),
                "visit_id": r["visit_id"],
                "patient_id": r["patient_id"],
                "triage_level": r["triage_level"],
                "department": r["department"],
                "allotted_doctor": r["allotted_doctor"],
                "wait_min": int(r["wait_min"]),
                "comfort": bool(r["comfort_priority"]),
                "recheck_due": bool(r["recheck_due"]),
                "red_flags": json.loads(r["red_flags_json"]),
            }
            for r in wait_rows
        ]

        alert_rows = conn.execute(
            "SELECT * FROM clinical_alerts WHERE acknowledged = 0 ORDER BY id DESC LIMIT 15"
        ).fetchall()
        alerts = [
            {
                "id": int(a["id"]),
                "time": a["created_at"][11:19] if len(a["created_at"]) >= 19 else a["created_at"],
                "severity": a["severity"],
                "token_no": a["token_no"],
                "visit_id": a["visit_id"],
                "message": a["message"],
            }
            for a in alert_rows
        ]

        roster = [dict(d) for d in conn.execute("SELECT * FROM hospital_doctors ORDER BY doctor_id ASC").fetchall()]
        total_docs = len(roster)
        avail_docs = sum(1 for d in roster if d["available_today"] == 1)

        served_db = conn.execute("SELECT COUNT(*) FROM opd_queue WHERE status IN ('COMPLETED', 'DISPATCHED')").fetchone()[0]
        max_tok = conn.execute("SELECT COALESCE(MAX(token_no), 144) FROM opd_queue").fetchone()[0]
        counts = {
            "patient_medical_history": conn.execute("SELECT COUNT(*) FROM patient_medical_history").fetchone()[0],
            "patients_intake": conn.execute("SELECT COUNT(*) FROM patients_intake").fetchone()[0],
            "triage_assessments": conn.execute("SELECT COUNT(*) FROM triage_assessments").fetchone()[0],
            "waiting": len(waiting),
            "alerts_active": len(alerts),
            "overrides": conn.execute("SELECT COUNT(*) FROM clinician_overrides").fetchone()[0],
            "rectifications": conn.execute("SELECT COUNT(*) FROM data_rectifications").fetchone()[0],
            "doctors_total": total_docs,
            "doctors_available": avail_docs,
        }

    return {
        "doctors": doctors,
        "waiting": waiting,
        "alerts": alerts,
        "roster": roster,
        "next_token": int(max_tok) + 1,
        "served_count": 141 + int(served_db),
        "db_stats": counts,
    }


def get_patient_full_record(db_path: str, visit_id: str) -> dict[str, Any] | None:
    with get_conn(db_path) as conn:
        intake = conn.execute("SELECT * FROM patients_intake WHERE visit_id = ?", (visit_id,)).fetchone()
        if not intake:
            return None
        assess = conn.execute("SELECT * FROM triage_assessments WHERE visit_id = ?", (visit_id,)).fetchone()
        qrow = conn.execute("SELECT * FROM opd_queue WHERE visit_id = ?", (visit_id,)).fetchone()
    pid = intake["patient_id"] or ""
    history = fetch_patient_history_db(db_path, pid, exclude_visit_id=visit_id)
    return {
        "intake": dict(intake),
        "assessment": dict(assess) if assess else None,
        "queue_row": dict(qrow) if qrow else None,
        "past_records": history,
    }


def save_triage_and_enqueue(
    db_path: str,
    excel_path: str,
    record: dict[str, Any],
    result: dict[str, Any],
    enqueue: bool = True,
) -> tuple[int, int, dict[str, Any]]:
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    vid = str(result["visit_id"])
    pid = str(record.get("patient_id") or "")
    lvl = str(result["triage_level"])
    dept = str(result["department"] or "Nurse Desk")
    comfort = 1 if len(result.get("comfort_tags", [])) > 0 else 0

    with get_conn(db_path) as conn:
        prev_intake = conn.execute("SELECT * FROM patients_intake WHERE visit_id = ?", (vid,)).fetchone()
        prev_assess = conn.execute("SELECT * FROM triage_assessments WHERE visit_id = ?", (vid,)).fetchone()
        allotted_doc = _pick_dept_doctor(conn, dept)

        if not prev_assess:
            conn.execute("UPDATE hospital_doctors SET allotted_patients = allotted_patients + 1 WHERE name = ?", (allotted_doc.split(" (")[0],))

        conn.execute(
            """INSERT INTO patients_intake
               (visit_id, patient_id, arrival_ts, age_years, age_months, sex, pregnant, arrival_mode,
                bp_systolic, bp_diastolic, pulse_bpm, temp_c, spo2_pct,
                chief_complaint, known_conditions, current_medications, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(visit_id) DO UPDATE SET
                patient_id=excluded.patient_id, arrival_ts=excluded.arrival_ts, age_years=excluded.age_years,
                age_months=excluded.age_months, sex=excluded.sex, pregnant=excluded.pregnant,
                arrival_mode=excluded.arrival_mode, bp_systolic=excluded.bp_systolic,
                bp_diastolic=excluded.bp_diastolic, pulse_bpm=excluded.pulse_bpm,
                temp_c=excluded.temp_c, spo2_pct=excluded.spo2_pct,
                chief_complaint=excluded.chief_complaint, known_conditions=excluded.known_conditions,
                current_medications=excluded.current_medications""",
            (
                vid, pid, str(record.get("arrival_ts") or now_str),
                int(record["age_years"]), record.get("age_months"),
                str(record["sex"]), record.get("pregnant"), str(record["arrival_mode"]),
                record.get("bp_systolic"), record.get("bp_diastolic"),
                record.get("pulse_bpm"), record.get("temp_c"), record.get("spo2_pct"),
                record.get("chief_complaint"), record.get("known_conditions"), record.get("current_medications"),
                now_str,
            ),
        )

        conn.execute(
            """INSERT INTO triage_assessments
               (visit_id, patient_id, triage_level, department, allotted_doctor, red_flags, confidence, decision_source,
                level_reasons_json, cleaned_vitals_json, vital_anomalies_json, silent_risk_alert, past_history_used, assessed_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(visit_id) DO UPDATE SET
                patient_id=excluded.patient_id, triage_level=excluded.triage_level, department=excluded.department,
                allotted_doctor=excluded.allotted_doctor, red_flags=excluded.red_flags, confidence=excluded.confidence,
                decision_source=excluded.decision_source, level_reasons_json=excluded.level_reasons_json,
                cleaned_vitals_json=excluded.cleaned_vitals_json, vital_anomalies_json=excluded.vital_anomalies_json,
                silent_risk_alert=excluded.silent_risk_alert, past_history_used=excluded.past_history_used, assessed_at=excluded.assessed_at""",
            (
                vid, pid, lvl, dept, allotted_doc,
                ";".join(result.get("red_flags", [])),
                float(result["confidence"]),
                str(result["decision_source"]),
                json.dumps(result.get("level_reasons", [])),
                json.dumps(result.get("cleaned_vitals", {})),
                json.dumps(result.get("vital_anomalies", [])),
                1 if result.get("mismatch_analysis", {}).get("silent_risk_alert") else 0,
                1 if result.get("past_records") else 0,
                now_str,
            ),
        )

        existing = conn.execute("SELECT token_no FROM opd_queue WHERE visit_id = ?", (vid,)).fetchone()
        if existing:
            tok = int(existing["token_no"])
            if enqueue:
                conn.execute(
                    """UPDATE opd_queue SET patient_id=?, triage_level=?, department=?, allotted_doctor=?, status='WAITING', doctor_slot=NULL,
                       wait_min=0, comfort_priority=?, recheck_due=0, red_flags_json=?, enqueued_at=?
                       WHERE token_no=?""",
                    (pid, lvl, dept, allotted_doc, comfort, json.dumps(result.get("red_flags", [])), now_str, tok),
                )
        else:
            max_tok = conn.execute("SELECT COALESCE(MAX(token_no), 144) FROM opd_queue").fetchone()[0]
            tok = int(max_tok) + 1
            if enqueue:
                conn.execute(
                    """INSERT INTO opd_queue
                       (token_no, visit_id, patient_id, triage_level, department, allotted_doctor, desk_doctor, status, doctor_slot,
                        wait_min, comfort_priority, recheck_due, red_flags_json, enqueued_at)
                       VALUES (?, ?, ?, ?, ?, ?, '', 'WAITING', NULL, 0, ?, 0, ?, ?)""",
                    (tok, vid, pid, lvl, dept, allotted_doc, comfort, json.dumps(result.get("red_flags", [])), now_str),
                )

        rectification_info = None
        if prev_intake and prev_assess:
            tracked = ["patient_id", "age_years", "age_months", "sex", "pregnant", "arrival_mode", "bp_systolic", "bp_diastolic", "pulse_bpm", "temp_c", "spo2_pct", "chief_complaint", "known_conditions", "current_medications"]
            changed = []
            for f in tracked:
                old_v = prev_intake[f]
                new_v = record.get(f)
                if (old_v is None and new_v not in (None, "")) or (old_v is not None and str(old_v) != str(new_v)):
                    changed.append(f)
            if changed:
                old_lvl = str(prev_assess["triage_level"])
                pen, pen_reason = compute_evaluate_penalty(old_lvl, lvl)
                conn.execute(
                    """INSERT INTO data_rectifications (visit_id, token_no, old_level, new_level, changed_fields, penalty_executed, penalty_reason, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    (vid, tok, old_lvl, lvl, ", ".join(changed), pen, pen_reason, now_str),
                )
                rectification_info = {
                    "old_level": old_lvl,
                    "new_level": lvl,
                    "changed_fields": changed,
                    "penalty_executed": pen,
                    "penalty_reason": pen_reason,
                }
                if pen > 0:
                    conn.execute(
                        "INSERT INTO clinical_alerts (token_no, visit_id, severity, message, acknowledged, created_at) VALUES (?, ?, 'WARN', ?, 0, ?)",
                        (tok, vid, f"Token #{tok} rectified ({', '.join(changed)}) · Penalty {pen:.1f}: {pen_reason}", now_str),
                    )

        if lvl in ("1", "2"):
            conn.execute(
                "INSERT INTO clinical_alerts (token_no, visit_id, severity, message, acknowledged, created_at) VALUES (?, ?, 'CRITICAL', ?, 0, ?)",
                (tok, vid, f"AMBULANCE SIREN · Token #{tok} ({vid}) · LEVEL {lvl} -> {dept} ({allotted_doc})", now_str),
            )
        elif lvl == "ABSTAIN":
            chk = result["next_best_checks"][0] if result.get("next_best_checks") else "Immediate nurse review"
            conn.execute(
                "INSERT INTO clinical_alerts (token_no, visit_id, severity, message, acknowledged, created_at) VALUES (?, ?, 'ABSTAIN', ?, 0, ?)",
                (tok, vid, f"Token #{tok} ({vid}) · ABSTAIN -> {chk}", now_str),
            )
        if result.get("mismatch_analysis", {}).get("silent_risk_alert"):
            conn.execute(
                "INSERT INTO clinical_alerts (token_no, visit_id, severity, message, acknowledged, created_at) VALUES (?, ?, 'WARN', ?, 0, ?)",
                (tok, vid, f"Token #{tok} · Silent risk mismatch detected", now_str),
            )
        if result.get("vital_anomalies"):
            conn.execute(
                "INSERT INTO clinical_alerts (token_no, visit_id, severity, message, acknowledged, created_at) VALUES (?, ?, 'INFO', ?, 0, ?)",
                (tok, vid, f"Token #{tok} · {result['vital_anomalies'][0]}", now_str),
            )

    sync_excel_database(db_path, excel_path)
    result["allotted_doctor"] = allotted_doc
    result["rectification"] = rectification_info
    snap = fetch_queue_snapshot(db_path)
    pos = next((i + 1 for i, w in enumerate(snap["waiting"]) if w["token_no"] == tok), 1)
    return tok, pos, snap


def advance_queue_db(db_path: str, excel_path: str) -> tuple[dict[str, Any], dict[str, Any] | None]:
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    served_visit_id: str | None = None
    with get_conn(db_path) as conn:
        wait_rows = [dict(r) for r in conn.execute("SELECT * FROM opd_queue WHERE status = 'WAITING'").fetchall()]
        if wait_rows:
            wait_rows.sort(key=_priority_key_row)
            chosen = wait_rows[0]
            served_visit_id = str(chosen["visit_id"])
            served_cnt = conn.execute("SELECT COUNT(*) FROM opd_queue WHERE status IN ('COMPLETED', 'DISPATCHED')").fetchone()[0]
            slot = 1 if (served_cnt % 2 == 0) else 2
            desk_doc = "Dr. A. Verma (Desk 1)" if slot == 1 else "Dr. S. Rao (Desk 2)"

            conn.execute("UPDATE opd_queue SET status='COMPLETED', doctor_slot=NULL WHERE status='SERVING' AND doctor_slot=?", (slot,))
            conn.execute("UPDATE opd_queue SET status='SERVING', doctor_slot=?, desk_doctor=?, served_at=? WHERE token_no=?", (slot, desk_doc, now_str, chosen["token_no"]))
            conn.execute("UPDATE hospital_doctors SET allotted_patients = allotted_patients + 1 WHERE doctor_id = ?", (f"DOC-0{slot}",))
            conn.execute("UPDATE clinical_alerts SET acknowledged = 1 WHERE token_no = ?", (chosen["token_no"],))
            conn.execute("UPDATE opd_queue SET wait_min = wait_min + 2 WHERE status='WAITING'")
            rechecks = conn.execute(
                "SELECT token_no, visit_id, wait_min FROM opd_queue WHERE status='WAITING' AND triage_level='3' AND wait_min >= 30 AND recheck_due = 0"
            ).fetchall()
            for rc in rechecks:
                conn.execute("UPDATE opd_queue SET recheck_due=1 WHERE token_no=?", (rc["token_no"],))
                conn.execute(
                    "INSERT INTO clinical_alerts (token_no, visit_id, severity, message, acknowledged, created_at) VALUES (?, ?, 'WARN', ?, 0, ?)",
                    (rc["token_no"], rc["visit_id"], f"Token #{rc['token_no']} (Level 3) waited {rc['wait_min']}m — vitals re-check due", now_str),
                )

    sync_excel_database(db_path, excel_path)
    snap = fetch_queue_snapshot(db_path)
    detail = get_patient_full_record(db_path, served_visit_id) if served_visit_id else None
    return snap, detail


def ack_alert_db(db_path: str, excel_path: str, alert_id: int) -> dict[str, Any]:
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_conn(db_path) as conn:
        row = conn.execute("SELECT token_no FROM clinical_alerts WHERE id = ?", (alert_id,)).fetchone()
        conn.execute("UPDATE clinical_alerts SET acknowledged = 1 WHERE id = ?", (alert_id,))
        if row and row["token_no"] is not None:
            tok = int(row["token_no"])
            conn.execute("UPDATE clinical_alerts SET acknowledged = 1 WHERE token_no = ?", (tok,))
            conn.execute(
                "UPDATE opd_queue SET status = 'DISPATCHED', served_at = ? WHERE token_no = ? AND status = 'WAITING'",
                (now_str, tok),
            )
    sync_excel_database(db_path, excel_path)
    return fetch_queue_snapshot(db_path)


def reset_queue_db(db_path: str, excel_path: str, repo_root: str) -> dict[str, Any]:
    with get_conn(db_path) as conn:
        conn.execute("DELETE FROM clinical_alerts")
        conn.execute("DELETE FROM opd_queue")
        seed_queue_from_files(conn, os.path.join(repo_root, "data"), os.path.join(repo_root, "submission", "H1_predictions.csv"))
    sync_excel_database(db_path, excel_path)
    return fetch_queue_snapshot(db_path)


def log_override_db(
    db_path: str,
    excel_path: str,
    visit_id: str,
    token_no: int | None,
    ai_level: str,
    nurse_level: str,
    action: str,
    reason: str,
) -> list[dict[str, Any]]:
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    pen, _ = compute_evaluate_penalty(ai_level, nurse_level) if action == "OVERRIDE" else (0.0, "")
    with get_conn(db_path) as conn:
        conn.execute(
            """INSERT INTO clinician_overrides (visit_id, token_no, ai_level, nurse_level, action, reason, penalty_cost, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (visit_id, token_no, ai_level, nurse_level, action, reason, pen, now_str),
        )
        if action == "OVERRIDE":
            conn.execute(
                "UPDATE opd_queue SET triage_level = ? WHERE visit_id = ? AND status = 'WAITING'",
                (nurse_level, visit_id),
            )
    sync_excel_database(db_path, excel_path)
    return fetch_overrides_db(db_path)


def fetch_overrides_db(db_path: str) -> list[dict[str, Any]]:
    with get_conn(db_path) as conn:
        rows = conn.execute("SELECT * FROM clinician_overrides ORDER BY id DESC LIMIT 50").fetchall()
    return [
        {
            "id": int(r["id"]),
            "timestamp": r["created_at"][11:19] if len(r["created_at"]) >= 19 else r["created_at"],
            "visit_id": r["visit_id"],
            "token_no": r["token_no"],
            "ai_level": r["ai_level"],
            "nurse_level": r["nurse_level"],
            "action": r["action"],
            "reason": r["reason"],
            "penalty_cost": float(r["penalty_cost"]),
        }
        for r in rows
    ]


def fetch_rectifications_db(db_path: str) -> list[dict[str, Any]]:
    with get_conn(db_path) as conn:
        rows = conn.execute("SELECT * FROM data_rectifications ORDER BY id DESC LIMIT 50").fetchall()
    return [
        {
            "id": int(r["id"]),
            "timestamp": r["created_at"][11:19] if len(r["created_at"]) >= 19 else r["created_at"],
            "visit_id": r["visit_id"],
            "token_no": r["token_no"],
            "old_level": r["old_level"],
            "new_level": r["new_level"],
            "changed_fields": r["changed_fields"],
            "penalty_executed": float(r["penalty_executed"]),
            "penalty_reason": r["penalty_reason"],
        }
        for r in rows
    ]


def inspect_db_table(db_path: str, table_name: str, limit: int = 100) -> dict[str, Any]:
    if table_name not in set(ALL_TABLES):
        raise ValueError(f"Unknown table: {table_name}")
    with get_conn(db_path) as conn:
        schema = [dict(r) for r in conn.execute(f"PRAGMA table_info({table_name})").fetchall()]
        total = conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
        rows = [dict(r) for r in conn.execute(f"SELECT * FROM {table_name} LIMIT ?", (limit,)).fetchall()]
        counts = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ALL_TABLES}
    return {
        "db_path": db_path,
        "engine": "Excel (.xlsx) + SQLite 3 (WAL Mode)",
        "table": table_name,
        "total_rows": int(total),
        "table_counts": counts,
        "columns": [{"name": c["name"], "type": c["type"], "pk": bool(c["pk"])} for c in schema],
        "rows": rows,
    }


def fetch_patient_reports_db(db_path: str, patient_id: str) -> list[dict[str, Any]]:
    pid = (patient_id or "").strip()
    if not pid:
        return []
    with get_conn(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM patient_diagnostic_reports WHERE patient_id = ? ORDER BY report_date DESC, report_id DESC",
            (pid,),
        ).fetchall()
    out = []
    for r in rows:
        item = dict(r)
        try:
            item["details"] = json.loads(item.pop("details_json", "{}"))
        except Exception:
            item["details"] = {}
        out.append(item)
    return out


def get_login_directory(db_path: str) -> dict[str, Any]:
    with get_conn(db_path) as conn:
        docs = [dict(d) for d in conn.execute("SELECT * FROM hospital_doctors ORDER BY doctor_id ASC").fetchall()]
        for d in docs:
            nm = d["name"]
            cnt_q = conn.execute(
                "SELECT COUNT(DISTINCT visit_id) FROM opd_queue WHERE allotted_doctor LIKE ? OR desk_doctor LIKE ?",
                (f"{nm}%", f"{nm}%"),
            ).fetchone()[0]
            cnt_rep = conn.execute(
                "SELECT COUNT(DISTINCT patient_id) FROM patient_diagnostic_reports WHERE ordered_by LIKE ?",
                (f"{nm}%",),
            ).fetchone()[0]
            d["treated_or_assigned_count"] = int(cnt_q) + int(cnt_rep)
            d["diagnostic_patient_count"] = int(cnt_rep)

        nurses = [dict(n) for n in conn.execute("SELECT * FROM nursing_staff ORDER BY nurse_id ASC").fetchall()]

        pat_rows = conn.execute(
            """SELECT DISTINCT patient_id FROM (
                 SELECT patient_id FROM patient_medical_history
                 UNION
                 SELECT patient_id FROM patients_intake WHERE patient_id != ''
               ) ORDER BY patient_id ASC"""
        ).fetchall()
        patients = []
        for pr in pat_rows:
            pid = pr["patient_id"]
            if not pid:
                continue
            pname, page, psex = PATIENT_NAMES_MAP.get(pid, (f"Patient {pid}", None, ""))
            if page is None:
                ir = conn.execute("SELECT age_years, sex FROM patients_intake WHERE patient_id = ? LIMIT 1", (pid,)).fetchone()
                if ir:
                    page, psex = int(ir["age_years"]), str(ir["sex"])
            rep_cnt = conn.execute("SELECT COUNT(*) FROM patient_diagnostic_reports WHERE patient_id = ?", (pid,)).fetchone()[0]
            hist_cnt = conn.execute("SELECT COUNT(*) FROM patient_medical_history WHERE patient_id = ?", (pid,)).fetchone()[0]
            patients.append({
                "patient_id": pid,
                "name": pname,
                "age_years": page,
                "sex": psex,
                "report_count": int(rep_cnt),
                "history_count": int(hist_cnt),
            })

    return {
        "doctors": docs,
        "nurses": nurses,
        "patients": patients,
        "demo_passcode": "careline",
    }


def authenticate_user(db_path: str, role: str, user_id: str, passcode: str) -> dict[str, Any] | None:
    role_u = (role or "").strip().upper()
    uid = (user_id or "").strip().upper()
    pwd = (passcode or "").strip()
    if pwd not in ("careline", "1234", "demo"):
        return None
    with get_conn(db_path) as conn:
        if role_u == "DOCTOR":
            row = conn.execute(
                "SELECT * FROM hospital_doctors WHERE UPPER(doctor_id) = ? OR UPPER(name) = ?",
                (uid, (user_id or "").strip().upper()),
            ).fetchone()
            if not row:
                return None
            return {
                "role": "DOCTOR",
                "user_id": row["doctor_id"],
                "display_name": row["name"],
                "subtitle": f"{row['department']} · {row['specialty']}",
                "department": row["department"],
                "shift_status": row["shift_status"],
            }
        if role_u == "NURSE":
            row = conn.execute(
                "SELECT * FROM nursing_staff WHERE UPPER(nurse_id) = ? OR UPPER(name) = ?",
                (uid, (user_id or "").strip().upper()),
            ).fetchone()
            if not row:
                return None
            return {
                "role": "NURSE",
                "user_id": row["nurse_id"],
                "display_name": row["name"],
                "subtitle": f"{row['station']} · {row['role_title']}",
                "department": row["station"],
                "shift_status": row["shift_status"],
            }
        if role_u == "PATIENT":
            exists = conn.execute(
                """SELECT 1 FROM patients_intake WHERE UPPER(patient_id) = ?
                   UNION SELECT 1 FROM patient_medical_history WHERE UPPER(patient_id) = ?
                   UNION SELECT 1 FROM patient_diagnostic_reports WHERE UPPER(patient_id) = ?
                   LIMIT 1""",
                (uid, uid, uid),
            ).fetchone()
            if not exists:
                return None
            pname, page, psex = PATIENT_NAMES_MAP.get(uid, (f"OPD Patient {uid}", None, ""))
            if page is None:
                ir = conn.execute("SELECT age_years, sex FROM patients_intake WHERE UPPER(patient_id) = ? LIMIT 1", (uid,)).fetchone()
                if ir:
                    page, psex = int(ir["age_years"]), str(ir["sex"])
            return {
                "role": "PATIENT",
                "user_id": uid,
                "display_name": pname,
                "subtitle": f"Patient ID: {uid}" + (f" · {page}y/{psex}" if page is not None else ""),
                "age_years": page,
                "sex": psex,
            }
    return None


def fetch_doctor_portal_db(db_path: str, doctor_id: str) -> dict[str, Any] | None:
    """Strictly return ONLY the patients treated by or allotted to the logged-in doctor."""
    with get_conn(db_path) as conn:
        doc = conn.execute("SELECT * FROM hospital_doctors WHERE UPPER(doctor_id) = ?", (doctor_id.strip().upper(),)).fetchone()
        if not doc:
            return None
        doc_dict = dict(doc)
        dname = doc_dict["name"]

        # Pull ONLY visits allotted to or screened at desk by this doctor
        qrows = conn.execute(
            """SELECT q.*, pi.age_years, pi.age_months, pi.sex, pi.pregnant, pi.arrival_mode,
                      pi.bp_systolic, pi.bp_diastolic, pi.pulse_bpm, pi.temp_c, pi.spo2_pct,
                      pi.chief_complaint, pi.known_conditions, pi.current_medications,
                      ta.confidence, ta.decision_source, ta.level_reasons_json, ta.silent_risk_alert
               FROM opd_queue q
               JOIN patients_intake pi ON pi.visit_id = q.visit_id
               LEFT JOIN triage_assessments ta ON ta.visit_id = q.visit_id
               WHERE q.allotted_doctor LIKE ? OR q.desk_doctor LIKE ?
               ORDER BY q.token_no DESC""",
            (f"{dname}%", f"{dname}%"),
        ).fetchall()

        my_visits = []
        my_visit_ids: set[str] = set()
        my_patient_ids: set[str] = set()
        for r in qrows:
            row = dict(r)
            my_visit_ids.add(row["visit_id"])
            if row["patient_id"]:
                my_patient_ids.add(row["patient_id"])
            row["red_flags"] = json.loads(row.get("red_flags_json") or "[]")
            row["patient_name"] = PATIENT_NAMES_MAP.get(row["patient_id"], (f"Patient {row['patient_id']}", None, None))[0]
            my_visits.append(row)

        # Also include patients whose diagnostic reports were ordered by this doctor (historical treated cases)
        rep_pids = conn.execute(
            "SELECT DISTINCT patient_id FROM patient_diagnostic_reports WHERE ordered_by LIKE ?",
            (f"{dname}%",),
        ).fetchall()
        for rp in rep_pids:
            if rp["patient_id"]:
                my_patient_ids.add(rp["patient_id"])

        active_queue = [v for v in my_visits if v["status"] in ("WAITING", "SERVING")]
        active_queue.sort(key=_priority_key_row)
        treated_patients = [v for v in my_visits if v["status"] in ("COMPLETED", "DISPATCHED")]

        # Include patients treated by this doctor in longitudinal history/diagnostics (outside today's completed queue)
        covered_treated_pids = {v["patient_id"] for v in treated_patients if v.get("patient_id")}
        for pid in sorted(my_patient_ids):
            if pid in covered_treated_pids:
                continue
            hist_row = conn.execute(
                "SELECT * FROM patient_medical_history WHERE patient_id = ? ORDER BY visit_date DESC LIMIT 1",
                (pid,),
            ).fetchone()
            rep_row = conn.execute(
                "SELECT * FROM patient_diagnostic_reports WHERE patient_id = ? AND ordered_by LIKE ? ORDER BY report_date DESC LIMIT 1",
                (pid, f"{dname}%"),
            ).fetchone()
            if hist_row or rep_row:
                pname, page, psex = PATIENT_NAMES_MAP.get(pid, (f"Patient {pid}", None, ""))
                treated_patients.append({
                    "record_mode": "HISTORY",
                    "visit_id": f"HIST-{pid}",
                    "token_no": "-",
                    "patient_id": pid,
                    "patient_name": pname,
                    "age_years": page if page is not None else "-",
                    "sex": psex or "-",
                    "triage_level": hist_row["past_triage_level"] if hist_row else "3",
                    "department": doc_dict["department"],
                    "chief_complaint": hist_row["diagnosis_summary"] if hist_row else rep_row["title"],
                    "bp_systolic": "-", "bp_diastolic": "-", "pulse_bpm": "-", "spo2_pct": "-",
                    "vitals_summary": hist_row["recorded_vitals"] if hist_row else (rep_row["summary"] if rep_row else "-"),
                    "status": "TREATED",
                })

        # Alerts strictly filtered to this doctor's visit_ids
        my_alerts = []
        if my_visit_ids:
            placeholders = ",".join("?" for _ in my_visit_ids)
            arows = conn.execute(
                f"SELECT * FROM clinical_alerts WHERE acknowledged = 0 AND visit_id IN ({placeholders}) ORDER BY id DESC",
                tuple(my_visit_ids),
            ).fetchall()
            for a in arows:
                my_alerts.append({
                    "id": int(a["id"]),
                    "time": a["created_at"][11:19] if len(a["created_at"]) >= 19 else a["created_at"],
                    "severity": a["severity"],
                    "token_no": a["token_no"],
                    "visit_id": a["visit_id"],
                    "message": a["message"],
                })

        # Historical consultations / reports ONLY for this doctor's patients
        patient_summaries = []
        for pid in sorted(my_patient_ids):
            pname, page, psex = PATIENT_NAMES_MAP.get(pid, (f"Patient {pid}", None, ""))
            hist = conn.execute(
                "SELECT * FROM patient_medical_history WHERE patient_id = ? ORDER BY visit_date DESC",
                (pid,),
            ).fetchall()
            reps = conn.execute(
                "SELECT report_id, report_date, report_type, title, status, ordered_by, summary FROM patient_diagnostic_reports WHERE patient_id = ? ORDER BY report_date DESC",
                (pid,),
            ).fetchall()
            visits_for_pid = [v for v in my_visits if v["patient_id"] == pid]
            patient_summaries.append({
                "patient_id": pid,
                "name": pname,
                "age_years": page if page is not None else (visits_for_pid[0]["age_years"] if visits_for_pid else None),
                "sex": psex or (visits_for_pid[0]["sex"] if visits_for_pid else ""),
                "visits": visits_for_pid,
                "history_records": [dict(h) for h in hist],
                "diagnostic_reports_count": len(reps),
            })

        # Overrides and rectifications strictly for this doctor's visits
        my_overrides = []
        my_rectifications = []
        if my_visit_ids:
            placeholders = ",".join("?" for _ in my_visit_ids)
            for r in conn.execute(
                f"SELECT * FROM clinician_overrides WHERE visit_id IN ({placeholders}) ORDER BY id DESC LIMIT 30",
                tuple(my_visit_ids),
            ).fetchall():
                my_overrides.append({
                    "id": int(r["id"]),
                    "timestamp": r["created_at"][11:19] if len(r["created_at"]) >= 19 else r["created_at"],
                    "visit_id": r["visit_id"],
                    "token_no": r["token_no"],
                    "ai_level": r["ai_level"],
                    "nurse_level": r["nurse_level"],
                    "action": r["action"],
                    "reason": r["reason"],
                    "penalty_cost": float(r["penalty_cost"]),
                })
            for r in conn.execute(
                f"SELECT * FROM data_rectifications WHERE visit_id IN ({placeholders}) ORDER BY id DESC LIMIT 30",
                tuple(my_visit_ids),
            ).fetchall():
                my_rectifications.append({
                    "id": int(r["id"]),
                    "timestamp": r["created_at"][11:19] if len(r["created_at"]) >= 19 else r["created_at"],
                    "visit_id": r["visit_id"],
                    "token_no": r["token_no"],
                    "old_level": r["old_level"],
                    "new_level": r["new_level"],
                    "changed_fields": r["changed_fields"],
                    "penalty_executed": float(r["penalty_executed"]),
                    "penalty_reason": r["penalty_reason"],
                })

    return {
        "doctor": doc_dict,
        "alerts": my_alerts,
        "active_queue": active_queue,
        "treated_patients": treated_patients,
        "patient_summaries": patient_summaries,
        "overrides": my_overrides,
        "rectifications": my_rectifications,
    }


def fetch_patient_portal_db(db_path: str, patient_id: str) -> dict[str, Any] | None:
    """Strictly return ONLY the logged-in patient's own queue ticket, visits, history & Lab/Scan/X-Ray/ECG reports."""
    pid = (patient_id or "").strip().upper()
    if not pid:
        return None
    reports = fetch_patient_reports_db(db_path, pid)
    history = fetch_patient_history_db(db_path, pid)

    with get_conn(db_path) as conn:
        qrows = conn.execute(
            """SELECT q.*, pi.age_years, pi.sex, pi.chief_complaint, pi.bp_systolic, pi.bp_diastolic,
                      pi.pulse_bpm, pi.temp_c, pi.spo2_pct, pi.known_conditions, pi.current_medications,
                      ta.confidence, ta.level_reasons_json
               FROM opd_queue q
               JOIN patients_intake pi ON pi.visit_id = q.visit_id
               LEFT JOIN triage_assessments ta ON ta.visit_id = q.visit_id
               WHERE UPPER(q.patient_id) = ?
               ORDER BY q.token_no DESC""",
            (pid,),
        ).fetchall()

    visits = []
    for r in qrows:
        d = dict(r)
        d["red_flags"] = json.loads(d.get("red_flags_json") or "[]")
        d["reasons"] = json.loads(d.get("level_reasons_json") or "[]")
        visits.append(d)

    pname, page, psex = PATIENT_NAMES_MAP.get(pid, (f"Patient {pid}", None, ""))
    if page is None and visits:
        page, psex = visits[0].get("age_years"), visits[0].get("sex", "")

    grouped = {
        "LAB": [r for r in reports if r["report_type"] == "LAB"],
        "SCAN": [r for r in reports if r["report_type"] == "SCAN"],
        "XRAY": [r for r in reports if r["report_type"] == "XRAY"],
        "ECG": [r for r in reports if r["report_type"] == "ECG"],
    }

    return {
        "patient": {
            "patient_id": pid,
            "name": pname,
            "age_years": page,
            "sex": psex,
        },
        "current_visits": [v for v in visits if v["status"] in ("WAITING", "SERVING", "DISPATCHED")],
        "past_opd_visits": [v for v in visits if v["status"] == "COMPLETED"],
        "medical_history": history,
        "reports_by_type": grouped,
        "all_reports_count": len(reports),
    }
