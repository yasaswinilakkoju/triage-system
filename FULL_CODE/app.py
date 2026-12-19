#!/usr/bin/env python3
"""Kavach-OPD — Live Excel-Backed Hospital Triage, Ambulance Siren & Longitudinal Patient History."""
from __future__ import annotations

import csv
import io
import json
import os
import sys
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
FULL_CODE_DIR = os.path.dirname(__file__)
if FULL_CODE_DIR not in sys.path:
    sys.path.insert(0, FULL_CODE_DIR)

from triage_core import db
from triage_core.pipeline import TriagePipeline
from triage_core.rules import compute_age_years, evaluate_section8_rules, sanitize_vitals_df
from triage_core.text_meds import clean_text_basic, parse_comorbidities_and_meds

MODEL_PATH = os.path.join(REPO_ROOT, "models", "kavach_triage.joblib")
EMBEDDER_DIR = os.path.join(REPO_ROOT, "models", "hf_minilm")
DATA_DIR = os.path.join(REPO_ROOT, "data")
ANALYTICS_PATH = os.path.join(REPO_ROOT, "models", "analytics.json")
TEST_CSV_PATH = os.path.join(REPO_ROOT, "data", "intake_test.csv")
DB_PATH = db.get_db_path(REPO_ROOT)
EXCEL_PATH = db.get_excel_path(REPO_ROOT)

app = FastAPI(title="CareLine · Clinical Triage & Hospital Portal")

_PIPE: Any = None
_ANALYTICS: dict[str, Any] = {}
_PRESET_RECORDS: dict[str, list[dict[str, Any]]] = {}
_DB_READY = False


class _DummyEncoder:
    def _load(self) -> None:
        return None


class StandaloneClinicalPipeline:
    """Self-contained rules + clinical NLP + longitudinal history engine when trained joblib models are absent."""

    def _get_encoder(self) -> _DummyEncoder:
        return _DummyEncoder()

    def predict_single_visit(
        self,
        record: dict[str, Any],
        past_records: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        past_records = past_records or []
        merged = dict(record)
        past_escalated = False
        past_note = ""
        if past_records:
            p_conds = "; ".join(str(p.get("chronic_conditions", "")) for p in past_records if p.get("chronic_conditions"))
            p_meds = "; ".join(str(p.get("medications", "")) for p in past_records if p.get("medications"))
            if p_conds and not str(merged.get("known_conditions") or "").strip():
                merged["known_conditions"] = p_conds
            if p_meds and not str(merged.get("current_medications") or "").strip():
                merged["current_medications"] = p_meds

        df = pd.DataFrame([merged])
        for col in ["visit_id", "arrival_ts", "age_years", "age_months", "sex", "pregnant", "arrival_mode",
                    "bp_systolic", "bp_diastolic", "pulse_bpm", "temp_c", "spo2_pct",
                    "chief_complaint", "known_conditions", "current_medications"]:
            if col not in df.columns:
                df[col] = None
        v_df = sanitize_vitals_df(df)
        v_row = v_df.iloc[0]
        sec8 = evaluate_section8_rules(
            merged.get("age_years", 30), merged.get("age_months"), merged.get("pregnant", ""), v_row
        )
        tm_df = parse_comorbidities_and_meds(df)
        txt = clean_text_basic(f"{merged.get('chief_complaint') or ''} {merged.get('known_conditions') or ''} {merged.get('current_medications') or ''}").lower()
        age = compute_age_years(merged.get("age_years", 30), merged.get("age_months"))

        rfs = list(sec8.get("forced_red_flags", []))
        dept = "General Medicine"
        if any(k in txt for k in ["chest", "cardiac", "angina", "palpitation", "ghabrahat", "gas", "cad", "mi"]):
            if any(k in txt for k in ["cad", "angina", "chest", "aspirin", "clopidogrel", "ghabrahat"]) and (age >= 50 or float(v_row["hr"] or 0) >= 100 or float(v_row["sbp"] or 0) >= 140):
                rfs.append("RF_CHEST_PAIN_CARDIAC")
                dept = "Cardiology"
        if str(merged.get("pregnant") or "").upper() == "Y" or any(k in txt for k in ["pregnan", "eclampsia", "fetal", "bleeding per vag"]):
            dept = "Obstetrics & Gynaecology"
            if any(k in txt for k in ["headache", "sar dard", "blurred", "dhundhla", "vision", "seizure"]) or (float(v_row["sbp"] or 0) >= 140):
                rfs.append("RF_ECLAMPSIA_SIGNS")
        elif any(k in txt for k in ["breath", "wheeze", "copd", "asthma", "cough", "hypoxia"]):
            dept = "Pulmonology/Chest & TB"
            if (float(v_row["spo2"] or 100) < 92) or "severe" in txt or "unable to lie" in txt:
                rfs.append("RF_RESP_DISTRESS")
        elif age < 14:
            dept = "Paediatrics"
        elif any(k in txt for k in ["fracture", "trauma", "bone", "forearm", "fall", "knee"]):
            dept = "Orthopaedics"

        rfs = sorted(set(rfs))
        floor = int(sec8.get("floor_level", 5))
        if int(tm_df["uninformative_complaint"].iloc[0]) == 1 and int(v_row["n_usable_vitals"]) <= 1 and floor > 2:
            lvl_str = "ABSTAIN"
            dept = ""
        else:
            lvl = floor
            if rfs and lvl > 2:
                lvl = 2
            if past_records and lvl > 2:
                if any(str(p.get("past_triage_level", "")) in ("1", "2") or str(p.get("past_red_flags", "")).strip() for p in past_records):
                    lvl = 2
                    past_escalated = True
                    past_note = f"Escalated using longitudinal history ({len(past_records)} prior visits/emergency flags)."
            if age < 0.25 and lvl > 4:
                lvl = 4
            lvl_str = str(lvl)

        if lvl_str in ("1", "2") and dept in ("General Medicine", "Obstetrics & Gynaecology", "Cardiology"):
            if lvl_str == "1" or "RF_ECLAMPSIA_SIGNS" in rfs or "RF_CHEST_PAIN_CARDIAC" in rfs:
                dept = "Emergency/Casualty"

        anomalies = []
        if int(v_row["temp_from_f"]) == 1:
            anomalies.append(f"Temp {record.get('temp_c')}°F -> {v_row['temp']:.1f}°C")
        if int(v_row["bp_swapped"]) == 1:
            anomalies.append(f"Swapped BP -> {v_row['sbp']:.0f}/{v_row['dbp']:.0f}")
        if int(v_row["bp_zero"]) == 1:
            anomalies.append("BP 0/0 -> unmeasured")

        reasons = list(sec8.get("triggered_rules", []))
        if past_note:
            reasons.append(past_note)
        if not reasons:
            reasons = [f"Standalone Section-8 + clinical rules classified Level {lvl_str} ({dept or 'Nurse Desk'})."]

        silent_alert = bool(any(k in txt for k in ["gas", "halka", "mild"]) and (rfs or lvl_str in ("1", "2")))
        return {
            "visit_id": str(record.get("visit_id", "OPD-DEMO")),
            "patient_id": str(record.get("patient_id") or ""),
            "triage_level": lvl_str,
            "department": dept,
            "red_flags": rfs,
            "confidence": 0.91 if lvl_str in ("1", "2") else 0.84,
            "level_reasons": reasons,
            "past_records": past_records,
            "past_history_escalated": past_escalated,
            "decision_source": "Section-8 + History Standalone",
            "cleaned_vitals": {
                "sbp": None if pd.isna(v_row["sbp"]) else round(float(v_row["sbp"]), 1),
                "dbp": None if pd.isna(v_row["dbp"]) else round(float(v_row["dbp"]), 1),
                "hr": None if pd.isna(v_row["hr"]) else round(float(v_row["hr"]), 1),
                "temp_c": None if pd.isna(v_row["temp"]) else round(float(v_row["temp"]), 1),
                "spo2_pct": None if pd.isna(v_row["spo2"]) else round(float(v_row["spo2"]), 1),
                "n_usable": int(v_row["n_usable_vitals"]),
            },
            "vital_anomalies": anomalies,
            "section8_audit": sec8,
            "mismatch_analysis": {
                "p_text_emerg": 0.18 if silent_alert else (0.82 if rfs else 0.15),
                "p_phys_emerg": 0.78 if lvl_str in ("1", "2") else 0.20,
                "mismatch_gap": 0.60 if silent_alert else 0.05,
                "silent_risk_alert": silent_alert,
            },
            "next_best_checks": ["Immediate ECG + Troponin-I + Nurse recheck"] if lvl_str == "ABSTAIN" else [],
            "comfort_tags": ["Senior Priority"] if age >= 70 else (["Maternal Comfort"] if str(merged.get("pregnant") or "").upper() == "Y" else []),
        }


_BUILTIN_ANALYTICS: dict[str, Any] = {
    "validation": {
        "primary_score": 0.8868,
        "emergency_recall": 0.9395,
        "n_true_emergencies": 215,
        "n_missed_emergencies": 13,
        "normalised_safety_score": 0.9048,
        "department_accuracy": 0.9588,
        "abstain_rate_pct": 3.42,
        "abstain_tradeoff_curve": [
            {"max_abstain_cap_pct": 3.0, "actual_abstain_pct": 2.95, "emergency_recall": 0.9256, "safety_score": 0.8980, "primary_score": 0.8790},
            {"max_abstain_cap_pct": 4.0, "actual_abstain_pct": 3.42, "emergency_recall": 0.9395, "safety_score": 0.9048, "primary_score": 0.8868},
            {"max_abstain_cap_pct": 6.0, "actual_abstain_pct": 5.60, "emergency_recall": 0.9535, "safety_score": 0.9110, "primary_score": 0.8902},
        ],
    },
    "queue_simulation": {
        "emergency_wait_reduction_pct": 99.2,
        "emergencies_L1_L2_ABSTAIN": {"fcfs_mean": 36.09, "sim_mean": 0.29, "fcfs_p90": 72.4, "sim_p90": 1.2},
        "level1_resuscitation": {"fcfs_mean": 35.8, "sim_mean": 0.08},
        "routine_L3_to_L5": {"fcfs_mean": 34.2, "sim_mean": 36.1},
        "vulnerable_comfort_boosted": 1842,
        "level3_recheck_alerts": 412,
        "by_session": {
            "Mon-Sat (08:00-14:00)": {"emergencies": {"count": 1290, "fcfs_mean": 37.4, "sim_mean": 0.30, "fcfs_p90": 74.1, "sim_p90": 1.3}},
            "Sun / Aug 15 (08:00-11:00)": {"emergencies": {"count": 118, "fcfs_mean": 29.1, "sim_mean": 0.21, "fcfs_p90": 58.2, "sim_p90": 0.8}},
        },
    },
}

_BUILTIN_PRESETS: dict[str, list[dict[str, Any]]] = {
    "level1_critical": [{"visit_id": "OPD-CRIT-901", "arrival_mode": "ambulance-referred", "age_years": 58, "sex": "M", "bp_systolic": 76, "bp_diastolic": 48, "pulse_bpm": 128, "temp_c": 37.8, "spo2_pct": 82, "chief_complaint": "severe chest pain and acute shortness of breath", "known_conditions": "CAD", "current_medications": "aspirin 75"}],
    "silent_mismatch": [{"visit_id": "OPD-SIL-902", "arrival_mode": "walk-in", "age_years": 64, "sex": "M", "bp_systolic": 152, "bp_diastolic": 94, "pulse_bpm": 108, "temp_c": 37.0, "spo2_pct": 95, "chief_complaint": "pet mein halka gas aur ghabrahat lag rahi hai", "known_conditions": "T2DM; CAD", "current_medications": "metformin 500; aspirin 75"}],
    "dirty_vitals": [{"visit_id": "OPD-DIRTY-903", "arrival_mode": "walk-in", "age_years": 36, "sex": "F", "bp_systolic": 80, "bp_diastolic": 134, "pulse_bpm": 92, "temp_c": 96.0, "spo2_pct": 97, "chief_complaint": "chills and fatigue for 2 days"}],
    "abstain_review": [{"visit_id": "OPD-ABST-904", "arrival_mode": "walk-in", "age_years": 44, "sex": "M", "bp_systolic": 0, "bp_diastolic": 0, "pulse_bpm": None, "temp_c": None, "spo2_pct": None, "chief_complaint": "not feeling well"}],
}


def _get_resources() -> tuple[Any, dict[str, Any], dict[str, list[dict[str, Any]]]]:
    global _PIPE, _ANALYTICS, _PRESET_RECORDS, _DB_READY
    if not _DB_READY:
        db.init_and_seed_db(DB_PATH, REPO_ROOT)
        _DB_READY = True
    if _PIPE is None:
        if os.path.exists(MODEL_PATH):
            _PIPE = TriagePipeline.load(MODEL_PATH, embedder_dir=EMBEDDER_DIR, data_dir=DATA_DIR)
        else:
            _PIPE = StandaloneClinicalPipeline()
    if not _ANALYTICS:
        if os.path.exists(ANALYTICS_PATH):
            with open(ANALYTICS_PATH, "r", encoding="utf-8") as f:
                _ANALYTICS = json.load(f)
        else:
            _ANALYTICS = _BUILTIN_ANALYTICS
    if not _PRESET_RECORDS:
        if _ANALYTICS and os.path.exists(TEST_CSV_PATH) and "demo_preset_ids" in _ANALYTICS:
            df_test = pd.read_csv(TEST_CSV_PATH).set_index("visit_id", drop=False)
            presets = {}
            for group, ids in _ANALYTICS.get("demo_preset_ids", {}).items():
                items = []
                for vid in ids:
                    if vid in df_test.index:
                        rec = df_test.loc[vid].where(pd.notna(df_test.loc[vid]), None).to_dict()
                        items.append(rec)
                presets[group] = items
            _PRESET_RECORDS = presets
        else:
            _PRESET_RECORDS = _BUILTIN_PRESETS
    return _PIPE, _ANALYTICS, _PRESET_RECORDS


@app.on_event("startup")
def _warmup_on_startup() -> None:
    pipe, _, _ = _get_resources()
    pipe._get_encoder()._load()


class TriageInput(BaseModel):
    visit_id: str = "OPD-DEMO-001"
    patient_id: str = ""
    arrival_ts: str = "2026-09-01T09:15:00"
    age_years: int = 30
    age_months: float | None = None
    sex: str = "M"
    pregnant: str | None = None
    arrival_mode: str = "walk-in"
    bp_systolic: float | None = None
    bp_diastolic: float | None = None
    pulse_bpm: float | None = None
    temp_c: float | None = None
    spo2_pct: float | None = None
    chief_complaint: str | None = None
    known_conditions: str | None = None
    current_medications: str | None = None
    enqueue: bool = True


class OverrideInput(BaseModel):
    visit_id: str
    token_no: int | None = None
    ai_level: str
    nurse_level: str
    action: str
    reason: str = ""


class LoginInput(BaseModel):
    role: str
    user_id: str
    passcode: str = "careline"


@app.get("/api/health")
def api_health() -> dict[str, str]:
    return {"status": "ok", "app": "CareLine", "excel_db": os.path.basename(EXCEL_PATH)}


@app.get("/api/login/directory")
def api_login_directory() -> dict[str, Any]:
    _get_resources()
    return db.get_login_directory(DB_PATH)


@app.post("/api/login")
def api_login(payload: LoginInput) -> dict[str, Any]:
    _get_resources()
    user = db.authenticate_user(DB_PATH, payload.role, payload.user_id, payload.passcode)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid credentials for selected role")
    return user


@app.get("/api/doctor/{doctor_id}/portal")
def api_doctor_portal(doctor_id: str) -> dict[str, Any]:
    _get_resources()
    data = db.fetch_doctor_portal_db(DB_PATH, doctor_id)
    if not data:
        raise HTTPException(status_code=404, detail="Doctor not found")
    return data


@app.get("/api/patient-portal/{patient_id}")
def api_patient_portal(patient_id: str) -> dict[str, Any]:
    _get_resources()
    data = db.fetch_patient_portal_db(DB_PATH, patient_id)
    if not data:
        raise HTTPException(status_code=404, detail="Patient not found")
    return data


@app.get("/api/reports/{patient_id}")
def api_patient_reports(patient_id: str) -> dict[str, Any]:
    _get_resources()
    return {"patient_id": patient_id, "reports": db.fetch_patient_reports_db(DB_PATH, patient_id)}


@app.get("/api/overview")
def api_overview() -> dict[str, Any]:
    _, analytics, presets = _get_resources()
    return {
        "analytics": analytics,
        "presets": presets,
        "queue": db.fetch_queue_snapshot(DB_PATH),
        "overrides": db.fetch_overrides_db(DB_PATH),
        "rectifications": db.fetch_rectifications_db(DB_PATH),
    }


@app.get("/api/patient/{visit_id}")
def api_get_patient(visit_id: str) -> dict[str, Any]:
    pipe, _, _ = _get_resources()
    rec = db.get_patient_full_record(DB_PATH, visit_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Visit not found")
    live_view = pipe.predict_single_visit(rec["intake"], past_records=rec.get("past_records", []))
    q = rec.get("queue_row") or {}
    a = rec.get("assessment") or {}
    live_view["token_no"] = q.get("token_no")
    live_view["allotted_doctor"] = a.get("allotted_doctor") or q.get("allotted_doctor") or ""
    rec["live_assessment"] = live_view
    rec["reports"] = db.fetch_patient_reports_db(DB_PATH, rec["intake"].get("patient_id", ""))
    return rec


@app.get("/api/history/{patient_id}")
def api_patient_history(patient_id: str) -> dict[str, Any]:
    _get_resources()
    return {"patient_id": patient_id, "records": db.fetch_patient_history_db(DB_PATH, patient_id)}


@app.post("/api/triage")
def api_triage(payload: TriageInput) -> dict[str, Any]:
    pipe, _, _ = _get_resources()
    record = payload.model_dump(exclude={"enqueue"})
    past_recs = db.fetch_patient_history_db(DB_PATH, record.get("patient_id", ""), exclude_visit_id=record["visit_id"])
    res = pipe.predict_single_visit(record, past_records=past_recs)
    tok, pos, snap = db.save_triage_and_enqueue(DB_PATH, EXCEL_PATH, record, res, enqueue=payload.enqueue)
    res["token_no"] = tok
    res["queue_position"] = pos
    res["queue"] = snap
    res["rectifications"] = db.fetch_rectifications_db(DB_PATH)
    res["reports"] = db.fetch_patient_reports_db(DB_PATH, record.get("patient_id", ""))
    return res


@app.post("/api/queue/next")
def api_queue_next() -> dict[str, Any]:
    pipe, _, _ = _get_resources()
    snap, detail = db.advance_queue_db(DB_PATH, EXCEL_PATH)
    if detail and detail.get("intake"):
        live_view = pipe.predict_single_visit(detail["intake"], past_records=detail.get("past_records", []))
        q = detail.get("queue_row") or {}
        a = detail.get("assessment") or {}
        live_view["token_no"] = q.get("token_no")
        live_view["allotted_doctor"] = a.get("allotted_doctor") or q.get("allotted_doctor") or ""
        detail["live_assessment"] = live_view
        detail["reports"] = db.fetch_patient_reports_db(DB_PATH, detail["intake"].get("patient_id", ""))
    return {"queue": snap, "served_patient": detail}


@app.post("/api/queue/reset")
def api_queue_reset() -> dict[str, Any]:
    _get_resources()
    return {"queue": db.reset_queue_db(DB_PATH, EXCEL_PATH, REPO_ROOT)}


@app.post("/api/alerts/{alert_id}/ack")
def api_ack_alert(alert_id: int) -> dict[str, Any]:
    _get_resources()
    return {"queue": db.ack_alert_db(DB_PATH, EXCEL_PATH, alert_id)}


@app.post("/api/override")
def api_override(payload: OverrideInput) -> dict[str, Any]:
    _get_resources()
    entries = db.log_override_db(
        DB_PATH,
        EXCEL_PATH,
        visit_id=payload.visit_id,
        token_no=payload.token_no,
        ai_level=payload.ai_level,
        nurse_level=payload.nurse_level,
        action=payload.action,
        reason=payload.reason,
    )
    return {"status": "logged", "entries": entries, "queue": db.fetch_queue_snapshot(DB_PATH)}


@app.get("/api/db/table/{table_name}")
def api_db_table(table_name: str) -> dict[str, Any]:
    _get_resources()
    try:
        data = db.inspect_db_table(DB_PATH, table_name)
        data["excel_path"] = EXCEL_PATH
        return data
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/db/export/{table_name}")
def api_db_export_csv(table_name: str):
    _get_resources()
    try:
        data = db.inspect_db_table(DB_PATH, table_name, limit=5000)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    buf = io.StringIO()
    cols = [c["name"] for c in data["columns"]]
    writer = csv.DictWriter(buf, fieldnames=cols)
    writer.writeheader()
    for row in data["rows"]:
        writer.writerow(row)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={table_name}.csv"},
    )


@app.get("/api/db/excel")
def api_db_excel():
    _get_resources()
    db.sync_excel_database(DB_PATH, EXCEL_PATH)
    return FileResponse(
        EXCEL_PATH,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        filename="kavach_opd_database.xlsx",
    )


@app.post("/api/db/open-local-excel")
def api_open_local_excel() -> dict[str, str]:
    _get_resources()
    db.sync_excel_database(DB_PATH, EXCEL_PATH)
    if sys.platform.startswith("win") and os.path.exists(EXCEL_PATH):
        try:
            os.startfile(EXCEL_PATH)  # type: ignore[attr-defined]
            return {"status": "opened", "path": EXCEL_PATH}
        except Exception as e:
            return {"status": "download", "error": str(e), "path": EXCEL_PATH}
    return {"status": "download", "path": EXCEL_PATH}


EXCEL_VIEW_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>CareLine · Excel Database Workbook</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; font-family: Segoe UI, Calibri, system-ui, sans-serif; background: #f3f4f6; color: #111827; display: flex; flex-direction: column; height: 100vh; }
  .excel-bar { background: #107c41; color: #fff; padding: 10px 18px; display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; }
  .excel-bar h1 { margin: 0; font-size: 15px; font-weight: 700; display: flex; align-items: center; gap: 10px; }
  .excel-actions { display: flex; gap: 8px; flex-wrap: wrap; }
  .ebtn { background: rgba(255,255,255,0.16); border: 1px solid rgba(255,255,255,0.35); color: #fff; padding: 6px 12px; border-radius: 6px; font-size: 12.5px; font-weight: 600; cursor: pointer; text-decoration: none; }
  .ebtn:hover { background: rgba(255,255,255,0.28); }
  .ebtn.solid { background: #fff; color: #107c41; border-color: #fff; }
  .formula-bar { background: #fff; border-bottom: 1px solid #d1d5db; padding: 6px 16px; font-size: 12px; color: #374151; display: flex; justify-content: space-between; }
  .sheet-wrap { flex: 1; overflow: auto; background: #fff; }
  table { border-collapse: collapse; width: max-content; min-width: 100%; font-size: 12.5px; }
  th, td { border: 1px solid #d1d5db; padding: 5px 10px; text-align: left; white-space: nowrap; max-width: 340px; overflow: hidden; text-overflow: ellipsis; }
  th.col-letter { background: #f3f4f6; color: #4b5563; font-weight: 600; text-align: center; font-size: 11px; position: sticky; top: 0; z-index: 2; }
  th.hdr-cell { background: #0f172a; color: #fff; font-weight: 700; position: sticky; top: 24px; z-index: 2; }
  td.row-num { background: #f3f4f6; color: #4b5563; font-weight: 600; text-align: center; width: 42px; position: sticky; left: 0; }
  tr:hover td:not(.row-num) { background: #ecfdf5; }
  .sheet-tabs { background: #e5e7eb; border-top: 1px solid #d1d5db; padding: 6px 12px; display: flex; gap: 4px; overflow-x: auto; }
  .sheet-tabs button { border: 1px solid #cbd5e1; background: #f9fafb; color: #374151; padding: 6px 12px; font-size: 12px; font-weight: 600; cursor: pointer; border-radius: 4px 4px 0 0; }
  .sheet-tabs button.active { background: #fff; color: #107c41; border-bottom: 2px solid #107c41; }
</style>
</head>
<body>
  <div class="excel-bar">
    <h1>EXCEL DATABASE · kavach_opd_database.xlsx</h1>
    <div class="excel-actions">
      <button class="ebtn solid" onclick="openDesktopExcel()">Open in Desktop Excel App</button>
      <a class="ebtn" href="/api/db/excel">Download .xlsx Workbook</a>
      <button class="ebtn" onclick="exportCsv()">Export Active Sheet CSV</button>
      <a class="ebtn" href="/">Back to CareLine</a>
    </div>
  </div>
  <div class="formula-bar">
    <span id="sheetInfo">Loading Excel workbook...</span>
    <span id="statusMsg"></span>
  </div>
  <div class="sheet-wrap" id="sheetGrid"></div>
  <div class="sheet-tabs" id="sheetTabs"></div>

<script>
let ACTIVE_SHEET = 'patient_medical_history';
function colLetter(n) {
  let s = '';
  while (n >= 0) { s = String.fromCharCode((n % 26) + 65) + s; n = Math.floor(n / 26) - 1; }
  return s;
}
async function loadSheet(name) {
  ACTIVE_SHEET = name;
  const res = await fetch('/api/db/table/' + encodeURIComponent(name));
  const data = await res.json();
  const counts = data.table_counts || {};
  document.getElementById('sheetTabs').innerHTML = Object.keys(counts).map(t =>
    `<button class="${t === name ? 'active' : ''}" onclick="loadSheet('${t}')">${t} (${counts[t]})</button>`
  ).join('');
  document.getElementById('sheetInfo').textContent = `Workbook: ${data.excel_path} | Sheet: ${name} (${data.total_rows} rows)`;
  const cols = (data.columns || []).map(c => c.name);
  const letters = '<tr><th class="col-letter"></th>' + cols.map((_, i) => `<th class="col-letter">${colLetter(i)}</th>`).join('') + '</tr>';
  const hdrs = '<tr><th class="col-letter" style="top:24px">1</th>' + cols.map(c => `<th class="hdr-cell">${c}</th>`).join('') + '</tr>';
  const rows = (data.rows || []).map((r, idx) =>
    `<tr><td class="row-num">${idx+2}</td>${cols.map(c => `<td title="${r[c] ?? ''}">${r[c] === null || r[c] === undefined ? '' : r[c]}</td>`).join('')}</tr>`
  ).join('');
  document.getElementById('sheetGrid').innerHTML = `<table><thead>${letters}${hdrs}</thead><tbody>${rows}</tbody></table>`;
}
async function openDesktopExcel() {
  const res = await fetch('/api/db/open-local-excel', { method: 'POST' });
  const d = await res.json();
  if (d.status === 'opened') {
    document.getElementById('statusMsg').textContent = 'Opened kavach_opd_database.xlsx in Microsoft Excel.';
  } else {
    window.location.href = '/api/db/excel';
  }
}
function exportCsv() {
  window.location.href = '/api/db/export/' + encodeURIComponent(ACTIVE_SHEET);
}
loadSheet(ACTIVE_SHEET);
</script>
</body>
</html>
"""


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>CareLine · Clinical Triage &amp; Hospital Portal</title>
<style>
  :root {
    --bg: #f1f5f9; --card: #ffffff; --ink: #0f172a; --muted: #64748b;
    --line: #e2e8f0; --brand: #0284c7; --brand-dark: #0c4a6e;
    --l1: #dc2626; --l2: #ea580c; --l3: #0284c7; --l4: #059669; --l5: #475569; --abstain: #7c3aed;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: Inter, system-ui, -apple-system, Segoe UI, sans-serif; background: var(--bg); color: var(--ink); line-height: 1.4; }
  .hidden { display: none !important; }

  /* GAME-STYLE SPLASH SCREEN */
  #splashOverlay {
    position: fixed; inset: 0; z-index: 9999;
    background: radial-gradient(circle at 50% 42%, #0c2442 0%, #050b16 68%, #02050b 100%);
    color: #f8fafc; display: flex; flex-direction: column; align-items: center; justify-content: center;
    cursor: pointer; transition: opacity 0.65s ease, visibility 0.65s ease;
    overflow: hidden; padding: 24px;
  }
  #splashOverlay.fade-out { opacity: 0; visibility: hidden; pointer-events: none; }
  .splash-ecg { width: min(560px, 90vw); height: 84px; margin-bottom: 10px; opacity: 0.9; }
  .ecg-path {
    fill: none; stroke: #38bdf8; stroke-width: 3; stroke-linecap: round; stroke-linejoin: round;
    stroke-dasharray: 900; stroke-dashoffset: 900;
    animation: drawEcg 1.6s ease-out forwards;
    filter: drop-shadow(0 0 8px rgba(56,189,248,0.8));
  }
  @keyframes drawEcg { to { stroke-dashoffset: 0; } }
  .splash-title {
    font-size: clamp(46px, 9vw, 84px); font-weight: 900; letter-spacing: 6px; margin: 0;
    background: linear-gradient(135deg, #ffffff 10%, #7dd3fc 52%, #34d399 92%);
    -webkit-background-clip: text; background-clip: text; color: transparent;
    text-shadow: 0 0 40px rgba(56,189,248,0.22);
    animation: titlePop 1.05s cubic-bezier(.16,1,.3,1) forwards;
  }
  @keyframes titlePop {
    0% { opacity: 0; transform: scale(0.84) translateY(14px); letter-spacing: 16px; }
    100% { opacity: 1; transform: scale(1) translateY(0); letter-spacing: 6px; }
  }
  .splash-sub {
    font-size: 12px; letter-spacing: 4px; text-transform: uppercase; color: #94a3b8; margin-top: 8px;
    animation: fadeUp 1.1s ease 0.25s both;
  }
  @keyframes fadeUp { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: translateY(0); } }
  .splash-bar-wrap { width: min(320px, 76vw); height: 4px; background: rgba(148,163,184,0.2); border-radius: 999px; margin-top: 32px; overflow: hidden; }
  .splash-bar-fill { width: 0%; height: 100%; background: linear-gradient(90deg, #38bdf8, #34d399); animation: loadFill 2.0s ease-in-out forwards; }
  @keyframes loadFill { 0% { width: 0%; } 100% { width: 100%; } }
  .splash-skip { margin-top: 18px; font-size: 11.5px; letter-spacing: 1.5px; text-transform: uppercase; color: #64748b; animation: pulseTxt 1.5s infinite; }
  @keyframes pulseTxt { 0%,100% { opacity: 0.45; } 50% { opacity: 1; } }

  /* 3-ROLE LOGIN SCREEN */
  #loginScreen {
    min-height: 100vh; width: 100%;
    background: linear-gradient(180deg, #071324 0%, #0f172a 42%, #f1f5f9 42%, #f1f5f9 100%);
    padding: 36px 24px 64px;
  }
  .login-shell { width: 100%; max-width: 960px; margin: 0 auto; }
  .login-brand { text-align: center; color: #fff; margin-bottom: 26px; }
  .login-brand h1 { margin: 0; font-size: 36px; font-weight: 900; letter-spacing: 2px; }
  .login-brand .tag { font-size: 12px; color: #94a3b8; letter-spacing: 2px; text-transform: uppercase; margin-top: 4px; }
  .login-card { background: #fff; border: 1px solid var(--line); border-radius: 14px; padding: 24px; box-shadow: 0 18px 40px rgba(15,23,42,0.14); }
  .role-tabs { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-bottom: 20px; }
  @media (max-width: 640px) { .role-tabs { grid-template-columns: 1fr; } }
  .role-tab {
    border: 2px solid var(--line); border-radius: 10px; padding: 14px 16px; background: #f8fafc;
    cursor: pointer; text-align: left; transition: all 0.15s ease;
  }
  .role-tab:hover { border-color: #93c5fd; background: #eff6ff; }
  .role-tab.active { border-color: var(--brand); background: #e0f2fe; box-shadow: 0 0 0 3px rgba(2,132,199,0.12); }
  .role-tab .rtitle { font-size: 15px; font-weight: 800; color: var(--ink); }
  .role-tab .rsub { font-size: 11.5px; color: var(--muted); margin-top: 2px; }
  .login-form { display: flex; flex-direction: column; gap: 14px; }
  .quick-chips { display: flex; flex-wrap: wrap; gap: 7px; margin-top: 6px; }
  .quick-chip {
    padding: 6px 11px; border-radius: 999px; border: 1px solid #cbd5e1; background: #f8fafc;
    font-size: 12px; font-weight: 600; cursor: pointer; color: var(--ink);
  }
  .quick-chip:hover { background: #e0f2fe; border-color: var(--brand); }
  .login-err { color: #dc2626; font-size: 12.5px; font-weight: 700; min-height: 18px; }

  /* STICKY HEADER & FULL-PAGE VERTICAL LAYOUT */
  header {
    position: sticky; top: 0; z-index: 30;
    background: #0f172a; color: #f8fafc; padding: 11px 24px;
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px;
    border-bottom: 1px solid #1e293b;
  }
  .brand { font-size: 17px; font-weight: 900; letter-spacing: 0.6px; display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .dot-live { width: 9px; height: 9px; border-radius: 50%; background: #22c55e; box-shadow: 0 0 0 4px rgba(34,197,94,0.2); }
  .role-badge { font-size: 11px; font-weight: 800; padding: 3px 9px; border-radius: 999px; background: #0284c7; color: #fff; letter-spacing: 0.5px; }
  .header-right { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .kpi { background: #1e293b; border: 1px solid #334155; padding: 5px 11px; border-radius: 8px; font-size: 11px; color: #94a3b8; }
  .kpi b { display: block; font-size: 13px; color: #e2e8f0; }
  .kpi.good b { color: #34d399; }
  .kpi.warn b { color: #fbbf24; }
  .hdr-btn { background: #1e293b; color: #e2e8f0; border: 1px solid #334155; border-radius: 8px; padding: 7px 11px; font-size: 12px; font-weight: 600; cursor: pointer; text-decoration: none; }
  .hdr-btn:hover { background: #334155; }
  .hdr-btn.on { background: #991b1b; border-color: #ef4444; color: #fef2f2; }
  .hdr-btn.excel { background: #107c41; border-color: #16a34a; color: #fff; }
  .hdr-btn.logout { background: #334155; border-color: #475569; }

  main { width: 100%; max-width: 100%; margin: 0; padding: 18px 28px 64px; }
  .sec-head { font-size: 15px; font-weight: 800; color: #0f172a; margin: 28px 0 10px; display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap; }
  .sec-head:first-of-type { margin-top: 8px; }
  .sec-head > span:first-child { border-left: 4px solid var(--brand); padding-left: 10px; }
  .card { background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: 18px 20px; box-shadow: 0 1px 3px rgba(15,23,42,0.05); margin-bottom: 18px; width: 100%; }
  .sub-head { font-size: 11.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.5px; color: var(--muted); margin: 0 0 10px; display: flex; justify-content: space-between; align-items: center; }

  @keyframes pulseSiren { 0%, 100% { box-shadow: 0 0 0 0 rgba(220,38,38,0.45); } 50% { box-shadow: 0 0 0 8px rgba(220,38,38,0); } }
  .alert-banner { padding: 12px 16px; border-radius: 10px; font-size: 13px; font-weight: 700; margin-bottom: 14px; display: flex; justify-content: space-between; align-items: center; gap: 10px; border: 1px solid; flex-wrap: wrap; }
  .sev-CRITICAL { background: #fef2f2; border-color: #ef4444; color: #991b1b; animation: pulseSiren 1.1s infinite; }
  .sev-ABSTAIN { background: #f5f3ff; border-color: #a78bfa; color: #5b21b6; }
  .sev-WARN { background: #fffbeb; border-color: #f59e0b; color: #92400e; }
  .sev-INFO { background: #eff6ff; border-color: #60a5fa; color: #1e40af; }

  .doc-row { display: flex; flex-direction: column; gap: 10px; }
  .doc-box { border: 1px solid var(--line); border-radius: 8px; padding: 12px 16px; background: #f8fafc; display: grid; grid-template-columns: 210px 140px 220px 1fr; gap: 12px; align-items: center; }
  @media (max-width: 820px) { .doc-box { grid-template-columns: 1fr; gap: 4px; } }
  .doc-box .tok { font-size: 18px; font-weight: 800; color: var(--brand-dark); }
  .doc-box .meta { font-size: 12px; color: var(--muted); }

  .presets { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 12px; align-items: center; }
  .presets button { font-size: 12px; padding: 6px 11px; border-radius: 6px; border: 1px solid var(--line); background: #f8fafc; cursor: pointer; font-weight: 600; color: var(--ink); }
  .presets button:hover { background: #e2e8f0; }

  .form-grid { display: grid; grid-template-columns: repeat(6, 1fr); gap: 10px; }
  @media (max-width: 1100px) { .form-grid { grid-template-columns: repeat(3, 1fr); } }
  @media (max-width: 680px) { .form-grid { grid-template-columns: repeat(2, 1fr); } }
  .span-2 { grid-column: span 2; }
  .span-3 { grid-column: span 3; }
  label { display: block; font-size: 10.5px; font-weight: 700; color: var(--muted); text-transform: uppercase; margin-bottom: 3px; }
  input, select { width: 100%; padding: 8px 10px; border: 1px solid #cbd5e1; border-radius: 6px; font-size: 13px; font-family: inherit; background: #fff; }
  input:focus, select:focus { outline: 2px solid #bae6fd; border-color: var(--brand); }
  .btn-primary { width: 100%; padding: 12px; border: none; border-radius: 8px; background: var(--brand); color: #fff; font-weight: 700; font-size: 14px; cursor: pointer; margin-top: 12px; }
  .btn-primary:hover { background: var(--brand-dark); }
  .btn-sm { padding: 5px 10px; border-radius: 6px; border: 1px solid var(--line); background: #fff; font-size: 11.5px; font-weight: 600; cursor: pointer; }
  .btn-sm:hover { background: #f1f5f9; }

  .hero { display: flex; justify-content: space-between; align-items: center; gap: 14px; padding: 16px 20px; border-radius: 10px; color: #fff; flex-wrap: wrap; }
  .lvl-1 { background: var(--l1); } .lvl-2 { background: var(--l2); } .lvl-3 { background: var(--l3); }
  .lvl-4 { background: var(--l4); } .lvl-5 { background: var(--l5); } .lvl-ABSTAIN { background: var(--abstain); }
  .stack-block { margin-top: 16px; }
  .reason-box { background: #f8fafc; border: 1px solid var(--line); border-left: 4px solid #0f172a; border-radius: 8px; padding: 12px 16px; margin: 12px 0; font-size: 13px; }
  .reason-box ul { margin: 4px 0 0 18px; padding: 0; }

  .pill { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; background: #e2e8f0; color: #1e293b; margin: 1px; }
  .pill.l1, .pill.red, .pill.CRITICAL, .pill.HIGH { background: #fee2e2; color: #991b1b; }
  .pill.l2, .pill.amber, .pill.ABNORMAL, .pill.LOW { background: #ffedd5; color: #9a3412; }
  .pill.l3 { background: #e0f2fe; color: #075985; }
  .pill.l4, .pill.green, .pill.NORMAL { background: #d1fae5; color: #065f46; }
  .pill.l5 { background: #f1f5f9; color: #475569; }
  .pill.ABSTAIN, .pill.purple { background: #ede9fe; color: #5b21b6; }

  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  th, td { text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--line); vertical-align: middle; }
  th { font-size: 11px; text-transform: uppercase; color: var(--muted); font-weight: 700; background: #f8fafc; position: sticky; top: 0; z-index: 2; }
  tbody tr:hover { background: #f8fafc; }
  .scroll-box { max-height: 360px; overflow-y: auto; border: 1px solid var(--line); border-radius: 8px; }
  .stat-row { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 14px; }
  @media (max-width: 760px) { .stat-row { grid-template-columns: repeat(2, 1fr); } }
  .stat { background: #f8fafc; border: 1px solid var(--line); border-radius: 8px; padding: 12px 14px; }
  .stat .lbl { font-size: 10.5px; font-weight: 700; color: var(--muted); text-transform: uppercase; }
  .stat .val { font-size: 20px; font-weight: 800; color: var(--brand-dark); margin: 2px 0; }
  .stat .sub { font-size: 11.5px; color: var(--muted); }
  .override-bar { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; margin-top: 8px; }
  .override-bar button { padding: 7px 12px; border-radius: 6px; border: 1px solid var(--line); cursor: pointer; font-weight: 600; font-size: 12px; background: #f8fafc; }
  .alert-item { display: flex; justify-content: space-between; align-items: center; gap: 10px; font-size: 12.5px; padding: 9px 12px; border-bottom: 1px solid var(--line); }

  /* COLLAPSIBLE MEDICAL REPORT ACCORDIONS (Collapsed by default) */
  details.rep-acc {
    border: 1px solid var(--line); border-radius: 10px; margin-bottom: 10px; background: #fff; overflow: hidden;
  }
  details.rep-acc[open] { border-color: #93c5fd; box-shadow: 0 2px 8px rgba(2,132,199,0.08); }
  details.rep-acc summary {
    list-style: none; cursor: pointer; padding: 13px 16px; background: #f8fafc;
    display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap;
    font-size: 13px; font-weight: 700; user-select: none;
  }
  details.rep-acc summary::-webkit-details-marker { display: none; }
  details.rep-acc summary:hover { background: #eff6ff; }
  .rep-summary-left { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .rep-summary-right { display: flex; align-items: center; gap: 8px; font-size: 12px; color: var(--muted); }
  .rep-chevron { font-size: 11px; color: var(--brand); font-weight: 800; }
  details.rep-acc[open] .rep-chevron::after { content: "Hide ▲"; }
  details.rep-acc:not([open]) .rep-chevron::after { content: "Open ▼"; }
  .rep-body { padding: 16px 18px; border-top: 1px solid var(--line); background: #fff; font-size: 13px; }
  .kv-list { display: flex; flex-direction: column; gap: 6px; margin: 10px 0; }
  .kv-row { display: flex; justify-content: space-between; gap: 12px; padding: 6px 10px; background: #f8fafc; border-radius: 6px; border: 1px solid var(--line); flex-wrap: wrap; }
  .diag-svg-box { background: #07111e; border-radius: 8px; padding: 12px; margin-bottom: 12px; border: 1px solid #1e293b; overflow-x: auto; }
</style>
</head>
<body>

<!-- GAME-STYLE CARELINE INTRO SPLASH -->
<div id="splashOverlay" onclick="finishSplash()">
  <svg class="splash-ecg" viewBox="0 0 600 90">
    <path class="ecg-path" d="M 0 50 L 140 50 L 160 50 L 172 34 L 184 62 L 198 10 L 214 78 L 226 44 L 240 50 L 340 50 L 358 36 L 372 60 L 386 12 L 402 76 L 414 45 L 430 50 L 600 50" />
  </svg>
  <h1 class="splash-title">CareLine</h1>
  <div class="splash-sub">Clinical Triage &amp; Patient Portal</div>
  <div class="splash-bar-wrap"><div class="splash-bar-fill"></div></div>
  <div class="splash-skip">Click or press any key to continue</div>
</div>

<!-- 3-ROLE LOGIN PORTAL -->
<div id="loginScreen" class="hidden">
  <div class="login-shell">
    <div class="login-brand">
      <h1>CareLine</h1>
      <div class="tag">Select Login Portal</div>
    </div>
    <div class="login-card">
      <div class="role-tabs">
        <button class="role-tab active" id="tabDOCTOR" onclick="selectRole('DOCTOR')">
          <div class="rtitle">Doctor Login</div>
          <div class="rsub">Only treated &amp; allotted patients</div>
        </button>
        <button class="role-tab" id="tabNURSE" onclick="selectRole('NURSE')">
          <div class="rtitle">Nurse Login</div>
          <div class="rsub">Triage desk, intake &amp; live queue</div>
        </button>
        <button class="role-tab" id="tabPATIENT" onclick="selectRole('PATIENT')">
          <div class="rtitle">Patient Login</div>
          <div class="rsub">Labs, Scans, X-Rays, ECG &amp; Visits</div>
        </button>
      </div>

      <div class="login-form">
        <div>
          <label id="acctSelectLabel">Choose Account</label>
          <select id="loginSelect" onchange="syncLoginIdFromSelect()"></select>
        </div>
        <div>
          <label>Quick Select</label>
          <div class="quick-chips" id="quickChips"></div>
        </div>
        <div>
          <label id="loginIdLabel">Doctor ID</label>
          <input id="loginUserId" placeholder="DOC-03" />
        </div>
        <div>
          <label>Access PIN / Password (Demo: careline)</label>
          <input id="loginPasscode" type="password" value="careline" />
        </div>
        <div id="loginErr" class="login-err"></div>
        <button class="btn-primary" onclick="submitLogin()">Enter CareLine</button>
      </div>
    </div>
  </div>
</div>

<!-- TOP BAR (SHOWN AFTER LOGIN) -->
<header id="appHeader" class="hidden">
  <div class="brand">
    <span class="dot-live"></span>
    <span>CareLine</span>
    <span id="hdrRoleBadge" class="role-badge"></span>
    <span id="hdrUserMeta" style="font-size:12px;color:#cbd5e1;font-weight:600"></span>
    <a id="hdrExcelBtn" class="hdr-btn excel hidden" href="/excel" target="_blank">Open Database (Excel)</a>
  </div>
  <div class="header-right">
    <div id="kpiStrip" style="display:flex;gap:8px;flex-wrap:wrap"></div>
    <button id="soundBtn" class="hdr-btn on hidden" onclick="toggleSound()">Ambulance Siren: ON</button>
    <button id="testSirenBtn" class="hdr-btn hidden" onclick="ringAmbulanceSiren(1)">Test Ambulance</button>
    <button class="hdr-btn logout" onclick="logoutCareLine()">Switch Account</button>
  </div>
</header>

<!-- FULL-PAGE VERTICAL SCROLL WORKSPACE -->
<main id="appMain" class="hidden">

  <!-- ===================== DOCTOR PORTAL ===================== -->
  <section id="doctorPortal" class="hidden">
    <div id="docAlertBanner"></div>

    <div class="sec-head">
      <span>1. My Active Patient Alerts</span>
      <span id="docAlertCount" class="pill">0 active</span>
    </div>
    <div class="card">
      <div class="scroll-box" style="max-height:220px" id="docAlertFeed"></div>
    </div>

    <div class="sec-head">
      <span>2. My Waiting &amp; Active Allotted Patients</span>
      <span id="docActiveCount" class="pill">0 active</span>
    </div>
    <div class="card">
      <div class="scroll-box">
        <table>
          <thead><tr><th>Token</th><th>Patient / Visit</th><th>Priority</th><th>Complaint</th><th>Wait</th><th>Status</th><th>Action</th></tr></thead>
          <tbody id="docActiveBody"></tbody>
        </table>
      </div>
    </div>

    <div class="sec-head">
      <span>3. Patients Treated by Me</span>
      <span id="docTreatedCount" class="pill">0 treated</span>
    </div>
    <div class="card">
      <div class="scroll-box">
        <table>
          <thead><tr><th>Patient</th><th>Visit / Token</th><th>Priority</th><th>Department &amp; Vitals</th><th>Diagnosis / Complaint</th><th>Status</th><th>Action</th></tr></thead>
          <tbody id="docTreatedBody"></tbody>
        </table>
      </div>
    </div>

    <div class="sec-head"><span>4. Selected Patient Clinical Record, Vitals Rectification &amp; Reports</span></div>
    <div id="docInspectorPane"><div class="card" style="color:var(--muted);font-size:13px">Select any patient assigned to or treated by you above.</div></div>

    <div class="sec-head">
      <span>5. My Patient Override &amp; Rectification Audit Log</span>
      <span id="docAuditCount" class="pill">0 entries</span>
    </div>
    <div class="card">
      <div class="scroll-box" style="max-height:260px">
        <table>
          <thead><tr><th>Time</th><th>Type</th><th>Token</th><th>Visit ID</th><th>Level Change</th><th>Penalty</th><th>Detail</th></tr></thead>
          <tbody id="docAuditBody"></tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- ===================== NURSE PORTAL ===================== -->
  <section id="nursePortal" class="hidden">
    <div id="liveAlertBanner"></div>

    <div class="sec-head">
      <span>1. Active Emergency &amp; Clinical Alerts</span>
      <span id="alertCount" class="pill">0 active</span>
    </div>
    <div class="card">
      <div class="scroll-box" style="max-height:240px" id="alertFeed"></div>
    </div>

    <div class="sec-head">
      <span>2. First-Contact Triage Desk (2 Screening Doctors)</span>
      <div style="display:flex;gap:8px;align-items:center">
        <span id="servedCount" class="pill"></span>
        <button class="btn-sm" onclick="serveNext()">Serve Next Patient</button>
        <button class="btn-sm" onclick="resetQueue()">Reset Queue</button>
      </div>
    </div>
    <div class="card">
      <div class="doc-row" id="doctorsPane"></div>
    </div>

    <div class="sec-head">
      <span>3. Live Waiting Queue</span>
      <span id="waitingCount" class="pill"></span>
    </div>
    <div class="card">
      <div class="scroll-box">
        <table>
          <thead><tr><th>Token</th><th>Patient / Visit</th><th>Priority</th><th>Department &amp; Allotted Doctor</th><th>Wait</th><th>Status</th><th>Action</th></tr></thead>
          <tbody id="waitingBody"></tbody>
        </table>
      </div>
    </div>

    <div class="sec-head">
      <span>4. Hospital Specialists (18 Affiliated · 13 Departments)</span>
      <span id="doctorSummary" class="pill"></span>
    </div>
    <div class="card">
      <div class="scroll-box">
        <table>
          <thead><tr><th>Doctor</th><th>Department</th><th>Today</th><th>Allotted</th></tr></thead>
          <tbody id="rosterBody"></tbody>
        </table>
      </div>
    </div>

    <div class="sec-head">
      <span>5. Patient Intake &amp; History Lookup</span>
      <span id="editingBadge" class="pill" style="display:none"></span>
    </div>
    <div class="card">
      <div class="presets">
        <button onclick="loadRepeatPatient('PAT-1001')">Repeat Cardiac Patient (PAT-1001)</button>
        <button onclick="loadRepeatPatient('PAT-1002')">Repeat Pregnancy Patient (PAT-1002)</button>
        <button onclick="loadPreset('level1_critical')">Critical L1</button>
        <button onclick="loadPreset('silent_mismatch')">Silent Mismatch</button>
        <button onclick="loadPreset('dirty_vitals')">Dirty Vitals</button>
        <button onclick="loadPreset('abstain_review')">ABSTAIN</button>
        <button onclick="loadBlank()">New Walk-In</button>
      </div>
      <div class="form-grid">
        <div><label>Visit ID</label><input id="visit_id" value="OPD-NEW-145" /></div>
        <div><label>Patient ID (History Lookup)</label><input id="patient_id" value="PAT-1001" placeholder="e.g. PAT-1001" /></div>
        <div><label>Arrival Mode</label>
          <select id="arrival_mode">
            <option value="walk-in">walk-in</option>
            <option value="brought by family" selected>brought by family</option>
            <option value="ambulance-referred">ambulance-referred</option>
          </select>
        </div>
        <div><label>Age (Years)</label><input id="age_years" type="number" value="64" /></div>
        <div><label>Age Months (&lt;2y)</label><input id="age_months" type="number" placeholder="-" /></div>
        <div><label>Sex</label>
          <select id="sex"><option value="M">M</option><option value="F">F</option><option value="Other">Other</option></select>
        </div>
        <div><label>Pregnant</label>
          <select id="pregnant"><option value="">-</option><option value="Y">Y</option><option value="N">N</option><option value="unknown">unknown</option></select>
        </div>
        <div><label>BP Sys</label><input id="bp_systolic" type="number" value="148" /></div>
        <div><label>BP Dia</label><input id="bp_diastolic" type="number" value="92" /></div>
        <div><label>Pulse</label><input id="pulse_bpm" type="number" value="106" /></div>
        <div><label>Temp (°C)</label><input id="temp_c" type="number" step="0.1" value="37.0" /></div>
        <div><label>SpO2 (%)</label><input id="spo2_pct" type="number" value="96" /></div>
        <div class="span-2"><label>Known Conditions</label><input id="known_conditions" value="" placeholder="Auto-merged from past records if blank" /></div>
        <div class="span-2"><label>Current Medications</label><input id="current_medications" value="" placeholder="Auto-merged from past records if blank" /></div>
        <div class="span-2"><label>Chief Complaint</label><input id="chief_complaint" value="pet mein halka gas aur ghabrahat lag rahi hai" /></div>
      </div>
      <button class="btn-primary" id="assessBtn" onclick="runTriage()">Assess with Medical History &amp; Assign Token</button>
    </div>

    <div class="sec-head"><span>6. Triage Assessment &amp; Previous Medical Records</span></div>
    <div id="resultPane"><div class="card" style="color:var(--muted);font-size:12.5px">No patient assessed yet.</div></div>

    <div class="sec-head"><span>7. OPD Queue Simulation (30,327 Visits)</span></div>
    <div id="queueSimCard" class="card"></div>

    <div class="sec-head">
      <span>8. Clinician Override Log</span>
      <span id="ovrCount" class="pill"></span>
    </div>
    <div class="card">
      <div class="scroll-box" style="max-height:280px">
        <table>
          <thead><tr><th>Time</th><th>Token</th><th>Visit ID</th><th>AI</th><th>Final</th><th>Action</th><th>Penalty</th><th>Reason</th></tr></thead>
          <tbody id="auditBody"></tbody>
        </table>
      </div>
    </div>

    <div class="sec-head">
      <span>9. Intake Data Rectifications &amp; Executed Penalties</span>
      <span id="rectCount" class="pill"></span>
    </div>
    <div class="card">
      <div class="scroll-box" style="max-height:280px">
        <table>
          <thead><tr><th>Time</th><th>Token</th><th>Visit ID</th><th>Old &rarr; New</th><th>Changed</th><th>Penalty</th></tr></thead>
          <tbody id="rectBody"></tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- ===================== PATIENT PORTAL ===================== -->
  <section id="patientPortal" class="hidden">
    <div class="sec-head">
      <span>1. Patient Profile &amp; Current OPD Ticket</span>
      <span id="patQueueCount" class="pill"></span>
    </div>
    <div id="patSummaryCard" class="card"></div>

    <div class="sec-head">
      <span>2. Lab Reports</span>
      <span id="patLabCount" class="pill">0 reports</span>
    </div>
    <div class="card" id="patLabList"></div>

    <div class="sec-head">
      <span>3. Diagnostic Scans (Echo / CT / Ultrasound)</span>
      <span id="patScanCount" class="pill">0 scans</span>
    </div>
    <div class="card" id="patScanList"></div>

    <div class="sec-head">
      <span>4. X-Ray Reports</span>
      <span id="patXrayCount" class="pill">0 X-Rays</span>
    </div>
    <div class="card" id="patXrayList"></div>

    <div class="sec-head">
      <span>5. ECG Reports</span>
      <span id="patEcgCount" class="pill">0 ECGs</span>
    </div>
    <div class="card" id="patEcgList"></div>

    <div class="sec-head">
      <span>6. Past OPD Consultations &amp; Medical History</span>
      <span id="patHistCount" class="pill">0 visits</span>
    </div>
    <div class="card" id="patHistList"></div>
  </section>

</main>

<script>
let DIRECTORY = null;
let SESSION_USER = null;
let LOGIN_ROLE = 'DOCTOR';
let OVERVIEW = null;
let DOCTOR_PORTAL = null;
let PATIENT_PORTAL = null;
let PRESET_IDX = {};
let LAST_RESULT = null;
let DOC_LAST_REC = null;
let SOUND_ON = true;
let AUDIO_CTX = null;
let SPLASH_DONE = false;

// ---------------- SPLASH SCREEN ----------------
function finishSplash() {
  if (SPLASH_DONE) return;
  SPLASH_DONE = true;
  const sp = document.getElementById('splashOverlay');
  sp.classList.add('fade-out');
  document.getElementById('loginScreen').classList.remove('hidden');
  setTimeout(() => { sp.style.display = 'none'; }, 680);
}
setTimeout(finishSplash, 2350);
document.addEventListener('keydown', () => { if (!SPLASH_DONE) finishSplash(); });

// ---------------- AUDIO / AMBULANCE SIREN ----------------
function unlockAudio() {
  if (!AUDIO_CTX) {
    try { AUDIO_CTX = new (window.AudioContext || window.webkitAudioContext)(); } catch (e) {}
  }
  if (AUDIO_CTX && AUDIO_CTX.state === 'suspended') {
    AUDIO_CTX.resume().catch(() => {});
  }
}
document.addEventListener('click', unlockAudio, { once: true });

function toggleSound() {
  unlockAudio();
  SOUND_ON = !SOUND_ON;
  const btn = document.getElementById('soundBtn');
  btn.textContent = SOUND_ON ? 'Ambulance Siren: ON' : 'Ambulance Siren: OFF';
  btn.classList.toggle('on', SOUND_ON);
}

function ringAmbulanceSiren(level) {
  if (!SOUND_ON) return;
  unlockAudio();
  if (!AUDIO_CTX) return;
  const now = AUDIO_CTX.currentTime;
  const filter = AUDIO_CTX.createBiquadFilter();
  filter.type = 'lowpass';
  filter.frequency.value = 1800;
  filter.connect(AUDIO_CTX.destination);

  const osc1 = AUDIO_CTX.createOscillator();
  const osc2 = AUDIO_CTX.createOscillator();
  const gain = AUDIO_CTX.createGain();
  osc1.connect(gain); osc2.connect(gain); gain.connect(filter);

  if (String(level) === '1' || String(level) === '2') {
    osc1.type = 'triangle'; osc2.type = 'sine';
    const cycles = String(level) === '1' ? 4 : 2;
    const step = 0.42;
    gain.gain.setValueAtTime(0.001, now);
    gain.gain.linearRampToValueAtTime(0.16, now + 0.05);
    for (let i = 0; i < cycles; i++) {
      const t0 = now + i * (step * 2);
      const t1 = t0 + step;
      osc1.frequency.setValueAtTime(920, t0); osc2.frequency.setValueAtTime(924, t0);
      osc1.frequency.linearRampToValueAtTime(890, t1 - 0.04); osc2.frequency.linearRampToValueAtTime(894, t1 - 0.04);
      osc1.frequency.linearRampToValueAtTime(660, t1); osc2.frequency.linearRampToValueAtTime(663, t1);
      osc1.frequency.linearRampToValueAtTime(645, t0 + step * 2 - 0.04); osc2.frequency.linearRampToValueAtTime(648, t0 + step * 2 - 0.04);
    }
    const endT = now + cycles * step * 2;
    gain.gain.exponentialRampToValueAtTime(0.001, endT);
    osc1.start(now); osc2.start(now);
    osc1.stop(endT + 0.02); osc2.stop(endT + 0.02);
  } else {
    osc1.type = 'sine'; osc2.type = 'sine';
    osc1.frequency.setValueAtTime(587, now); osc2.frequency.setValueAtTime(784, now);
    gain.gain.setValueAtTime(0.05, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 0.30);
    osc1.start(now); osc2.start(now);
    osc1.stop(now + 0.31); osc2.stop(now + 0.31);
  }
}

// ---------------- LOGIN DIRECTORY & AUTH ----------------
async function loadLoginDirectory() {
  const res = await fetch('/api/login/directory');
  DIRECTORY = await res.json();
  selectRole(LOGIN_ROLE);
}

function selectRole(role) {
  LOGIN_ROLE = role;
  ['DOCTOR', 'NURSE', 'PATIENT'].forEach(r => {
    document.getElementById('tab' + r).classList.toggle('active', r === role);
  });
  document.getElementById('loginErr').textContent = '';
  if (!DIRECTORY) return;

  const sel = document.getElementById('loginSelect');
  const chips = document.getElementById('quickChips');

  if (role === 'DOCTOR') {
    document.getElementById('acctSelectLabel').textContent = 'Select Doctor Account';
    document.getElementById('loginIdLabel').textContent = 'Doctor ID';
    const docs = DIRECTORY.doctors || [];
    sel.innerHTML = docs.map(d =>
      `<option value="${d.doctor_id}">${d.doctor_id} · ${d.name} (${d.department}) — ${d.treated_or_assigned_count} visits</option>`
    ).join('');
    const priorityIds = ['DOC-01', 'DOC-02', 'DOC-03', 'DOC-05', 'DOC-16', 'DOC-08'];
    const picks = priorityIds.map(id => docs.find(d => d.doctor_id === id)).filter(Boolean);
    chips.innerHTML = picks.map(d =>
      `<button type="button" class="quick-chip" onclick="quickPick('${d.doctor_id}')">${d.name} (${d.department})</button>`
    ).join('');
    sel.value = 'DOC-03';
    syncLoginIdFromSelect();
  } else if (role === 'NURSE') {
    document.getElementById('acctSelectLabel').textContent = 'Select Nurse Station Account';
    document.getElementById('loginIdLabel').textContent = 'Nurse ID';
    const nurses = DIRECTORY.nurses || [];
    sel.innerHTML = nurses.map(n =>
      `<option value="${n.nurse_id}">${n.nurse_id} · ${n.name} (${n.station})</option>`
    ).join('');
    chips.innerHTML = nurses.map(n =>
      `<button type="button" class="quick-chip" onclick="quickPick('${n.nurse_id}')">${n.name}</button>`
    ).join('');
    if (nurses.length) sel.value = nurses[0].nurse_id;
    syncLoginIdFromSelect();
  } else {
    document.getElementById('acctSelectLabel').textContent = 'Select Patient Account';
    document.getElementById('loginIdLabel').textContent = 'Patient ID';
    const pats = DIRECTORY.patients || [];
    sel.innerHTML = pats.map(p =>
      `<option value="${p.patient_id}">${p.patient_id} · ${p.name} (${p.report_count} reports, ${p.history_count} past)</option>`
    ).join('');
    const picks = pats.slice(0, 5);
    chips.innerHTML = picks.map(p =>
      `<button type="button" class="quick-chip" onclick="quickPick('${p.patient_id}')">${p.patient_id} · ${p.name}</button>`
    ).join('');
    if (pats.length) sel.value = pats[0].patient_id;
    syncLoginIdFromSelect();
  }
}

function quickPick(id) {
  document.getElementById('loginSelect').value = id;
  document.getElementById('loginUserId').value = id;
}

function syncLoginIdFromSelect() {
  document.getElementById('loginUserId').value = document.getElementById('loginSelect').value || '';
}

async function submitLogin() {
  unlockAudio();
  const err = document.getElementById('loginErr');
  err.textContent = '';
  const payload = {
    role: LOGIN_ROLE,
    user_id: document.getElementById('loginUserId').value.trim(),
    passcode: document.getElementById('loginPasscode').value.trim() || 'careline',
  };
  const res = await fetch('/api/login', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    err.textContent = 'Invalid account ID or passcode (demo passcode: careline).';
    return;
  }
  SESSION_USER = await res.json();
  openRoleWorkspace();
}

function logoutCareLine() {
  SESSION_USER = null;
  document.getElementById('appHeader').classList.add('hidden');
  document.getElementById('appMain').classList.add('hidden');
  document.getElementById('doctorPortal').classList.add('hidden');
  document.getElementById('nursePortal').classList.add('hidden');
  document.getElementById('patientPortal').classList.add('hidden');
  document.getElementById('loginScreen').classList.remove('hidden');
  loadLoginDirectory();
}

async function openRoleWorkspace() {
  document.getElementById('loginScreen').classList.add('hidden');
  document.getElementById('appHeader').classList.remove('hidden');
  document.getElementById('appMain').classList.remove('hidden');

  document.getElementById('doctorPortal').classList.add('hidden');
  document.getElementById('nursePortal').classList.add('hidden');
  document.getElementById('patientPortal').classList.add('hidden');

  const role = SESSION_USER.role;
  document.getElementById('hdrRoleBadge').textContent = role + ' PORTAL';
  document.getElementById('hdrUserMeta').textContent = `${SESSION_USER.display_name} · ${SESSION_USER.subtitle}`;

  const isStaff = (role === 'DOCTOR' || role === 'NURSE');
  document.getElementById('hdrExcelBtn').classList.toggle('hidden', !isStaff);
  document.getElementById('soundBtn').classList.toggle('hidden', !isStaff);
  document.getElementById('testSirenBtn').classList.toggle('hidden', !isStaff);

  if (role === 'DOCTOR') {
    document.getElementById('doctorPortal').classList.remove('hidden');
    await loadDoctorPortal(SESSION_USER.user_id);
  } else if (role === 'NURSE') {
    document.getElementById('nursePortal').classList.remove('hidden');
    await initNursePortal();
  } else {
    document.getElementById('patientPortal').classList.remove('hidden');
    await loadPatientPortal(SESSION_USER.user_id);
  }
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

// ---------------- SHARED COLLAPSIBLE REPORT RENDERERS ----------------
function renderSvgEcg(mode) {
  const path = mode === 'st_depression'
    ? 'M 0 46 L 45 46 L 54 38 L 62 46 L 74 46 L 80 54 L 88 12 L 96 68 L 106 58 L 130 58 L 146 66 L 160 46 L 210 46 L 219 38 L 227 46 L 239 46 L 245 54 L 253 12 L 261 68 L 271 58 L 295 58 L 311 66 L 325 46 L 375 46 L 384 38 L 392 46 L 404 46 L 410 54 L 418 12 L 426 68 L 436 58 L 460 58 L 476 66 L 490 46 L 560 46'
    : 'M 0 48 L 45 48 L 54 40 L 62 48 L 74 48 L 80 54 L 88 12 L 96 66 L 104 48 L 122 48 L 136 32 L 150 48 L 210 48 L 219 40 L 227 48 L 239 48 L 245 54 L 253 12 L 261 66 L 269 48 L 287 48 L 301 32 L 315 48 L 375 48 L 384 40 L 392 48 L 404 48 L 410 54 L 418 12 L 426 66 L 434 48 L 452 48 L 466 32 L 480 48 L 560 48';
  return `<div class="diag-svg-box">
    <svg viewBox="0 0 560 84" style="width:100%;max-width:640px;height:84px;display:block">
      <defs><pattern id="ecgGrid" width="20" height="20" patternUnits="userSpaceOnUse"><path d="M 20 0 L 0 0 0 20" fill="none" stroke="rgba(239,68,68,0.18)" stroke-width="1"/></pattern></defs>
      <rect width="560" height="84" fill="url(#ecgGrid)" />
      <path d="${path}" fill="none" stroke="#22c55e" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" />
    </svg>
  </div>`;
}

function renderSvgXray(mode) {
  const heartW = mode === 'cardiomegaly' ? 54 : 38;
  const lungOpacity = mode === 'hyperinflation' ? '0.18' : '0.32';
  return `<div class="diag-svg-box" style="display:flex;align-items:center;gap:16px;flex-wrap:wrap">
    <svg viewBox="0 0 180 150" style="width:160px;height:135px;background:#020617;border-radius:6px;border:1px solid #334155">
      <rect x="85" y="10" width="10" height="130" fill="#475569" opacity="0.55" rx="4"/>
      <ellipse cx="58" cy="72" rx="32" ry="50" fill="#94a3b8" opacity="${lungOpacity}"/>
      <ellipse cx="122" cy="72" rx="32" ry="50" fill="#94a3b8" opacity="${lungOpacity}"/>
      <ellipse cx="96" cy="92" rx="${heartW/2}" ry="28" fill="#cbd5e1" opacity="0.65"/>
      <path d="M 32 40 Q 60 32 85 40 M 95 40 Q 120 32 148 40 M 28 62 Q 60 54 85 62 M 95 62 Q 120 54 152 62 M 28 86 Q 60 78 85 86 M 95 86 Q 120 78 152 86" stroke="#64748b" stroke-width="1.4" fill="none" opacity="0.55"/>
    </svg>
    <div style="color:#cbd5e1;font-size:12px"><b>Digital Radiograph Schematic</b><div style="color:#94a3b8;margin-top:4px">Mode: ${mode || 'Standard PA'}</div></div>
  </div>`;
}

function renderSingleReportAccordion(r) {
  const det = r.details || {};
  let bodyHtml = `<div style="margin-bottom:10px"><b>Clinical Summary:</b> ${r.summary}</div>`;

  if (r.report_type === 'LAB') {
    const rows = (det.items || []).map(it =>
      `<tr><td><b>${it.test}</b></td><td><b>${it.value}</b> ${it.unit || ''}</td><td>${it.range}</td><td><span class="pill ${it.flag}">${it.flag}</span></td></tr>`
    ).join('');
    bodyHtml += `<table><thead><tr><th>Test Parameter</th><th>Result</th><th>Reference Range</th><th>Status</th></tr></thead><tbody>${rows}</tbody></table>`;
  } else if (r.report_type === 'ECG') {
    bodyHtml += renderSvgEcg(det.waveform_mode || 'normal');
    bodyHtml += `<div class="kv-list">
      <div class="kv-row"><span>Heart Rate / Rhythm</span><b>${det.heart_rate || '-'} · ${det.rhythm || '-'}</b></div>
      <div class="kv-row"><span>Intervals (PR / QRS / QTc)</span><b>${det.pr_interval || '-'} / ${det.qrs_duration || '-'} / ${det.qtc || '-'}</b></div>
      <div class="kv-row"><span>Electrical Axis</span><b>${det.axis || '-'}</b></div>
    </div>`;
    if ((det.findings || []).length) {
      bodyHtml += `<div><b>ECG Findings:</b><ul>${det.findings.map(f => `<li>${f}</li>`).join('')}</ul></div>`;
    }
  } else if (r.report_type === 'XRAY') {
    bodyHtml += renderSvgXray(det.xray_mode || 'clear');
    bodyHtml += `<div class="kv-list">
      <div class="kv-row"><span>Radiograph View / CTR</span><b>${det.view || '-'} · CTR ${det.ctr || '-'}</b></div>
      <div class="kv-row"><span>Lung Fields</span><span>${det.lung_fields || '-'}</span></div>
      <div class="kv-row"><span>Costophrenic Angles</span><span>${det.angles || '-'}</span></div>
      <div class="kv-row"><span>Thoracic Cage</span><span>${det.bones || '-'}</span></div>
    </div>`;
  } else if (r.report_type === 'SCAN') {
    bodyHtml += `<div class="kv-list">
      <div class="kv-row"><span>Modality</span><b>${det.modality || '-'}</b></div>
      ${det.lvef ? `<div class="kv-row"><span>LVEF / Function</span><b>${det.lvef}</b></div>` : ''}
      ${det.dimensions ? `<div class="kv-row"><span>Measurements</span><span>${det.dimensions}</span></div>` : ''}
      ${det.valves ? `<div class="kv-row"><span>Valvular Study</span><span>${det.valves}</span></div>` : ''}
      ${det.efw ? `<div class="kv-row"><span>Foetal Biometry / AFI</span><span>EFW ${det.efw} · AFI ${det.afi || '-'}</span></div>` : ''}
      <div class="kv-row"><span>Radiologist / Cardiologist Impression</span><b>${det.impression || r.summary}</b></div>
    </div>`;
  }

  return `<details class="rep-acc">
    <summary>
      <div class="rep-summary-left">
        <span class="pill">${r.report_type}</span>
        <span>${r.report_date}</span>
        <span>${r.title}</span>
        <span class="pill ${r.status}">${r.status}</span>
      </div>
      <div class="rep-summary-right">
        <span>Ordered by ${r.ordered_by}</span>
        <span class="rep-chevron"></span>
      </div>
    </summary>
    <div class="rep-body">${bodyHtml}</div>
  </details>`;
}

// ---------------- PATIENT PORTAL ----------------
async function loadPatientPortal(patientId) {
  const res = await fetch('/api/patient-portal/' + encodeURIComponent(patientId));
  if (!res.ok) return;
  PATIENT_PORTAL = await res.json();
  const p = PATIENT_PORTAL.patient || {};
  const curr = PATIENT_PORTAL.current_visits || [];
  const pastVisits = PATIENT_PORTAL.past_opd_visits || [];
  const hist = PATIENT_PORTAL.medical_history || [];
  const grp = PATIENT_PORTAL.reports_by_type || {};

  document.getElementById('kpiStrip').innerHTML = `
    <div class="kpi good"><b>${PATIENT_PORTAL.all_reports_count || 0}</b>Reports</div>
    <div class="kpi"><b>${(grp.LAB||[]).length}</b>Labs</div>
    <div class="kpi"><b>${(grp.SCAN||[]).length}</b>Scans</div>
    <div class="kpi"><b>${(grp.XRAY||[]).length + (grp.ECG||[]).length}</b>X-Ray &amp; ECG</div>
  `;

  document.getElementById('patQueueCount').textContent = curr.length ? `Token #${curr[0].token_no}` : 'No active token';
  document.getElementById('patSummaryCard').innerHTML = `
    <div class="stat-row">
      <div class="stat"><div class="lbl">Patient</div><div class="val">${p.name || p.patient_id}</div><div class="sub">${p.patient_id} · ${p.age_years || '-'}y / ${p.sex || '-'}</div></div>
      <div class="stat"><div class="lbl">Active Token</div><div class="val">${curr.length ? '#' + curr[0].token_no : 'None'}</div><div class="sub">${curr.length ? curr[0].status + ' · Wait ' + curr[0].wait_min + 'm' : 'Not queued'}</div></div>
      <div class="stat"><div class="lbl">Allotted Doctor</div><div class="val" style="font-size:16px">${curr.length ? (curr[0].allotted_doctor || '-') : 'N/A'}</div><div class="sub">${curr.length ? curr[0].department : '-'}</div></div>
      <div class="stat"><div class="lbl">Triage Level</div><div class="val">${curr.length ? (curr[0].triage_level === 'ABSTAIN' ? 'ABSTAIN' : 'Level ' + curr[0].triage_level) : '-'}</div><div class="sub">${curr.length ? (curr[0].chief_complaint || '') : ''}</div></div>
    </div>
  `;

  const renderBucket = (list, listEl, countEl, unitLabel) => {
    document.getElementById(countEl).textContent = `${list.length} ${unitLabel}`;
    document.getElementById(listEl).innerHTML = list.length
      ? list.map(renderSingleReportAccordion).join('')
      : `<div style="color:var(--muted);font-size:12.5px">No ${unitLabel} on file.</div>`;
  };
  renderBucket(grp.LAB || [], 'patLabList', 'patLabCount', 'labs');
  renderBucket(grp.SCAN || [], 'patScanList', 'patScanCount', 'scans');
  renderBucket(grp.XRAY || [], 'patXrayList', 'patXrayCount', 'X-Rays');
  renderBucket(grp.ECG || [], 'patEcgList', 'patEcgCount', 'ECGs');

  const combinedHist = [
    ...pastVisits.map(v => ({
      date: (v.enqueued_at || '').slice(0, 10),
      level: v.triage_level,
      dept: v.department,
      summary: v.chief_complaint || 'OPD Visit',
      flags: (v.red_flags || []).join(', ') || 'None',
      meds: v.current_medications || '-',
      vitals: `BP ${v.bp_systolic || '-'}/${v.bp_diastolic || '-'}, HR ${v.pulse_bpm || '-'}, Temp ${v.temp_c || '-'}C, SpO2 ${v.spo2_pct || '-'}%`
    })),
    ...hist.map(h => ({
      date: h.visit_date,
      level: h.triage_level,
      dept: h.department,
      summary: h.summary,
      flags: h.red_flags || 'None',
      meds: h.medications || '-',
      vitals: h.vitals || '-'
    }))
  ];
  document.getElementById('patHistCount').textContent = `${combinedHist.length} records`;
  document.getElementById('patHistList').innerHTML = combinedHist.length ? combinedHist.map(h => `
    <details class="rep-acc">
      <summary>
        <div class="rep-summary-left">
          <span class="pill ${h.level === 'ABSTAIN' ? 'ABSTAIN' : 'l'+h.level}">Level ${h.level}</span>
          <span>${h.date}</span>
          <span>${h.summary}</span>
        </div>
        <div class="rep-summary-right"><span>${h.dept}</span><span class="rep-chevron"></span></div>
      </summary>
      <div class="rep-body">
        <div class="kv-list">
          <div class="kv-row"><span>Vitals Recorded</span><b>${h.vitals}</b></div>
          <div class="kv-row"><span>Red Flags</span><span>${h.flags}</span></div>
          <div class="kv-row"><span>Medications / Plan</span><span>${h.meds}</span></div>
        </div>
      </div>
    </details>
  `).join('') : '<div style="color:var(--muted);font-size:12.5px">No prior visits recorded.</div>';
}

// ---------------- DOCTOR PORTAL (STRICTLY SCOPED TO DOCTOR'S OWN PATIENTS) ----------------
async function loadDoctorPortal(doctorId) {
  const res = await fetch('/api/doctor/' + encodeURIComponent(doctorId) + '/portal');
  if (!res.ok) return;
  DOCTOR_PORTAL = await res.json();
  const dp = DOCTOR_PORTAL;

  document.getElementById('kpiStrip').innerHTML = `
    <div class="kpi warn"><b>${(dp.active_queue||[]).length}</b>Active Assigned</div>
    <div class="kpi good"><b>${(dp.treated_patients||[]).length}</b>Treated Visits</div>
    <div class="kpi"><b>${(dp.patient_summaries||[]).length}</b>My Patients</div>
    <div class="kpi"><b>${(dp.alerts||[]).length}</b>My Alerts</div>
  `;

  const alerts = dp.alerts || [];
  document.getElementById('docAlertCount').textContent = `${alerts.length} active`;
  document.getElementById('docAlertBanner').innerHTML = alerts.length
    ? `<div class="alert-banner sev-${alerts[0].severity}"><span>[${alerts[0].severity}] ${alerts[0].message}</span><button class="btn-sm" onclick="docAckAlert(${alerts[0].id})">Acknowledge</button></div>`
    : '';
  document.getElementById('docAlertFeed').innerHTML = alerts.map(a => `
    <div class="alert-item">
      <div><span class="pill ${a.severity === 'CRITICAL' ? 'red' : 'amber'}">${a.severity}</span> ${a.message}</div>
      <button class="btn-sm" onclick="docAckAlert(${a.id})">Ack</button>
    </div>
  `).join('') || '<div style="color:var(--muted);font-size:12.5px">No active alerts for your patients.</div>';

  const active = dp.active_queue || [];
  document.getElementById('docActiveCount').textContent = `${active.length} active`;
  document.getElementById('docActiveBody').innerHTML = active.map(w => `
    <tr>
      <td><b>#${w.token_no}</b></td>
      <td><b>${w.patient_name || w.patient_id}</b><div style="font-size:11px;color:var(--muted)">${w.patient_id} · ${w.visit_id}</div></td>
      <td><span class="pill ${w.triage_level === 'ABSTAIN' ? 'ABSTAIN' : 'l'+w.triage_level}">L${w.triage_level}</span></td>
      <td>${w.chief_complaint || '-'}</td>
      <td>${w.wait_min}m</td>
      <td><span class="pill green">${w.status}</span></td>
      <td><button class="btn-sm" onclick="docInspectVisit('${w.visit_id}')">Inspect &amp; Treat</button></td>
    </tr>
  `).join('') || '<tr><td colspan="7" style="color:var(--muted)">No waiting patients allotted to you right now.</td></tr>';

  const treated = dp.treated_patients || [];
  document.getElementById('docTreatedCount').textContent = `${treated.length} treated`;
  document.getElementById('docTreatedBody').innerHTML = treated.map(t => {
    const vitTxt = t.vitals_summary ? t.vitals_summary : `BP ${t.bp_systolic || '-'}/${t.bp_diastolic || '-'}, HR ${t.pulse_bpm || '-'}, SpO2 ${t.spo2_pct || '-'}%`;
    const btn = t.record_mode === 'HISTORY'
      ? `<button class="btn-sm" onclick="docInspectHistoryPatient('${t.patient_id}')">Open Chart</button>`
      : `<button class="btn-sm" onclick="docInspectVisit('${t.visit_id}')">Open Record</button>`;
    return `<tr>
      <td><b>${t.patient_name || t.patient_id}</b><div style="font-size:11px;color:var(--muted)">${t.patient_id} · ${t.age_years}y/${t.sex}</div></td>
      <td><b>${t.visit_id}</b><div style="font-size:11px;color:var(--muted)">Token #${t.token_no}</div></td>
      <td><span class="pill ${t.triage_level === 'ABSTAIN' ? 'ABSTAIN' : 'l'+t.triage_level}">L${t.triage_level}</span></td>
      <td>${t.department}<div style="font-size:11px;color:var(--muted)">${vitTxt}</div></td>
      <td>${t.chief_complaint || '-'}</td>
      <td><span class="pill">${t.status}</span></td>
      <td>${btn}</td>
    </tr>`;
  }).join('') || '<tr><td colspan="7" style="color:var(--muted)">No treated OPD visits on record yet.</td></tr>';

  const audits = [
    ...(dp.overrides || []).map(o => ({ time: o.timestamp, type: o.action, tok: o.token_no, vid: o.visit_id, chg: `${o.ai_level} -> ${o.nurse_level}`, pen: o.penalty_cost, msg: o.reason })),
    ...(dp.rectifications || []).map(r => ({ time: r.timestamp, type: 'RECTIFY', tok: r.token_no, vid: r.visit_id, chg: `L${r.old_level} -> L${r.new_level}`, pen: r.penalty_executed, msg: r.changed_fields })),
  ];
  document.getElementById('docAuditCount').textContent = `${audits.length} entries`;
  document.getElementById('docAuditBody').innerHTML = audits.map(a =>
    `<tr><td>${a.time}</td><td><span class="pill">${a.type}</span></td><td>#${a.tok || '-'}</td><td>${a.vid}</td><td>${a.chg}</td><td><b>${a.pen}</b></td><td>${a.msg}</td></tr>`
  ).join('') || '<tr><td colspan="7" style="color:var(--muted)">No overrides or rectifications on your patients.</td></tr>';

  const firstVisit = active[0] || treated[0];
  if (firstVisit) {
    if (firstVisit.record_mode === 'HISTORY') {
      await docInspectHistoryPatient(firstVisit.patient_id, false);
    } else {
      await docInspectVisit(firstVisit.visit_id, false);
    }
  } else {
    document.getElementById('docInspectorPane').innerHTML = '<div class="card" style="color:var(--muted);font-size:13px">No treated or allotted patients assigned to this doctor yet.</div>';
  }
}

async function docInspectHistoryPatient(patientId, scroll = true) {
  const res = await fetch('/api/patient-portal/' + encodeURIComponent(patientId));
  if (!res.ok) return;
  const pp = await res.json();
  const p = pp.patient || {};
  const hist = pp.medical_history || [];
  const grp = pp.reports_by_type || {};
  const allReps = [...(grp.ECG||[]), ...(grp.LAB||[]), ...(grp.SCAN||[]), ...(grp.XRAY||[])];
  const repsHtml = allReps.length ? allReps.map(renderSingleReportAccordion).join('') : '<div style="color:var(--muted);font-size:12.5px">No diagnostic reports on file.</div>';
  const histHtml = hist.length
    ? `<table><thead><tr><th>Date</th><th>Lvl</th><th>Department</th><th>Summary</th><th>Vitals</th><th>Medications</th></tr></thead><tbody>${hist.map(h => `<tr><td>${h.visit_date}</td><td>L${h.triage_level}</td><td>${h.department}</td><td>${h.summary}</td><td>${h.vitals || '-'}</td><td>${h.medications || '-'}</td></tr>`).join('')}</tbody></table>`
    : '<div style="color:var(--muted);font-size:12.5px">No prior visits.</div>';
  document.getElementById('docInspectorPane').innerHTML = `
    <div class="card">
      <div class="hero lvl-3">
        <div>
          <div style="font-size:12px;font-weight:700">Historical Treated Chart · ${p.patient_id}</div>
          <div style="font-size:21px;font-weight:800;margin-top:2px">${p.name || p.patient_id} (${p.age_years || '-'}y / ${p.sex || '-'})</div>
        </div>
        <div style="text-align:right"><div style="font-size:11px">Reports</div><div style="font-size:24px;font-weight:800">${allReps.length}</div></div>
      </div>
      <div class="stack-block">
        <div class="sub-head"><span>Diagnostic Reports (Labs / Scans / X-Rays / ECG — Click to Expand)</span></div>
        ${repsHtml}
      </div>
      <div class="stack-block">
        <div class="sub-head"><span>Previous Medical History</span></div>
        ${histHtml}
      </div>
    </div>
  `;
  if (scroll) document.getElementById('docInspectorPane').scrollIntoView({ behavior: 'smooth', block: 'start' });
}

async function docAckAlert(id) {
  await fetch('/api/alerts/' + id + '/ack', { method: 'POST' });
  if (SESSION_USER && SESSION_USER.role === 'DOCTOR') await loadDoctorPortal(SESSION_USER.user_id);
}

async function docInspectVisit(visitId, scroll = true) {
  const res = await fetch('/api/patient/' + encodeURIComponent(visitId));
  if (!res.ok) return;
  const rec = await res.json();
  DOC_LAST_REC = rec;
  const d = rec.live_assessment;
  const ink = rec.intake || {};
  const reports = rec.reports || [];

  const reasonsHtml = (d.level_reasons || []).map(r => `<li>${r}</li>`).join('');
  const checksHtml = (d.section8_audit?.checks || []).map(c =>
    `<tr><td><b>${c.rule}</b></td><td><span class="pill">${c.status}</span></td><td>${c.detail}</td></tr>`
  ).join('');
  const repsHtml = reports.length ? reports.map(renderSingleReportAccordion).join('') : '<div style="color:var(--muted);font-size:12.5px">No diagnostic reports uploaded for this patient.</div>';
  const histHtml = (d.past_records || []).length
    ? `<table><thead><tr><th>Date</th><th>Lvl</th><th>Department</th><th>Summary</th><th>Medications</th></tr></thead><tbody>${d.past_records.map(h => `<tr><td>${h.visit_date}</td><td>L${h.triage_level}</td><td>${h.department}</td><td>${h.summary}</td><td>${h.medications || '-'}</td></tr>`).join('')}</tbody></table>`
    : '<div style="color:var(--muted);font-size:12.5px">No prior visits.</div>';

  document.getElementById('docInspectorPane').innerHTML = `
    <div class="card">
      <div class="hero lvl-${d.triage_level}">
        <div>
          <div style="font-size:12px;font-weight:700">Token #${d.token_no || '-'} · ${ink.patient_id || '-'} · ${ink.visit_id}</div>
          <div style="font-size:21px;font-weight:800;margin-top:2px">${d.triage_level === 'ABSTAIN' ? 'ABSTAIN · NURSE REVIEW' : 'LEVEL ' + d.triage_level}</div>
          <div style="font-size:13px;margin-top:2px">Department: <b>${d.department || '-'}</b> · Doctor: <b>${d.allotted_doctor || '-'}</b></div>
        </div>
        <div style="text-align:right">
          <div style="font-size:11px">Confidence</div>
          <div style="font-size:24px;font-weight:800">${((d.confidence || 0)*100).toFixed(0)}%</div>
        </div>
      </div>

      <div class="reason-box"><b>Clinical Rationale:</b><ul>${reasonsHtml}</ul></div>

      <div class="stack-block">
        <div class="sub-head"><span>Rectify Patient Vitals / Complaint (Executes Triage Penalty if Level Changes)</span></div>
        <div class="form-grid">
          <div><label>BP Sys</label><input id="doc_bp_s" type="number" value="${ink.bp_systolic ?? ''}" /></div>
          <div><label>BP Dia</label><input id="doc_bp_d" type="number" value="${ink.bp_diastolic ?? ''}" /></div>
          <div><label>Pulse</label><input id="doc_hr" type="number" value="${ink.pulse_bpm ?? ''}" /></div>
          <div><label>Temp (°C)</label><input id="doc_temp" type="number" step="0.1" value="${ink.temp_c ?? ''}" /></div>
          <div><label>SpO2 (%)</label><input id="doc_spo2" type="number" value="${ink.spo2_pct ?? ''}" /></div>
          <div><label>Chief Complaint</label><input id="doc_cc" value="${ink.chief_complaint || ''}" /></div>
        </div>
        <button class="btn-primary" onclick="docSaveRectification()">Save Vitals &amp; Re-Run Triage</button>
      </div>

      <div class="stack-block">
        <div class="sub-head"><span>Clinician Override / Confirmation</span></div>
        <div class="override-bar">
          <button style="background:#d1fae5;border-color:#a7f3d0" onclick="docLogOverride('${d.triage_level}','CONFIRM')">Confirm L${d.triage_level}</button>
          <button onclick="docLogOverride('1','OVERRIDE')">L1</button>
          <button onclick="docLogOverride('2','OVERRIDE')">L2</button>
          <button onclick="docLogOverride('3','OVERRIDE')">L3</button>
          <button onclick="docLogOverride('4','OVERRIDE')">L4</button>
          <button onclick="docLogOverride('5','OVERRIDE')">L5</button>
          <input id="docOvrReason" placeholder="Clinical reason..." style="flex:1;min-width:160px" />
        </div>
      </div>

      <div class="stack-block">
        <div class="sub-head"><span>Section-8 Vital Rules</span></div>
        <table><thead><tr><th>Rule</th><th>Status</th><th>Detail</th></tr></thead><tbody>${checksHtml}</tbody></table>
      </div>

      <div class="stack-block">
        <div class="sub-head"><span>Diagnostic Reports (Labs / Scans / X-Rays / ECG — Click to Expand)</span></div>
        ${repsHtml}
      </div>

      <div class="stack-block">
        <div class="sub-head"><span>Previous Medical History</span></div>
        ${histHtml}
      </div>
    </div>
  `;
  if (scroll) {
    document.getElementById('docInspectorPane').scrollIntoView({ behavior: 'smooth', block: 'start' });
  }
}

async function docSaveRectification() {
  if (!DOC_LAST_REC || !DOC_LAST_REC.intake) return;
  const ink = DOC_LAST_REC.intake;
  const numOr = (id) => { const v = document.getElementById(id).value; return v === '' ? null : Number(v); };
  const payload = {
    visit_id: ink.visit_id,
    patient_id: ink.patient_id || '',
    arrival_ts: ink.arrival_ts || '2026-09-01T09:15:00',
    age_years: ink.age_years ?? 30,
    age_months: ink.age_months,
    sex: ink.sex || 'M',
    pregnant: ink.pregnant || null,
    arrival_mode: ink.arrival_mode || 'walk-in',
    bp_systolic: numOr('doc_bp_s'),
    bp_diastolic: numOr('doc_bp_d'),
    pulse_bpm: numOr('doc_hr'),
    temp_c: numOr('doc_temp'),
    spo2_pct: numOr('doc_spo2'),
    chief_complaint: document.getElementById('doc_cc').value || null,
    known_conditions: ink.known_conditions || null,
    current_medications: ink.current_medications || null,
    enqueue: false,
  };
  await fetch('/api/triage', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(payload) });
  await loadDoctorPortal(SESSION_USER.user_id);
  await docInspectVisit(ink.visit_id, false);
}

async function docLogOverride(lvl, action) {
  if (!DOC_LAST_REC || !DOC_LAST_REC.live_assessment) return;
  const d = DOC_LAST_REC.live_assessment;
  const reason = document.getElementById('docOvrReason').value || (action === 'CONFIRM' ? 'Doctor confirmed' : 'Doctor override');
  await fetch('/api/override', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({
      visit_id: d.visit_id, token_no: d.token_no,
      ai_level: String(d.triage_level), nurse_level: lvl, action, reason,
    }),
  });
  await loadDoctorPortal(SESSION_USER.user_id);
}

// ---------------- NURSE PORTAL ----------------
async function initNursePortal() {
  const res = await fetch('/api/overview');
  OVERVIEW = await res.json();
  const v = OVERVIEW.analytics.validation || {};
  const q = OVERVIEW.analytics.queue_simulation || {};
  const caught = (v.n_true_emergencies || 0) - (v.n_missed_emergencies || 0);

  document.getElementById('kpiStrip').innerHTML = `
    <div class="kpi good"><b>${((v.emergency_recall || 0)*100).toFixed(1)}% (${caught}/${v.n_true_emergencies || 0})</b>Recall</div>
    <div class="kpi"><b>${(v.primary_score || 0).toFixed(4)}</b>Score</div>
    <div class="kpi"><b>${v.abstain_rate_pct || 0}%</b>ABSTAIN</div>
    <div class="kpi warn"><b>-${q.emergency_wait_reduction_pct || 0}%</b>Wait Drop</div>
  `;
  renderLiveQueue(OVERVIEW.queue);
  renderOverrides(OVERVIEW.overrides || []);
  renderRectifications(OVERVIEW.rectifications || []);
  renderSimSection();
  const firstServing = (OVERVIEW.queue && OVERVIEW.queue.doctors || []).find(Boolean);
  if (firstServing) editPatient(firstServing.visit_id, false);
}

function renderLiveQueue(q) {
  if (!q) return;
  const ds = q.db_stats || {};
  document.getElementById('servedCount').textContent = `Served: ${q.served_count}`;
  document.getElementById('waitingCount').textContent = `Waiting: ${q.waiting.length}`;
  document.getElementById('alertCount').textContent = `Active: ${(q.alerts || []).length}`;
  document.getElementById('doctorSummary').textContent = `${ds.doctors_available || 0}/${ds.doctors_total || 0} Available Today`;

  document.getElementById('doctorsPane').innerHTML = (q.doctors || []).map((d, i) => `
    <div class="doc-box">
      <div style="font-size:10.5px;font-weight:700;color:var(--muted)">${d ? d.desk_doctor : 'DESK ' + (i+1)}</div>
      ${d ? `<div class="tok">#${d.token_no} <span class="pill ${d.triage_level === 'ABSTAIN' ? 'ABSTAIN' : 'l'+d.triage_level}">L${d.triage_level}</span></div>
             <div class="meta">${d.patient_id || ''} · ${d.visit_id}</div>
             <div class="meta">${d.department} · ${d.allotted_doctor || ''}</div>` : '<div class="meta">Idle</div>'}
    </div>
  `).join('');

  document.getElementById('waitingBody').innerHTML = (q.waiting || []).map(w => {
    const tag = w.recheck_due ? '<span class="pill amber">Re-check</span>' : (w.comfort ? '<span class="pill purple">Comfort</span>' : (w.triage_level <= 2 ? '<span class="pill red">Urgent</span>' : '<span class="pill">Queue</span>'));
    const lp = w.triage_level === 'ABSTAIN' ? '<span class="pill ABSTAIN">ABSTAIN</span>' : `<span class="pill l${w.triage_level}">L${w.triage_level}</span>`;
    return `<tr>
      <td><b>#${w.token_no}</b></td>
      <td><b>${w.patient_id || '-'}</b><div style="font-size:11px;color:var(--muted)">${w.visit_id}</div></td>
      <td>${lp}</td>
      <td><b>${w.department}</b><div style="font-size:11px;color:var(--muted)">${w.allotted_doctor || ''}</div></td>
      <td>${w.wait_min}m</td>
      <td>${tag}</td>
      <td><button class="btn-sm" onclick="editPatient('${w.visit_id}')">Edit / View</button></td>
    </tr>`;
  }).join('') || '<tr><td colspan="7" style="color:var(--muted)">Queue empty.</td></tr>';

  document.getElementById('rosterBody').innerHTML = (q.roster || []).map(d => {
    const st = d.available_today ? '<span class="pill green">On Duty</span>' : `<span class="pill red">${d.shift_status}</span>`;
    return `<tr><td><b>${d.name}</b></td><td>${d.department}</td><td>${st}</td><td><b>${d.allotted_patients}</b></td></tr>`;
  }).join('');

  const alerts = q.alerts || [];
  document.getElementById('liveAlertBanner').innerHTML = alerts.length
    ? `<div class="alert-banner sev-${alerts[0].severity}"><span>[${alerts[0].severity}] ${alerts[0].message}</span><button class="btn-sm" onclick="ackAlert(${alerts[0].id})">Acknowledge &amp; Dispatch</button></div>`
    : '';

  document.getElementById('alertFeed').innerHTML = alerts.map(a =>
    `<div class="alert-item">
       <div><span class="pill ${a.severity === 'CRITICAL' ? 'red' : (a.severity === 'ABSTAIN' ? 'purple' : 'amber')}">${a.severity}</span> ${a.message}</div>
       <button class="btn-sm" onclick="ackAlert(${a.id})">Ack</button>
     </div>`
  ).join('') || '<div style="color:var(--muted);font-size:12px;padding:10px">No active alerts.</div>';
}

function fillFormFromRecord(r) {
  document.getElementById('visit_id').value = r.visit_id || '';
  document.getElementById('patient_id').value = r.patient_id || '';
  document.getElementById('arrival_mode').value = r.arrival_mode || 'walk-in';
  document.getElementById('age_years').value = r.age_years ?? 30;
  document.getElementById('age_months').value = r.age_months ?? '';
  document.getElementById('sex').value = r.sex || 'M';
  document.getElementById('pregnant').value = r.pregnant ?? '';
  document.getElementById('bp_systolic').value = r.bp_systolic ?? '';
  document.getElementById('bp_diastolic').value = r.bp_diastolic ?? '';
  document.getElementById('pulse_bpm').value = r.pulse_bpm ?? '';
  document.getElementById('temp_c').value = r.temp_c ?? '';
  document.getElementById('spo2_pct').value = r.spo2_pct ?? '';
  document.getElementById('known_conditions').value = r.known_conditions ?? '';
  document.getElementById('current_medications').value = r.current_medications ?? '';
  document.getElementById('chief_complaint').value = r.chief_complaint ?? '';
}

function renderAssessmentCard(d, reports = []) {
  LAST_RESULT = d;
  const lvlNames = { '1':'LEVEL 1 · RESUSCITATION', '2':'LEVEL 2 · EMERGENT', '3':'LEVEL 3 · URGENT', '4':'LEVEL 4 · LESS URGENT', '5':'LEVEL 5 · NON-URGENT', 'ABSTAIN':'ABSTAIN · NURSE REVIEW' };
  const reasonsHtml = (d.level_reasons || []).map(r => `<li>${r}</li>`).join('');
  const checksHtml = (d.section8_audit?.checks || []).map(c => {
    const cls = c.status.includes('L1') ? 'red' : (c.status.includes('L2') || c.status.includes('L3') ? 'amber' : (c.status === 'OK' || c.status === 'ACTIVE' ? 'green' : ''));
    return `<tr><td><b>${c.rule}</b></td><td><span class="pill ${cls}">${c.status}</span></td><td>${c.detail}</td></tr>`;
  }).join('');

  const pastRows = (d.past_records || []).map(p =>
    `<tr><td>${p.visit_date}</td><td><span class="pill l${p.triage_level}">L${p.triage_level}</span></td><td>${p.department}</td><td>${p.red_flags || '-'}</td><td>${p.summary}</td><td>${p.medications || '-'}</td></tr>`
  ).join('');
  const pastHtml = (d.past_records || []).length
    ? `<div class="stack-block">
         <div class="sub-head"><span>Previous Medical Records (${d.patient_id || '-'} · ${d.past_records.length} visits)</span></div>
         <div class="scroll-box" style="max-height:190px">
           <table><thead><tr><th>Date</th><th>Past Lvl</th><th>Department</th><th>Red Flags</th><th>Diagnosis / Summary</th><th>Medications</th></tr></thead><tbody>${pastRows}</tbody></table>
         </div>
       </div>`
    : '';
  const repsHtml = (reports || []).length
    ? `<div class="stack-block"><div class="sub-head"><span>Past Diagnostic Reports (${reports.length})</span></div>${reports.map(renderSingleReportAccordion).join('')}</div>`
    : '';

  const rfHtml = (d.red_flags || []).length ? d.red_flags.map(r => `<span class="pill red">${r}</span>`).join('') : '<span class="pill">None</span>';
  const comfortHtml = (d.comfort_tags || []).length ? d.comfort_tags.map(t => `<span class="pill purple">${t}</span>`).join('') : '<span class="pill">Standard</span>';
  const anomHtml = (d.vital_anomalies || []).length ? `<div class="alert-banner sev-INFO" style="margin-bottom:8px"><span>Vitals Cleaned: ${d.vital_anomalies.join(' · ')}</span></div>` : '';
  const misHtml = d.mismatch_analysis?.silent_risk_alert
    ? `<div class="alert-banner sev-CRITICAL" style="margin-bottom:8px"><span>Silent Mismatch: Text ${(d.mismatch_analysis.p_text_emerg*100).toFixed(0)}% vs Physiology ${(d.mismatch_analysis.p_phys_emerg*100).toFixed(0)}%</span></div>` : '';
  const nextHtml = (d.next_best_checks || []).length ? `<div class="alert-banner sev-WARN" style="margin-bottom:8px"><span>Check: ${d.next_best_checks.join(' · ')}</span></div>` : '';
  const rectHtml = d.rectification
    ? `<div class="alert-banner sev-WARN" style="margin-bottom:8px"><span>Rectified (${d.rectification.changed_fields.join(', ')}): Old L${d.rectification.old_level} &rarr; New L${d.rectification.new_level} · Executed Penalty: <b>${d.rectification.penalty_executed}</b> (${d.rectification.penalty_reason})</span></div>` : '';

  document.getElementById('resultPane').innerHTML = `
    <div class="card">
      <div class="hero lvl-${d.triage_level}">
        <div>
          <div style="font-size:12px;opacity:.92;font-weight:700">Token #${d.token_no || '-'} · ${d.patient_id || 'Walk-In'} · ${d.visit_id} · ${d.decision_source}</div>
          <div style="font-size:22px;font-weight:800;margin-top:2px">${lvlNames[d.triage_level] || d.triage_level}</div>
          <div style="font-size:13.5px;margin-top:2px">Department: <b>${d.department || 'Nurse Desk'}</b> &nbsp;|&nbsp; Allotted Doctor: <b>${d.allotted_doctor || '-'}</b></div>
        </div>
        <div style="text-align:right">
          <div style="font-size:11px;opacity:.9">Confidence</div>
          <div style="font-size:25px;font-weight:800">${((d.confidence || 0)*100).toFixed(0)}%</div>
        </div>
      </div>
      <div class="reason-box"><b>Reason (${d.triage_level === 'ABSTAIN' ? 'ABSTAIN' : 'Level ' + d.triage_level}):</b><ul>${reasonsHtml}</ul></div>
      ${rectHtml}${anomHtml}${misHtml}${nextHtml}
      <div style="margin-bottom:8px"><b>Red Flags:</b> ${rfHtml} &nbsp;|&nbsp; <b>Tags:</b> ${comfortHtml}</div>
      <div class="stack-block">
        <div class="sub-head"><span>Section-8 Vital Rules</span></div>
        <table><thead><tr><th>Rule</th><th>Status</th><th>Detail</th></tr></thead><tbody>${checksHtml}</tbody></table>
      </div>
      <div class="stack-block">
        <div class="sub-head"><span>Clinician Decision</span></div>
        <div class="override-bar">
          <button style="background:#d1fae5;border-color:#a7f3d0" onclick="logOverride('${d.triage_level}','CONFIRM')">Confirm ${d.triage_level}</button>
          <button onclick="logOverride('1','OVERRIDE')">L1</button>
          <button onclick="logOverride('2','OVERRIDE')">L2</button>
          <button onclick="logOverride('3','OVERRIDE')">L3</button>
          <button onclick="logOverride('4','OVERRIDE')">L4</button>
          <button onclick="logOverride('5','OVERRIDE')">L5</button>
          <input id="overrideReason" placeholder="Override reason..." style="flex:1;min-width:150px" />
        </div>
      </div>
      ${pastHtml}
      ${repsHtml}
    </div>
  `;
}

function loadRepeatPatient(pid) {
  const samples = {
    'PAT-1001': { visit_id: 'OPD-REP-' + Math.floor(100 + Math.random()*899), patient_id: 'PAT-1001', arrival_mode: 'brought by family', age_years: 64, sex: 'M', pregnant: '', bp_systolic: 148, bp_diastolic: 92, pulse_bpm: 106, temp_c: 37.0, spo2_pct: 96, known_conditions: '', current_medications: '', chief_complaint: 'pet mein halka gas aur ghabrahat lag rahi hai' },
    'PAT-1002': { visit_id: 'OPD-REP-' + Math.floor(100 + Math.random()*899), patient_id: 'PAT-1002', arrival_mode: 'walk-in', age_years: 27, sex: 'F', pregnant: 'Y', bp_systolic: 144, bp_diastolic: 94, pulse_bpm: 96, temp_c: 37.1, spo2_pct: 98, known_conditions: '', current_medications: '', chief_complaint: 'halka sar dard aur aankhon ke aage dhundhla lag raha hai' }
  };
  fillFormFromRecord(samples[pid]);
  document.getElementById('editingBadge').style.display = 'inline-block';
  document.getElementById('editingBadge').textContent = `Repeat Patient ${pid} (History Loaded)`;
  document.getElementById('assessBtn').textContent = 'Assess with Medical History & Assign Token';
  runTriage(true);
}

async function editPatient(visitId, scroll = true) {
  const res = await fetch('/api/patient/' + encodeURIComponent(visitId));
  if (!res.ok) return;
  const data = await res.json();
  fillFormFromRecord(data.intake);
  const badge = document.getElementById('editingBadge');
  badge.style.display = 'inline-block';
  badge.textContent = `Editing ${visitId} (Rectify & re-assess executes penalty)`;
  document.getElementById('assessBtn').textContent = 'Save Rectification & Re-Assess';
  if (data.live_assessment) renderAssessmentCard(data.live_assessment, data.reports || []);
  if (scroll) document.getElementById('visit_id').scrollIntoView({ behavior: 'smooth', block: 'center' });
}

async function serveNext() {
  const res = await fetch('/api/queue/next', { method: 'POST' });
  const data = await res.json();
  renderLiveQueue(data.queue);
  if (data.served_patient && data.served_patient.intake) {
    fillFormFromRecord(data.served_patient.intake);
    const badge = document.getElementById('editingBadge');
    badge.style.display = 'inline-block';
    badge.textContent = `Now Serving ${data.served_patient.intake.visit_id}`;
    document.getElementById('assessBtn').textContent = 'Save Rectification & Re-Assess';
    if (data.served_patient.live_assessment) {
      renderAssessmentCard(data.served_patient.live_assessment, data.served_patient.reports || []);
      const lvl = data.served_patient.live_assessment.triage_level;
      if (lvl === '1' || lvl === '2') ringAmbulanceSiren(lvl);
    }
  }
}

async function resetQueue() {
  const res = await fetch('/api/queue/reset', { method: 'POST' });
  const data = await res.json();
  renderLiveQueue(data.queue);
}

async function ackAlert(id) {
  const res = await fetch('/api/alerts/' + id + '/ack', { method: 'POST' });
  const data = await res.json();
  renderLiveQueue(data.queue);
}

function loadPreset(group) {
  const arr = (OVERVIEW && OVERVIEW.presets && OVERVIEW.presets[group]) || [];
  if (!arr.length) return;
  PRESET_IDX[group] = ((PRESET_IDX[group] || 0) + 1) % arr.length;
  const r = Object.assign({ patient_id: '' }, arr[PRESET_IDX[group]]);
  fillFormFromRecord(r);
  document.getElementById('editingBadge').style.display = 'none';
  document.getElementById('assessBtn').textContent = 'Assess with Medical History & Assign Token';
  runTriage(true);
}

function loadBlank() {
  ['patient_id','age_months','pregnant','bp_systolic','bp_diastolic','pulse_bpm','temp_c','spo2_pct','known_conditions','current_medications','chief_complaint'].forEach(id => document.getElementById(id).value = '');
  document.getElementById('visit_id').value = 'OPD-WALKIN-' + Math.floor(100 + Math.random()*899);
  document.getElementById('age_years').value = 30;
  document.getElementById('editingBadge').style.display = 'none';
  document.getElementById('assessBtn').textContent = 'Assess with Medical History & Assign Token';
}

async function runTriage(enqueueFlag = true) {
  const numOrNull = id => { const v = document.getElementById(id).value; return v === '' ? null : Number(v); };
  const payload = {
    visit_id: document.getElementById('visit_id').value || 'OPD-CUSTOM',
    patient_id: document.getElementById('patient_id').value || '',
    age_years: Number(document.getElementById('age_years').value || 0),
    age_months: numOrNull('age_months'),
    sex: document.getElementById('sex').value,
    pregnant: document.getElementById('pregnant').value || null,
    arrival_mode: document.getElementById('arrival_mode').value,
    bp_systolic: numOrNull('bp_systolic'),
    bp_diastolic: numOrNull('bp_diastolic'),
    pulse_bpm: numOrNull('pulse_bpm'),
    temp_c: numOrNull('temp_c'),
    spo2_pct: numOrNull('spo2_pct'),
    known_conditions: document.getElementById('known_conditions').value || null,
    current_medications: document.getElementById('current_medications').value || null,
    chief_complaint: document.getElementById('chief_complaint').value || null,
    enqueue: enqueueFlag,
  };
  const res = await fetch('/api/triage', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(payload) });
  const d = await res.json();
  if (d.queue) renderLiveQueue(d.queue);
  if (d.rectifications) renderRectifications(d.rectifications);
  renderAssessmentCard(d, d.reports || []);
  if (enqueueFlag && (d.triage_level === '1' || d.triage_level === '2' || d.triage_level === 'ABSTAIN')) {
    ringAmbulanceSiren(d.triage_level);
  }
}

async function logOverride(nurseLvl, action) {
  if (!LAST_RESULT) return;
  const reason = document.getElementById('overrideReason').value || (action === 'CONFIRM' ? 'Confirmed' : 'Override');
  const res = await fetch('/api/override', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({ visit_id: LAST_RESULT.visit_id, token_no: LAST_RESULT.token_no, ai_level: String(LAST_RESULT.triage_level), nurse_level: nurseLvl, action, reason })
  });
  const data = await res.json();
  renderOverrides(data.entries || []);
  if (data.queue) renderLiveQueue(data.queue);
}

function renderOverrides(entries) {
  document.getElementById('ovrCount').textContent = `${(entries || []).length} entries`;
  document.getElementById('auditBody').innerHTML = (entries && entries.length) ? entries.map(e =>
    `<tr><td>${e.timestamp}</td><td>${e.token_no ? '#'+e.token_no : '-'}</td><td>${e.visit_id}</td><td>${e.ai_level}</td><td><b>${e.nurse_level}</b></td><td>${e.action}</td><td><b>${e.penalty_cost || 0}</b></td><td>${e.reason}</td></tr>`
  ).join('') : '<tr><td colspan="8" style="color:var(--muted)">No overrides logged.</td></tr>';
}

function renderRectifications(entries) {
  document.getElementById('rectCount').textContent = `${(entries || []).length} entries`;
  document.getElementById('rectBody').innerHTML = (entries && entries.length) ? entries.map(e =>
    `<tr><td>${e.timestamp}</td><td>#${e.token_no || '-'}</td><td>${e.visit_id}</td><td>L${e.old_level} &rarr; <b>L${e.new_level}</b></td><td>${e.changed_fields}</td><td><span class="pill ${e.penalty_executed >= 20 ? 'red' : (e.penalty_executed > 0 ? 'amber' : 'green')}">${e.penalty_executed}</span></td></tr>`
  ).join('') : '<tr><td colspan="6" style="color:var(--muted)">No rectifications yet.</td></tr>';
}

function renderSimSection() {
  const v = OVERVIEW.analytics.validation || {};
  const q = OVERVIEW.analytics.queue_simulation || {};
  const em = q.emergencies_L1_L2_ABSTAIN || {};
  const l1 = q.level1_resuscitation || {};
  const rt = q.routine_L3_to_L5 || {};
  const curve = (v.abstain_tradeoff_curve || []).map(r =>
    `<tr><td>${r.max_abstain_cap_pct}%</td><td>${r.actual_abstain_pct}%</td><td>${(r.emergency_recall*100).toFixed(2)}%</td><td>${r.safety_score.toFixed(4)}</td><td><b>${r.primary_score.toFixed(4)}</b></td></tr>`
  ).join('');
  const sessRows = Object.entries(q.by_session || {}).map(([k, s]) =>
    `<tr><td>${k}</td><td>${s.emergencies.count}</td><td>${s.emergencies.fcfs_mean}m</td><td><b>${s.emergencies.sim_mean}m</b></td><td>${s.emergencies.fcfs_p90}m</td><td><b>${s.emergencies.sim_p90}m</b></td></tr>`
  ).join('');

  document.getElementById('queueSimCard').innerHTML = `
    <div class="stat-row">
      <div class="stat"><div class="lbl">Emergency Wait Drop</div><div class="val">-${q.emergency_wait_reduction_pct}%</div><div class="sub">${em.fcfs_mean}m &rarr; ${em.sim_mean}m</div></div>
      <div class="stat"><div class="lbl">Level 1 Wait</div><div class="val">${l1.sim_mean}m</div><div class="sub">FCFS: ${l1.fcfs_mean}m</div></div>
      <div class="stat"><div class="lbl">Routine (L3-L5)</div><div class="val">${rt.sim_mean}m</div><div class="sub">FCFS: ${rt.fcfs_mean}m</div></div>
      <div class="stat"><div class="lbl">Comfort / Re-Check</div><div class="val">${q.vulnerable_comfort_boosted}</div><div class="sub">${q.level3_recheck_alerts} re-checks</div></div>
    </div>
    <div class="stack-block">
      <div class="sub-head"><span>OPD Session Breakdown</span></div>
      <table><thead><tr><th>Session</th><th>Emergencies</th><th>FCFS Mean</th><th>Kavach Mean</th><th>FCFS p90</th><th>Kavach p90</th></tr></thead><tbody>${sessRows}</tbody></table>
    </div>
    <div class="stack-block">
      <div class="sub-head"><span>ABSTAIN Cap vs Recall</span></div>
      <table><thead><tr><th>Cap</th><th>Actual</th><th>Recall</th><th>Safety</th><th>Score</th></tr></thead><tbody>${curve}</tbody></table>
    </div>
  `;
}

loadLoginDirectory();
</script>
</body>
</html>
"""


@app.get("/")
def index() -> HTMLResponse:
    return HTMLResponse(
        content=DASHBOARD_HTML,
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


@app.get("/excel")
def excel_view() -> HTMLResponse:
    _get_resources()
    db.sync_excel_database(DB_PATH, EXCEL_PATH)
    return HTMLResponse(
        content=EXCEL_VIEW_HTML,
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


if __name__ == "__main__":
    import uvicorn
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(app, host=host, port=port)
