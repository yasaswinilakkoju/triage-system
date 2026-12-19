"""Vital-sign sanitization and deterministic Section-8 clinical escalation rules."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class CleanedVitals:
    sbp: float
    dbp: float
    hr: float
    temp: float
    spo2: float
    bp_zero: bool
    bp_swapped: bool
    temp_from_f: bool
    any_corrupted: bool
    n_usable: int
    shock_index: float
    pulse_pressure: float
    map_est: float


def compute_age_years(age_years: Any, age_months: Any) -> float:
    if pd.notna(age_months) and str(age_months).strip() != "":
        return float(age_months) / 12.0
    return float(age_years)


def sanitize_vitals_df(df: pd.DataFrame) -> pd.DataFrame:
    """Vectorized vital-sign cleaning with anomaly flags for ML and audit trails."""
    out = pd.DataFrame(index=df.index)

    raw_s = pd.to_numeric(df["bp_systolic"], errors="coerce").astype(float)
    raw_d = pd.to_numeric(df["bp_diastolic"], errors="coerce").astype(float)
    bp_zero = (raw_s == 0) | (raw_d == 0)
    both_pos = (raw_s > 0) & (raw_d > 0)
    bp_swapped = both_pos & (raw_s < raw_d)

    s = np.where(bp_swapped, raw_d, raw_s)
    d = np.where(bp_swapped, raw_s, raw_d)

    s_valid = (s >= 30) & (s <= 260)
    d_valid = (d >= 20) & (d <= 160)
    # Require valid pair when both exist, or valid systolic
    bp_pair_valid = pd.Series(s_valid & d_valid & (s > d), index=df.index)
    out["sbp"] = pd.Series(s, index=df.index).where(s_valid)
    out["dbp"] = pd.Series(d, index=df.index).where(d_valid)
    out["bp_zero"] = bp_zero.astype(int)
    out["bp_swapped"] = bp_swapped.astype(int)
    out["bp_corrupted"] = ((raw_s.notna() & ~s_valid & ~bp_zero) | (raw_d.notna() & ~d_valid & ~bp_zero)).astype(int)

    raw_hr = pd.to_numeric(df["pulse_bpm"], errors="coerce").astype(float)
    hr_valid = (raw_hr >= 25) & (raw_hr <= 250)
    out["hr"] = raw_hr.where(hr_valid)
    out["hr_corrupted"] = (raw_hr.notna() & ~hr_valid).astype(int)

    raw_t = pd.to_numeric(df["temp_c"], errors="coerce").astype(float)
    temp_from_f = (raw_t >= 86.0) & (raw_t <= 113.0)
    t_conv = np.where(temp_from_f, (raw_t - 32.0) * 5.0 / 9.0, raw_t)
    t_valid = (t_conv >= 30.0) & (t_conv <= 45.0)
    out["temp"] = pd.Series(t_conv, index=df.index).where(t_valid)
    out["temp_from_f"] = temp_from_f.astype(int)
    out["temp_corrupted"] = (raw_t.notna() & ~t_valid).astype(int)

    raw_o = pd.to_numeric(df["spo2_pct"], errors="coerce").astype(float)
    o_valid = (raw_o >= 50.0) & (raw_o <= 100.0)
    out["spo2"] = raw_o.where(o_valid)
    out["spo2_corrupted"] = (raw_o.notna() & ~o_valid).astype(int)

    out["any_corrupted"] = (
        (out["bp_zero"] == 1)
        | (out["bp_swapped"] == 1)
        | (out["bp_corrupted"] == 1)
        | (out["hr_corrupted"] == 1)
        | (out["temp_corrupted"] == 1)
        | (out["spo2_corrupted"] == 1)
    ).astype(int)

    out["n_usable_vitals"] = (
        bp_pair_valid.astype(int)
        + out["hr"].notna().astype(int)
        + out["temp"].notna().astype(int)
        + out["spo2"].notna().astype(int)
    )

    out["shock_index"] = out["hr"] / out["sbp"].replace(0, np.nan)
    out["pulse_pressure"] = out["sbp"] - out["dbp"]
    out["map_est"] = (out["sbp"] + 2.0 * out["dbp"]) / 3.0
    return out


def evaluate_section8_rules(
    age_years_val: float,
    age_months_val: float | None,
    pregnant_val: str,
    v_row: pd.Series | dict[str, Any],
) -> dict[str, Any]:
    """
    Apply deterministic primer Section 3 & Section 8 vital-sign escalation rules.

    Returns a floor level (1, 2, 3, 4, or 5=no floor), triggered rule strings,
    forced red-flag codes, and a structured checklist for the clinician UI.
    """
    age = compute_age_years(age_years_val, age_months_val)
    preg = str(pregnant_val).strip().upper() if pd.notna(pregnant_val) else ""

    sbp = float(v_row["sbp"]) if pd.notna(v_row["sbp"]) else np.nan
    dbp = float(v_row["dbp"]) if pd.notna(v_row["dbp"]) else np.nan
    hr = float(v_row["hr"]) if pd.notna(v_row["hr"]) else np.nan
    temp = float(v_row["temp"]) if pd.notna(v_row["temp"]) else np.nan
    spo2 = float(v_row["spo2"]) if pd.notna(v_row["spo2"]) else np.nan

    floor = 5
    triggered: list[str] = []
    forced_rf: list[str] = []
    checks: list[dict[str, str]] = []

    def add_check(name: str, status: str, detail: str) -> None:
        checks.append({"rule": name, "status": status, "detail": detail})

    # --- Level 1 Critical Vital Rules ---
    if np.isnan(spo2):
        add_check("SpO2 Critical (<85% L1 / <92% L2)", "MISSING", "SpO2 not recorded or invalid")
    elif spo2 < 85:
        floor = min(floor, 1)
        msg = f"SpO2 {spo2:.0f}% < 85% (Level 1 critical hypoxia)"
        triggered.append(msg)
        add_check("SpO2 Critical (<85% L1 / <92% L2)", "TRIGGERED_L1", msg)
    elif spo2 < 92:
        floor = min(floor, 2)
        msg = f"SpO2 {spo2:.0f}% < 92% (Level 2 danger zone)"
        triggered.append(msg)
        add_check("SpO2 Critical (<85% L1 / <92% L2)", "TRIGGERED_L2", msg)
    elif 92 <= spo2 <= 93:
        floor = min(floor, 3)
        msg = f"SpO2 {spo2:.0f}% in 92-93% (Level 3 amber)"
        triggered.append(msg)
        add_check("SpO2 Critical (<85% L1 / <92% L2)", "AMBER_L3", msg)
    else:
        add_check("SpO2 Critical (<85% L1 / <92% L2)", "OK", f"SpO2 {spo2:.0f}% normal")

    # Systolic BP rules (age-dependent PALS + adult)
    if np.isnan(sbp):
        bp_note = "BP normally unmeasured in young children" if age < 3 else "BP missing or invalid (e.g. 0/0)"
        add_check("Blood Pressure Hypotension / Crisis", "MISSING", bp_note)
    else:
        # PALS hypotension thresholds for L1
        if age < (1.0 / 12.0):
            l1_sbp_lim = 60.0
        elif age < 1.0:
            l1_sbp_lim = 70.0
        elif age < 10.0:
            l1_sbp_lim = 70.0 + 2.0 * float(age_years_val)
        else:
            l1_sbp_lim = 80.0

        if sbp < l1_sbp_lim:
            floor = min(floor, 1)
            msg = f"Systolic BP {sbp:.0f} < {l1_sbp_lim:.0f} mmHg (Level 1 shock hypotension)"
            triggered.append(msg)
            add_check("Blood Pressure Hypotension / Crisis", "TRIGGERED_L1", msg)
        elif (age >= 10.0 and sbp <= 90.0) or (age >= 16.0 and sbp >= 220.0):
            floor = min(floor, 2)
            msg = f"Systolic BP {sbp:.0f} mmHg in Level 2 danger zone"
            triggered.append(msg)
            add_check("Blood Pressure Hypotension / Crisis", "TRIGGERED_L2", msg)
        elif preg == "Y" and ((not np.isnan(sbp) and sbp >= 160.0) or (not np.isnan(dbp) and dbp >= 110.0)):
            floor = min(floor, 2)
            msg = f"Pregnancy severe BP {sbp:.0f}/{dbp:.0f} >= 160/110 (Level 2)"
            triggered.append(msg)
            add_check("Blood Pressure Hypotension / Crisis", "TRIGGERED_L2", msg)
        elif preg == "Y" and ((140.0 <= sbp <= 159.0) or (not np.isnan(dbp) and 90.0 <= dbp <= 109.0)):
            floor = min(floor, 3)
            msg = f"Pregnancy amber BP {sbp:.0f}/{dbp:.0f} (Level 3)"
            triggered.append(msg)
            add_check("Blood Pressure Hypotension / Crisis", "AMBER_L3", msg)
        else:
            add_check("Blood Pressure Hypotension / Crisis", "OK", f"BP {sbp:.0f}/{dbp:.0f} mmHg")

    # Heart rate rules (age-banded)
    if np.isnan(hr):
        add_check("Heart Rate Age-Band Guardrail", "MISSING", "Pulse not recorded or invalid")
    else:
        if age < 8.0 and hr < 60.0:
            floor = min(floor, 1)
            msg = f"Child (<8y) bradycardia HR {hr:.0f} < 60 /min (Level 1)"
            triggered.append(msg)
            add_check("Heart Rate Age-Band Guardrail", "TRIGGERED_L1", msg)
        elif (
            (age < 0.25 and hr > 180.0)
            or (0.25 <= age < 3.0 and hr > 160.0)
            or (3.0 <= age < 8.0 and hr > 140.0)
            or (8.0 <= age < 16.0 and (hr > 120.0 or hr <= 40.0))
            or (age >= 16.0 and (hr >= 131.0 or hr <= 40.0))
        ):
            floor = min(floor, 2)
            msg = f"Heart rate {hr:.0f} /min in Level 2 danger band for age {age:.1f}y"
            triggered.append(msg)
            add_check("Heart Rate Age-Band Guardrail", "TRIGGERED_L2", msg)
        elif age >= 16.0 and 111.0 <= hr <= 130.0:
            floor = min(floor, 3)
            msg = f"Adult HR {hr:.0f} /min in 111-130 amber band (Level 3)"
            triggered.append(msg)
            add_check("Heart Rate Age-Band Guardrail", "AMBER_L3", msg)
        else:
            add_check("Heart Rate Age-Band Guardrail", "OK", f"HR {hr:.0f} /min")

    # Temperature rules
    if np.isnan(temp):
        add_check("Temperature Hypothermia / Infant Fever", "MISSING", "Temperature not recorded or invalid")
    else:
        if temp <= 35.0:
            floor = min(floor, 2)
            msg = f"Hypothermia Temp {temp:.1f}°C <= 35.0°C (Level 2)"
            triggered.append(msg)
            add_check("Temperature Hypothermia / Infant Fever", "TRIGGERED_L2", msg)
        elif age < 0.25 and (temp >= 38.0 or temp < 36.0):
            floor = min(floor, 2)
            msg = f"Infant (<3m) Temp {temp:.1f}°C danger zone (Level 2)"
            triggered.append(msg)
            if temp >= 38.0:
                forced_rf.append("RF_HIGH_FEVER_INFANT")
            add_check("Temperature Hypothermia / Infant Fever", "TRIGGERED_L2", msg)
        elif age >= 0.25 and temp >= 39.1:
            floor = min(floor, 3)
            msg = f"High fever Temp {temp:.1f}°C >= 39.1°C (Level 3 amber)"
            triggered.append(msg)
            add_check("Temperature Hypothermia / Infant Fever", "AMBER_L3", msg)
        else:
            add_check("Temperature Hypothermia / Infant Fever", "OK", f"Temp {temp:.1f}°C")

    # Infant < 3 months floor
    if age < 0.25:
        if floor > 4:
            floor = 4
        add_check("Infant (<3m) Safety Floor", "ACTIVE", "Infants <3 months are never Level 5 (min Level 4)")

    return {
        "floor_level": floor,
        "triggered_rules": triggered,
        "forced_red_flags": sorted(set(forced_rf)),
        "checks": checks,
    }


def batch_section8_floors(df: pd.DataFrame, v_df: pd.DataFrame) -> pd.DataFrame:
    """Compute hard-coded Section-8 vital floors and forced red flags over a dataframe."""
    floors = []
    forced_rfs = []
    n_trig = []
    for i in range(len(df)):
        row = df.iloc[i]
        v_row = v_df.iloc[i]
        res = evaluate_section8_rules(
            age_years_val=row["age_years"],
            age_months_val=row.get("age_months", np.nan),
            pregnant_val=row.get("pregnant", ""),
            v_row=v_row,
        )
        floors.append(res["floor_level"])
        forced_rfs.append(res["forced_red_flags"])
        n_trig.append(len(res["triggered_rules"]))
    return pd.DataFrame(
        {
            "hard_floor": floors,
            "forced_rf": forced_rfs,
            "n_hard_rules_triggered": n_trig,
        },
        index=df.index,
    )
