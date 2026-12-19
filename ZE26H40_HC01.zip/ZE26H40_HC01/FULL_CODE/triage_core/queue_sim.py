"""Chandrapuri OPD 2-doctor queue simulator: FCFS vs Safety+Comfort Priority Queue."""
from __future__ import annotations

import heapq
from typing import Any

import numpy as np
import pandas as pd


def _is_reduced_session(opd_date: str) -> bool:
    """OPD runs 08:00-11:00 on Sundays and Independence Day (Aug 15), 08:00-14:00 Mon-Sat."""
    ts = pd.Timestamp(opd_date)
    return ts.dayofweek == 6 or (ts.month == 8 and ts.day == 15)


def simulate_opd_queue(
    arrival_df: pd.DataFrame,
    pred_levels: dict[str, int],
    patient_meta: dict[str, dict[str, Any]] | None = None,
    aging_minutes_per_level: float = 35.0,
    recheck_threshold_min: float = 30.0,
) -> dict[str, Any]:
    """
    Simulate the 2-doctor first-contact desk on arrival_log.csv.

    pred_levels maps visit_id -> predicted level (1..5, or 0=ABSTAIN treated as L2 priority).
    patient_meta optionally provides {'age_years': float, 'pregnant': str} for comfort boost.
    """
    df = arrival_df.copy()
    df["arr_dt"] = pd.to_datetime(df["arrival_ts"])
    df["fcfs_dt"] = pd.to_datetime(df["fcfs_consult_start_ts"])
    df["fcfs_wait_min"] = (df["fcfs_dt"] - df["arr_dt"]).dt.total_seconds() / 60.0
    df["pred_lvl"] = df["visit_id"].map(pred_levels).fillna(4).astype(int)

    sim_waits: dict[str, float] = {}
    recheck_flags = 0
    comfort_boosted = 0

    for opd_date, day_df in df.groupby("opd_date", sort=True):
        day_df = day_df.sort_values(["arr_dt", "token_no"]).reset_index(drop=True)
        n = len(day_df)
        day_start = pd.Timestamp(f"{opd_date} 08:00:00")
        doc_free = [day_start, day_start]

        arr_times = day_df["arr_dt"].tolist()
        consult_mins = day_df["consult_minutes"].astype(float).tolist()
        vids = day_df["visit_id"].tolist()
        lvls = day_df["pred_lvl"].tolist()

        idx = 0
        waiting: list[int] = []
        done = 0

        while done < n:
            # Pick whichever doctor becomes free first
            doc_idx = 0 if doc_free[0] <= doc_free[1] else 1
            t_now = doc_free[doc_idx]

            # If nobody is waiting yet, advance clock to next arrival
            if not waiting and idx < n and arr_times[idx] > t_now:
                t_now = arr_times[idx]

            # Enqueue everyone who has arrived by t_now
            while idx < n and arr_times[idx] <= t_now:
                waiting.append(idx)
                idx += 1

            # Choose next patient using Safety + Comfort + Anti-Starvation score (lower = higher priority)
            best_pos = 0
            best_score = float("inf")
            for pos, w_i in enumerate(waiting):
                lvl = lvls[w_i]
                # ABSTAIN (0) routed urgently at L2 priority
                eff_lvl = 2 if lvl == 0 else lvl
                wait_m = max(0.0, (t_now - arr_times[w_i]).total_seconds() / 60.0)

                if eff_lvl == 1:
                    score = -10000.0 - wait_m
                elif eff_lvl == 2:
                    score = -1000.0 - wait_m
                else:
                    # Level 3, 4, 5: base priority + aging credit + vulnerable comfort bonus
                    comfort = 0.0
                    if patient_meta and vids[w_i] in patient_meta:
                        m = patient_meta[vids[w_i]]
                        if m.get("age_years", 30) < 2 or m.get("age_years", 30) >= 70 or m.get("pregnant") == "Y":
                            comfort = 0.35
                    score = float(eff_lvl) - comfort - (wait_m / aging_minutes_per_level)

                if score < best_score:
                    best_score = score
                    best_pos = pos

            chosen = waiting.pop(best_pos)
            start_dt = max(t_now, arr_times[chosen])
            wait_min = (start_dt - arr_times[chosen]).total_seconds() / 60.0
            sim_waits[vids[chosen]] = wait_min
            if lvls[chosen] == 3 and wait_min > recheck_threshold_min:
                recheck_flags += 1
            if patient_meta and vids[chosen] in patient_meta:
                m = patient_meta[vids[chosen]]
                if m.get("age_years", 30) < 2 or m.get("age_years", 30) >= 70 or m.get("pregnant") == "Y":
                    comfort_boosted += 1

            doc_free[doc_idx] = start_dt + pd.Timedelta(minutes=consult_mins[chosen])
            done += 1

    df["sim_wait_min"] = df["visit_id"].map(sim_waits)
    df["session_type"] = df["opd_date"].map(lambda d: "Reduced (Sun / Aug 15)" if _is_reduced_session(d) else "Regular (Mon-Sat)")

    emerg_mask = df["pred_lvl"].isin([0, 1, 2])
    l1_mask = df["pred_lvl"] == 1
    routine_mask = df["pred_lvl"].isin([3, 4, 5])

    def stats(sub: pd.DataFrame) -> dict[str, float]:
        if len(sub) == 0:
            return {"count": 0, "fcfs_mean": 0.0, "sim_mean": 0.0, "fcfs_p90": 0.0, "sim_p90": 0.0, "sim_max": 0.0}
        return {
            "count": int(len(sub)),
            "fcfs_mean": round(float(sub["fcfs_wait_min"].mean()), 2),
            "sim_mean": round(float(sub["sim_wait_min"].mean()), 2),
            "fcfs_p90": round(float(sub["fcfs_wait_min"].quantile(0.9)), 2),
            "sim_p90": round(float(sub["sim_wait_min"].quantile(0.9)), 2),
            "fcfs_max": round(float(sub["fcfs_wait_min"].max()), 2),
            "sim_max": round(float(sub["sim_wait_min"].max()), 2),
        }

    em_s = stats(df[emerg_mask])
    reduction_pct = (
        round((1.0 - em_s["sim_mean"] / em_s["fcfs_mean"]) * 100.0, 1)
        if em_s["fcfs_mean"] > 0
        else 0.0
    )

    by_session = {}
    for stype, sdf in df.groupby("session_type"):
        by_session[stype] = {
            "all": stats(sdf),
            "emergencies": stats(sdf[sdf["pred_lvl"].isin([0, 1, 2])]),
        }

    return {
        "emergency_wait_reduction_pct": reduction_pct,
        "emergencies_L1_L2_ABSTAIN": em_s,
        "level1_resuscitation": stats(df[l1_mask]),
        "routine_L3_to_L5": stats(df[routine_mask]),
        "all_visits": stats(df),
        "by_session": by_session,
        "level3_recheck_alerts": recheck_flags,
        "vulnerable_comfort_boosted": comfort_boosted,
    }
