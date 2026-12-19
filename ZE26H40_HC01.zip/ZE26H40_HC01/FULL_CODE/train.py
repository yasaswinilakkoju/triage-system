#!/usr/bin/env python3
"""Train Deep Neural + HGB Kavach-OPD pipeline, run temporal validation, and simulate OPD queue."""
from __future__ import annotations

import argparse
import json
import os
import sys

import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
FULL_CODE_DIR = os.path.dirname(__file__)
if FULL_CODE_DIR not in sys.path:
    sys.path.insert(0, FULL_CODE_DIR)

from triage_core.pipeline import TriagePipeline
from triage_core.queue_sim import simulate_opd_queue
from triage_core.rules import compute_age_years


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(REPO_ROOT, "data"))
    ap.add_argument("--embedder-dir", default=os.path.join(REPO_ROOT, "models", "hf_minilm"))
    ap.add_argument("--model-out", default=os.path.join(REPO_ROOT, "models", "kavach_triage.joblib"))
    ap.add_argument("--analytics-out", default=os.path.join(REPO_ROOT, "models", "analytics.json"))
    args = ap.parse_args()

    intake_train = pd.read_csv(os.path.join(args.data_dir, "intake_train.csv"))
    train_labels = pd.read_csv(os.path.join(args.data_dir, "train_labels.csv"))
    intake_test = pd.read_csv(os.path.join(args.data_dir, "intake_test.csv"))
    arrival_log = pd.read_csv(os.path.join(args.data_dir, "arrival_log.csv"))

    emb_train_cache = os.path.join(REPO_ROOT, "models", "emb_train.npy")
    emb_test_cache = os.path.join(REPO_ROOT, "models", "emb_test.npy")

    print("Training Multilingual Transformer + CrossModalTriageNet pipeline on", len(intake_train), "visits...")
    pipe = TriagePipeline(embedder_dir=args.embedder_dir, data_dir=args.data_dir)
    val_metrics = pipe.fit(intake_train, train_labels, cache_emb_path=emb_train_cache)

    print("\n=== TEMPORAL VALIDATION (Aug 23 - Aug 29) ===")
    print(json.dumps(val_metrics, indent=2))

    pipe.save(args.model_out)
    print(f"\nSaved model bundle -> {args.model_out}")

    sub_test, diag_test = pipe.predict_df(intake_test, cache_emb_path=emb_test_cache)
    sub_train, diag_train = pipe.predict_df(intake_train, cache_emb_path=emb_train_cache)

    all_sub = pd.concat([sub_train, sub_test], ignore_index=True)
    pred_levels = {
        r["visit_id"]: (0 if str(r["triage_level"]) == "ABSTAIN" else int(r["triage_level"]))
        for _, r in all_sub.iterrows()
    }
    all_intake = pd.concat([intake_train, intake_test], ignore_index=True)
    patient_meta = {
        r["visit_id"]: {
            "age_years": compute_age_years(r["age_years"], r.get("age_months")),
            "pregnant": str(r.get("pregnant", "")),
        }
        for _, r in all_intake.iterrows()
    }

    print("\nRunning 2-doctor Chandrapuri OPD queue simulation on arrival_log.csv (30,327 visits)...")
    queue_stats = simulate_opd_queue(arrival_log, pred_levels, patient_meta=patient_meta)
    print("Emergency wait reduction:", queue_stats["emergency_wait_reduction_pct"], "%")
    print("Emergency FCFS vs Smart mean (min):", queue_stats["emergencies_L1_L2_ABSTAIN"]["fcfs_mean"], "->", queue_stats["emergencies_L1_L2_ABSTAIN"]["sim_mean"])

    merged_test = intake_test.merge(sub_test, on="visit_id").merge(diag_test, on="visit_id")
    silent_cases = merged_test[merged_test["silent_risk_alert"] == 1].head(5)["visit_id"].tolist()
    dirty_cases = merged_test[(merged_test["temp_from_f"] == 1) | (merged_test["bp_zero"] == 1) | (merged_test["bp_swapped"] == 1)].head(5)["visit_id"].tolist()
    abstain_cases = merged_test[merged_test["triage_level"] == "ABSTAIN"].head(5)["visit_id"].tolist()
    l1_cases = merged_test[merged_test["triage_level"] == "1"].head(5)["visit_id"].tolist()

    analytics = {
        "validation": val_metrics,
        "queue_simulation": queue_stats,
        "test_distribution": sub_test["triage_level"].astype(str).value_counts().to_dict(),
        "demo_preset_ids": {
            "level1_critical": l1_cases,
            "silent_mismatch": silent_cases,
            "dirty_vitals": dirty_cases,
            "abstain_review": abstain_cases,
        },
    }
    os.makedirs(os.path.dirname(args.analytics_out) or ".", exist_ok=True)
    with open(args.analytics_out, "w", encoding="utf-8") as f:
        json.dump(analytics, f, indent=2)
    print(f"Saved analytics -> {args.analytics_out}")


if __name__ == "__main__":
    main()
