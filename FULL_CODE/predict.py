#!/usr/bin/env python3
"""Generate submission/H1_predictions.csv using the trained Deep Neural + HGB Kavach-OPD bundle."""
from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
FULL_CODE_DIR = os.path.dirname(__file__)
if FULL_CODE_DIR not in sys.path:
    sys.path.insert(0, FULL_CODE_DIR)

try:
    from evaluate import load_submission
except ImportError:
    def load_submission(path: str) -> None:
        df_chk = pd.read_csv(path)
        required = {"visit_id", "triage_level", "department", "red_flags", "confidence"}
        missing = required - set(df_chk.columns)
        if missing:
            raise ValueError(f"Missing required submission columns: {missing}")
        if df_chk["triage_level"].isna().any():
            raise ValueError("Null triage_level values detected")

from triage_core.pipeline import TriagePipeline


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=os.path.join(REPO_ROOT, "data", "intake_test.csv"))
    ap.add_argument("--model", default=os.path.join(REPO_ROOT, "models", "kavach_triage.joblib"))
    ap.add_argument("--embedder-dir", default=os.path.join(REPO_ROOT, "models", "hf_minilm"))
    ap.add_argument("--data-dir", default=os.path.join(REPO_ROOT, "data"))
    ap.add_argument("--out", default=os.path.join(REPO_ROOT, "submission", "H1_predictions.csv"))
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    pipe = TriagePipeline.load(args.model, embedder_dir=args.embedder_dir, data_dir=args.data_dir)
    emb_cache = os.path.join(REPO_ROOT, "models", "emb_test.npy")
    sub, _ = pipe.predict_df(df, cache_emb_path=emb_cache)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    sub.to_csv(args.out, index=False, encoding="utf-8")
    print(f"Wrote {len(sub)} predictions to {args.out}")
    print(sub["triage_level"].astype(str).value_counts().sort_index().to_string())

    load_submission(args.out)
    print("Submission passed evaluate.py format check.")


if __name__ == "__main__":
    main()
