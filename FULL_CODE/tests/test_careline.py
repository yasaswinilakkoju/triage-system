"""Unit tests for CareLine triage safety rules, vitals sanitization, and 3-role DB scoping."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

import pandas as pd

FULL_CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REPO_ROOT = os.path.abspath(os.path.join(FULL_CODE_DIR, ".."))
if FULL_CODE_DIR not in sys.path:
    sys.path.insert(0, FULL_CODE_DIR)

from triage_core import db
from triage_core.rules import evaluate_section8_rules, sanitize_vitals_df


class CareLineCoreTests(unittest.TestCase):
    def test_sanitize_vitals_repairs_dirty_entries(self) -> None:
        df = pd.DataFrame([
            {"bp_systolic": 0, "bp_diastolic": 0, "pulse_bpm": 102, "temp_c": 96.0, "spo2_pct": 95},
            {"bp_systolic": 80, "bp_diastolic": 130, "pulse_bpm": 88, "temp_c": 37.0, "spo2_pct": 98},
        ])
        out = sanitize_vitals_df(df)
        self.assertTrue(pd.isna(out.loc[0, "sbp"]))
        self.assertEqual(int(out.loc[0, "bp_zero"]), 1)
        self.assertEqual(int(out.loc[0, "temp_from_f"]), 1)
        self.assertAlmostEqual(float(out.loc[0, "temp"]), 35.56, places=1)

        self.assertEqual(int(out.loc[1, "bp_swapped"]), 1)
        self.assertEqual(float(out.loc[1, "sbp"]), 130.0)
        self.assertEqual(float(out.loc[1, "dbp"]), 80.0)

    def test_section8_safety_floor_escalates_hypoxia_and_crisis(self) -> None:
        res1 = evaluate_section8_rules(
            54, None, "", {"sbp": 110.0, "dbp": 70.0, "hr": 118.0, "temp": 37.2, "spo2": 82.0}
        )
        self.assertEqual(res1["floor_level"], 1)
        self.assertTrue(len(res1["triggered_rules"]) >= 1)

        res2 = evaluate_section8_rules(
            60, None, "", {"sbp": 225.0, "dbp": 110.0, "hr": 96.0, "temp": 37.0, "spo2": 97.0}
        )
        self.assertEqual(res2["floor_level"], 2)

    def test_db_roles_strict_doctor_scoping_and_patient_reports(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_careline.db")
            excel_path = os.path.join(tmpdir, "test_careline.xlsx")
            orig_excel = os.environ.get("KAVACH_EXCEL_PATH")
            os.environ["KAVACH_EXCEL_PATH"] = excel_path
            try:
                db.init_and_seed_db(db_path, REPO_ROOT)
                self.assertTrue(os.path.exists(excel_path))

                doc_user = db.authenticate_user(db_path, "DOCTOR", "DOC-16", "careline")
                nurse_user = db.authenticate_user(db_path, "NURSE", "NUR-01", "careline")
                pat_user = db.authenticate_user(db_path, "PATIENT", "PAT-1001", "careline")
                self.assertIsNotNone(doc_user)
                self.assertIsNotNone(nurse_user)
                self.assertIsNotNone(pat_user)
                self.assertIsNone(db.authenticate_user(db_path, "DOCTOR", "DOC-16", "wrong"))

                doc16 = db.fetch_doctor_portal_db(db_path, "DOC-16")
                self.assertIsNotNone(doc16)
                treated_pids = {t["patient_id"] for t in doc16["treated_patients"]}
                self.assertIn("PAT-1001", treated_pids)
                for v in doc16["active_queue"] + doc16["treated_patients"]:
                    dept = v.get("department", "")
                    allotted = v.get("allotted_doctor", "")
                    self.assertTrue(
                        dept == "Cardiology" or "Dr. B. Chatterjee" in allotted,
                        f"Leaked cross-doctor patient: {v}",
                    )

                pat_portal = db.fetch_patient_portal_db(db_path, "PAT-1001")
                self.assertIsNotNone(pat_portal)
                grp = pat_portal["reports_by_type"]
                self.assertGreaterEqual(len(grp["LAB"]), 1)
                self.assertGreaterEqual(len(grp["SCAN"]), 1)
                self.assertGreaterEqual(len(grp["XRAY"]), 1)
                self.assertGreaterEqual(len(grp["ECG"]), 1)
            finally:
                if orig_excel is None:
                    os.environ.pop("KAVACH_EXCEL_PATH", None)
                else:
                    os.environ["KAVACH_EXCEL_PATH"] = orig_excel


if __name__ == "__main__":
    unittest.main()
