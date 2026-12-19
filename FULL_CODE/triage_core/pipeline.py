"""Hybrid Multilingual Transformer + PyTorch CrossModalTriageNet + Clinical Subword + HGB Ensemble."""
from __future__ import annotations

import os
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.sparse import hstack
from scipy.special import softmax
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from .decision import bayes_optimal_decode
from .neural import (
    CrossModalTriageNet,
    MultilingualSemanticEncoder,
    predict_neural_triage_net,
    prepare_phys_matrix,
    train_neural_triage_net,
)
from .rules import (
    batch_section8_floors,
    compute_age_years,
    evaluate_section8_rules,
    sanitize_vitals_df,
)
from .text_meds import clean_text_basic, parse_comorbidities_and_meds

DEPARTMENTS = [
    "General Medicine",
    "Paediatrics",
    "Obstetrics & Gynaecology",
    "General Surgery",
    "Orthopaedics",
    "ENT",
    "Ophthalmology",
    "Dermatology",
    "Psychiatry",
    "Dental",
    "Cardiology",
    "Pulmonology/Chest & TB",
    "Emergency/Casualty",
]

RED_FLAG_CODES = [
    "RF_CHEST_PAIN_CARDIAC", "RF_STROKE_SIGNS", "RF_RESP_DISTRESS", "RF_ALTERED_SENSORIUM", "RF_SEIZURE",
    "RF_SEVERE_BLEEDING", "RF_PREGNANCY_BLEEDING", "RF_ECLAMPSIA_SIGNS", "RF_REDUCED_FETAL_MOVEMENT",
    "RF_POISONING", "RF_SNAKEBITE", "RF_SCORPION_STING", "RF_SEVERE_DEHYDRATION", "RF_HIGH_FEVER_INFANT",
    "RF_CHILD_DANGER_SIGNS", "RF_SEPSIS_SIGNS", "RF_MENINGITIS_SIGNS", "RF_DENGUE_WARNING", "RF_SUICIDAL",
    "RF_ACUTE_PSYCHOSIS_AGITATION", "RF_TRAUMA_MAJOR", "RF_ANAPHYLAXIS", "RF_DKA_SIGNS", "RF_HYPOGLYCAEMIA",
    "RF_HEAT_STROKE", "RF_ACUTE_ABDOMEN", "RF_THUNDERCLAP_HEADACHE", "RF_TESTICULAR_TORSION",
    "RF_EYE_EMERGENCY", "RF_BURNS_MAJOR",
]


def _build_base_tabular(df: pd.DataFrame, v_df: pd.DataFrame, tm_df: pd.DataFrame, hr_df: pd.DataFrame) -> pd.DataFrame:
    tab = pd.DataFrame(index=df.index)
    for col in [
        "sbp", "dbp", "hr", "temp", "spo2", "shock_index", "pulse_pressure", "map_est",
        "n_usable_vitals", "bp_zero", "bp_swapped", "temp_from_f", "any_corrupted",
    ]:
        tab[col] = v_df[col].astype(float)

    age_exact = np.array([compute_age_years(r["age_years"], r.get("age_months", np.nan)) for _, r in df.iterrows()], dtype=float)
    tab["age_exact"] = age_exact
    tab["is_infant_u3m"] = (age_exact < 0.25).astype(int)
    tab["is_child_u5"] = (age_exact < 5.0).astype(int)
    tab["is_child_u12"] = (age_exact < 12.0).astype(int)
    tab["is_elderly"] = (age_exact >= 60.0).astype(int)

    sex = df["sex"].fillna("").astype(str).str.upper()
    tab["sex_m"] = (sex == "M").astype(int)
    tab["sex_f"] = (sex == "F").astype(int)

    preg = df["pregnant"].fillna("").astype(str).str.upper()
    tab["preg_y"] = (preg == "Y").astype(int)
    tab["preg_n"] = (preg == "N").astype(int)
    tab["preg_unk"] = (preg == "UNKNOWN").astype(int)

    mode = df["arrival_mode"].fillna("").astype(str).str.lower()
    tab["mode_walkin"] = (mode == "walk-in").astype(int)
    tab["mode_family"] = (mode == "brought by family").astype(int)
    tab["mode_ambulance"] = (mode == "ambulance-referred").astype(int)

    ts = pd.to_datetime(df["arrival_ts"])
    tab["arr_hour"] = ts.dt.hour + ts.dt.minute / 60.0
    tab["is_monday"] = (ts.dt.dayofweek == 0).astype(int)
    tab["is_reduced_day"] = ((ts.dt.dayofweek == 6) | ((ts.dt.month == 8) & (ts.dt.day == 15))).astype(int)

    tab["hard_floor"] = hr_df["hard_floor"].astype(float)
    tab["n_hard_rules"] = hr_df["n_hard_rules_triggered"].astype(float)

    med_cols = [c for c in tm_df.columns if c.startswith("has_") or c == "n_comorbidities"]
    for c in med_cols:
        tab[c] = tm_df[c].astype(float)

    for c in tm_df.columns:
        if c not in med_cols and c not in ("enriched_complaint", "enriched_history"):
            tab[c] = tm_df[c].astype(float)

    return tab


def _split_flags(val: Any) -> list[str]:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return []
    return [t.strip().upper() for t in str(val).replace(",", ";").split(";") if t.strip()]


def _compose_semantic_strings(df: pd.DataFrame) -> list[str]:
    cc = df["chief_complaint"].fillna("").astype(str).map(clean_text_basic)
    cond = df["known_conditions"].fillna("").astype(str).map(clean_text_basic)
    med = df["current_medications"].fillna("").astype(str).map(clean_text_basic)
    out = []
    for c_i, k_i, m_i in zip(cc, cond, med):
        parts = [c_i if c_i else "no complaint"]
        if k_i and k_i not in {"nil", "-", "none", "nothing", "koi nahi", "0", "no"}:
            parts.append(f"conditions: {k_i}")
        if m_i and m_i not in {"nil", "-", "none", "koi dawai nahi", "no medicine"}:
            parts.append(f"medications: {m_i}")
        out.append(" | ".join(parts))
    return out


class TriagePipeline:
    """Multilingual Transformer + CrossModalTriageNet (PyTorch) + Subword Clinical Ensemble + Bayes Cost."""

    def __init__(self, embedder_dir: str = "", data_dir: str = "") -> None:
        self.embedder_dir = embedder_dir
        self.data_dir = data_dir

        # Subword/lexicon clinical encoders (catch transliterated Hinglish/Telugu/Bengali typos)
        self.word_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=7000, sublinear_tf=True)
        self.char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=8000, sublinear_tf=True)
        self.hist_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=1200, sublinear_tf=True)

        self.sub_lvl_clf = LogisticRegression(C=2.0, max_iter=500, class_weight="balanced")
        self.sub_em_clf = LogisticRegression(C=2.0, max_iter=500, class_weight="balanced")
        self.sub_dept_clf = LogisticRegression(C=2.0, max_iter=500)
        self.sub_rf_clfs: dict[str, LogisticRegression] = {}

        # Transformer dense encoder & CrossModalTriageNet
        self.pca = PCA(n_components=32, random_state=42)
        self.phys_scaler: StandardScaler | None = None
        self.rf_def_embs: np.ndarray | None = None
        self.dept_def_embs: np.ndarray | None = None
        self.neural_net: CrossModalTriageNet | None = None

        # Gradient Boosted meta-ensemble
        self.hgb_lvl_model: HistGradientBoostingClassifier | None = None
        self.hgb_assess_model: HistGradientBoostingClassifier | None = None
        self.hgb_dept_model: HistGradientBoostingClassifier | None = None
        self.hgb_rf_models: dict[str, HistGradientBoostingClassifier] = {}

        self.phys_feature_cols: list[str] = []
        self.full_feature_cols: list[str] = []
        self.rf_thresholds: dict[str, float] = {}
        self.nn_blend_w: float = 0.10
        self.rf_weights: tuple[float, float, float] = (0.08, 0.42, 0.50)
        self.temp_scale: float = 1.0
        self.missed_emerg_cost_param: float = 24.0
        self.max_abstain_rate: float = 0.04
        self.unassessable_thresh: float = 0.50
        self.val_metrics: dict[str, Any] = {}

        self._encoder: MultilingualSemanticEncoder | None = None

    def _get_encoder(self) -> MultilingualSemanticEncoder:
        if self._encoder is None:
            self._encoder = MultilingualSemanticEncoder(self.embedder_dir)
        return self._encoder

    def _compute_embeddings(self, df: pd.DataFrame, cache_path: str | None = None) -> np.ndarray:
        if cache_path and os.path.exists(cache_path):
            arr = np.load(cache_path)
            if len(arr) == len(df):
                return arr.astype(np.float32)
        texts = _compose_semantic_strings(df)
        embs = self._get_encoder().encode_texts(texts)
        if cache_path:
            os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
            np.save(cache_path, embs)
        return embs

    def _encode_subwords(self, tm_df: pd.DataFrame, fit: bool = False) -> Any:
        if fit:
            xw = self.word_vec.fit_transform(tm_df["enriched_complaint"])
            xc = self.char_vec.fit_transform(tm_df["enriched_complaint"])
            xh = self.hist_vec.fit_transform(tm_df["enriched_history"])
        else:
            xw = self.word_vec.transform(tm_df["enriched_complaint"])
            xc = self.char_vec.transform(tm_df["enriched_complaint"])
            xh = self.hist_vec.transform(tm_df["enriched_history"])
        return hstack([xw, xc, xh]).tocsr()

    def _init_definition_embeddings(self) -> None:
        enc = self._get_encoder()
        rf_df = pd.read_csv(os.path.join(self.data_dir, "red_flag_codes.csv")).set_index("code")
        self.rf_def_embs = enc.encode_texts([f"{c}: {rf_df.loc[c, 'definition']}" for c in RED_FLAG_CODES])
        dept_df = pd.read_csv(os.path.join(self.data_dir, "departments.csv")).set_index("department")
        self.dept_def_embs = enc.encode_texts([f"{d}: {dept_df.loc[d, 'typical_complaints']}" for d in DEPARTMENTS])

    def _assemble_features(
        self,
        df: pd.DataFrame,
        x_emb: np.ndarray,
        y_lvl: np.ndarray | None = None,
        y_em: np.ndarray | None = None,
        y_dept: np.ndarray | None = None,
        fit: bool = False,
    ) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, pd.DataFrame, Any]:
        v_df = sanitize_vitals_df(df)
        tm_df = parse_comorbidities_and_meds(df)
        hr_df = batch_section8_floors(df, v_df)
        tab = _build_base_tabular(df, v_df, tm_df, hr_df)
        X_sub = self._encode_subwords(tm_df, fit=fit)

        if fit:
            assert y_lvl is not None and y_em is not None and y_dept is not None
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            n = len(df)
            oof_sub_lvl = np.zeros((n, 5), dtype=float)
            oof_sub_em = np.zeros(n, dtype=float)
            oof_sub_dept = np.zeros((n, len(DEPARTMENTS)), dtype=float)
            for tr_i, va_i in skf.split(tab, y_lvl):
                m1 = LogisticRegression(C=2.0, max_iter=400, class_weight="balanced").fit(X_sub[tr_i], y_lvl[tr_i])
                oof_sub_lvl[va_i] = m1.predict_proba(X_sub[va_i])
                m2 = LogisticRegression(C=2.0, max_iter=400, class_weight="balanced").fit(X_sub[tr_i], y_em[tr_i])
                oof_sub_em[va_i] = m2.predict_proba(X_sub[va_i])[:, 1]
                m3 = LogisticRegression(C=2.0, max_iter=400).fit(X_sub[tr_i], y_dept[tr_i])
                oof_sub_dept[va_i] = m3.predict_proba(X_sub[va_i])
            self.sub_lvl_clf.fit(X_sub, y_lvl)
            self.sub_em_clf.fit(X_sub, y_em)
            self.sub_dept_clf.fit(X_sub, y_dept)
            p_sub_lvl, p_sub_em, p_sub_dept = oof_sub_lvl, oof_sub_em, oof_sub_dept
        else:
            p_sub_lvl = self.sub_lvl_clf.predict_proba(X_sub)
            p_sub_em = self.sub_em_clf.predict_proba(X_sub)[:, 1]
            p_sub_dept = self.sub_dept_clf.predict_proba(X_sub)

        phys_cols = [
            c for c in tab.columns
            if not c.startswith("txt_") and c not in ("uninformative_complaint", "complaint_len", "complaint_words", "has_exclaim_or_caps")
        ]
        if fit:
            self.phys_feature_cols = phys_cols
            x_pca = self.pca.fit_transform(x_emb)
            self._init_definition_embeddings()
        else:
            x_pca = self.pca.transform(x_emb)

        x_phys_scaled, self.phys_scaler = prepare_phys_matrix(
            tab[self.phys_feature_cols].values,
            scaler=self.phys_scaler,
            fit=fit,
        )

        assert self.rf_def_embs is not None and self.dept_def_embs is not None
        rf_sims = x_emb @ self.rf_def_embs.T
        dept_sims = x_emb @ self.dept_def_embs.T

        extra: dict[str, np.ndarray] = {}
        for k in range(5):
            extra[f"sub_lvl_{k+1}"] = p_sub_lvl[:, k]
        extra["sub_p_emerg"] = p_sub_em
        for k in range(len(DEPARTMENTS)):
            extra[f"sub_dept_{k}"] = p_sub_dept[:, k]
        for k in range(x_pca.shape[1]):
            extra[f"emb_pca_{k}"] = x_pca[:, k]
        for j, code in enumerate(RED_FLAG_CODES):
            extra[f"sim_{code}"] = rf_sims[:, j]
        for k in range(len(DEPARTMENTS)):
            extra[f"sim_dept_{k}"] = dept_sims[:, k]

        tab_full = pd.concat([tab, pd.DataFrame(extra, index=tab.index)], axis=1)
        return tab_full, x_phys_scaled, v_df, hr_df, X_sub

    def fit(self, intake_df: pd.DataFrame, labels_df: pd.DataFrame, cache_emb_path: str | None = None) -> dict[str, Any]:
        df = intake_df.merge(labels_df, on="visit_id", how="inner").reset_index(drop=True)
        dept_to_id = {d: i for i, d in enumerate(DEPARTMENTS)}
        y_lvl = df["triage_level"].astype(int).values - 1
        y_em = df["true_emergency"].astype(int).values
        y_unass = 1 - df["assessable"].astype(int).values
        y_dept = df["department"].map(dept_to_id).values

        rf_to_id = {c: i for i, c in enumerate(RED_FLAG_CODES)}
        Y_rf = np.zeros((len(df), len(RED_FLAG_CODES)), dtype=int)
        for i, raw in enumerate(df["red_flags"]):
            for c in _split_flags(raw):
                if c in rf_to_id:
                    Y_rf[i, rf_to_id[c]] = 1

        x_emb = self._compute_embeddings(df, cache_path=cache_emb_path)
        tab_base, x_phys_scaled, v_df, hr_df, X_sub = self._assemble_features(
            df, x_emb, y_lvl=y_lvl, y_em=y_em, y_dept=y_dept, fit=True
        )

        ts = pd.to_datetime(df["arrival_ts"])
        val_mask = (ts >= "2026-08-23").values

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        n = len(df)
        nn_lvl_oof = np.zeros((n, 5), dtype=float)
        nn_ua_oof = np.zeros(n, dtype=float)
        nn_dept_oof = np.zeros((n, len(DEPARTMENTS)), dtype=float)
        nn_rf_oof = np.zeros((n, len(RED_FLAG_CODES)), dtype=float)
        nn_txt_em_oof = np.zeros(n, dtype=float)
        nn_phys_em_oof = np.zeros(n, dtype=float)

        print("Training 5-fold PyTorch CrossModalTriageNet + HGB Hybrid...", flush=True)
        for fold, (tr_idx, va_idx) in enumerate(skf.split(tab_base, y_lvl)):
            net = train_neural_triage_net(
                x_emb[tr_idx], x_phys_scaled[tr_idx],
                y_lvl[tr_idx], y_em[tr_idx], y_unass[tr_idx], y_dept[tr_idx], Y_rf[tr_idx],
                epochs=16, batch_size=256, lr=1.5e-3, seed=42 + fold,
            )
            preds = predict_neural_triage_net(net, x_emb[va_idx], x_phys_scaled[va_idx])
            nn_lvl_oof[va_idx] = preds["level_probs"]
            nn_ua_oof[va_idx] = preds["unass_prob"]
            nn_dept_oof[va_idx] = preds["dept_probs"]
            nn_rf_oof[va_idx] = preds["rf_probs"]
            nn_txt_em_oof[va_idx] = preds["text_emerg_prob"]
            nn_phys_em_oof[va_idx] = preds["phys_emerg_prob"]
            print(f"  Neural fold {fold+1}/5 done", flush=True)

        X_full = tab_base.copy()
        for k in range(5):
            X_full[f"nn_lvl_{k+1}"] = nn_lvl_oof[:, k]
        # Cross-modal mismatch blends neural text tower & subword emergency signal vs physiology tower
        p_txt_comb = 0.5 * X_full["sub_p_emerg"].values + 0.5 * nn_txt_em_oof
        X_full["p_text_emerg"] = p_txt_comb
        X_full["p_phys_emerg"] = nn_phys_em_oof
        X_full["mismatch_gap"] = nn_phys_em_oof - p_txt_comb
        X_full["silent_risk_alert"] = ((nn_phys_em_oof >= 0.45) & (p_txt_comb < 0.25)).astype(int)
        for k in range(len(DEPARTMENTS)):
            X_full[f"nn_dept_{k}"] = nn_dept_oof[:, k]
        self.full_feature_cols = list(X_full.columns)

        hgb_lvl_oof = np.zeros((n, 5), dtype=float)
        hgb_ua_oof = np.zeros(n, dtype=float)
        hgb_dept_oof = np.zeros((n, len(DEPARTMENTS)), dtype=float)
        sub_rf_oof = np.zeros((n, len(RED_FLAG_CODES)), dtype=float)
        hgb_rf_oof = np.zeros((n, len(RED_FLAG_CODES)), dtype=float)

        for fold, (tr_idx, va_idx) in enumerate(skf.split(X_full, y_lvl)):
            m_lvl = HistGradientBoostingClassifier(max_iter=260, learning_rate=0.05, max_leaf_nodes=47, l2_regularization=1.0, random_state=42)
            m_lvl.fit(X_full.iloc[tr_idx], y_lvl[tr_idx])
            hgb_lvl_oof[va_idx] = m_lvl.predict_proba(X_full.iloc[va_idx])

            m_ua = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.05, max_leaf_nodes=23, random_state=42)
            m_ua.fit(X_full.iloc[tr_idx], y_unass[tr_idx])
            hgb_ua_oof[va_idx] = m_ua.predict_proba(X_full.iloc[va_idx])[:, 1]

            m_dp = HistGradientBoostingClassifier(max_iter=180, learning_rate=0.05, max_leaf_nodes=31, random_state=42)
            m_dp.fit(X_full.iloc[tr_idx], y_dept[tr_idx])
            hgb_dept_oof[va_idx] = m_dp.predict_proba(X_full.iloc[va_idx])

            for j in range(len(RED_FLAG_CODES)):
                yj = Y_rf[:, j]
                if yj[tr_idx].sum() < 2:
                    continue
                lr = LogisticRegression(C=3.0, max_iter=300, class_weight="balanced").fit(X_sub[tr_idx], yj[tr_idx])
                sub_rf_oof[va_idx, j] = lr.predict_proba(X_sub[va_idx])[:, 1]
                gbm = HistGradientBoostingClassifier(max_iter=70, learning_rate=0.06, max_leaf_nodes=15, random_state=42)
                gbm.fit(X_full.iloc[tr_idx], yj[tr_idx])
                hgb_rf_oof[va_idx, j] = gbm.predict_proba(X_full.iloc[va_idx])[:, 1]
            print(f"  Ensemble fold {fold+1}/5 done", flush=True)

        # Tune blend weight w on temporal holdout, and RF blend weights on OOF micro-F1
        rw_nn, rw_sub, rw_hgb = self.rf_weights
        ens_rf_oof = rw_nn * nn_rf_oof + rw_sub * sub_rf_oof + rw_hgb * hgb_rf_oof
        ens_ua_oof = 0.15 * nn_ua_oof + 0.85 * hgb_ua_oof
        ens_dept_oof = 0.15 * nn_dept_oof + 0.85 * hgb_dept_oof

        best_w = 0.10
        best_nll = 1e9
        eps = 1e-6
        for cand_w in [0.05, 0.10, 0.15, 0.25]:
            cand_lvl = cand_w * nn_lvl_oof + (1.0 - cand_w) * hgb_lvl_oof
            nll = -np.mean(np.log(np.clip(cand_lvl[np.arange(len(y_lvl)), y_lvl], eps, 1.0)))
            if nll < best_nll:
                best_nll = nll
                best_w = cand_w
        self.nn_blend_w = best_w
        ens_lvl_oof = self.nn_blend_w * nn_lvl_oof + (1.0 - self.nn_blend_w) * hgb_lvl_oof

        oof_logits = np.log(np.clip(ens_lvl_oof, eps, 1.0))

        def nll_temp(t_arr: np.ndarray) -> float:
            t_val = max(0.2, float(t_arr[0]))
            p = softmax(oof_logits / t_val, axis=1)
            return float(-np.mean(np.log(np.clip(p[np.arange(len(y_lvl)), y_lvl], eps, 1.0))))

        res_t = minimize(nll_temp, x0=[1.0], bounds=[(0.3, 3.0)])
        self.temp_scale = float(res_t.x[0])
        cal_oof_probs = softmax(oof_logits / self.temp_scale, axis=1)

        best_global_th, best_f1 = 0.45, -1.0
        for th in np.linspace(0.25, 0.70, 19):
            pred_rf = (ens_rf_oof >= th).astype(int)
            tp = int((pred_rf & Y_rf).sum())
            fp = int((pred_rf & (1 - Y_rf)).sum())
            fn = int(((1 - pred_rf) & Y_rf).sum())
            f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 1.0
            if f1 > best_f1:
                best_f1, best_global_th = f1, float(th)

        self.rf_thresholds = {}
        for j, code in enumerate(RED_FLAG_CODES):
            yj = Y_rf[:, j]
            if yj.sum() >= 15:
                c_best_th, c_best_f1 = best_global_th, -1.0
                for th in np.linspace(0.25, 0.75, 21):
                    p_j = (ens_rf_oof[:, j] >= th).astype(int)
                    tp = int((p_j & yj).sum())
                    fp = int((p_j & (1 - yj)).sum())
                    fn = int(((1 - p_j) & yj).sum())
                    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
                    if f1 > c_best_f1:
                        c_best_f1, c_best_th = f1, float(th)
                self.rf_thresholds[code] = c_best_th
            else:
                self.rf_thresholds[code] = best_global_th

        has_rf_oof = (ens_rf_oof >= np.array([self.rf_thresholds[c] for c in RED_FLAG_CODES])).any(axis=1)
        for i, fr in enumerate(hr_df["forced_rf"]):
            if fr:
                has_rf_oof[i] = True

        from evaluate import score as eval_score

        best_cfg = (24.0, 0.04, 0.50)
        best_primary = -1.0
        tradeoff_curve = []

        for cap in [0.02, 0.04, 0.06, 0.08]:
            for me_cost in [20.0, 24.0, 28.0, 32.0]:
                acts, conf = bayes_optimal_decode(
                    cal_oof_probs[val_mask], ens_ua_oof[val_mask],
                    hr_df["hard_floor"].values[val_mask], has_rf_oof[val_mask],
                    missed_emerg_cost=me_cost, max_abstain_rate=cap, unassessable_thresh=0.50,
                )
                sub_val = self._assemble_submission_df(
                    df.iloc[val_mask], acts, conf, ens_dept_oof[val_mask],
                    ens_rf_oof[val_mask], hr_df.iloc[val_mask]
                )
                val_truth = df.iloc[val_mask][["visit_id", "triage_level", "department", "true_emergency", "red_flags", "assessable"]].copy()
                val_truth["t_level"] = val_truth["triage_level"].astype(int)
                val_truth["t_emerg"] = val_truth["true_emergency"].astype(int)
                val_truth["t_assess"] = val_truth["assessable"].astype(int)
                val_truth["t_flags"] = val_truth["red_flags"].map(lambda x: sorted(set(_split_flags(x))))
                val_truth["t_dept"] = val_truth["department"].astype(str)

                sub_p = sub_val.copy()
                sub_p["p_level"] = sub_p["triage_level"].map(lambda x: 0 if str(x) == "ABSTAIN" else int(x))
                sub_p["p_dept"] = sub_p["department"]
                sub_p["p_flags"] = sub_p["red_flags"].map(lambda x: sorted(set(_split_flags(x))))
                sub_p["p_conf"] = sub_p["confidence"]

                metrics = eval_score(sub_p, val_truth)
                if me_cost == 24.0:
                    tradeoff_curve.append({
                        "max_abstain_cap_pct": round(cap * 100, 1),
                        "actual_abstain_pct": round(metrics["n_abstain"] / len(val_truth) * 100, 2),
                        "emergency_recall": metrics["emergency_recall"],
                        "primary_score": metrics["primary_score"],
                        "safety_score": metrics["normalised_safety_score"],
                    })
                if metrics["primary_score"] > best_primary and cap <= 0.06:
                    best_primary = metrics["primary_score"]
                    best_cfg = (me_cost, cap, 0.50)

        self.missed_emerg_cost_param, self.max_abstain_rate, self.unassessable_thresh = best_cfg

        acts_v, conf_v = bayes_optimal_decode(
            cal_oof_probs[val_mask], ens_ua_oof[val_mask],
            hr_df["hard_floor"].values[val_mask], has_rf_oof[val_mask],
            missed_emerg_cost=self.missed_emerg_cost_param,
            max_abstain_rate=self.max_abstain_rate,
            unassessable_thresh=self.unassessable_thresh,
        )
        sub_val_best = self._assemble_submission_df(
            df.iloc[val_mask], acts_v, conf_v, ens_dept_oof[val_mask],
            ens_rf_oof[val_mask], hr_df.iloc[val_mask]
        )
        val_truth = df.iloc[val_mask][["visit_id", "triage_level", "department", "true_emergency", "red_flags", "assessable"]].copy()
        val_truth["t_level"] = val_truth["triage_level"].astype(int)
        val_truth["t_emerg"] = val_truth["true_emergency"].astype(int)
        val_truth["t_assess"] = val_truth["assessable"].astype(int)
        val_truth["t_flags"] = val_truth["red_flags"].map(lambda x: sorted(set(_split_flags(x))))
        val_truth["t_dept"] = val_truth["department"].astype(str)
        sub_val_best["p_level"] = sub_val_best["triage_level"].map(lambda x: 0 if str(x) == "ABSTAIN" else int(x))
        sub_val_best["p_dept"] = sub_val_best["department"]
        sub_val_best["p_flags"] = sub_val_best["red_flags"].map(lambda x: sorted(set(_split_flags(x))))
        sub_val_best["p_conf"] = sub_val_best["confidence"]
        final_val = eval_score(sub_val_best, val_truth)

        self.val_metrics = {
            "model_architecture": "Multilingual-MiniLM-L12-v2 + PyTorch CrossModalTriageNet + HGB + Bayes Cost",
            "temporal_val_days": "2026-08-23 to 2026-08-29",
            "n_val": int(val_mask.sum()),
            "primary_score": final_val["primary_score"],
            "emergency_recall": final_val["emergency_recall"],
            "n_true_emergencies": final_val["n_true_emergencies"],
            "n_missed_emergencies": final_val["n_missed_emergencies"],
            "normalised_safety_score": final_val["normalised_safety_score"],
            "department_accuracy": final_val["department_accuracy"],
            "red_flag_micro_f1": final_val["red_flag_micro_f1"],
            "abstain_rate_pct": round(final_val["n_abstain"] / len(val_truth) * 100, 2),
            "chosen_config": {
                "missed_emerg_cost": self.missed_emerg_cost_param,
                "max_abstain_rate": self.max_abstain_rate,
                "temp_scale": round(self.temp_scale, 3),
            },
            "abstain_tradeoff_curve": tradeoff_curve,
        }

        print("Fitting final production CrossModalTriageNet + HGB models...", flush=True)
        self.neural_net = train_neural_triage_net(
            x_emb, x_phys_scaled, y_lvl, y_em, y_unass, y_dept, Y_rf,
            epochs=18, batch_size=256, lr=1.5e-3, seed=42,
        )
        self.hgb_lvl_model = HistGradientBoostingClassifier(max_iter=280, learning_rate=0.05, max_leaf_nodes=47, l2_regularization=1.0, random_state=42)
        self.hgb_lvl_model.fit(X_full, y_lvl)

        self.hgb_assess_model = HistGradientBoostingClassifier(max_iter=140, learning_rate=0.05, max_leaf_nodes=23, random_state=42)
        self.hgb_assess_model.fit(X_full, y_unass)

        self.hgb_dept_model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=31, random_state=42)
        self.hgb_dept_model.fit(X_full, y_dept)

        self.sub_rf_clfs = {}
        self.hgb_rf_models = {}
        for j, code in enumerate(RED_FLAG_CODES):
            yj = Y_rf[:, j]
            self.sub_rf_clfs[code] = LogisticRegression(C=3.0, max_iter=300, class_weight="balanced").fit(X_sub, yj)
            gbm = HistGradientBoostingClassifier(max_iter=80, learning_rate=0.06, max_leaf_nodes=15, random_state=42)
            gbm.fit(X_full, yj)
            self.hgb_rf_models[code] = gbm

        return self.val_metrics

    def _assemble_submission_df(
        self,
        raw_df: pd.DataFrame,
        actions: np.ndarray,
        conf: np.ndarray,
        dept_probs: np.ndarray,
        rf_probs: np.ndarray,
        hr_df: pd.DataFrame,
    ) -> pd.DataFrame:
        em_idx = DEPARTMENTS.index("Emergency/Casualty")
        non_em_probs = dept_probs.copy()
        non_em_probs[:, em_idx] = -1.0
        best_non_em_idx = np.argmax(non_em_probs, axis=1)

        rows = []
        for i in range(len(raw_df)):
            vid = raw_df.iloc[i]["visit_id"]
            act = int(actions[i])
            flags = [code for j, code in enumerate(RED_FLAG_CODES) if rf_probs[i, j] >= self.rf_thresholds.get(code, 0.45)]
            flags.extend(hr_df.iloc[i]["forced_rf"])
            flags_str = ";".join(sorted(set(flags)))

            if act == 0:
                lvl_str, dept = "ABSTAIN", ""
            elif act <= 2:
                lvl_str, dept = str(act), "Emergency/Casualty"
            else:
                lvl_str = str(act)
                dept = DEPARTMENTS[int(best_non_em_idx[i])]
                age = compute_age_years(raw_df.iloc[i]["age_years"], raw_df.iloc[i].get("age_months", np.nan))
                if age < 12.0 and dept in {"General Medicine", "Pulmonology/Chest & TB"}:
                    dept = "Paediatrics"

            rows.append((vid, lvl_str, dept, flags_str, float(conf[i])))

        return pd.DataFrame(rows, columns=["visit_id", "triage_level", "department", "red_flags", "confidence"])

    def predict_df(self, intake_df: pd.DataFrame, cache_emb_path: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
        assert self.neural_net is not None and self.hgb_lvl_model is not None
        x_emb = self._compute_embeddings(intake_df, cache_path=cache_emb_path)
        tab_base, x_phys_scaled, v_df, hr_df, X_sub = self._assemble_features(intake_df, x_emb, fit=False)

        nn_preds = predict_neural_triage_net(self.neural_net, x_emb, x_phys_scaled)

        X_full = tab_base.copy()
        for k in range(5):
            X_full[f"nn_lvl_{k+1}"] = nn_preds["level_probs"][:, k]
        p_txt_comb = 0.5 * X_full["sub_p_emerg"].values + 0.5 * nn_preds["text_emerg_prob"]
        X_full["p_text_emerg"] = p_txt_comb
        X_full["p_phys_emerg"] = nn_preds["phys_emerg_prob"]
        X_full["mismatch_gap"] = nn_preds["phys_emerg_prob"] - p_txt_comb
        X_full["silent_risk_alert"] = ((nn_preds["phys_emerg_prob"] >= 0.45) & (p_txt_comb < 0.25)).astype(int)
        for k in range(len(DEPARTMENTS)):
            X_full[f"nn_dept_{k}"] = nn_preds["dept_probs"][:, k]
        X_full = X_full[self.full_feature_cols]

        hgb_lvl = self.hgb_lvl_model.predict_proba(X_full)
        hgb_ua = self.hgb_assess_model.predict_proba(X_full)[:, 1]
        hgb_dept = self.hgb_dept_model.predict_proba(X_full)

        text_anchored_rfs = {
            "RF_SUICIDAL", "RF_SNAKEBITE", "RF_SCORPION_STING", "RF_EYE_EMERGENCY",
            "RF_BURNS_MAJOR", "RF_TESTICULAR_TORSION", "RF_THUNDERCLAP_HEADACHE",
            "RF_ACUTE_PSYCHOSIS_AGITATION",
        }
        rw_nn, rw_sub, rw_hgb = getattr(self, "rf_weights", (0.08, 0.42, 0.50))
        ens_rf = np.zeros((len(intake_df), len(RED_FLAG_CODES)), dtype=float)
        for j, code in enumerate(RED_FLAG_CODES):
            p_sub = self.sub_rf_clfs[code].predict_proba(X_sub)[:, 1]
            p_gb = self.hgb_rf_models[code].predict_proba(X_full)[:, 1]
            p_nn = nn_preds["rf_probs"][:, j]
            blended = rw_nn * p_nn + rw_sub * p_sub + rw_hgb * p_gb
            if code in text_anchored_rfs:
                blended = np.where((p_sub < 0.03) & (p_nn < 0.15), p_sub, blended)
            ens_rf[:, j] = blended

        w = self.nn_blend_w
        ens_lvl = w * nn_preds["level_probs"] + (1.0 - w) * hgb_lvl
        ens_ua = 0.15 * nn_preds["unass_prob"] + 0.85 * hgb_ua
        ens_dept = 0.15 * nn_preds["dept_probs"] + 0.85 * hgb_dept

        cal_probs = softmax(np.log(np.clip(ens_lvl, 1e-6, 1.0)) / self.temp_scale, axis=1)

        has_rf = (ens_rf >= np.array([self.rf_thresholds.get(c, 0.45) for c in RED_FLAG_CODES])).any(axis=1)
        for i, fr in enumerate(hr_df["forced_rf"]):
            if fr:
                has_rf[i] = True

        eff_cap = None if len(intake_df) <= 10 else self.max_abstain_rate
        min_gain = 0.15 if len(intake_df) <= 10 else 0.0
        actions, conf = bayes_optimal_decode(
            cal_probs, ens_ua, hr_df["hard_floor"].values, has_rf,
            missed_emerg_cost=self.missed_emerg_cost_param,
            max_abstain_rate=eff_cap,
            unassessable_thresh=self.unassessable_thresh,
            min_abstain_gain=min_gain,
        )
        sub_df = self._assemble_submission_df(intake_df, actions, conf, ens_dept, ens_rf, hr_df)

        diag = pd.DataFrame({
            "visit_id": intake_df["visit_id"],
            "p_text_emerg": np.round(X_full["p_text_emerg"].values, 4),
            "p_phys_emerg": np.round(X_full["p_phys_emerg"].values, 4),
            "mismatch_gap": np.round(X_full["mismatch_gap"].values, 4),
            "silent_risk_alert": X_full["silent_risk_alert"].values,
            "p_unassessable": np.round(ens_ua, 4),
            "hard_floor": hr_df["hard_floor"].values,
            "temp_from_f": v_df["temp_from_f"].values,
            "bp_swapped": v_df["bp_swapped"].values,
            "bp_zero": v_df["bp_zero"].values,
        })
        return sub_df, diag

    def predict_single_visit(self, record: dict[str, Any], past_records: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        """Single-patient live neural+HGB triage + longitudinal medical-history check + Section-8 audit."""
        past_records = past_records or []
        enriched_record = dict(record)

        # Merge past chronic conditions & medications from patient's longitudinal medical records
        past_conds = [str(p.get("chronic_conditions", "")).strip() for p in past_records if p.get("chronic_conditions")]
        past_meds = [str(p.get("medications", "")).strip() for p in past_records if p.get("medications")]
        if past_conds:
            cur_c = str(enriched_record.get("known_conditions") or "").strip()
            enriched_record["known_conditions"] = "; ".join([x for x in [cur_c, *past_conds] if x])
        if past_meds:
            cur_m = str(enriched_record.get("current_medications") or "").strip()
            enriched_record["current_medications"] = "; ".join([x for x in [cur_m, *past_meds] if x])

        df = pd.DataFrame([enriched_record])
        sub_df, diag = self.predict_df(df)
        v_df = sanitize_vitals_df(df)
        tm_df = parse_comorbidities_and_meds(df)
        sub_row = sub_df.iloc[0]
        d_row = diag.iloc[0]
        v_row = v_df.iloc[0]

        sec8 = evaluate_section8_rules(
            age_years_val=enriched_record["age_years"],
            age_months_val=enriched_record.get("age_months", np.nan),
            pregnant_val=enriched_record.get("pregnant", ""),
            v_row=v_row,
        )

        # Longitudinal risk assessment from patient's previous medical records
        past_emergencies = [p for p in past_records if str(p.get("triage_level")) in ("1", "2")]
        past_rfs = {
            rf.strip()
            for p in past_records
            for rf in str(p.get("red_flags") or "").split(";")
            if rf.strip()
        }
        cc_low = str(record.get("chief_complaint") or "").lower()
        lvl_str = str(sub_row["triage_level"])
        dept_str = str(sub_row["department"])
        rf_list = [f for f in str(sub_row["red_flags"]).split(";") if f]
        past_escalated = False
        past_note = ""

        if past_records and lvl_str not in ("1", "ABSTAIN"):
            high_risk_rfs = {"RF_CHEST_PAIN_CARDIAC", "RF_STROKE_SIGNS", "RF_ECLAMPSIA_SIGNS", "RF_RESP_DISTRESS", "RF_SEIZURE", "RF_DKA_SIGNS", "RF_HYPOGLYCAEMIA"}
            has_critical_hist = len(past_emergencies) > 0 or bool(past_rfs & high_risk_rfs)
            if has_critical_hist and lvl_str in ("3", "4", "5"):
                # Check symptom/vital link with previous emergency record
                cardiac_link = ("RF_CHEST_PAIN_CARDIAC" in past_rfs or "RF_HYPOGLYCAEMIA" in past_rfs) and any(k in cc_low for k in ["gas", "ghabrahat", "chest", "chakkar", "sweat", "pasina", "bechaini", "kamzori", "pain"])
                resp_link = ("RF_RESP_DISTRESS" in past_rfs) and (any(k in cc_low for k in ["saans", "breath", "cough", "khansi", "wheez", "chest"]) or (pd.notna(v_row["spo2"]) and float(v_row["spo2"]) <= 94))
                ob_link = ("RF_ECLAMPSIA_SIGNS" in past_rfs) and (any(k in cc_low for k in ["headache", "sar", "vision", "swell", "pet"]) or (pd.notna(v_row["sbp"]) and float(v_row["sbp"]) >= 140))
                neuro_link = (("RF_SEIZURE" in past_rfs) or ("RF_STROKE_SIGNS" in past_rfs)) and (any(k in cc_low for k in ["fever", "bukhar", "chakkar", "weak", "slur", "fit", "jhatke", "headache"]) or (pd.notna(v_row["temp"]) and float(v_row["temp"]) >= 38.0))

                if cardiac_link or resp_link or ob_link or neuro_link:
                    lvl_str = "2"
                    dept_str = "Emergency/Casualty"
                    past_escalated = True
                    hist_rfs = ", ".join(sorted(past_rfs)) or "previous Level 1/2 emergency"
                    past_note = f"Previous Medical History ({record.get('patient_id', '')} · {len(past_records)} prior visits): Prior {hist_rfs} + matching symptoms escalated this visit to Level 2."
                elif len(past_records) >= 2 and lvl_str == "5":
                    lvl_str = "4"
                    past_escalated = True
                    past_note = f"Previous Medical History ({len(past_records)} prior visits with chronic conditions): Upgraded routine Level 5 -> Level 4 for mandatory physician review."
            if not past_note:
                past_note = f"Reviewed {len(past_records)} previous medical record(s) (latest: {past_records[0].get('visit_date', '')} · {past_records[0].get('summary', '')})."

        missing_checks = []
        if pd.isna(v_row["spo2"]):
            missing_checks.append("Measure SpO2")
        if pd.isna(v_row["sbp"]):
            missing_checks.append("Check BP (age >= 3y)")
        if pd.isna(v_row["hr"]):
            missing_checks.append("Measure Pulse")
        if pd.isna(v_row["temp"]):
            missing_checks.append("Measure Temp")
        if int(tm_df["uninformative_complaint"].iloc[0]) == 1:
            missing_checks.append("Ask chief complaint")

        age = compute_age_years(record["age_years"], record.get("age_months", np.nan))
        comfort_tags = []
        if age < 2.0:
            comfort_tags.append("Infant Priority")
        if str(record.get("pregnant", "")).upper() == "Y":
            comfort_tags.append("Pregnancy Priority")
        if age >= 70.0:
            comfort_tags.append("Senior Priority")
        if str(lvl_str) == "3":
            comfort_tags.append("30m Re-check Timer")

        anomalies = []
        if int(v_row["temp_from_f"]) == 1:
            anomalies.append(f"Temp {record.get('temp_c')}°F -> {v_row['temp']:.1f}°C")
        if int(v_row["bp_swapped"]) == 1:
            anomalies.append(f"Swapped BP -> {v_row['sbp']:.0f}/{v_row['dbp']:.0f}")
        if int(v_row["bp_zero"]) == 1:
            anomalies.append("BP 0/0 -> unmeasured")
        if int(v_row["any_corrupted"]) == 1 and not anomalies:
            anomalies.append("Out-of-range vital filtered")

        level_reasons: list[str] = []

        if lvl_str == "ABSTAIN":
            if int(tm_df["uninformative_complaint"].iloc[0]) == 1 and int(v_row["n_usable_vitals"]) <= 1:
                level_reasons.append(f"Uninformative complaint and {int(v_row['n_usable_vitals'])} usable vital sign (Section 7 unassessable).")
            else:
                level_reasons.append("Borderline emergency/non-emergency risk; escalated to nurse under 20x safety threshold.")
        elif lvl_str == "1":
            if sec8["triggered_rules"] and int(sec8["floor_level"]) == 1:
                level_reasons.extend(sec8["triggered_rules"])
            else:
                level_reasons.append("Immediate life-threatening presentation predicted by neural + clinical ensemble.")
            if rf_list:
                level_reasons.append(f"Red flag(s): {', '.join(rf_list)}.")
        elif lvl_str == "2":
            if sec8["triggered_rules"] and int(sec8["floor_level"]) <= 2:
                level_reasons.extend(sec8["triggered_rules"])
            if rf_list:
                level_reasons.append(f"Red flag(s) detected: {', '.join(rf_list)} (mandates <= Level 2).")
            if bool(d_row["silent_risk_alert"]):
                level_reasons.append("Cross-modal mismatch: complaint sounds mild, but vitals/age/medications indicate high risk.")
            if past_escalated and past_note:
                level_reasons.append(past_note)
            if not level_reasons:
                level_reasons.append("High calibrated emergency probability under 20x missed-emergency cost weighting.")
        elif lvl_str == "3":
            if sec8["triggered_rules"] and int(sec8["floor_level"]) == 3:
                level_reasons.extend(sec8["triggered_rules"])
            level_reasons.append("Stable without Level 1-2 red flags; likely requires >= 2 hospital resources.")
        elif lvl_str == "4":
            if age < 0.25:
                level_reasons.append("Infant < 3 months safety floor (minimum Level 4).")
            elif past_escalated and past_note:
                level_reasons.append(past_note)
            else:
                level_reasons.append("Stable vitals and no red flags; likely requires 1 hospital resource.")
        else:
            level_reasons.append("Stable vitals, no red flags, and 0 hospital resources expected.")

        if not past_escalated and past_note:
            level_reasons.append(past_note)

        return {
            "visit_id": sub_row["visit_id"],
            "patient_id": str(record.get("patient_id") or ""),
            "triage_level": lvl_str,
            "department": dept_str,
            "red_flags": rf_list,
            "confidence": float(sub_row["confidence"]),
            "level_reasons": level_reasons,
            "past_records": past_records,
            "past_history_escalated": past_escalated,
            "decision_source": (
                "ABSTAIN"
                if lvl_str == "ABSTAIN"
                else ("Section-8 Rule" if int(sec8["floor_level"]) <= int(lvl_str) and sec8["triggered_rules"] else ("Past History + Neural" if past_escalated else "Neural + Bayes Cost"))
            ),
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
                "p_text_emerg": float(d_row["p_text_emerg"]),
                "p_phys_emerg": float(d_row["p_phys_emerg"]),
                "mismatch_gap": float(d_row["mismatch_gap"]),
                "silent_risk_alert": bool(d_row["silent_risk_alert"]),
            },
            "next_best_checks": missing_checks[:3],
            "comfort_tags": comfort_tags,
        }

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        enc = self._encoder
        self._encoder = None
        joblib.dump(self, path)
        self._encoder = enc

    @classmethod
    def load(cls, path: str, embedder_dir: str | None = None, data_dir: str | None = None) -> "TriagePipeline":
        obj = joblib.load(path)
        if embedder_dir:
            obj.embedder_dir = embedder_dir
        if data_dir:
            obj.data_dir = data_dir
        obj._encoder = None
        return obj
