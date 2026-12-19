"""Multilingual Transformer semantic encoder and PyTorch Cross-Modal Multi-Task Neural Network."""
from __future__ import annotations

import os
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


class MultilingualSemanticEncoder:
    """Offline-capable wrapper around paraphrase-multilingual-MiniLM-L12-v2 (384-D)."""

    def __init__(self, model_dir: str) -> None:
        self.model_dir = model_dir
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_dir, device="cpu")
        return self._model

    def encode_texts(self, texts: list[str], batch_size: int = 128) -> np.ndarray:
        """Deduplicate strings before encoding for fast CPU throughput, returning (N, 384) float32."""
        model = self._load()
        clean = [str(t).strip() if t is not None else "" for t in texts]
        unique = list(dict.fromkeys(clean))
        embs = model.encode(
            unique,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        lookup = {txt: embs[i] for i, txt in enumerate(unique)}
        return np.vstack([lookup[t] for t in clean]).astype(np.float32)


class CrossModalTriageNet(nn.Module):
    """
    Dual-Tower Gated Fusion Multi-Task Neural Network for OPD Triage.

    Branch A: 384-D Multilingual Transformer semantic embedding -> h_text + text_emerg_logit
    Branch B: Standardized physiology, vitals, age, meds vector -> h_phys + phys_emerg_logit
    Fusion:   Learned sigmoid gate + cross-modal discrepancy |h_text - h_phys| -> 5 heads
    """

    def __init__(self, emb_dim: int = 384, phys_dim: int = 40, n_depts: int = 13, n_rfs: int = 30) -> None:
        super().__init__()
        self.text_tower = nn.Sequential(
            nn.Linear(emb_dim, 160),
            nn.LayerNorm(160),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(160, 96),
            nn.LayerNorm(96),
            nn.GELU(),
        )
        self.phys_tower = nn.Sequential(
            nn.Linear(phys_dim, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(96, 96),
            nn.LayerNorm(96),
            nn.GELU(),
        )
        self.text_emerg_head = nn.Linear(96, 1)
        self.phys_emerg_head = nn.Linear(96, 1)

        self.gate_proj = nn.Sequential(
            nn.Linear(192, 96),
            nn.Sigmoid(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(96 * 3, 160),
            nn.LayerNorm(160),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(160, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        self.level_head = nn.Linear(128, 5)
        self.emerg_head = nn.Linear(128, 1)
        self.unass_head = nn.Linear(128, 1)
        self.dept_head = nn.Linear(128, n_depts)
        self.rf_head = nn.Linear(128, n_rfs)

    def forward(self, x_emb: torch.Tensor, x_phys: torch.Tensor) -> dict[str, torch.Tensor]:
        h_text = self.text_tower(x_emb)
        h_phys = self.phys_tower(x_phys)

        text_emerg_logit = self.text_emerg_head(h_text).squeeze(-1)
        phys_emerg_logit = self.phys_emerg_head(h_phys).squeeze(-1)

        g = self.gate_proj(torch.cat([h_text, h_phys], dim=-1))
        h_gated = g * h_text + (1.0 - g) * h_phys
        h_diff = torch.abs(h_text - h_phys)
        h_joint = self.fusion(torch.cat([h_gated, h_diff, h_text * h_phys], dim=-1))

        return {
            "level_logits": self.level_head(h_joint),
            "emerg_logit": self.emerg_head(h_joint).squeeze(-1),
            "unass_logit": self.unass_head(h_joint).squeeze(-1),
            "dept_logits": self.dept_head(h_joint),
            "rf_logits": self.rf_head(h_joint),
            "text_emerg_logit": text_emerg_logit,
            "phys_emerg_logit": phys_emerg_logit,
        }


def prepare_phys_matrix(
    df_tab: np.ndarray,
    scaler: StandardScaler | None = None,
    fit: bool = False,
) -> tuple[np.ndarray, StandardScaler]:
    """Impute NaNs with 0 after adding missingness indicators and standardize."""
    nan_mask = np.isnan(df_tab).astype(np.float32)
    filled = np.nan_to_num(df_tab, nan=0.0).astype(np.float32)
    mat = np.hstack([filled, nan_mask])
    if fit:
        scaler = StandardScaler()
        scaled = scaler.fit_transform(mat).astype(np.float32)
    else:
        assert scaler is not None
        scaled = scaler.transform(mat).astype(np.float32)
    return scaled, scaler


def train_neural_triage_net(
    x_emb_tr: np.ndarray,
    x_phys_tr: np.ndarray,
    y_lvl_tr: np.ndarray,
    y_em_tr: np.ndarray,
    y_unass_tr: np.ndarray,
    y_dept_tr: np.ndarray,
    y_rf_tr: np.ndarray,
    epochs: int = 18,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    seed: int = 42,
) -> CrossModalTriageNet:
    """Train the multi-task CrossModalTriageNet on CPU in ~15-25 seconds."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = CrossModalTriageNet(
        emb_dim=x_emb_tr.shape[1],
        phys_dim=x_phys_tr.shape[1],
        n_depts=13,
        n_rfs=y_rf_tr.shape[1],
    )

    ds = TensorDataset(
        torch.from_numpy(x_emb_tr),
        torch.from_numpy(x_phys_tr),
        torch.from_numpy(y_lvl_tr.astype(np.int64)),
        torch.from_numpy(y_em_tr.astype(np.float32)),
        torch.from_numpy(y_unass_tr.astype(np.float32)),
        torch.from_numpy(y_dept_tr.astype(np.int64)),
        torch.from_numpy(y_rf_tr.astype(np.float32)),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    # Mild cost-aware weights on levels (L1/L2 boosted without breaking calibration)
    lvl_weights = torch.tensor([3.0, 2.2, 1.2, 1.0, 1.0], dtype=torch.float32)
    ce_lvl = nn.CrossEntropyLoss(weight=lvl_weights)
    ce_dept = nn.CrossEntropyLoss()
    # Emergency pos weight for auxiliary stream losses
    em_pos_w = torch.tensor([6.0], dtype=torch.float32)
    bce_em = nn.BCEWithLogitsLoss(pos_weight=em_pos_w)
    bce_ua = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([8.0], dtype=torch.float32))

    # Capped pos_weight for rare red-flag BCE
    pos_counts = np.maximum(y_rf_tr.sum(axis=0), 1.0)
    rf_pos_w = np.clip((len(y_rf_tr) - pos_counts) / pos_counts, 1.0, 25.0)
    bce_rf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(rf_pos_w, dtype=torch.float32))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    model.train()
    for _ in range(epochs):
        for bx_e, bx_p, by_l, by_em, by_ua, by_d, by_rf in loader:
            opt.zero_grad()
            out = model(bx_e, bx_p)
            loss = (
                1.3 * ce_lvl(out["level_logits"], by_l)
                + 0.7 * bce_em(out["emerg_logit"], by_em)
                + 0.4 * bce_em(out["text_emerg_logit"], by_em)
                + 0.4 * bce_em(out["phys_emerg_logit"], by_em)
                + 0.5 * bce_ua(out["unass_logit"], by_ua)
                + 0.9 * ce_dept(out["dept_logits"], by_d)
                + 1.0 * bce_rf(out["rf_logits"], by_rf)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    model.eval()
    return model


@torch.no_grad()
def predict_neural_triage_net(
    model: CrossModalTriageNet,
    x_emb: np.ndarray,
    x_phys: np.ndarray,
    batch_size: int = 1024,
) -> dict[str, np.ndarray]:
    model.eval()
    n = len(x_emb)
    lvl_probs, em_p, ua_p, dept_probs, rf_probs, txt_em, phys_em = [], [], [], [], [], [], []
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        be = torch.from_numpy(x_emb[start:end])
        bp = torch.from_numpy(x_phys[start:end])
        out = model(be, bp)
        lvl_probs.append(torch.softmax(out["level_logits"], dim=-1).numpy())
        em_p.append(torch.sigmoid(out["emerg_logit"]).numpy())
        ua_p.append(torch.sigmoid(out["unass_logit"]).numpy())
        dept_probs.append(torch.softmax(out["dept_logits"], dim=-1).numpy())
        rf_probs.append(torch.sigmoid(out["rf_logits"]).numpy())
        txt_em.append(torch.sigmoid(out["text_emerg_logit"]).numpy())
        phys_em.append(torch.sigmoid(out["phys_emerg_logit"]).numpy())

    return {
        "level_probs": np.vstack(lvl_probs),
        "emerg_prob": np.concatenate(em_p),
        "unass_prob": np.concatenate(ua_p),
        "dept_probs": np.vstack(dept_probs),
        "rf_probs": np.vstack(rf_probs),
        "text_emerg_prob": np.concatenate(txt_em),
        "phys_emerg_prob": np.concatenate(phys_em),
    }
