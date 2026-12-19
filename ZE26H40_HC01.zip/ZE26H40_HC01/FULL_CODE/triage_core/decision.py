"""Bayes-optimal asymmetric cost-matrix decoder with Section-8 floor & nurse-capacity control."""
from __future__ import annotations

import numpy as np

# Exact constants from evaluate.py
COST_MISSED_EMERGENCY = 20.0
COST_UNDER_PER_LEVEL = 2.0
COST_OVER_PER_LEVEL = 1.0
COST_OVER_CAP = 4.0
COST_ABSTAIN_ASSESSABLE = 1.5


def build_cost_matrix(missed_emerg_cost: float = COST_MISSED_EMERGENCY) -> np.ndarray:
    """
    Return 5x5 matrix C[t_idx, a_idx] for t, a in {1,2,3,4,5} (0-indexed).
    """
    mat = np.zeros((5, 5), dtype=float)
    for t in range(1, 6):
        for a in range(1, 6):
            if t <= 2:
                mat[t - 1, a - 1] = 0.0 if a <= 2 else missed_emerg_cost
            else:
                if a > t:
                    mat[t - 1, a - 1] = COST_UNDER_PER_LEVEL * (a - t)
                elif a < t:
                    mat[t - 1, a - 1] = min(COST_OVER_CAP, COST_OVER_PER_LEVEL * (t - a))
                else:
                    mat[t - 1, a - 1] = 0.0
    return mat


def bayes_optimal_decode(
    probs_5: np.ndarray,
    p_unassessable: np.ndarray,
    hard_floors: np.ndarray,
    has_red_flag: np.ndarray,
    missed_emerg_cost: float = COST_MISSED_EMERGENCY,
    abstain_cost_effective: float = COST_ABSTAIN_ASSESSABLE,
    unassessable_thresh: float = 0.55,
    max_abstain_rate: float | None = 0.08,
    min_abstain_gain: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Choose triage action in {1,2,3,4,5, 0=ABSTAIN} minimizing expected clinical cost.

    Enforces:
    1. Section-8 hard vital floor (cannot downgrade below hard_floors).
    2. Predicted red-flag floor (any detected red flag => at least Level 2).
    3. Optional max_abstain_rate cap so ABSTAIN never overwhelms nurse bandwidth.
    Returns (actions, confidence).
    """
    n = len(probs_5)
    cmat = build_cost_matrix(missed_emerg_cost=missed_emerg_cost)
    # Expected cost for actions 1..5: shape (N, 5)
    exp_cost_levels = probs_5 @ cmat  # (N, 5)

    # Expected cost for ABSTAIN (action 0):
    # 0 if unassessable or true emergency (L1/L2); abstain_cost_effective otherwise
    p_non_emerg = probs_5[:, 2] + probs_5[:, 3] + probs_5[:, 4]
    exp_cost_abstain = (1.0 - p_unassessable) * p_non_emerg * abstain_cost_effective

    best_lvl = np.argmin(exp_cost_levels, axis=1) + 1  # 1..5
    best_lvl_cost = exp_cost_levels[np.arange(n), best_lvl - 1]

    # Enforce hard Section-8 floor & red flag floor on level choices
    for i in range(n):
        floor = int(hard_floors[i])
        if has_red_flag[i] and floor > 2:
            floor = 2
        if best_lvl[i] > floor:
            best_lvl[i] = floor
            best_lvl_cost[i] = exp_cost_levels[i, floor - 1]

    # Margin favoring ABSTAIN = best_lvl_cost - exp_cost_abstain
    abstain_gain = best_lvl_cost - exp_cost_abstain
    actions = best_lvl.copy()

    # Always abstain if clearly unassessable AND no hard L1/L2 vital rule fired
    clear_unass = (p_unassessable >= unassessable_thresh) & (hard_floors > 2)
    actions[clear_unass] = 0

    # Never borderline-ABSTAIN when already >=50% certain it is an emergency (L1/L2)
    p_emerg = probs_5[:, 0] + probs_5[:, 1]
    borderline = (~clear_unass) & (abstain_gain > min_abstain_gain) & (hard_floors > 2) & (p_emerg < 0.50)
    if max_abstain_rate is not None:
        max_total = int(np.floor(max_abstain_rate * n))
        remaining_budget = max(0, max_total - int(clear_unass.sum()))
        cand_idx = np.where(borderline)[0]
        if len(cand_idx) > remaining_budget:
            # Keep only highest expected-cost-saving abstains within nurse bandwidth
            top_order = cand_idx[np.argsort(-abstain_gain[cand_idx])[:remaining_budget]]
            actions[top_order] = 0
        else:
            actions[borderline] = 0
    else:
        actions[borderline] = 0

    # Confidence = calibrated probability of chosen level (or p_emerg if <=2, or p_unassessable if ABSTAIN)
    conf = np.zeros(n, dtype=float)
    for i in range(n):
        act = actions[i]
        if act == 0:
            conf[i] = float(np.clip(max(p_unassessable[i], 1.0 - np.max(probs_5[i])), 0.05, 0.99))
        elif act <= 2:
            conf[i] = float(np.clip(probs_5[i, 0] + probs_5[i, 1], 0.05, 0.99))
        else:
            conf[i] = float(np.clip(probs_5[i, act - 1], 0.05, 0.99))
    return actions, np.round(conf, 4)
