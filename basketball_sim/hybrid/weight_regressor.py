"""Regression model predicting multiplicative weights applied to baseline Markov rates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from basketball_sim.features.context import CONTEXT_COLS
from basketball_sim.models import TeamStats

# (actual_col, baseline_pre_col, sample_weight_col, clip_min, clip_max)
RATE_TARGETS: List[Tuple[str, str, str, float, float]] = [
    ("two_pt_pct", "pre_two_pt_pct", "fg2a", 0.30, 0.75),
    ("three_pt_pct", "pre_three_pt_pct", "fg3a", 0.15, 0.55),
    ("opp_two_pt_pct", "pre_opp_two_pt_pct", "opp_fg2a", 0.30, 0.75),
    ("opp_three_pt_pct", "pre_opp_three_pt_pct", "opp_fg3a", 0.15, 0.55),
    ("orb_pct", "pre_orb_pct", "orb_chances", 0.05, 0.50),
    ("drb_pct", "pre_drb_pct", "drb_chances", 0.50, 0.95),
    ("tov_pct", "pre_tov_pct", "tov_plays", 0.04, 0.28),
    ("opp_tov_pct", "pre_opp_tov_pct", "opp_tov_plays", 0.04, 0.28),
    ("ft_pct", "pre_ft_pct", "fta", 0.50, 0.95),
    ("game_foul_rate", "pre_foul_rate", "fga_plus_ft", 0.02, 0.30),
    ("opp_game_foul_rate", "pre_opp_foul_rate", "opp_fga_plus_ft", 0.02, 0.30),
    ("pace", "pre_pace", "one_weight", 85.0, 115.0),
]


@dataclass
class WeightModel:
    """Fits Ridge to output multiplicative weights w ~ 1.0 for each Markov probability."""

    ridge_alpha: float = 150.0
    min_weight: float = 0.70
    max_weight: float = 1.35
    scaler: StandardScaler | None = None
    regressors: Dict[str, Ridge] | None = None

    def fit(self, train_df: pd.DataFrame) -> "WeightModel":
        x_raw = train_df[CONTEXT_COLS].to_numpy(dtype=float)
        self.scaler = StandardScaler()
        x_scaled = self.scaler.fit_transform(x_raw)
        self.regressors = {}

        for actual_col, base_col, wt_col, _, _ in RATE_TARGETS:
            base = np.maximum(1e-6, train_df[base_col].to_numpy(dtype=float))
            actual = train_df[actual_col].to_numpy(dtype=float)
            vol = train_df[wt_col].to_numpy(dtype=float)

            # Target relative weight shift (actual / base - 1.0) with least-squares weight vol * base^2.
            y_weight_delta = (actual / base) - 1.0
            ls_weight = vol * (base ** 2)

            reg = Ridge(alpha=self.ridge_alpha)
            reg.fit(x_scaled, y_weight_delta, sample_weight=ls_weight)
            self.regressors[actual_col] = reg
        return self

    def predict_weights(self, df: pd.DataFrame) -> Dict[str, np.ndarray]:
        """Return multiplicative weights w centered at 1.0 for each RATE_TARGETS entry."""
        if self.scaler is None or self.regressors is None:
            raise RuntimeError("WeightModel must be fit before calling predict_weights")
        x_scaled = self.scaler.transform(df[CONTEXT_COLS].to_numpy(dtype=float))
        weights: Dict[str, np.ndarray] = {}
        for actual_col, *_ in RATE_TARGETS:
            raw_w = 1.0 + self.regressors[actual_col].predict(x_scaled)
            weights[actual_col] = np.clip(raw_w, self.min_weight, self.max_weight)
        return weights

    def apply_weights(self, df: pd.DataFrame) -> Dict[str, np.ndarray]:
        """Scale each baseline rate by its predicted multiplicative weight and clip."""
        weights = self.predict_weights(df)
        adjusted: Dict[str, np.ndarray] = {}
        for actual_col, base_col, _, lo, hi in RATE_TARGETS:
            base = df[base_col].to_numpy(dtype=float)
            adjusted[actual_col] = np.clip(weights[actual_col] * base, lo, hi)
        return adjusted

    def unstandardized_weight_effects(self, target: str) -> Dict[str, float]:
        """Return per-unit effect of each context feature on the multiplicative weight w."""
        if self.scaler is None or self.regressors is None:
            raise RuntimeError("WeightModel must be fit before inspecting coefficients")
        raw_coefs = self.regressors[target].coef_ / self.scaler.scale_
        return dict(zip(CONTEXT_COLS, raw_coefs))


def row_to_adjusted_team_stats(row: pd.Series, adjusted: Dict[str, float]) -> TeamStats:
    two_pt_rate = float(row["pre_two_pt_rate"])
    mix = max(1e-6, two_pt_rate + (1.0 - two_pt_rate) / 9.0)
    f_2 = min(0.95, adjusted["game_foul_rate"] / mix)
    opp_f_2 = min(0.95, adjusted["opp_game_foul_rate"] / mix)

    return TeamStats(
        name=str(row["team_name"]),
        two_pt_rate=two_pt_rate,
        two_pt_pct=adjusted["two_pt_pct"],
        three_pt_pct=adjusted["three_pt_pct"],
        opp_two_pt_pct=adjusted["opp_two_pt_pct"],
        opp_three_pt_pct=adjusted["opp_three_pt_pct"],
        orb_pct=adjusted["orb_pct"],
        drb_pct=adjusted["drb_pct"],
        transition_to_pct=adjusted["tov_pct"],
        transition_steal_pct=adjusted["opp_tov_pct"],
        pace=adjusted["pace"],
        two_pt_foul_rate=f_2,
        three_pt_foul_rate=f_2 / 9.0,
        opp_two_pt_foul_rate=opp_f_2,
        opp_three_pt_foul_rate=opp_f_2 / 9.0,
        ft_pct=adjusted["ft_pct"],
    )


def row_to_base_team_stats(row: pd.Series) -> TeamStats:
    return TeamStats(
        name=str(row["team_name"]),
        two_pt_rate=float(row["pre_two_pt_rate"]),
        two_pt_pct=float(row["pre_two_pt_pct"]),
        three_pt_pct=float(row["pre_three_pt_pct"]),
        opp_two_pt_pct=float(row["pre_opp_two_pt_pct"]),
        opp_three_pt_pct=float(row["pre_opp_three_pt_pct"]),
        orb_pct=float(row["pre_orb_pct"]),
        drb_pct=float(row["pre_drb_pct"]),
        transition_to_pct=float(row["pre_tov_pct"]),
        transition_steal_pct=float(row["pre_opp_tov_pct"]),
        pace=float(row["pre_pace"]),
        two_pt_foul_rate=float(row["pre_two_pt_foul_rate"]),
        three_pt_foul_rate=float(row["pre_three_pt_foul_rate"]),
        opp_two_pt_foul_rate=float(row["pre_opp_two_pt_foul_rate"]),
        opp_three_pt_foul_rate=float(row["pre_opp_three_pt_foul_rate"]),
        ft_pct=float(row["pre_ft_pct"]),
    )
