"""Leakage-free schedule, rest, and lineup-continuity contextual features."""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

CONTEXT_COLS = [
    "is_home",
    "is_neutral",
    "is_b2b",
    "rest_days",
    "opp_is_b2b",
    "opp_rest_days",
    "lineup_changed",
    "prev_overlap",
    "mean_hist_overlap",
]


def add_contextual_columns(team_games_with_pre: pd.DataFrame) -> pd.DataFrame:
    """Add leakage-free schedule, rest, and lineup continuity features per team-game row."""
    work = team_games_with_pre.sort_values(["team", "date", "game_num"]).copy()

    work["ft_pct"] = np.where(work["fta"] > 0, work["ft"] / work["fta"], 0.783)
    work["fga_plus_ft"] = work["fga"] + 0.44 * work["fta"]
    work["opp_fga_plus_ft"] = work["opp_fga"] + 0.44 * work["opp_fta"]
    work["game_foul_rate"] = np.where(work["fga_plus_ft"] > 0, (0.44 * work["fta"]) / work["fga_plus_ft"], 0.104)
    work["opp_game_foul_rate"] = np.where(
        work["opp_fga_plus_ft"] > 0, (0.44 * work["opp_fta"]) / work["opp_fga_plus_ft"], 0.104
    )
    work["pre_foul_rate"] = (
        work["pre_two_pt_rate"] * work["pre_two_pt_foul_rate"]
        + (1.0 - work["pre_two_pt_rate"]) * work["pre_three_pt_foul_rate"]
    )
    opp_pre = work[["game_id", "team", "pre_two_pt_rate"]].rename(
        columns={"team": "opp", "pre_two_pt_rate": "opp_pre_two_pt_rate"}
    )
    work = work.merge(opp_pre, on=["game_id", "opp"], how="left")
    opp_r2_est = work["opp_pre_two_pt_rate"].fillna(52.0 / 89.0).to_numpy(dtype=float)
    work["pre_opp_foul_rate"] = (
        opp_r2_est * work["pre_opp_two_pt_foul_rate"]
        + (1.0 - opp_r2_est) * work["pre_opp_three_pt_foul_rate"]
    )
    work["one_weight"] = 1.0

    dates_dt = pd.to_datetime(work["date"])
    rest_days = np.full(len(work), 3.0, dtype=float)
    is_b2b = np.zeros(len(work), dtype=float)
    lineup_changed = np.zeros(len(work), dtype=float)
    prev_overlap = np.ones(len(work), dtype=float)
    mean_hist_overlap = np.ones(len(work), dtype=float)

    starters_sets = [
        frozenset(s.split("|")) if isinstance(s, str) and s else frozenset()
        for s in work["starters"]
    ]

    for _, idx_arr in work.groupby("team", sort=False).indices.items():
        idxs = list(idx_arr)
        seen_starters: List[frozenset[str]] = []
        for pos, cur_idx in enumerate(idxs):
            if pos > 0:
                prev_idx = idxs[pos - 1]
                gap = float((dates_dt.iloc[cur_idx] - dates_dt.iloc[prev_idx]).days - 1)
                rest = max(0.0, min(4.0, gap))
                rest_days[cur_idx] = rest
                is_b2b[cur_idx] = 1.0 if rest == 0.0 else 0.0

                cur_s = starters_sets[cur_idx]
                ov_prev = len(cur_s & starters_sets[prev_idx]) / 5.0
                prev_overlap[cur_idx] = ov_prev
                lineup_changed[cur_idx] = 1.0 if ov_prev < 1.0 else 0.0
                mean_hist_overlap[cur_idx] = float(np.mean([len(cur_s & s) / 5.0 for s in seen_starters]))
            seen_starters.append(starters_sets[cur_idx])

    work["rest_days"] = rest_days
    work["is_b2b"] = is_b2b
    work["lineup_changed"] = lineup_changed
    work["prev_overlap"] = prev_overlap
    work["mean_hist_overlap"] = mean_hist_overlap

    opp_sched = work[["game_id", "team", "is_b2b", "rest_days"]].rename(
        columns={"team": "opp", "is_b2b": "opp_is_b2b", "rest_days": "opp_rest_days"}
    )
    work = work.merge(opp_sched, on=["game_id", "opp"], how="left")

    return work.sort_values(["date", "game_id", "is_home", "team"], ascending=[True, True, False, True]).reset_index(drop=True)
