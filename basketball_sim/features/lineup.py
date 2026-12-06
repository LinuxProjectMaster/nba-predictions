"""Lineup-similarity weighted rolling pre-game feature generator."""

from __future__ import annotations

from typing import FrozenSet, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from basketball_sim.blending import split_foul_rates
from basketball_sim.data.paths import STARTERS_CSV

PRIOR_PER_GAME = {
    "fg2a": 52.0,
    "fg2": 52.0 * 0.55,
    "fg3a": 37.0,
    "fg3": 37.0 * 0.36,
    "opp_fg2a": 52.0,
    "opp_fg2": 52.0 * 0.55,
    "opp_fg3a": 37.0,
    "opp_fg3": 37.0 * 0.36,
    "orb_chances": 44.0,
    "orb": 44.0 * 0.26,
    "drb_chances": 44.0,
    "drb": 44.0 * 0.74,
    "tov_plays": 114.0,
    "tov": 114.0 * 0.127,
    "opp_tov_plays": 114.0,
    "opp_tov": 114.0 * 0.127,
    "fta": 23.5,
    "ft": 23.5 * 0.783,
    "opp_fta": 23.5,
    "pace": 99.4,
    "win": 0.5,
}

_SUM_COLS = [
    "win", "fg2", "fg2a", "fg3", "fg3a", "fga_total", "ft", "fta",
    "opp_fg2", "opp_fg2a", "opp_fg3", "opp_fg3a", "opp_fta",
    "orb", "orb_chances", "drb", "drb_chances",
    "tov", "tov_plays", "opp_tov", "opp_tov_plays", "pace",
]

PRE_FEATURE_COLS = [
    "pre_games_played", "pre_effective_games", "pre_exact_lineup_games",
    "pre_win_pct", "pre_two_pt_rate", "pre_two_pt_pct", "pre_three_pt_pct",
    "pre_opp_two_pt_pct", "pre_opp_three_pt_pct", "pre_orb_pct", "pre_drb_pct",
    "pre_tov_pct", "pre_opp_tov_pct", "pre_pace", "pre_ft_pct",
    "pre_two_pt_foul_rate", "pre_three_pt_foul_rate",
    "pre_opp_two_pt_foul_rate", "pre_opp_three_pt_foul_rate",
]


def exponential_lineup_weights(decay: float) -> Tuple[float, float, float, float, float, float]:
    """Return weights for starter overlaps (0..5) with exact 5/5 match = 1.0."""
    if not (0.0 <= decay <= 1.0):
        raise ValueError(f"decay must be in [0, 1], got {decay}")
    return tuple(decay ** (5 - m) for m in range(6))  # type: ignore[return-value]


def _parse_starters(raw: object) -> FrozenSet[str]:
    return frozenset(raw.split("|")) if isinstance(raw, str) and raw else frozenset()


def _safe_ratio(num: np.ndarray, den: np.ndarray, fallback: float) -> np.ndarray:
    out = np.full(num.shape, fallback, dtype=float)
    return np.divide(num, den, out=out, where=den > 0)


def add_pregame_features(
    df: pd.DataFrame,
    window: Optional[int] = None,
    prior_weight: float = 5.0,
    starters_df: Optional[pd.DataFrame] = None,
    lineup_weights: Optional[Sequence[float]] = None,
) -> pd.DataFrame:
    """Add strictly prior-game Markov stats weighted by starting-lineup similarity."""
    if lineup_weights is not None and len(lineup_weights) != 6:
        raise ValueError(f"lineup_weights must have 6 values (0..5), got {len(lineup_weights)}")

    work = df.sort_values(["team", "date", "game_num"]).copy()
    if "starters" not in work.columns:
        if starters_df is None and STARTERS_CSV.exists() and lineup_weights is not None:
            starters_df = pd.read_csv(STARTERS_CSV)
        if starters_df is not None:
            work = work.merge(starters_df[["team", "date", "starters"]], on=["team", "date"], how="left")

    work["fga_total"] = work["fg2a"] + work["fg3a"]
    work["orb_chances"] = work["orb"] + work["opp_drb"]
    work["drb_chances"] = work["drb"] + work["opp_orb"]
    work["tov_plays"] = work["fga"] + 0.44 * work["fta"] + work["tov"]
    work["opp_tov_plays"] = work["opp_fga"] + 0.44 * work["opp_fta"] + work["opp_tov"]

    weights_tuple = tuple(float(x) for x in lineup_weights) if lineup_weights is not None else (1.0,) * 6
    use_lineup = lineup_weights is not None and "starters" in work.columns

    n_rows = len(work)
    weighted_sums = np.zeros((n_rows, len(_SUM_COLS)), dtype=float)
    eff_games = np.zeros(n_rows, dtype=float)
    games_played = np.zeros(n_rows, dtype=int)
    exact_lineup_games = np.zeros(n_rows, dtype=int)

    values_matrix = work[_SUM_COLS].to_numpy(dtype=float)
    starters_list: List[FrozenSet[str]] = (
        [_parse_starters(s) for s in work["starters"]] if use_lineup else [frozenset()] * n_rows
    )

    for _, idx_arr in work.groupby("team", sort=False).indices.items():
        idxs = list(idx_arr)
        for pos, cur_idx in enumerate(idxs):
            games_played[cur_idx] = pos
            if pos == 0:
                continue
            start_pos = 0 if window is None else max(0, pos - window)
            prior_idxs = idxs[start_pos:pos]

            if use_lineup:
                cur_starters = starters_list[cur_idx]
                w_vec = np.empty(len(prior_idxs), dtype=float)
                exact_cnt = 0
                for j, p_idx in enumerate(prior_idxs):
                    overlap = len(cur_starters & starters_list[p_idx])
                    if overlap == 5:
                        exact_cnt += 1
                    w_vec[j] = weights_tuple[overlap]
                exact_lineup_games[cur_idx] = exact_cnt
            else:
                w_vec = np.ones(len(prior_idxs), dtype=float)

            eff_games[cur_idx] = float(w_vec.sum())
            weighted_sums[cur_idx] = w_vec @ values_matrix[prior_idxs]

    col_idx = {c: i for i, c in enumerate(_SUM_COLS)}
    c = lambda name: weighted_sums[:, col_idx[name]]  # noqa: E731
    w = prior_weight

    work["pre_games_played"] = games_played
    work["pre_effective_games"] = np.round(eff_games, 4)
    work["pre_exact_lineup_games"] = exact_lineup_games
    work["pre_win_pct"] = _safe_ratio(c("win") + w * PRIOR_PER_GAME["win"], eff_games + w, 0.5)
    work["pre_two_pt_rate"] = _safe_ratio(
        c("fg2a") + w * PRIOR_PER_GAME["fg2a"],
        c("fga_total") + w * (PRIOR_PER_GAME["fg2a"] + PRIOR_PER_GAME["fg3a"]),
        52.0 / 89.0,
    )
    work["pre_two_pt_pct"] = _safe_ratio(c("fg2") + w * PRIOR_PER_GAME["fg2"], c("fg2a") + w * PRIOR_PER_GAME["fg2a"], 0.55)
    work["pre_three_pt_pct"] = _safe_ratio(c("fg3") + w * PRIOR_PER_GAME["fg3"], c("fg3a") + w * PRIOR_PER_GAME["fg3a"], 0.36)
    work["pre_opp_two_pt_pct"] = _safe_ratio(
        c("opp_fg2") + w * PRIOR_PER_GAME["opp_fg2"], c("opp_fg2a") + w * PRIOR_PER_GAME["opp_fg2a"], 0.55
    )
    work["pre_opp_three_pt_pct"] = _safe_ratio(
        c("opp_fg3") + w * PRIOR_PER_GAME["opp_fg3"], c("opp_fg3a") + w * PRIOR_PER_GAME["opp_fg3a"], 0.36
    )
    work["pre_orb_pct"] = _safe_ratio(c("orb") + w * PRIOR_PER_GAME["orb"], c("orb_chances") + w * PRIOR_PER_GAME["orb_chances"], 0.26)
    work["pre_drb_pct"] = _safe_ratio(c("drb") + w * PRIOR_PER_GAME["drb"], c("drb_chances") + w * PRIOR_PER_GAME["drb_chances"], 0.74)
    work["pre_tov_pct"] = _safe_ratio(c("tov") + w * PRIOR_PER_GAME["tov"], c("tov_plays") + w * PRIOR_PER_GAME["tov_plays"], 0.127)
    work["pre_opp_tov_pct"] = _safe_ratio(
        c("opp_tov") + w * PRIOR_PER_GAME["opp_tov"], c("opp_tov_plays") + w * PRIOR_PER_GAME["opp_tov_plays"], 0.127
    )
    work["pre_pace"] = _safe_ratio(c("pace") + w * PRIOR_PER_GAME["pace"], eff_games + w, PRIOR_PER_GAME["pace"])
    work["pre_ft_pct"] = _safe_ratio(c("ft") + w * PRIOR_PER_GAME["ft"], c("fta") + w * PRIOR_PER_GAME["fta"], 0.783)

    fta_s = c("fta") + w * PRIOR_PER_GAME["fta"]
    fga_s = c("fga_total") + w * (PRIOR_PER_GAME["fg2a"] + PRIOR_PER_GAME["fg3a"])
    r2_s = work["pre_two_pt_rate"].to_numpy()
    opp_fta_s = c("opp_fta") + w * PRIOR_PER_GAME["opp_fta"]
    opp_fg2a_s = c("opp_fg2a") + w * PRIOR_PER_GAME["opp_fg2a"]
    opp_fga_s = opp_fg2a_s + c("opp_fg3a") + w * PRIOR_PER_GAME["opp_fg3a"]
    opp_r2_s = _safe_ratio(opp_fg2a_s, opp_fga_s, 52.0 / 89.0)

    foul_pairs = [split_foul_rates(fta_s[i], fga_s[i], r2_s[i]) for i in range(n_rows)]
    opp_foul_pairs = [split_foul_rates(opp_fta_s[i], opp_fga_s[i], opp_r2_s[i]) for i in range(n_rows)]
    work["pre_two_pt_foul_rate"] = [p[0] for p in foul_pairs]
    work["pre_three_pt_foul_rate"] = [p[1] for p in foul_pairs]
    work["pre_opp_two_pt_foul_rate"] = [p[0] for p in opp_foul_pairs]
    work["pre_opp_three_pt_foul_rate"] = [p[1] for p in opp_foul_pairs]

    daily = (
        work.groupby("date", sort=True)[
            ["fg2", "fg2a", "fg3", "fg3a", "fga_total", "fta", "orb", "orb_chances", "tov", "tov_plays"]
        ]
        .sum()
        .sort_index()
    )
    cum_daily = daily.shift(1).expanding(min_periods=1).sum().fillna(0.0)
    lg_w = 50.0
    work_dates = pd.DataFrame(index=daily.index)
    work_dates["lg_two_pt_pct"] = (cum_daily["fg2"] + lg_w * PRIOR_PER_GAME["fg2"]) / (cum_daily["fg2a"] + lg_w * PRIOR_PER_GAME["fg2a"])
    work_dates["lg_three_pt_pct"] = (cum_daily["fg3"] + lg_w * PRIOR_PER_GAME["fg3"]) / (cum_daily["fg3a"] + lg_w * PRIOR_PER_GAME["fg3a"])
    work_dates["lg_orb_pct"] = (cum_daily["orb"] + lg_w * PRIOR_PER_GAME["orb"]) / (cum_daily["orb_chances"] + lg_w * PRIOR_PER_GAME["orb_chances"])
    work_dates["lg_tov_pct"] = (cum_daily["tov"] + lg_w * PRIOR_PER_GAME["tov"]) / (cum_daily["tov_plays"] + lg_w * PRIOR_PER_GAME["tov_plays"])
    lg_fta = cum_daily["fta"] + lg_w * PRIOR_PER_GAME["fta"]
    lg_fga = cum_daily["fga_total"] + lg_w * (PRIOR_PER_GAME["fg2a"] + PRIOR_PER_GAME["fg3a"])
    lg_r2 = (cum_daily["fg2a"] + lg_w * PRIOR_PER_GAME["fg2a"]) / lg_fga
    lg_foul_pairs = [split_foul_rates(lg_fta.iloc[i], lg_fga.iloc[i], lg_r2.iloc[i]) for i in range(len(daily))]
    work_dates["lg_two_pt_foul_rate"] = [p[0] for p in lg_foul_pairs]
    work_dates["lg_three_pt_foul_rate"] = [p[1] for p in lg_foul_pairs]

    work = work.merge(work_dates, on="date", how="left")
    return work.sort_values(["date", "game_id", "is_home", "team"], ascending=[True, True, False, True]).reset_index(drop=True)


def build_matchup_dataset(team_games_with_pre: pd.DataFrame) -> pd.DataFrame:
    """Combine each game's two team rows into one matchup row (team_a vs team_b)."""
    ordered = team_games_with_pre.sort_values(
        ["date", "game_id", "is_home", "team"], ascending=[True, True, False, True]
    ).reset_index(drop=True)
    team_a_rows = ordered.groupby("game_id", sort=False).nth(0).reset_index(drop=True)
    team_b_rows = ordered.groupby("game_id", sort=False).nth(1).reset_index(drop=True)

    if not (team_a_rows["game_id"].values == team_b_rows["game_id"].values).all():
        raise ValueError("Mismatch pairing game_ids into matchups")

    out = pd.DataFrame(
        {
            "season": team_a_rows["season"],
            "game_id": team_a_rows["game_id"],
            "date": team_a_rows["date"],
            "is_neutral": team_a_rows["is_neutral"],
            "team_a": team_a_rows["team"],
            "team_a_name": team_a_rows["team_name"],
            "team_b": team_b_rows["team"],
            "team_b_name": team_b_rows["team_name"],
            "team_a_is_home": team_a_rows["is_home"],
            "team_a_pts": team_a_rows["pts"],
            "team_b_pts": team_b_rows["pts"],
            "team_a_won": team_a_rows["win"],
            "min_games_played": pd.concat([team_a_rows["pre_games_played"], team_b_rows["pre_games_played"]], axis=1).min(axis=1),
            "lg_two_pt_pct": team_a_rows["lg_two_pt_pct"].round(5),
            "lg_three_pt_pct": team_a_rows["lg_three_pt_pct"].round(5),
            "lg_orb_pct": team_a_rows["lg_orb_pct"].round(5),
            "lg_tov_pct": team_a_rows["lg_tov_pct"].round(5),
            "lg_two_pt_foul_rate": team_a_rows["lg_two_pt_foul_rate"].round(5),
            "lg_three_pt_foul_rate": team_a_rows["lg_three_pt_foul_rate"].round(5),
        }
    )

    for col in PRE_FEATURE_COLS:
        short = col.removeprefix("pre_")
        val_a, val_b = team_a_rows[col], team_b_rows[col]
        if col not in ("pre_games_played", "pre_exact_lineup_games"):
            val_a, val_b = val_a.round(5), val_b.round(5)
        out[f"a_{short}"] = val_a
        out[f"b_{short}"] = val_b
    return out
