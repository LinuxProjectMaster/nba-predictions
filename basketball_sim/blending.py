"""Probability blending helpers (Log5, foul-rate splitting, matchup adjustments)."""

from __future__ import annotations

from typing import Tuple

from basketball_sim.models import LeagueAverages, TeamStats


def clamp_prob(p: float, eps: float = 1e-6) -> float:
    return max(eps, min(1.0 - eps, p))


def split_foul_rates(
    fta: float,
    fga: float,
    two_pt_rate: float,
    two_to_three_ratio: float = 9.0,
) -> Tuple[float, float]:
    """Estimate (two_pt_foul_rate, three_pt_foul_rate) from FTA, FGA, and 2pt shot share."""
    denom = fga + 0.44 * fta
    if denom <= 0 or fta <= 0:
        return 0.0, 0.0
    overall_foul_rate = min(0.95, (0.44 * fta) / denom)
    mix = max(1e-6, two_pt_rate + (1.0 - two_pt_rate) / two_to_three_ratio)
    p_foul_2 = min(0.95, overall_foul_rate / mix)
    p_foul_3 = p_foul_2 / two_to_three_ratio
    return p_foul_2, p_foul_3


def log5(off_rate: float, def_allowed_rate: float, league_avg: float) -> float:
    """Combine offensive rate and defensive rate allowed against a league baseline."""
    if off_rate <= 0.0 or def_allowed_rate <= 0.0:
        return 0.0
    if off_rate >= 1.0 or def_allowed_rate >= 1.0:
        return 1.0

    p_off = clamp_prob(off_rate)
    p_def = clamp_prob(def_allowed_rate)
    p_lg = clamp_prob(league_avg)

    odds_off = p_off / (1.0 - p_off)
    odds_def = p_def / (1.0 - p_def)
    odds_lg = p_lg / (1.0 - p_lg)

    matchup_odds = (odds_off * odds_def) / odds_lg
    return matchup_odds / (1.0 + matchup_odds)


def effective_shot_probs(
    shooter: TeamStats,
    defender: TeamStats,
    league: LeagueAverages = LeagueAverages(),
) -> Tuple[float, float]:
    """Return matchup-adjusted (two_pt_pct, three_pt_pct) using Log5 when defense stats exist."""
    p_2pt = (
        log5(shooter.two_pt_pct, defender.opp_two_pt_pct, league.two_pt_pct)
        if defender.opp_two_pt_pct is not None
        else shooter.two_pt_pct
    )
    p_3pt = (
        log5(shooter.three_pt_pct, defender.opp_three_pt_pct, league.three_pt_pct)
        if defender.opp_three_pt_pct is not None
        else shooter.three_pt_pct
    )
    return p_2pt, p_3pt


def effective_foul_probs(
    shooter: TeamStats,
    defender: TeamStats,
    league: LeagueAverages = LeagueAverages(),
) -> Tuple[float, float]:
    """Return matchup-adjusted (two_pt_foul_rate, three_pt_foul_rate)."""
    f_2 = (
        log5(shooter.two_pt_foul_rate, defender.opp_two_pt_foul_rate, league.two_pt_foul_rate)
        if defender.opp_two_pt_foul_rate is not None and shooter.two_pt_foul_rate > 0.0
        else shooter.two_pt_foul_rate
    )
    f_3 = (
        log5(shooter.three_pt_foul_rate, defender.opp_three_pt_foul_rate, league.three_pt_foul_rate)
        if defender.opp_three_pt_foul_rate is not None and shooter.three_pt_foul_rate > 0.0
        else shooter.three_pt_foul_rate
    )
    return f_2, f_3
