"""Live NBA schedule fetching and hybrid Markov model predictions."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
import json
from pathlib import Path
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

from bs4 import BeautifulSoup
import numpy as np
import pandas as pd
import requests
from sklearn.linear_model import LinearRegression, LogisticRegression

from basketball_sim.blending import split_foul_rates
from basketball_sim.data.fetch_teams import _extract_table
from basketball_sim.data.loaders import load_nba_data
from basketball_sim.data.paths import (
    CURRENT_GAMES_CSV,
    CURRENT_STARTERS_CSV,
    CURRENT_TEAMS_JSON,
    GAMES_CSV,
    STARTERS_CSV,
    TEAMS_JSON,
)
from basketball_sim.features.context import add_contextual_columns
from basketball_sim.features.lineup import add_pregame_features, exponential_lineup_weights
from basketball_sim.hybrid.weight_regressor import (
    RATE_TARGETS,
    WeightModel,
    row_to_adjusted_team_stats,
    row_to_base_team_stats,
)
from basketball_sim.models import LeagueAverages, TeamStats
from basketball_sim.simulator import expected_points_per_possession, simulate_series
from basketball_sim.web.lineups import (
    TeamLineup,
    fetch_espn_injuries,
    fetch_rotowire_lineups,
    to_bbref_abbr,
)

BBREF_2027_URL = "https://www.basketball-reference.com/leagues/NBA_2027.html"
ESPN_SCOREBOARD_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
REQUEST_HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}
EASTERN_TZ = ZoneInfo("America/New_York")

ESPN_TO_BBREF_NAME: Dict[str, str] = {
    "LA Clippers": "Los Angeles Clippers",
}

CACHE_TTL_SECONDS = 900
CACHE_FILE = Path(tempfile.gettempdir()) / "basketball_sim_live_predictions_cache.json"


@dataclass
class FittedHybridModel:
    """Trained contextual WeightModel + margin/win-probability calibrators."""

    weight_model: WeightModel
    margin_slope: float
    home_bias_correction: float
    calibrator: LogisticRegression
    trained_at: str
    season_eval: Dict[str, Any]


_MODEL_LOCK = threading.Lock()
_FITTED_MODEL: Optional[FittedHybridModel] = None
_CACHE_LOCK = threading.Lock()
_MEMORY_CACHE: Dict[int, Tuple[float, Dict[str, Any]]] = {}


def _prepare_season_df(games_csv: Path, starters_csv: Path) -> pd.DataFrame:
    raw_df = pd.read_csv(games_csv)
    starters_df = pd.read_csv(starters_csv)
    weights = exponential_lineup_weights(0.60)
    df_pre = add_pregame_features(
        raw_df,
        window=None,
        prior_weight=5.0,
        starters_df=starters_df,
        lineup_weights=weights,
    )
    df = add_contextual_columns(df_pre)
    df["min_games_played"] = df.groupby("game_id")["pre_games_played"].transform("min")
    return df


def _evaluate_season_snapshot(df_cur: pd.DataFrame) -> Dict[str, Any]:
    """Compute current-season 2026-27 Base Markov accuracy across all played games."""
    ordered = df_cur.sort_values(
        ["date", "game_id", "is_home", "team"], ascending=[True, True, False, True]
    ).reset_index(drop=True)
    ra = ordered.groupby("game_id", sort=False).nth(0).reset_index(drop=True)
    rb = ordered.groupby("game_id", sort=False).nth(1).reset_index(drop=True)

    correct = 0
    correct_10 = 0
    n_10 = 0
    for i in range(len(ra)):
        r1, r2 = ra.iloc[i], rb.iloc[i]
        lg = LeagueAverages(
            orb_pct=float(r1["lg_orb_pct"]),
            transition_to_pct=float(r1["lg_tov_pct"]),
            two_pt_pct=float(r1["lg_two_pt_pct"]),
            three_pt_pct=float(r1["lg_three_pt_pct"]),
            two_pt_foul_rate=float(r1["lg_two_pt_foul_rate"]),
            three_pt_foul_rate=float(r1["lg_three_pt_foul_rate"]),
        )
        b1, b2 = row_to_base_team_stats(r1), row_to_base_team_stats(r2)
        epp1 = expected_points_per_possession(b1, b2, lg)
        epp2 = expected_points_per_possession(b2, b1, lg)
        pick = int(r1["is_home"]) if abs(epp1 - epp2) < 1e-12 else int(epp1 > epp2)
        hit = int(pick == int(r1["win"]))
        correct += hit
        if int(r1["min_games_played"]) >= 10:
            n_10 += 1
            correct_10 += hit

    n_all = len(ra)
    return {
        "season": "2026-27",
        "games": n_all,
        "date_min": str(df_cur["date"].min()),
        "date_max": str(df_cur["date"].max()),
        "base_acc_pct": round(100.0 * correct / n_all, 1) if n_all else 0.0,
        "base_correct": correct,
        "games_10g": n_10,
        "base_acc_10g_pct": round(100.0 * correct_10 / n_10, 1) if n_10 else 0.0,
        "base_correct_10g": correct_10,
    }


def get_fitted_model() -> FittedHybridModel:
    """Fit WeightModel and margin calibrator on 2025-26 + 2026-27 historical game logs."""
    global _FITTED_MODEL
    with _MODEL_LOCK:
        if _FITTED_MODEL is not None:
            return _FITTED_MODEL

        season_dfs = [_prepare_season_df(GAMES_CSV, STARTERS_CSV)]
        season_eval: Dict[str, Any] = {}
        if CURRENT_GAMES_CSV.exists() and CURRENT_STARTERS_CSV.exists():
            df_cur = _prepare_season_df(CURRENT_GAMES_CSV, CURRENT_STARTERS_CSV)
            season_dfs.append(df_cur)
            season_eval = _evaluate_season_snapshot(df_cur)

        df = pd.concat(season_dfs, ignore_index=True)
        wm = WeightModel(ridge_alpha=150.0).fit(df[df["pre_games_played"] >= 5])

        sub = df[df["min_games_played"] >= 10].copy()
        adj_cols = [t[0] for t in RATE_TARGETS]
        adj_all = wm.apply_weights(sub)
        for col in adj_cols:
            sub[f"adj_{col}"] = adj_all[col]
        sub = sub.sort_values(
            ["season", "date", "game_id", "is_home", "team"], ascending=[True, True, True, False, True]
        ).reset_index(drop=True)
        ra = sub.groupby(["season", "game_id"], sort=False).nth(0).reset_index(drop=True)
        rb = sub.groupby(["season", "game_id"], sort=False).nth(1).reset_index(drop=True)

        margins = np.zeros(len(ra), dtype=float)
        for i in range(len(ra)):
            r1, r2 = ra.iloc[i], rb.iloc[i]
            lg = LeagueAverages(
                orb_pct=float(r1["lg_orb_pct"]),
                transition_to_pct=float(r1["lg_tov_pct"]),
                two_pt_pct=float(r1["lg_two_pt_pct"]),
                three_pt_pct=float(r1["lg_three_pt_pct"]),
                two_pt_foul_rate=float(r1["lg_two_pt_foul_rate"]),
                three_pt_foul_rate=float(r1["lg_three_pt_foul_rate"]),
            )
            a1 = row_to_adjusted_team_stats(r1, {c: float(r1[f"adj_{c}"]) for c in adj_cols})
            a2 = row_to_adjusted_team_stats(r2, {c: float(r2[f"adj_{c}"]) for c in adj_cols})
            epp_diff = expected_points_per_possession(a1, a2, lg) - expected_points_per_possession(a2, a1, lg)
            margins[i] = epp_diff * ((a1.pace + a2.pace) / 2.0)

        act_margins = (ra["pts"] - rb["pts"]).to_numpy(dtype=float)
        non_neutral = (1.0 - ra["is_neutral"].to_numpy(dtype=float)).reshape(-1, 1)
        x_cal = np.column_stack([margins, non_neutral[:, 0]])
        margin_reg = LinearRegression(fit_intercept=False).fit(x_cal, act_margins)
        margin_slope = float(margin_reg.coef_[0])
        home_bias_correction = float(margin_reg.coef_[1])

        cal_margins = margin_slope * margins + home_bias_correction * non_neutral[:, 0]
        calibrator = LogisticRegression(C=1.0, fit_intercept=False, solver="liblinear")
        calibrator.fit(cal_margins.reshape(-1, 1), ra["win"].to_numpy(dtype=int))

        _FITTED_MODEL = FittedHybridModel(
            weight_model=wm,
            margin_slope=margin_slope,
            home_bias_correction=home_bias_correction,
            calibrator=calibrator,
            trained_at=datetime.now(EASTERN_TZ).isoformat(),
            season_eval=season_eval,
        )
        return _FITTED_MODEL


def fetch_current_team_stats() -> Tuple[Dict[str, TeamStats], Dict[str, Dict[str, Any]], LeagueAverages, str]:
    """Fetch 2026-27 NBA team stats from Basketball-Reference, falling back to local JSON."""
    try:
        resp = requests.get(BBREF_2027_URL, headers=REQUEST_HEADERS, timeout=12)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")

        pg_team = _extract_table(soup, "per_game-team")
        pg_opp = _extract_table(soup, "per_game-opponent")
        adv_team = _extract_table(soup, "advanced-team")

        lg_pg = pg_team["League Average"]
        lg_adv = adv_team["League Average"]
        lg_fga = float(lg_pg["fga"])
        lg_r2 = float(lg_pg["fg2a"]) / lg_fga
        lg_f2, lg_f3 = split_foul_rates(float(lg_pg["fta"]), lg_fga, lg_r2)

        league = LeagueAverages(
            two_pt_pct=float(lg_pg["fg2_pct"]),
            three_pt_pct=float(lg_pg["fg3_pct"]),
            orb_pct=float(lg_adv["orb_pct"]) / 100.0,
            transition_to_pct=float(lg_adv["tov_pct"]) / 100.0,
            two_pt_foul_rate=round(lg_f2, 4),
            three_pt_foul_rate=round(lg_f3, 4),
        )

        teams: Dict[str, TeamStats] = {}
        meta: Dict[str, Dict[str, Any]] = {}
        for name, adv in adv_team.items():
            if name == "League Average":
                continue
            pg = pg_team[name]
            opp = pg_opp[name]
            fg2a = float(pg["fg2a"])
            fga = float(pg["fga"])
            two_pt_rate = fg2a / fga
            f2, f3 = split_foul_rates(float(pg["fta"]), fga, two_pt_rate)
            opp_fga = float(opp["opp_fga"])
            opp_r2 = float(opp["opp_fg2a"]) / opp_fga
            opp_f2, opp_f3 = split_foul_rates(float(opp["opp_fta"]), opp_fga, opp_r2)

            stats = TeamStats(
                name=name,
                two_pt_rate=round(two_pt_rate, 4),
                two_pt_pct=float(pg["fg2_pct"]),
                three_pt_pct=float(pg["fg3_pct"]),
                opp_two_pt_pct=float(opp["opp_fg2_pct"]),
                opp_three_pt_pct=float(opp["opp_fg3_pct"]),
                orb_pct=round(float(adv["orb_pct"]) / 100.0, 4),
                drb_pct=round(float(adv["drb_pct"]) / 100.0, 4),
                transition_to_pct=round(float(adv["tov_pct"]) / 100.0, 4),
                transition_steal_pct=round(float(adv["opp_tov_pct"]) / 100.0, 4),
                pace=float(adv["pace"]),
                two_pt_foul_rate=round(f2, 4),
                three_pt_foul_rate=round(f3, 4),
                opp_two_pt_foul_rate=round(opp_f2, 4),
                opp_three_pt_foul_rate=round(opp_f3, 4),
                ft_pct=float(pg["ft_pct"]),
            )
            teams[name] = stats
            meta[name] = {
                "wins": int(adv["wins"]),
                "losses": int(adv["losses"]),
                "off_rtg": float(adv["off_rtg"]),
                "def_rtg": float(adv["def_rtg"]),
                "net_rtg": float(adv["net_rtg"]),
                "pace": float(adv["pace"]),
            }

        if len(teams) == 30:
            return teams, meta, league, "2026-27 Basketball-Reference (live)"
    except Exception:
        pass

    if CURRENT_TEAMS_JSON.exists():
        teams, meta, league = load_nba_data(CURRENT_TEAMS_JSON)
        return teams, meta, league, "2026-27 local snapshot (offline fallback)"

    teams, meta, league = load_nba_data(TEAMS_JSON)
    return teams, meta, league, "2025-26 local baseline (offline fallback)"


def _build_dummy_row(template_row: Dict[str, Any], abbr: str, team_name: str, next_game_num: int) -> Dict[str, Any]:
    dummy_date = "9999-12-31"
    g = dict(template_row)
    g["game_id"] = f"{dummy_date}_{abbr}_NEXT"
    g["date"] = dummy_date
    g["team"] = abbr
    g["team_name"] = team_name
    g["game_num"] = next_game_num
    g["opp"] = abbr
    g["opp_name"] = team_name
    g["is_home"] = 1
    g["is_neutral"] = 0
    return g


def _compute_single_team_override(
    games_df: pd.DataFrame,
    starters_df: pd.DataFrame,
    team_name: str,
    target_starters_key: str,
) -> Optional[Tuple[TeamStats, float, float, float]]:
    """Recompute decay=0.60 TeamStats & lineup-continuity features for a specific projected 5."""
    t_games = games_df[games_df["team_name"] == team_name].sort_values(["date", "game_num"])
    if t_games.empty:
        return None
    abbr = str(t_games.iloc[-1]["team"])
    next_gnum = int(t_games.iloc[-1]["game_num"]) + 1
    dummy_date = "9999-12-31"

    t_starters = starters_df[starters_df["team"] == abbr]
    dummy_g = _build_dummy_row(t_games.iloc[-1].to_dict(), abbr, team_name, next_gnum)
    dummy_s = {
        "team": abbr,
        "date": dummy_date,
        "game_num": str(next_gnum),
        "starters": target_starters_key,
        "starter_names": "",
    }
    comb_g = pd.concat([t_games, pd.DataFrame([dummy_g])], ignore_index=True)
    comb_s = pd.concat([t_starters, pd.DataFrame([dummy_s])], ignore_index=True)
    df_pre = add_pregame_features(
        comb_g,
        window=None,
        prior_weight=5.0,
        starters_df=comb_s,
        lineup_weights=exponential_lineup_weights(0.60),
    )
    df_ctx = add_contextual_columns(df_pre)
    nr = df_ctx[df_ctx["date"] == dummy_date].iloc[0]
    return (
        row_to_base_team_stats(nr),
        float(nr["lineup_changed"]),
        float(nr["prev_overlap"]),
        float(nr["mean_hist_overlap"]),
    )


def _build_lineup_weighted_team_stats(
    meta: Dict[str, Dict[str, Any]],
    fallback_teams: Dict[str, TeamStats],
    fallback_league: LeagueAverages,
) -> Tuple[
    Dict[str, TeamStats],
    LeagueAverages,
    Dict[str, float],
    Dict[str, Dict[str, Any]],
    Optional[pd.DataFrame],
    Optional[pd.DataFrame],
    bool,
]:
    """Compute decay=0.60 lineup-weighted pregame TeamStats from 2026-27 game logs if current."""
    if not (CURRENT_GAMES_CSV.exists() and CURRENT_STARTERS_CSV.exists()):
        return fallback_teams, fallback_league, {}, {}, None, None, False

    games_df = pd.read_csv(CURRENT_GAMES_CSV)
    starters_df = pd.read_csv(CURRENT_STARTERS_CSV)
    live_total_team_games = sum(int(m.get("wins", 0)) + int(m.get("losses", 0)) for m in meta.values())
    if live_total_team_games > 0 and len(games_df) < live_total_team_games:
        return fallback_teams, fallback_league, {}, {}, None, None, False

    latest_starters = (
        starters_df.sort_values(["team", "date"])
        .groupby("team", as_index=False)
        .last()[["team", "starters", "starter_names"]]
    )
    latest_teams = (
        games_df.sort_values(["team", "date", "game_num"])
        .groupby("team", as_index=False)
        .last()
    )
    template_row = games_df.iloc[-1].to_dict()
    dummy_date = "9999-12-31"
    dummy_games: List[Dict[str, Any]] = []
    dummy_starters: List[Dict[str, Any]] = []
    starter_map = dict(zip(latest_starters["team"], latest_starters["starters"]))
    starter_names_map = dict(zip(latest_starters["team"], latest_starters["starter_names"]))

    for _, row in latest_teams.iterrows():
        abbr = str(row["team"])
        next_gnum = int(row["game_num"]) + 1
        dummy_games.append(_build_dummy_row(template_row, abbr, str(row["team_name"]), next_gnum))
        dummy_starters.append(
            {
                "team": abbr,
                "date": dummy_date,
                "game_num": str(next_gnum),
                "starters": starter_map.get(abbr, ""),
                "starter_names": "",
            }
        )

    combined_games = pd.concat([games_df, pd.DataFrame(dummy_games)], ignore_index=True)
    combined_starters = pd.concat([starters_df, pd.DataFrame(dummy_starters)], ignore_index=True)
    df_pre = add_pregame_features(
        combined_games,
        window=None,
        prior_weight=5.0,
        starters_df=combined_starters,
        lineup_weights=exponential_lineup_weights(0.60),
    )
    df_ctx = add_contextual_columns(df_pre)
    next_rows = df_ctx[df_ctx["date"] == dummy_date]
    if next_rows.empty:
        return fallback_teams, fallback_league, {}, {}, None, None, False

    first_row = next_rows.iloc[0]
    weighted_league = LeagueAverages(
        orb_pct=float(first_row["lg_orb_pct"]),
        transition_to_pct=float(first_row["lg_tov_pct"]),
        two_pt_pct=float(first_row["lg_two_pt_pct"]),
        three_pt_pct=float(first_row["lg_three_pt_pct"]),
        two_pt_foul_rate=float(first_row["lg_two_pt_foul_rate"]),
        three_pt_foul_rate=float(first_row["lg_three_pt_foul_rate"]),
    )
    weighted_teams: Dict[str, TeamStats] = dict(fallback_teams)
    hist_overlaps: Dict[str, float] = {}
    default_lineups: Dict[str, Dict[str, Any]] = {}
    for _, nr in next_rows.iterrows():
        t_name = str(nr["team_name"])
        abbr = str(nr["team"])
        weighted_teams[t_name] = row_to_base_team_stats(nr)
        hist_overlaps[t_name] = float(nr["mean_hist_overlap"])
        raw_names = str(starter_names_map.get(abbr, "")).split("|")
        default_lineups[t_name] = {
            "status": "Last Game",
            "players": [p for p in raw_names if p],
            "changed": False,
            "prev_overlap": 5,
        }

    return weighted_teams, weighted_league, hist_overlaps, default_lineups, games_df, starters_df, True


def normalize_team_name(espn_name: str, known_teams: Dict[str, TeamStats]) -> Optional[str]:
    if espn_name in known_teams:
        return espn_name
    mapped = ESPN_TO_BBREF_NAME.get(espn_name)
    if mapped and mapped in known_teams:
        return mapped
    return None


def _format_tipoff_et(iso_ts: str) -> str:
    if not iso_ts:
        return "TBD"
    try:
        dt = datetime.fromisoformat(iso_ts.replace("Z", "+00:00")).astimezone(EASTERN_TZ)
        return dt.strftime("%-I:%M %p ET")
    except Exception:
        return "TBD"


def _team_context_row(
    team: TeamStats,
    opp: TeamStats,
    is_home: float,
    is_neutral: float,
    rest_days: float,
    opp_rest_days: float,
    lineup_changed: float = 0.0,
    prev_overlap: float = 1.0,
    mean_hist_overlap: float = 1.0,
) -> Dict[str, Any]:
    is_b2b = 1.0 if rest_days == 0.0 else 0.0
    opp_is_b2b = 1.0 if opp_rest_days == 0.0 else 0.0
    pre_foul_rate = team.two_pt_rate * team.two_pt_foul_rate + (1.0 - team.two_pt_rate) * team.three_pt_foul_rate
    opp_f2 = team.opp_two_pt_foul_rate if team.opp_two_pt_foul_rate is not None else team.two_pt_foul_rate
    opp_f3 = team.opp_three_pt_foul_rate if team.opp_three_pt_foul_rate is not None else team.three_pt_foul_rate
    pre_opp_foul_rate = opp.two_pt_rate * opp_f2 + (1.0 - opp.two_pt_rate) * opp_f3

    return {
        "team_name": team.name,
        "is_home": is_home,
        "is_neutral": is_neutral,
        "is_b2b": is_b2b,
        "rest_days": rest_days,
        "opp_is_b2b": opp_is_b2b,
        "opp_rest_days": opp_rest_days,
        "lineup_changed": lineup_changed,
        "prev_overlap": prev_overlap,
        "mean_hist_overlap": mean_hist_overlap,
        "pre_two_pt_rate": team.two_pt_rate,
        "pre_two_pt_pct": team.two_pt_pct,
        "pre_three_pt_pct": team.three_pt_pct,
        "pre_opp_two_pt_pct": team.opp_two_pt_pct if team.opp_two_pt_pct is not None else 0.54,
        "pre_opp_three_pt_pct": team.opp_three_pt_pct if team.opp_three_pt_pct is not None else 0.36,
        "pre_orb_pct": team.orb_pct,
        "pre_drb_pct": team.drb_pct,
        "pre_tov_pct": team.transition_to_pct,
        "pre_opp_tov_pct": team.transition_steal_pct,
        "pre_ft_pct": team.ft_pct,
        "pre_two_pt_foul_rate": team.two_pt_foul_rate,
        "pre_three_pt_foul_rate": team.three_pt_foul_rate,
        "pre_opp_two_pt_foul_rate": opp_f2,
        "pre_opp_three_pt_foul_rate": opp_f3,
        "pre_foul_rate": pre_foul_rate,
        "pre_opp_foul_rate": pre_opp_foul_rate,
        "pre_pace": team.pace,
    }


def _fetch_espn_day(session: requests.Session, day: date) -> List[Dict[str, Any]]:
    resp = session.get(
        ESPN_SCOREBOARD_URL,
        params={"dates": day.strftime("%Y%m%d")},
        headers=REQUEST_HEADERS,
        timeout=10,
    )
    resp.raise_for_status()
    return resp.json().get("events", [])


def _extract_market_odds(comp: Dict[str, Any], home_abbr: str, away_abbr: str) -> Optional[Dict[str, Any]]:
    odds_list = comp.get("odds") or []
    if not odds_list:
        return None
    odds = odds_list[0]
    spread = odds.get("spread")
    over_under = odds.get("overUnder")
    details = odds.get("details")
    if spread is None and over_under is None and not details:
        return None

    home_spread = float(spread) if spread is not None else None
    fav_abbr = None
    if home_spread is not None:
        fav_abbr = home_abbr if home_spread < 0 else (away_abbr if home_spread > 0 else "PK")

    return {
        "provider": (odds.get("provider") or {}).get("name", "Market"),
        "details": details,
        "home_spread": home_spread,
        "over_under": float(over_under) if over_under is not None else None,
        "fav_abbr": fav_abbr,
    }


def _predict_single_game(
    fitted: FittedHybridModel,
    away_stats: TeamStats,
    home_stats: TeamStats,
    league: LeagueAverages,
    away_rest: float,
    home_rest: float,
    is_neutral: bool,
    game_seed: int,
    mc_games: int = 600,
    away_lineup_changed: float = 0.0,
    home_lineup_changed: float = 0.0,
    away_prev_overlap: float = 1.0,
    home_prev_overlap: float = 1.0,
    away_hist_overlap: float = 1.0,
    home_hist_overlap: float = 1.0,
) -> Dict[str, Any]:
    neutral_flag = 1.0 if is_neutral else 0.0
    home_flag = 0.0 if is_neutral else 1.0

    away_row = _team_context_row(
        away_stats,
        home_stats,
        is_home=0.0,
        is_neutral=neutral_flag,
        rest_days=away_rest,
        opp_rest_days=home_rest,
        lineup_changed=away_lineup_changed,
        prev_overlap=away_prev_overlap,
        mean_hist_overlap=away_hist_overlap,
    )
    home_row = _team_context_row(
        home_stats,
        away_stats,
        is_home=home_flag,
        is_neutral=neutral_flag,
        rest_days=home_rest,
        opp_rest_days=away_rest,
        lineup_changed=home_lineup_changed,
        prev_overlap=home_prev_overlap,
        mean_hist_overlap=home_hist_overlap,
    )

    pair_df = pd.DataFrame([away_row, home_row])
    weights = fitted.weight_model.predict_weights(pair_df)
    adjusted = fitted.weight_model.apply_weights(pair_df)

    adj_cols = [t[0] for t in RATE_TARGETS]
    adj_away = row_to_adjusted_team_stats(pair_df.iloc[0], {c: float(adjusted[c][0]) for c in adj_cols})
    adj_home = row_to_adjusted_team_stats(pair_df.iloc[1], {c: float(adjusted[c][1]) for c in adj_cols})

    epp_away = expected_points_per_possession(adj_away, adj_home, league)
    epp_home = expected_points_per_possession(adj_home, adj_away, league)
    avg_poss = (adj_away.pace + adj_home.pace) / 2.0
    raw_away_pts = epp_away * avg_poss
    raw_home_pts = epp_home * avg_poss
    raw_margin_home = raw_home_pts - raw_away_pts
    proj_total = raw_home_pts + raw_away_pts

    bias = 0.0 if is_neutral else fitted.home_bias_correction
    proj_margin_home = fitted.margin_slope * raw_margin_home + bias
    proj_home_pts = (proj_total + proj_margin_home) / 2.0
    proj_away_pts = (proj_total - proj_margin_home) / 2.0

    cal_home_prob = float(fitted.calibrator.predict_proba(np.array([[proj_margin_home]]))[0, 1])
    cal_away_prob = 1.0 - cal_home_prob

    sim = simulate_series(adj_home, adj_away, n_games=mc_games, seed=game_seed, league=league)

    def _side_breakdown(idx: int, adj: TeamStats) -> Dict[str, Any]:
        return {
            "two_pt_pct": round(adj.two_pt_pct * 100, 1),
            "three_pt_pct": round(adj.three_pt_pct * 100, 1),
            "orb_pct": round(adj.orb_pct * 100, 1),
            "tov_pct": round(adj.transition_to_pct * 100, 1),
            "ft_pct": round(adj.ft_pct * 100, 1),
            "pace": round(adj.pace, 1),
            "w_two_pt": round(float(weights["two_pt_pct"][idx]), 3),
            "w_three_pt": round(float(weights["three_pt_pct"][idx]), 3),
            "w_orb": round(float(weights["orb_pct"][idx]), 3),
            "w_tov": round(float(weights["tov_pct"][idx]), 3),
            "w_pace": round(float(weights["pace"][idx]), 3),
        }

    return {
        "home_win_prob": round(cal_home_prob, 4),
        "away_win_prob": round(cal_away_prob, 4),
        "proj_home_pts": round(proj_home_pts, 1),
        "proj_away_pts": round(proj_away_pts, 1),
        "proj_margin_home": round(proj_margin_home, 1),
        "proj_total": round(proj_total, 1),
        "avg_possessions": round(avg_poss, 1),
        "epp_home": round(epp_home, 3),
        "epp_away": round(epp_away, 3),
        "mc_home_win_prob": round(float(sim["win_prob_a"]), 4),
        "mc_avg_home_pts": round(float(sim["avg_score_a"]), 1),
        "mc_avg_away_pts": round(float(sim["avg_score_b"]), 1),
        "ot_rate": round(float(sim["ot_rate"]), 4),
        "mc_games": mc_games,
        "away_adj": _side_breakdown(0, adj_away),
        "home_adj": _side_breakdown(1, adj_home),
    }


def build_upcoming_predictions(days_ahead: int = 4, force_refresh: bool = False) -> Dict[str, Any]:
    """Build predictions for today and the next `days_ahead` days of NBA games."""
    now = time.time()
    if not force_refresh:
        with _CACHE_LOCK:
            cached = _MEMORY_CACHE.get(days_ahead)
            if cached and (now - cached[0]) < CACHE_TTL_SECONDS:
                return cached[1]
            if CACHE_FILE.exists():
                try:
                    file_payload = json.loads(CACHE_FILE.read_text())
                    if (
                        file_payload.get("days_ahead") == days_ahead
                        and (now - float(file_payload.get("cached_at_epoch", 0.0))) < CACHE_TTL_SECONDS
                    ):
                        _MEMORY_CACHE[days_ahead] = (float(file_payload["cached_at_epoch"]), file_payload)
                        return file_payload
                except Exception:
                    pass

    fitted = get_fitted_model()
    teams, meta, league, stats_source = fetch_current_team_stats()
    (
        teams,
        league,
        hist_overlaps,
        default_lineups,
        games_df_cur,
        starters_df_cur,
        used_lineup_weights,
    ) = _build_lineup_weighted_team_stats(meta, teams, league)
    rotowire_lineups: Dict[Tuple[str, str], Dict[str, TeamLineup]] = {}
    espn_injuries: Dict[str, List[Dict[str, str]]] = {}
    if used_lineup_weights:
        stats_source = f"{stats_source} + 2026-27 lineup-weighted logs (decay=0.60)"
        try:
            rotowire_lineups = fetch_rotowire_lineups()
            if rotowire_lineups:
                stats_source = f"{stats_source} + RotoWire projected lineups"
        except Exception:
            rotowire_lineups = {}
        try:
            espn_injuries = fetch_espn_injuries()
        except Exception:
            espn_injuries = {}

    today = datetime.now(EASTERN_TZ).date()
    lookback_start = today - timedelta(days=4)
    end_day = today + timedelta(days=days_ahead)

    all_events_by_day: Dict[date, List[Dict[str, Any]]] = {}
    with requests.Session() as session:
        cur = lookback_start
        while cur <= end_day:
            try:
                all_events_by_day[cur] = _fetch_espn_day(session, cur)
            except Exception:
                all_events_by_day[cur] = []
            cur += timedelta(days=1)

    # Track every team's played/scheduled game dates to compute accurate rest_days & B2B.
    team_game_dates: Dict[str, List[date]] = {}
    for d in sorted(all_events_by_day.keys()):
        for ev in all_events_by_day[d]:
            comp = ev["competitions"][0]
            for c in comp["competitors"]:
                t_name = normalize_team_name(c["team"]["displayName"], teams)
                if t_name:
                    team_game_dates.setdefault(t_name, []).append(d)

    def _rest_before(team_name: str, game_day: date) -> float:
        prior = [gd for gd in team_game_dates.get(team_name, []) if gd < game_day]
        if not prior:
            return 3.0
        gap = float((game_day - max(prior)).days - 1)
        return max(0.0, min(4.0, gap))

    days_output: List[Dict[str, Any]] = []
    total_games = 0

    for offset in range(days_ahead + 1):
        d = today + timedelta(days=offset)
        events = all_events_by_day.get(d, [])
        games_list: List[Dict[str, Any]] = []

        for ev in events:
            comp = ev["competitions"][0]
            competitors = comp["competitors"]
            away_c = next(c for c in competitors if c["homeAway"] == "away")
            home_c = next(c for c in competitors if c["homeAway"] == "home")

            away_name = normalize_team_name(away_c["team"]["displayName"], teams)
            home_name = normalize_team_name(home_c["team"]["displayName"], teams)
            if not away_name or not home_name:
                continue

            away_rest = _rest_before(away_name, d)
            home_rest = _rest_before(home_name, d)
            is_neutral = bool(comp.get("neutralSite", False))

            away_abbr = away_c["team"]["abbreviation"]
            home_abbr = home_c["team"]["abbreviation"]
            rw_pair = (
                rotowire_lineups.get((to_bbref_abbr(away_abbr), to_bbref_abbr(home_abbr)), {})
                if d == today
                else {}
            )

            def _resolve_side_inputs(
                t_name: str, side_key: str, espn_display_name: str
            ) -> Tuple[TeamStats, float, float, float, Dict[str, Any]]:
                t_stats = teams[t_name]
                l_chg, p_ov, m_ov = 0.0, 1.0, hist_overlaps.get(t_name, 1.0)
                base_info = default_lineups.get(
                    t_name, {"status": "Season Avg", "players": [], "changed": False, "prev_overlap": 5}
                )
                l_info: Dict[str, Any] = {
                    **base_info,
                    "injuries": espn_injuries.get(espn_display_name, espn_injuries.get(t_name, []))[:6],
                }
                rw_lu = rw_pair.get(side_key)
                if rw_lu is not None and games_df_cur is not None and starters_df_cur is not None:
                    override = _compute_single_team_override(
                        games_df_cur, starters_df_cur, t_name, rw_lu.starters_key
                    )
                    if override is not None:
                        t_stats, l_chg, p_ov, m_ov = override
                        l_info = {
                            "status": rw_lu.status,
                            "players": rw_lu.player_names,
                            "changed": bool(l_chg >= 0.5),
                            "prev_overlap": int(round(p_ov * 5)),
                            "injuries": l_info["injuries"],
                        }
                return t_stats, l_chg, p_ov, m_ov, l_info

            away_stats, away_lchg, away_pov, away_mov, away_lineup = _resolve_side_inputs(
                away_name, "away", away_c["team"]["displayName"]
            )
            home_stats, home_lchg, home_pov, home_mov, home_lineup = _resolve_side_inputs(
                home_name, "home", home_c["team"]["displayName"]
            )

            pred = _predict_single_game(
                fitted=fitted,
                away_stats=away_stats,
                home_stats=home_stats,
                league=league,
                away_rest=away_rest,
                home_rest=home_rest,
                is_neutral=is_neutral,
                game_seed=int(ev["id"]) if str(ev["id"]).isdigit() else 42,
                mc_games=600,
                away_lineup_changed=away_lchg,
                home_lineup_changed=home_lchg,
                away_prev_overlap=away_pov,
                home_prev_overlap=home_pov,
                away_hist_overlap=away_mov,
                home_hist_overlap=home_mov,
            )

            status_info = comp["status"]["type"]
            status_state = status_info.get("state", "pre")
            away_score = int(away_c["score"]) if status_state in ("in", "post") and str(away_c.get("score", "")).isdigit() else None
            home_score = int(home_c["score"]) if status_state in ("in", "post") and str(home_c.get("score", "")).isdigit() else None

            away_rec = (away_c.get("records") or [{}])[0].get("summary", f"{meta[away_name]['wins']}-{meta[away_name]['losses']}")
            home_rec = (home_c.get("records") or [{}])[0].get("summary", f"{meta[home_name]['wins']}-{meta[home_name]['losses']}")

            favored = "home" if pred["home_win_prob"] >= 0.5 else "away"
            fav_prob = pred["home_win_prob"] if favored == "home" else pred["away_win_prob"]
            fav_abbr = home_abbr if favored == "home" else away_abbr
            spread_for_fav = -abs(pred["proj_margin_home"])

            games_list.append(
                {
                    "id": str(ev["id"]),
                    "date": d.isoformat(),
                    "tipoff": _format_tipoff_et(ev.get("date", "")),
                    "tipoff_iso": ev.get("date", ""),
                    "venue": (comp.get("venue") or {}).get("fullName", ""),
                    "is_neutral": is_neutral,
                    "status_state": status_state,
                    "status_detail": status_info.get("shortDetail", ""),
                    "away": {
                        "name": away_name,
                        "short_name": away_c["team"].get("shortDisplayName", away_name.split()[-1]),
                        "abbr": away_abbr,
                        "logo": away_c["team"].get("logo", ""),
                        "color": f"#{away_c['team'].get('color', '27272a')}",
                        "record": away_rec,
                        "net_rtg": round(float(meta[away_name]["net_rtg"]), 1),
                        "rest_days": int(away_rest),
                        "is_b2b": away_rest == 0.0,
                        "score": away_score,
                        "lineup": away_lineup,
                    },
                    "home": {
                        "name": home_name,
                        "short_name": home_c["team"].get("shortDisplayName", home_name.split()[-1]),
                        "abbr": home_abbr,
                        "logo": home_c["team"].get("logo", ""),
                        "color": f"#{home_c['team'].get('color', '27272a')}",
                        "record": home_rec,
                        "net_rtg": round(float(meta[home_name]["net_rtg"]), 1),
                        "rest_days": int(home_rest),
                        "is_b2b": home_rest == 0.0,
                        "score": home_score,
                        "lineup": home_lineup,
                    },
                    "prediction": pred,
                    "favored": favored,
                    "fav_abbr": fav_abbr,
                    "fav_prob_pct": round(fav_prob * 100, 1),
                    "fav_spread": round(spread_for_fav, 1),
                    "market": _extract_market_odds(comp, home_abbr, away_abbr),
                }
            )

        games_list.sort(key=lambda g: g["tipoff_iso"])
        total_games += len(games_list)

        if offset == 0:
            label = f"Today · {d.strftime('%a, %b %-d')}"
            short_label = f"Today ({d.strftime('%b %-d')})"
        elif offset == 1:
            label = f"Tomorrow · {d.strftime('%a, %b %-d')}"
            short_label = f"Tomorrow ({d.strftime('%b %-d')})"
        else:
            label = d.strftime("%A, %b %-d")
            short_label = d.strftime("%a %b %-d")

        days_output.append(
            {
                "date": d.isoformat(),
                "label": label,
                "short_label": short_label,
                "game_count": len(games_list),
                "games": games_list,
            }
        )

    payload: Dict[str, Any] = {
        "generated_at": datetime.now(EASTERN_TZ).strftime("%b %-d, %Y · %-I:%M %p ET"),
        "cached_at_epoch": now,
        "days_ahead": days_ahead,
        "total_games": total_games,
        "stats_source": stats_source,
        "model_summary": "6-state Markov simulator + contextual Ridge weight regression (2025–26 + 2026–27 trained)",
        "season_eval": fitted.season_eval,
        "days": days_output,
    }

    with _CACHE_LOCK:
        _MEMORY_CACHE[days_ahead] = (now, payload)
        try:
            CACHE_FILE.write_text(json.dumps(payload))
        except Exception:
            pass

    return payload
