"""Loaders converting saved JSON/CSV files into TeamStats and LeagueAverages."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd

from basketball_sim.data.paths import TEAMS_JSON
from basketball_sim.models import LeagueAverages, TeamStats


def load_nba_data(
    path: Path = TEAMS_JSON,
) -> Tuple[Dict[str, TeamStats], Dict[str, Dict[str, Any]], LeagueAverages]:
    raw = json.loads(path.read_text())
    lg = raw["league_averages"]
    league = LeagueAverages(
        orb_pct=lg["orb_pct"],
        transition_to_pct=lg["transition_to_pct"],
        two_pt_pct=lg["two_pt_pct"],
        three_pt_pct=lg["three_pt_pct"],
        two_pt_foul_rate=lg.get("two_pt_foul_rate", 0.165),
        three_pt_foul_rate=lg.get("three_pt_foul_rate", 0.018),
    )

    teams: Dict[str, TeamStats] = {}
    meta: Dict[str, Dict[str, Any]] = {}
    for name, row in raw["teams"].items():
        teams[name] = TeamStats(
            name=name,
            two_pt_rate=row["two_pt_rate"],
            two_pt_pct=row["two_pt_pct"],
            three_pt_pct=row["three_pt_pct"],
            opp_two_pt_pct=row["opp_two_pt_pct"],
            opp_three_pt_pct=row["opp_three_pt_pct"],
            orb_pct=row["orb_pct"],
            drb_pct=row["drb_pct"],
            transition_to_pct=row["transition_to_pct"],
            transition_steal_pct=row["transition_steal_pct"],
            pace=row["pace"],
            two_pt_foul_rate=row.get("two_pt_foul_rate", 0.0),
            three_pt_foul_rate=row.get("three_pt_foul_rate", 0.0),
            opp_two_pt_foul_rate=row.get("opp_two_pt_foul_rate"),
            opp_three_pt_foul_rate=row.get("opp_three_pt_foul_rate"),
            ft_pct=row.get("ft_pct", 0.78),
        )
        meta[name] = row

    return teams, meta, league


def resolve_team(query: str, teams: Dict[str, TeamStats]) -> TeamStats:
    q = query.strip().lower()
    if query in teams:
        return teams[query]
    matches = [t for name, t in teams.items() if q in name.lower()]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise ValueError(f"No team matching '{query}'. Available: {', '.join(sorted(teams))}")
    raise ValueError(f"Ambiguous team '{query}': {[m.name for m in matches]}")


def row_to_team_stats(row: pd.Series, prefix: str) -> TeamStats:
    """Convert a matchup row's `a_*` or `b_*` pre-game columns into TeamStats."""
    return TeamStats(
        name=str(row[f"team_{prefix}_name"]),
        two_pt_rate=float(row[f"{prefix}_two_pt_rate"]),
        two_pt_pct=float(row[f"{prefix}_two_pt_pct"]),
        three_pt_pct=float(row[f"{prefix}_three_pt_pct"]),
        opp_two_pt_pct=float(row[f"{prefix}_opp_two_pt_pct"]),
        opp_three_pt_pct=float(row[f"{prefix}_opp_three_pt_pct"]),
        orb_pct=float(row[f"{prefix}_orb_pct"]),
        drb_pct=float(row[f"{prefix}_drb_pct"]),
        transition_to_pct=float(row[f"{prefix}_tov_pct"]),
        transition_steal_pct=float(row[f"{prefix}_opp_tov_pct"]),
        pace=float(row[f"{prefix}_pace"]),
        two_pt_foul_rate=float(row[f"{prefix}_two_pt_foul_rate"]),
        three_pt_foul_rate=float(row[f"{prefix}_three_pt_foul_rate"]),
        opp_two_pt_foul_rate=float(row[f"{prefix}_opp_two_pt_foul_rate"]),
        opp_three_pt_foul_rate=float(row[f"{prefix}_opp_three_pt_foul_rate"]),
        ft_pct=float(row[f"{prefix}_ft_pct"]),
    )


def row_to_league_averages(row: pd.Series) -> LeagueAverages:
    return LeagueAverages(
        orb_pct=float(row["lg_orb_pct"]),
        transition_to_pct=float(row["lg_tov_pct"]),
        two_pt_pct=float(row["lg_two_pt_pct"]),
        three_pt_pct=float(row["lg_three_pt_pct"]),
        two_pt_foul_rate=float(row["lg_two_pt_foul_rate"]),
        three_pt_foul_rate=float(row["lg_three_pt_foul_rate"]),
    )
