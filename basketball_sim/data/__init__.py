"""Data paths, scrapers, and loaders for 2025-26 NBA datasets."""

from basketball_sim.data.loaders import (
    load_nba_data,
    resolve_team,
    row_to_league_averages,
    row_to_team_stats,
)
from basketball_sim.data.paths import (
    GAMES_CSV,
    MATCHUPS_PREGAME_CSV,
    PROJECT_ROOT,
    STARTERS_CSV,
    TEAMS_JSON,
)

__all__ = [
    "GAMES_CSV",
    "MATCHUPS_PREGAME_CSV",
    "PROJECT_ROOT",
    "STARTERS_CSV",
    "TEAMS_JSON",
    "load_nba_data",
    "resolve_team",
    "row_to_league_averages",
    "row_to_team_stats",
]
