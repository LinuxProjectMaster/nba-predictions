"""Canonical file paths in the workspace root."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
TEAMS_JSON = PROJECT_ROOT / "nba_2025_26_teams.json"
GAMES_CSV = PROJECT_ROOT / "nba_2025_26_team_games.csv"
STARTERS_CSV = PROJECT_ROOT / "nba_2025_26_starters.csv"
MATCHUPS_PREGAME_CSV = PROJECT_ROOT / "nba_2025_26_matchups_pregame.csv"

CURRENT_SEASON = "2026-27"
CURRENT_SEASON_END_YEAR = 2027
CURRENT_TEAMS_JSON = PROJECT_ROOT / "nba_2026_27_teams.json"
CURRENT_GAMES_CSV = PROJECT_ROOT / "nba_2026_27_team_games.csv"
CURRENT_STARTERS_CSV = PROJECT_ROOT / "nba_2026_27_starters.csv"
CURRENT_MATCHUPS_PREGAME_CSV = PROJECT_ROOT / "nba_2026_27_matchups_pregame.csv"
