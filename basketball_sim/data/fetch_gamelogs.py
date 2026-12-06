"""Fetch NBA regular-season game logs for all 30 teams."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple

from bs4 import BeautifulSoup
import requests

from basketball_sim.data.fetch_teams import season_label_from_end_year
from basketball_sim.data.paths import CURRENT_GAMES_CSV, CURRENT_SEASON_END_YEAR, GAMES_CSV

SEASON_URL_TMPL = "https://www.basketball-reference.com/leagues/NBA_{year}.html"
GAMELOG_URL_TMPL = "https://www.basketball-reference.com/teams/{abbr}/{year}/gamelog/"
HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}


def get_with_retry(session: requests.Session, url: str, max_retries: int = 5) -> requests.Response:
    for attempt in range(max_retries):
        resp = session.get(url, headers=HEADERS, timeout=20)
        if resp.status_code == 429:
            wait_s = int(resp.headers.get("Retry-After", 15)) + attempt * 5
            time.sleep(wait_s)
            continue
        resp.raise_for_status()
        return resp
    raise RuntimeError(f"Failed to fetch {url} after {max_retries} retries")


def get_team_list(session: requests.Session, season_end_year: int = 2026) -> List[Tuple[str, str]]:
    resp = get_with_retry(session, SEASON_URL_TMPL.format(year=season_end_year))
    soup = BeautifulSoup(resp.text, "html.parser")
    table = soup.find("table", id="advanced-team")
    if table is None:
        raise ValueError("Could not find advanced-team table")
    teams: List[Tuple[str, str]] = []
    for tr in table.select("tbody tr"):
        link = tr.select_one('td[data-stat="team"] a')
        if link:
            teams.append((link["href"].split("/")[2], link.get_text(strip=True)))
    if len(teams) != 30:
        raise ValueError(f"Expected 30 teams, got {len(teams)}")
    return teams


def _parse_overtimes(raw_ot: str) -> int:
    s = raw_ot.strip().upper()
    if not s:
        return 0
    if s == "OT":
        return 1
    if s.endswith("OT") and s[:-2].isdigit():
        return int(s[:-2])
    raise ValueError(f"Unexpected overtimes value: '{raw_ot}'")


def _safe_div(num: float, den: float) -> float:
    return num / den if den > 0 else 0.0


def _parse_team_gamelog(
    html: str,
    team_abbr: str,
    abbr_to_name: Dict[str, str],
    season_label: str = "2025-26",
) -> List[Dict[str, Any]]:
    soup = BeautifulSoup(html, "html.parser")
    table = soup.find("table", id="team_game_log_reg")
    if table is None:
        raise ValueError(f"Could not find team_game_log_reg for {team_abbr}")

    rows: List[Dict[str, Any]] = []
    for tr in table.select("tbody tr"):
        if "thead" in (tr.get("class") or []):
            continue
        cells = {c.get("data-stat"): c.get_text(strip=True) for c in tr.select("th, td") if c.get("data-stat")}
        if not cells.get("date") or not cells.get("team_game_result"):
            continue

        date = cells["date"]
        opp_abbr = cells["opp_name_abbr"]
        loc = cells["game_location"]
        is_neutral = 1 if loc == "N" else 0
        is_home = 1 if loc == "" else 0
        if is_neutral:
            t1, t2 = sorted([team_abbr, opp_abbr])
            game_id = f"{date}_{t1}_{t2}"
        else:
            home_abbr = team_abbr if is_home else opp_abbr
            away_abbr = opp_abbr if is_home else team_abbr
            game_id = f"{date}_{home_abbr}_{away_abbr}"

        ot = _parse_overtimes(cells.get("overtimes", ""))
        pts, opp_pts = int(cells["team_game_score"]), int(cells["opp_team_game_score"])
        int_fields = [
            "fg", "fga", "fg2", "fg2a", "fg3", "fg3a", "ft", "fta",
            "orb", "drb", "trb", "ast", "stl", "blk", "tov", "pf",
            "opp_fg", "opp_fga", "opp_fg2", "opp_fg2a", "opp_fg3", "opp_fg3a",
            "opp_ft", "opp_fta", "opp_orb", "opp_drb", "opp_trb",
            "opp_ast", "opp_stl", "opp_blk", "opp_tov", "opp_pf",
        ]
        stats = {k: int(cells[k]) for k in int_fields}

        team_poss = stats["fga"] + 0.44 * stats["fta"] - stats["orb"] + stats["tov"]
        opp_poss = stats["opp_fga"] + 0.44 * stats["opp_fta"] - stats["opp_orb"] + stats["opp_tov"]
        possessions = 0.5 * (team_poss + opp_poss)
        pace = 48.0 * possessions / (48.0 + 5.0 * ot)

        rows.append(
            {
                "season": season_label,
                "game_id": game_id,
                "date": date,
                "team": team_abbr,
                "team_name": abbr_to_name[team_abbr],
                "game_num": int(cells["team_game_num_season"]),
                "opp": opp_abbr,
                "opp_name": abbr_to_name.get(opp_abbr, opp_abbr),
                "is_home": is_home,
                "is_neutral": is_neutral,
                "overtimes": ot,
                "win": 1 if cells["team_game_result"] == "W" else 0,
                "pts": pts,
                "opp_pts": opp_pts,
                "margin": pts - opp_pts,
                "two_pt_rate": round(_safe_div(stats["fg2a"], stats["fga"]), 4),
                "two_pt_pct": round(_safe_div(stats["fg2"], stats["fg2a"]), 4),
                "three_pt_pct": round(_safe_div(stats["fg3"], stats["fg3a"]), 4),
                "opp_two_pt_pct": round(_safe_div(stats["opp_fg2"], stats["opp_fg2a"]), 4),
                "opp_three_pt_pct": round(_safe_div(stats["opp_fg3"], stats["opp_fg3a"]), 4),
                "orb_pct": round(_safe_div(stats["orb"], stats["orb"] + stats["opp_drb"]), 4),
                "drb_pct": round(_safe_div(stats["drb"], stats["drb"] + stats["opp_orb"]), 4),
                "tov_pct": round(_safe_div(stats["tov"], stats["fga"] + 0.44 * stats["fta"] + stats["tov"]), 4),
                "opp_tov_pct": round(
                    _safe_div(stats["opp_tov"], stats["opp_fga"] + 0.44 * stats["opp_fta"] + stats["opp_tov"]), 4
                ),
                "possessions": round(possessions, 2),
                "pace": round(pace, 2),
                **stats,
            }
        )
    return rows


def build_season_dataset(
    output_csv: Path = GAMES_CSV,
    delay_s: float = 3.2,
    season_end_year: int = 2026,
) -> List[Dict[str, Any]]:
    season_label = season_label_from_end_year(season_end_year)
    all_rows: List[Dict[str, Any]] = []
    with requests.Session() as session:
        teams = get_team_list(session, season_end_year=season_end_year)
        abbr_to_name = dict(teams)
        for abbr, _ in teams:
            time.sleep(delay_s)
            resp = get_with_retry(session, GAMELOG_URL_TMPL.format(abbr=abbr, year=season_end_year))
            all_rows.extend(_parse_team_gamelog(resp.text, abbr, abbr_to_name, season_label=season_label))

    all_rows.sort(key=lambda r: (r["date"], r["game_id"], -r["is_home"], r["team"]))
    with output_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    return all_rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch NBA team game logs from Basketball-Reference.")
    parser.add_argument("--season-end-year", type=int, default=CURRENT_SEASON_END_YEAR)
    parser.add_argument("--delay", type=float, default=3.2)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    out = args.output or (CURRENT_GAMES_CSV if args.season_end_year == CURRENT_SEASON_END_YEAR else GAMES_CSV)
    rows = build_season_dataset(output_csv=out, delay_s=args.delay, season_end_year=args.season_end_year)
    print(f"Saved {len(rows)} team-game rows ({len(rows)//2} games) to {out}")
