"""Fetch NBA regular-season starting lineups for all 30 teams."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import time
from typing import Dict, List

from bs4 import BeautifulSoup
import requests

from basketball_sim.data.fetch_gamelogs import get_team_list, get_with_retry
from basketball_sim.data.paths import CURRENT_SEASON_END_YEAR, CURRENT_STARTERS_CSV, STARTERS_CSV

START_URL_TMPL = "https://www.basketball-reference.com/teams/{abbr}/{year}_start.html"


def _parse_starters_page(html: str, team_abbr: str) -> List[Dict[str, str]]:
    soup = BeautifulSoup(html, "html.parser")
    table = soup.find("table", id="starting_lineups_po0")
    if table is None:
        raise ValueError(f"Could not find starting_lineups_po0 for {team_abbr}")

    rows: List[Dict[str, str]] = []
    for tr in table.select("tbody tr"):
        if "thead" in (tr.get("class") or []):
            continue
        date_cell = tr.select_one('td[data-stat="date_game"]')
        starters_cell = tr.select_one('td[data-stat="game_starters"]')
        g_cell = tr.select_one('th[data-stat="g"], td[data-stat="g"]')
        if date_cell is None or starters_cell is None:
            continue
        date = date_cell.get_text(strip=True)
        if not date:
            continue

        links = starters_cell.select("a")
        player_ids = sorted(a["href"].split("/")[-1].removesuffix(".html") for a in links)
        player_names = [a.get_text(strip=True) for a in links]
        if not player_ids:
            # Future scheduled games in an in-progress season do not have starters yet.
            continue
        if len(player_ids) != 5:
            raise ValueError(f"Expected 5 starters for {team_abbr} on {date}, got {len(player_ids)}")
        rows.append(
            {
                "team": team_abbr,
                "date": date,
                "game_num": g_cell.get_text(strip=True) if g_cell else "",
                "starters": "|".join(player_ids),
                "starter_names": "|".join(player_names),
            }
        )
    return rows


def fetch_all_starters(
    output_csv: Path = STARTERS_CSV,
    delay_s: float = 3.2,
    season_end_year: int = 2026,
) -> List[Dict[str, str]]:
    all_rows: List[Dict[str, str]] = []
    with requests.Session() as session:
        for abbr, _ in get_team_list(session, season_end_year=season_end_year):
            time.sleep(delay_s)
            resp = get_with_retry(session, START_URL_TMPL.format(abbr=abbr, year=season_end_year))
            all_rows.extend(_parse_starters_page(resp.text, abbr))

    all_rows.sort(key=lambda r: (r["date"], r["team"]))
    with output_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["team", "date", "game_num", "starters", "starter_names"])
        writer.writeheader()
        writer.writerows(all_rows)
    return all_rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch NBA starting lineups from Basketball-Reference.")
    parser.add_argument("--season-end-year", type=int, default=CURRENT_SEASON_END_YEAR)
    parser.add_argument("--delay", type=float, default=3.2)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    out = args.output or (CURRENT_STARTERS_CSV if args.season_end_year == CURRENT_SEASON_END_YEAR else STARTERS_CSV)
    rows = fetch_all_starters(output_csv=out, delay_s=args.delay, season_end_year=args.season_end_year)
    print(f"Saved {len(rows)} starter rows to {out}")
