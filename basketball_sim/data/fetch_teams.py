"""Fetch NBA team season stats from Basketball-Reference and save to JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

from bs4 import BeautifulSoup, Comment
import requests

from basketball_sim.blending import split_foul_rates
from basketball_sim.data.paths import CURRENT_SEASON_END_YEAR, CURRENT_TEAMS_JSON, TEAMS_JSON

URL = "https://www.basketball-reference.com/leagues/NBA_2026.html"


def season_label_from_end_year(season_end_year: int) -> str:
    return f"{season_end_year - 1}-{str(season_end_year)[-2:]}"


def _extract_table(soup: BeautifulSoup, table_id: str) -> Dict[str, Dict[str, str]]:
    table = soup.find("table", id=table_id)
    if table is None:
        for comment in soup.find_all(string=lambda text: isinstance(text, Comment)):
            if table_id in comment:
                parsed = BeautifulSoup(comment, "html.parser").find("table", id=table_id)
                if parsed is not None:
                    table = parsed
                    break
    if table is None:
        raise ValueError(f"Could not find table '{table_id}' on {URL}")

    rows: Dict[str, Dict[str, str]] = {}
    for tr in table.select("tbody tr, tfoot tr"):
        if "thead" in (tr.get("class") or []):
            continue
        row = {
            cell.get("data-stat"): cell.get_text(strip=True)
            for cell in tr.select("th, td")
            if cell.get("data-stat")
        }
        team_name = row.get("team", "").rstrip("*")
        if team_name:
            rows[team_name] = row
    return rows


def fetch_and_save(
    output_path: Path = TEAMS_JSON,
    season_end_year: int = 2026,
) -> Dict[str, Any]:
    url = f"https://www.basketball-reference.com/leagues/NBA_{season_end_year}.html"
    resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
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

    league_averages = {
        "two_pt_pct": float(lg_pg["fg2_pct"]),
        "three_pt_pct": float(lg_pg["fg3_pct"]),
        "orb_pct": float(lg_adv["orb_pct"]) / 100.0,
        "transition_to_pct": float(lg_adv["tov_pct"]) / 100.0,
        "two_pt_foul_rate": round(lg_f2, 4),
        "three_pt_foul_rate": round(lg_f3, 4),
    }

    teams: Dict[str, Dict[str, Any]] = {}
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
        teams[name] = {
            "name": name,
            "wins": int(adv["wins"]),
            "losses": int(adv["losses"]),
            "off_rtg": float(adv["off_rtg"]),
            "def_rtg": float(adv["def_rtg"]),
            "net_rtg": float(adv["net_rtg"]),
            "two_pt_rate": round(two_pt_rate, 4),
            "two_pt_pct": float(pg["fg2_pct"]),
            "three_pt_pct": float(pg["fg3_pct"]),
            "opp_two_pt_pct": float(opp["opp_fg2_pct"]),
            "opp_three_pt_pct": float(opp["opp_fg3_pct"]),
            "orb_pct": round(float(adv["orb_pct"]) / 100.0, 4),
            "drb_pct": round(float(adv["drb_pct"]) / 100.0, 4),
            "transition_to_pct": round(float(adv["tov_pct"]) / 100.0, 4),
            "transition_steal_pct": round(float(adv["opp_tov_pct"]) / 100.0, 4),
            "pace": float(adv["pace"]),
            "two_pt_foul_rate": round(f2, 4),
            "three_pt_foul_rate": round(f3, 4),
            "opp_two_pt_foul_rate": round(opp_f2, 4),
            "opp_three_pt_foul_rate": round(opp_f3, 4),
            "ft_pct": float(pg["ft_pct"]),
        }

    payload = {
        "season": season_label_from_end_year(season_end_year),
        "source": url,
        "league_averages": league_averages,
        "teams": dict(sorted(teams.items())),
    }
    output_path.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch NBA team season stats from Basketball-Reference.")
    parser.add_argument("--season-end-year", type=int, default=CURRENT_SEASON_END_YEAR)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    out = args.output or (CURRENT_TEAMS_JSON if args.season_end_year == CURRENT_SEASON_END_YEAR else TEAMS_JSON)
    data = fetch_and_save(output_path=out, season_end_year=args.season_end_year)
    print(f"Saved {len(data['teams'])} teams ({data['season']}) to {out}")
