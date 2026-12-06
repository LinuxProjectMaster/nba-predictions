"""Live projected/confirmed starting lineups (RotoWire) and injury reports (ESPN)."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple
import unicodedata

from bs4 import BeautifulSoup
import pandas as pd
import requests

from basketball_sim.data.paths import CURRENT_STARTERS_CSV, STARTERS_CSV

ROTOWIRE_LINEUPS_URL = "https://www.rotowire.com/basketball/nba-lineups.php"
ESPN_INJURIES_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"
REQUEST_HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}

# Map ESPN and RotoWire abbreviations to Basketball-Reference team codes.
ABBR_TO_BBREF: Dict[str, str] = {
    "BKN": "BRK",
    "CHA": "CHO",
    "GS": "GSW",
    "NO": "NOP",
    "NY": "NYK",
    "PHX": "PHO",
    "SA": "SAS",
    "UTAH": "UTA",
    "WSH": "WAS",
}

BBREF_TO_STD_ABBR: Dict[str, str] = {
    "BRK": "BKN",
    "CHO": "CHA",
    "PHO": "PHX",
}


def to_bbref_abbr(abbr: str) -> str:
    clean = abbr.strip().upper()
    return ABBR_TO_BBREF.get(clean, clean)


def _normalize_name(full_name: str) -> str:
    s = unicodedata.normalize("NFKD", full_name).encode("ascii", "ignore").decode("ascii").lower()
    s = re.sub(r"[^a-z0-9 ]", "", s).strip()
    return s


def _bbref_slug_candidates(full_name: str) -> List[str]:
    s = unicodedata.normalize("NFKD", full_name).encode("ascii", "ignore").decode("ascii").lower()
    s = re.sub(r"[^a-z ]", "", s).strip()
    parts = s.split()
    for suf in ("jr", "sr", "ii", "iii", "iv"):
        if len(parts) > 2 and parts[-1] == suf:
            parts = parts[:-1]
    if not parts:
        return []
    first = parts[0]
    last_joined = "".join(parts[1:]) if len(parts) > 1 else first
    last_final = parts[-1] if len(parts) > 1 else first
    cands = [last_joined[:5] + first[:2], last_final[:5] + first[:2]]
    return list(dict.fromkeys(cands))


@dataclass(frozen=True)
class TeamLineup:
    bbref_abbr: str
    status: str  # "Confirmed", "Expected", or "Last Game"
    player_names: List[str]
    player_ids: List[str]

    @property
    def starters_key(self) -> str:
        return "|".join(sorted(self.player_ids))


class PlayerIdResolver:
    """Resolve player full names to Basketball-Reference starter IDs from historical CSVs."""

    def __init__(self, starter_csv_paths: Iterable[Any] = (CURRENT_STARTERS_CSV, STARTERS_CSV)) -> None:
        self.team_prefix_ids: Dict[str, Dict[str, set[str]]] = {}
        self.global_prefix_ids: Dict[str, set[str]] = {}
        self.latest_team_by_id: Dict[str, str] = {}
        self.active_latest_ids: set[str] = set()

        dfs: List[pd.DataFrame] = []
        for idx, path in enumerate(starter_csv_paths):
            if path is not None and hasattr(path, "exists") and path.exists():
                df = pd.read_csv(path)
                dfs.append(df)
                if idx == 0 and not df.empty:
                    latest = df.sort_values(["team", "date"]).groupby("team", as_index=False).last()
                    for _, row in latest.iterrows():
                        self.active_latest_ids.update(str(row["starters"]).split("|"))

        for df in reversed(dfs):
            for _, row in df.sort_values(["date", "team"]).iterrows():
                team = str(row["team"])
                for pid in str(row["starters"]).split("|"):
                    m = re.match(r"^([a-z]+?)(\d+)$", pid)
                    if not m:
                        continue
                    pref = m.group(1)
                    self.team_prefix_ids.setdefault(team, {}).setdefault(pref, set()).add(pid)
                    self.global_prefix_ids.setdefault(pref, set()).add(pid)
                    self.latest_team_by_id[pid] = team

    def resolve(self, full_name: str, team_bbref: str) -> str:
        cands = _bbref_slug_candidates(full_name)
        team_map = self.team_prefix_ids.get(team_bbref, {})
        for cand in cands:
            hits = sorted(team_map.get(cand, ()))
            if len(hits) == 1:
                return hits[0]
            if len(hits) > 1:
                return hits[0]

        for cand in cands:
            hits = sorted(self.global_prefix_ids.get(cand, ()))
            if len(hits) == 1:
                return hits[0]
            if len(hits) > 1:
                # Prefer an ID not currently locked into another team's active starting five.
                non_active = [pid for pid in hits if pid not in self.active_latest_ids]
                if len(non_active) == 1:
                    return non_active[0]
                return hits[0]

        return f"name:{_normalize_name(full_name).replace(' ', '_')}"


def fetch_rotowire_lineups(
    resolver: Optional[PlayerIdResolver] = None,
    timeout: int = 10,
) -> Dict[Tuple[str, str], Dict[str, TeamLineup]]:
    """Fetch today's Confirmed/Expected lineups from RotoWire keyed by (away_bbref, home_bbref)."""
    if resolver is None:
        resolver = PlayerIdResolver()

    resp = requests.get(ROTOWIRE_LINEUPS_URL, headers=REQUEST_HEADERS, timeout=timeout)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")

    matchups: Dict[Tuple[str, str], Dict[str, TeamLineup]] = {}
    for card in soup.select(".lineup.is-nba"):
        abbr_els = card.select(".lineup__abbr")
        if len(abbr_els) < 2:
            continue
        away_abbr = to_bbref_abbr(abbr_els[0].get_text(strip=True))
        home_abbr = to_bbref_abbr(abbr_els[1].get_text(strip=True))

        side_data: Dict[str, TeamLineup] = {}
        for side_key, css_cls, team_abbr in (
            ("away", "is-visit", away_abbr),
            ("home", "is-home", home_abbr),
        ):
            status_el = card.select_one(f".lineup__list.{css_cls} .lineup__status")
            raw_status = status_el.get_text(strip=True) if status_el else ""
            status = "Confirmed" if "Confirmed" in raw_status else ("Expected" if "Expected" in raw_status else raw_status or "Expected")

            links = card.select(f".lineup__list.{css_cls} .lineup__player a")[:5]
            names = [str(a.get("title") or a.get_text(strip=True)).strip() for a in links]
            if len(names) == 5:
                pids = [resolver.resolve(nm, team_abbr) for nm in names]
                side_data[side_key] = TeamLineup(
                    bbref_abbr=team_abbr,
                    status=status,
                    player_names=names,
                    player_ids=pids,
                )

        if len(side_data) == 2:
            matchups[(away_abbr, home_abbr)] = side_data

    return matchups


def fetch_espn_injuries(timeout: int = 10) -> Dict[str, List[Dict[str, str]]]:
    """Fetch current NBA injuries from ESPN keyed by full team display name."""
    resp = requests.get(ESPN_INJURIES_URL, headers=REQUEST_HEADERS, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()

    by_team: Dict[str, List[Dict[str, str]]] = {}
    for team_entry in data.get("injuries", []):
        t_name = str(team_entry.get("displayName", "")).strip()
        if not t_name:
            continue
        items: List[Dict[str, str]] = []
        for inj in team_entry.get("injuries", []):
            athlete = inj.get("athlete") or {}
            p_name = str(athlete.get("displayName", "")).strip()
            status = str(inj.get("status", "")).strip()
            if p_name and status:
                items.append({"name": p_name, "status": status})
        if items:
            by_team[t_name] = items
    return by_team
