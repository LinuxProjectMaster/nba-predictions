"""Core data models and Markov chain states."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class State(str, Enum):
    ON_SIDE_1 = "ON_SIDE_1"
    FREE_THROWS_1 = "FREE_THROWS_1"
    TRANSITION_1_TO_2 = "TRANSITION_1_TO_2"
    ON_SIDE_2 = "ON_SIDE_2"
    FREE_THROWS_2 = "FREE_THROWS_2"
    TRANSITION_2_TO_1 = "TRANSITION_2_TO_1"


@dataclass(frozen=True)
class LeagueAverages:
    orb_pct: float = 0.25
    transition_to_pct: float = 0.08
    two_pt_pct: float = 0.54
    three_pt_pct: float = 0.36
    two_pt_foul_rate: float = 0.165
    three_pt_foul_rate: float = 0.018


@dataclass(frozen=True)
class TeamStats:
    name: str
    two_pt_rate: float           # Share of FGA that are 2-pointers (3pt share = 1 - two_pt_rate)
    two_pt_pct: float            # Normal 2P%
    three_pt_pct: float          # Normal 3P%
    orb_pct: float               # Offensive rebound % when this team misses
    drb_pct: float               # Defensive rebound % when opponent misses
    transition_to_pct: float     # Turnover rate while advancing across half-court
    transition_steal_pct: float  # Steal/TO rate forced when opponent advances
    pace: float = 100.0          # Average possessions per game
    opp_two_pt_pct: float | None = None
    opp_three_pt_pct: float | None = None
    two_pt_foul_rate: float = 0.0        # Chance of getting fouled on a 2pt shot
    three_pt_foul_rate: float = 0.0      # Chance of getting fouled on a 3pt shot
    opp_two_pt_foul_rate: float | None = None
    opp_three_pt_foul_rate: float | None = None
    fouled_two_pt_pct: float = 0.25      # Make % when fouled on a 2pt shot
    fouled_three_pt_pct: float = 0.10    # Make % when fouled on a 3pt shot
    ft_pct: float = 0.78                 # Free throw %


@dataclass(frozen=True)
class GameResult:
    score_a: int
    score_b: int
    possessions_a: int
    possessions_b: int
    overtimes: int
