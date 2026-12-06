"""6-state Markov chain basketball simulation and hybrid prediction package."""

from basketball_sim.blending import (
    clamp_prob,
    effective_foul_probs,
    effective_shot_probs,
    log5,
    split_foul_rates,
)
from basketball_sim.models import GameResult, LeagueAverages, State, TeamStats
from basketball_sim.simulator import (
    build_transition_matrix,
    expected_points_per_possession,
    format_matrix,
    simulate_game,
    simulate_series,
)

__all__ = [
    "GameResult",
    "LeagueAverages",
    "State",
    "TeamStats",
    "build_transition_matrix",
    "clamp_prob",
    "effective_foul_probs",
    "effective_shot_probs",
    "expected_points_per_possession",
    "format_matrix",
    "log5",
    "simulate_game",
    "simulate_series",
    "split_foul_rates",
]
