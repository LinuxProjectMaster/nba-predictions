"""6-state Markov chain transition matrix, analytical EPP, and Monte Carlo simulator."""

from __future__ import annotations

import random
from typing import Dict, Tuple

from basketball_sim.blending import effective_foul_probs, effective_shot_probs, log5
from basketball_sim.models import GameResult, LeagueAverages, State, TeamStats


def expected_points_per_possession(
    offense: TeamStats,
    defense: TeamStats,
    league: LeagueAverages = LeagueAverages(),
) -> float:
    """Closed-form expected points per possession in the 6-state chain."""
    p_2, p_3 = effective_shot_probs(offense, defense, league)
    f_2, f_3 = effective_foul_probs(offense, defense, league)
    r_2 = offense.two_pt_rate
    r_3 = 1.0 - r_2
    ft = offense.ft_pct

    e_2 = f_2 * (
        offense.fouled_two_pt_pct * (2.0 + ft) + (1.0 - offense.fouled_two_pt_pct) * (2.0 * ft)
    ) + (1.0 - f_2) * p_2 * 2.0
    e_3 = f_3 * (
        offense.fouled_three_pt_pct * (3.0 + ft) + (1.0 - offense.fouled_three_pt_pct) * (3.0 * ft)
    ) + (1.0 - f_3) * p_3 * 3.0
    e_visit = r_2 * e_2 + r_3 * e_3

    p_orb = log5(offense.orb_pct, 1.0 - defense.drb_pct, league.orb_pct)
    p_to = log5(offense.transition_to_pct, defense.transition_steal_pct, league.transition_to_pct)
    p_stay = (r_2 * (1.0 - f_2) * (1.0 - p_2) + r_3 * (1.0 - f_3) * (1.0 - p_3)) * p_orb

    return (1.0 - p_to) * (e_visit / max(1e-9, 1.0 - p_stay))


def _offense_row_probs(
    shooter: TeamStats,
    defender: TeamStats,
    league: LeagueAverages,
) -> Tuple[float, float, float]:
    """Return (p_stay_orb, p_to_ft, p_end_normal) from ON_SIDE_1 or ON_SIDE_2."""
    p_2, p_3 = effective_shot_probs(shooter, defender, league)
    f_2, f_3 = effective_foul_probs(shooter, defender, league)
    p_orb = log5(shooter.orb_pct, 1.0 - defender.drb_pct, league.orb_pct)

    r_2 = shooter.two_pt_rate
    r_3 = 1.0 - r_2
    p_to_ft = r_2 * f_2 + r_3 * f_3
    p_stay_orb = (r_2 * (1.0 - f_2) * (1.0 - p_2) + r_3 * (1.0 - f_3) * (1.0 - p_3)) * p_orb
    p_end_normal = 1.0 - p_to_ft - p_stay_orb
    return p_stay_orb, p_to_ft, p_end_normal


def build_transition_matrix(
    team_a: TeamStats,
    team_b: TeamStats,
    league: LeagueAverages = LeagueAverages(),
) -> Dict[State, Dict[State, float]]:
    """Build the 6x6 Markov transition probability matrix for Team A vs Team B."""
    p_stay_1, p_ft_1, p_end_1 = _offense_row_probs(team_a, team_b, league)
    p_stay_2, p_ft_2, p_end_2 = _offense_row_probs(team_b, team_a, league)
    p_to_b = log5(team_b.transition_to_pct, team_a.transition_steal_pct, league.transition_to_pct)
    p_to_a = log5(team_a.transition_to_pct, team_b.transition_steal_pct, league.transition_to_pct)

    zero_row = {s: 0.0 for s in State}
    return {
        State.ON_SIDE_1: {
            **zero_row,
            State.ON_SIDE_1: p_stay_1,
            State.FREE_THROWS_1: p_ft_1,
            State.TRANSITION_1_TO_2: p_end_1,
        },
        State.FREE_THROWS_1: {**zero_row, State.TRANSITION_1_TO_2: 1.0},
        State.TRANSITION_1_TO_2: {
            **zero_row,
            State.ON_SIDE_1: p_to_b,
            State.ON_SIDE_2: 1.0 - p_to_b,
        },
        State.ON_SIDE_2: {
            **zero_row,
            State.ON_SIDE_2: p_stay_2,
            State.FREE_THROWS_2: p_ft_2,
            State.TRANSITION_2_TO_1: p_end_2,
        },
        State.FREE_THROWS_2: {**zero_row, State.TRANSITION_2_TO_1: 1.0},
        State.TRANSITION_2_TO_1: {
            **zero_row,
            State.ON_SIDE_1: 1.0 - p_to_a,
            State.ON_SIDE_2: p_to_a,
        },
    }


def _step_offense(
    shooter: TeamStats,
    defender: TeamStats,
    same_side: State,
    ft_state: State,
    next_transition: State,
    league: LeagueAverages,
    rng: random.Random,
) -> Tuple[int, State, bool, int]:
    """Resolve one shooting turn on Side 1 or Side 2."""
    p_2, p_3 = effective_shot_probs(shooter, defender, league)
    f_2, f_3 = effective_foul_probs(shooter, defender, league)

    is_two = rng.random() < shooter.two_pt_rate
    shot_pts = 2 if is_two else 3
    foul_prob = f_2 if is_two else f_3

    if rng.random() < foul_prob:
        fouled_make_prob = shooter.fouled_two_pt_pct if is_two else shooter.fouled_three_pt_pct
        if rng.random() < fouled_make_prob:
            return shot_pts, ft_state, False, 1
        return 0, ft_state, False, shot_pts

    make_prob = p_2 if is_two else p_3
    if rng.random() < make_prob:
        return shot_pts, next_transition, True, 0

    orb_prob = log5(shooter.orb_pct, 1.0 - defender.drb_pct, league.orb_pct)
    if rng.random() < orb_prob:
        return 0, same_side, False, 0

    return 0, next_transition, True, 0


def simulate_game(
    team_a: TeamStats,
    team_b: TeamStats,
    league: LeagueAverages = LeagueAverages(),
    rng: random.Random | None = None,
    overtime_possessions: int = 10,
) -> GameResult:
    """Simulate one full game using average possessions per team."""
    rng = rng or random.Random()
    target_possessions = max(1, round((team_a.pace + team_b.pace) / 2.0))

    p_to_a = log5(team_a.transition_to_pct, team_b.transition_steal_pct, league.transition_to_pct)
    p_to_b = log5(team_b.transition_to_pct, team_a.transition_steal_pct, league.transition_to_pct)

    score_a = 0
    score_b = 0
    poss_a = 0
    poss_b = 0
    pending_fts = 0
    state = State.ON_SIDE_1 if rng.random() < 0.5 else State.ON_SIDE_2

    def run_until(goal_a: int, goal_b: int) -> None:
        nonlocal score_a, score_b, poss_a, poss_b, state, pending_fts
        while poss_a < goal_a or poss_b < goal_b:
            if state == State.ON_SIDE_1:
                pts, state, ended, pending_fts = _step_offense(
                    team_a, team_b, State.ON_SIDE_1, State.FREE_THROWS_1, State.TRANSITION_1_TO_2, league, rng
                )
                score_a += pts
                if ended:
                    poss_a += 1
            elif state == State.FREE_THROWS_1:
                score_a += sum(1 for _ in range(pending_fts) if rng.random() < team_a.ft_pct)
                pending_fts = 0
                poss_a += 1
                state = State.TRANSITION_1_TO_2
            elif state == State.TRANSITION_1_TO_2:
                if rng.random() < p_to_b:
                    poss_b += 1
                    state = State.ON_SIDE_1
                else:
                    state = State.ON_SIDE_2
            elif state == State.ON_SIDE_2:
                pts, state, ended, pending_fts = _step_offense(
                    team_b, team_a, State.ON_SIDE_2, State.FREE_THROWS_2, State.TRANSITION_2_TO_1, league, rng
                )
                score_b += pts
                if ended:
                    poss_b += 1
            elif state == State.FREE_THROWS_2:
                score_b += sum(1 for _ in range(pending_fts) if rng.random() < team_b.ft_pct)
                pending_fts = 0
                poss_b += 1
                state = State.TRANSITION_2_TO_1
            else:
                if rng.random() < p_to_a:
                    poss_a += 1
                    state = State.ON_SIDE_2
                else:
                    state = State.ON_SIDE_1

    run_until(target_possessions, target_possessions)
    overtimes = 0
    while score_a == score_b:
        overtimes += 1
        goal = max(poss_a, poss_b) + overtime_possessions
        run_until(goal, goal)

    return GameResult(score_a=score_a, score_b=score_b, possessions_a=poss_a, possessions_b=poss_b, overtimes=overtimes)


def simulate_series(
    team_a: TeamStats,
    team_b: TeamStats,
    n_games: int = 5000,
    seed: int = 42,
    league: LeagueAverages = LeagueAverages(),
) -> Dict[str, float]:
    """Run Monte Carlo simulations and summarize win probabilities and scores."""
    rng = random.Random(seed)
    wins_a = 0
    total_a = 0
    total_b = 0
    ot_games = 0

    for _ in range(n_games):
        res = simulate_game(team_a, team_b, league=league, rng=rng)
        if res.score_a > res.score_b:
            wins_a += 1
        total_a += res.score_a
        total_b += res.score_b
        if res.overtimes > 0:
            ot_games += 1

    return {
        "games": float(n_games),
        "win_prob_a": wins_a / n_games,
        "win_prob_b": 1.0 - (wins_a / n_games),
        "avg_score_a": total_a / n_games,
        "avg_score_b": total_b / n_games,
        "avg_margin_a": (total_a - total_b) / n_games,
        "ot_rate": ot_games / n_games,
    }


def format_matrix(matrix: Dict[State, Dict[State, float]]) -> str:
    states = list(State)
    header = f"{'From \\ To':<19}" + "".join(f"{s.value:>19}" for s in states)
    lines = [header, "-" * len(header)]
    for row_state in states:
        row_str = f"{row_state.value:<19}" + "".join(
            f"{matrix[row_state][col_state]:>18.1%} " for col_state in states
        )
        lines.append(row_str)
    return "\n".join(lines)
