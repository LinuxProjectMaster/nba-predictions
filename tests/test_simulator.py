import random
import unittest

from basketball_sim.blending import effective_shot_probs, log5, split_foul_rates
from basketball_sim.models import LeagueAverages, State, TeamStats
from basketball_sim.simulator import (
    build_transition_matrix,
    expected_points_per_possession,
    simulate_game,
    simulate_series,
)


def make_avg_team(name: str = "Avg") -> TeamStats:
    return TeamStats(
        name=name,
        two_pt_rate=0.60,
        two_pt_pct=0.52,
        three_pt_pct=0.36,
        orb_pct=0.25,
        drb_pct=0.75,
        transition_to_pct=0.08,
        transition_steal_pct=0.08,
        pace=100.0,
    )


class TestSimulator(unittest.TestCase):
    def test_matrix_rows_sum_to_one(self) -> None:
        a = make_avg_team("A")
        b = TeamStats(
            name="B", two_pt_rate=0.50, two_pt_pct=0.55, three_pt_pct=0.39,
            orb_pct=0.30, drb_pct=0.72, transition_to_pct=0.10, transition_steal_pct=0.06, pace=96.0,
        )
        for from_state, row in build_transition_matrix(a, b).items():
            self.assertAlmostEqual(sum(row.values()), 1.0, places=9, msg=from_state)
            for p in row.values():
                self.assertGreaterEqual(p, 0.0)
                self.assertLessEqual(p, 1.0)

    def test_log5_rebounding_and_bounds(self) -> None:
        self.assertAlmostEqual(log5(0.25, 1.0 - 0.75, 0.25), 0.25, places=6)
        self.assertGreater(log5(0.35, 1.0 - 0.70, 0.25), 0.35)
        self.assertEqual(log5(0.0, 0.25, 0.25), 0.0)
        self.assertEqual(log5(1.0, 0.25, 0.25), 1.0)

    def test_possession_counts_and_no_ties(self) -> None:
        a, b = make_avg_team("A"), make_avg_team("B")
        rng = random.Random(7)
        for _ in range(50):
            res = simulate_game(a, b, LeagueAverages(), rng=rng, overtime_possessions=10)
            self.assertNotEqual(res.score_a, res.score_b)
            expected_min = 100 + 10 * res.overtimes
            self.assertGreaterEqual(res.possessions_a, expected_min)
            self.assertGreaterEqual(res.possessions_b, expected_min)
            self.assertLessEqual(abs(res.possessions_a - res.possessions_b), 1)

    def test_identical_teams_near_fifty_percent(self) -> None:
        summary = simulate_series(make_avg_team("A"), make_avg_team("B"), n_games=3000, seed=123)
        self.assertAlmostEqual(summary["win_prob_a"], 0.5, delta=0.03)
        self.assertAlmostEqual(summary["avg_score_a"], summary["avg_score_b"], delta=1.5)

    def test_better_shooting_increases_win_prob(self) -> None:
        a_weak = make_avg_team("Weak")
        a_strong = TeamStats(**{**a_weak.__dict__, "name": "Strong", "two_pt_pct": 0.60, "three_pt_pct": 0.42})
        b = make_avg_team("B")
        s_weak = simulate_series(a_weak, b, n_games=1500, seed=1)
        s_strong = simulate_series(a_strong, b, n_games=1500, seed=1)
        self.assertGreater(s_strong["win_prob_a"], s_weak["win_prob_a"] + 0.15)

    def test_opponent_defense_reduces_shot_probs(self) -> None:
        lg = LeagueAverages(two_pt_pct=0.55, three_pt_pct=0.36)
        shooter = make_avg_team("Shooter")
        lockdown = TeamStats(**{**make_avg_team("Lockdown").__dict__, "opp_two_pt_pct": 0.49, "opp_three_pt_pct": 0.33})
        p2, p3 = effective_shot_probs(shooter, lockdown, lg)
        self.assertLess(p2, shooter.two_pt_pct)
        self.assertLess(p3, shooter.three_pt_pct)

    def test_fouled_shot_free_throws_and_epp(self) -> None:
        foul_team = TeamStats(
            name="Fouled", two_pt_rate=1.0, two_pt_pct=0.0, three_pt_pct=0.0,
            orb_pct=0.0, drb_pct=1.0, transition_to_pct=0.0, transition_steal_pct=0.0, pace=50.0,
            two_pt_foul_rate=1.0, three_pt_foul_rate=1.0, fouled_two_pt_pct=0.0, ft_pct=1.0,
        )
        matrix = build_transition_matrix(foul_team, make_avg_team("Opp"))
        self.assertAlmostEqual(matrix[State.ON_SIDE_1][State.FREE_THROWS_1], 1.0)
        self.assertAlmostEqual(matrix[State.FREE_THROWS_1][State.TRANSITION_1_TO_2], 1.0)

        a = TeamStats(**{**make_avg_team("A").__dict__, "two_pt_foul_rate": 0.165, "three_pt_foul_rate": 0.018, "ft_pct": 0.80})
        b = TeamStats(**{**make_avg_team("B").__dict__, "two_pt_foul_rate": 0.14, "three_pt_foul_rate": 0.015, "ft_pct": 0.75})
        epp_a = expected_points_per_possession(a, b)
        sim = simulate_series(a, b, n_games=3000, seed=99)
        self.assertAlmostEqual(sim["avg_score_a"], epp_a * 100.0, delta=1.5)

        f2, f3 = split_foul_rates(23.5, 89.1, 52.1 / 89.1)
        self.assertGreater(f2, f3)
