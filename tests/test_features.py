import csv
from collections import Counter
import unittest

import pandas as pd

from basketball_sim.data.loaders import load_nba_data, resolve_team
from basketball_sim.data.paths import GAMES_CSV, STARTERS_CSV
from basketball_sim.features.lineup import add_pregame_features, build_matchup_dataset, exponential_lineup_weights
from basketball_sim.simulator import simulate_series


class TestFeaturesAndData(unittest.TestCase):
    def test_load_real_nba_teams_and_simulate(self) -> None:
        teams, meta, league = load_nba_data()
        self.assertEqual(len(teams), 30)
        okc = resolve_team("Thunder", teams)
        bos = resolve_team("Celtics", teams)
        self.assertIn(okc.name, meta)
        summary = simulate_series(okc, bos, n_games=200, seed=9, league=league)
        self.assertGreater(summary["avg_score_a"], 80.0)
        self.assertGreater(summary["avg_score_b"], 80.0)

    def test_season_gamelogs_train_set_integrity(self) -> None:
        with GAMES_CSV.open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 2460)
        game_counts = Counter(r["game_id"] for r in rows)
        team_counts = Counter(r["team"] for r in rows)
        self.assertEqual(len(game_counts), 1230)
        self.assertTrue(all(c == 2 for c in game_counts.values()))
        self.assertEqual(len(team_counts), 30)
        self.assertTrue(all(c == 82 for c in team_counts.values()))

    def test_pregame_features_no_leakage_and_unclipped_games_played(self) -> None:
        raw_df = pd.read_csv(GAMES_CSV)
        df_pre_10 = add_pregame_features(raw_df, window=10, prior_weight=5.0)
        self.assertEqual(int(df_pre_10["pre_games_played"].max()), 81)

        mutated = raw_df.copy()
        mask = (mutated["team"] == "OKC") & (mutated["game_num"] == 25)
        mutated.loc[mask, "fg2"] = 0
        mutated.loc[mask, "fg3"] = 0
        df_mut = add_pregame_features(mutated, window=10, prior_weight=5.0)

        row_orig = df_pre_10[(df_pre_10["team"] == "OKC") & (df_pre_10["game_num"] == 25)].iloc[0]
        row_mut = df_mut[(df_mut["team"] == "OKC") & (df_mut["game_num"] == 25)].iloc[0]
        self.assertAlmostEqual(row_orig["pre_two_pt_pct"], row_mut["pre_two_pt_pct"])
        self.assertAlmostEqual(row_orig["pre_three_pt_pct"], row_mut["pre_three_pt_pct"])
        self.assertEqual(len(build_matchup_dataset(df_pre_10)), 1230)

    def test_starters_integrity_and_lineup_weighting(self) -> None:
        starters_df = pd.read_csv(STARTERS_CSV)
        self.assertEqual(len(starters_df), 2460)
        self.assertTrue((starters_df["starters"].str.split("|").str.len() == 5).all())
        self.assertEqual(exponential_lineup_weights(0.5), (0.03125, 0.0625, 0.125, 0.25, 0.5, 1.0))

        raw_df = pd.read_csv(GAMES_CSV)
        okc = raw_df[raw_df["team"] == "OKC"].head(3).copy()
        okc.loc[okc.index[0], "fg2"], okc.loc[okc.index[0], "fg2a"] = 45, 50
        okc.loc[okc.index[1], "fg2"], okc.loc[okc.index[1], "fg2a"] = 10, 50
        toy_starters = pd.DataFrame(
            {"team": ["OKC", "OKC", "OKC"], "date": okc["date"].tolist(), "starters": ["p1|p2|p3|p4|p5", "p1|p2|p3|p8|p9", "p1|p2|p3|p4|p5"]}
        )
        unweighted = add_pregame_features(okc, prior_weight=0.0, starters_df=toy_starters, lineup_weights=None)
        weighted = add_pregame_features(
            okc, prior_weight=0.0, starters_df=toy_starters, lineup_weights=exponential_lineup_weights(0.5)
        )
        self.assertAlmostEqual(float(unweighted.iloc[2]["pre_two_pt_pct"]), 0.55, places=6)
        self.assertGreater(float(weighted.iloc[2]["pre_two_pt_pct"]), 0.70)
