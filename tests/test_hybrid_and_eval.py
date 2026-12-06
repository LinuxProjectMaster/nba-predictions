import unittest

import pandas as pd

from basketball_sim.data.paths import GAMES_CSV, MATCHUPS_PREGAME_CSV, STARTERS_CSV
from basketball_sim.eval.lightgbm_bench import build_feature_table, walk_forward_lightgbm
from basketball_sim.features.context import add_contextual_columns
from basketball_sim.features.lineup import add_pregame_features, exponential_lineup_weights
from basketball_sim.hybrid.evaluate import run_hybrid_validation
from basketball_sim.hybrid.weight_regressor import WeightModel


class TestHybridAndEval(unittest.TestCase):
    def test_weight_regressor_outputs_multiplicative_weights(self) -> None:
        raw_df = pd.read_csv(GAMES_CSV)
        starters_df = pd.read_csv(STARTERS_CSV)
        df_pre = add_pregame_features(raw_df, starters_df=starters_df, lineup_weights=exponential_lineup_weights(0.8))
        df_ctx = add_contextual_columns(df_pre)
        train = df_ctx[df_ctx["pre_games_played"] >= 5]

        wm = WeightModel(ridge_alpha=150.0).fit(train)
        weights = wm.predict_weights(df_ctx.tail(20))
        for w_arr in weights.values():
            self.assertTrue(((w_arr >= 0.70) & (w_arr <= 1.35)).all())
        # Home court should produce a positive shooting weight boost (> 0 on unstandardized coefficient).
        self.assertGreater(wm.unstandardized_weight_effects("two_pt_pct")["is_home"], 0.0)

    def test_hybrid_validation_runs_cleanly(self) -> None:
        res = run_hybrid_validation(decay=0.80, min_games=20, retrain_every_dates=30, mc_games=0)
        self.assertEqual(res["n_games"], 921.0)
        self.assertGreater(res["hybrid_acc"], 0.65)

    def test_lightgbm_walk_forward_pipeline(self) -> None:
        matchups = pd.read_csv(MATCHUPS_PREGAME_CSV)
        df, markov_cols, full_cols = build_feature_table(matchups)
        self.assertEqual(len(markov_cols), 45)
        self.assertEqual(len(full_cols), 50)
        eval_df, _ = walk_forward_lightgbm(df, markov_cols, min_games=20, retrain_every_dates=30)
        self.assertEqual(len(eval_df), 921)
        self.assertTrue(((eval_df["lgbm_prob_a"] > 0.0) & (eval_df["lgbm_prob_a"] < 1.0)).all())
