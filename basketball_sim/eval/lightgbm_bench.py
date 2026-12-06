"""Walk-forward LightGBM benchmark vs 6-state Markov simulator."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from lightgbm import LGBMClassifier
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from basketball_sim.data.loaders import row_to_league_averages, row_to_team_stats
from basketball_sim.data.paths import MATCHUPS_PREGAME_CSV
from basketball_sim.simulator import expected_points_per_possession

MARKOV_STAT_NAMES = [
    "two_pt_rate", "two_pt_pct", "three_pt_pct", "opp_two_pt_pct", "opp_three_pt_pct",
    "orb_pct", "drb_pct", "tov_pct", "opp_tov_pct", "pace",
    "ft_pct", "two_pt_foul_rate", "three_pt_foul_rate", "opp_two_pt_foul_rate", "opp_three_pt_foul_rate",
]


def build_feature_table(matchups: pd.DataFrame) -> Tuple[pd.DataFrame, List[str], List[str]]:
    df = matchups.sort_values(["date", "game_id"]).reset_index(drop=True).copy()
    markov_cols: List[str] = []
    for stat in MARKOV_STAT_NAMES:
        a_col, b_col, d_col = f"a_{stat}", f"b_{stat}", f"diff_{stat}"
        df[d_col] = df[a_col] - df[b_col]
        markov_cols.extend([a_col, b_col, d_col])
    df["diff_win_pct"] = df["a_win_pct"] - df["b_win_pct"]
    full_cols = markov_cols + ["a_win_pct", "b_win_pct", "diff_win_pct", "team_a_is_home", "is_neutral"]
    return df, markov_cols, full_cols


def markov_predictions(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    picks = np.zeros(len(df), dtype=int)
    epp_diffs = np.zeros(len(df), dtype=float)
    for i, row in df.iterrows():
        ta, tb = row_to_team_stats(row, "a"), row_to_team_stats(row, "b")
        lg = row_to_league_averages(row)
        ea, eb = expected_points_per_possession(ta, tb, lg), expected_points_per_possession(tb, ta, lg)
        epp_diffs[i] = ea - eb
        picks[i] = int(row["team_a_is_home"]) if abs(ea - eb) < 1e-12 else int(ea > eb)
    return picks, epp_diffs


def walk_forward_lightgbm(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    min_games: int = 10,
    retrain_every_dates: int = 5,
    seed: int = 42,
) -> Tuple[pd.DataFrame, LGBMClassifier]:
    eval_mask = df["min_games_played"] >= min_games
    eval_dates = sorted(df.loc[eval_mask, "date"].unique())
    preds = np.full(len(df), np.nan, dtype=float)
    last_model: LGBMClassifier | None = None

    for start in range(0, len(eval_dates), retrain_every_dates):
        block = eval_dates[start : start + retrain_every_dates]
        train_idx = df["date"] < block[0]
        test_idx = eval_mask & df["date"].isin(block)
        model = LGBMClassifier(
            n_estimators=150, learning_rate=0.03, max_depth=3, num_leaves=7,
            min_child_samples=35, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_alpha=1.0, reg_lambda=5.0, random_state=seed, verbose=-1,
        )
        model.fit(df.loc[train_idx, list(feature_cols)], df.loc[train_idx, "team_a_won"].astype(int))
        preds[test_idx] = model.predict_proba(df.loc[test_idx, list(feature_cols)])[:, 1]
        last_model = model

    assert last_model is not None
    out = df.loc[eval_mask].copy()
    out["lgbm_prob_a"] = preds[eval_mask]
    out["lgbm_pick_a"] = (out["lgbm_prob_a"] > 0.5).astype(int)
    return out, last_model


def run_comparison(matchups_csv: Path = MATCHUPS_PREGAME_CSV, min_games: int = 10) -> Dict[str, float]:
    df, markov_cols, full_cols = build_feature_table(pd.read_csv(matchups_csv))
    df["markov_pick_a"], df["markov_epp_diff"] = markov_predictions(df)
    eval_mk, _ = walk_forward_lightgbm(df, markov_cols, min_games=min_games)
    eval_full, _ = walk_forward_lightgbm(df, full_cols, min_games=min_games)

    actuals = eval_mk["team_a_won"].to_numpy(dtype=int)
    mk_picks = eval_mk["markov_pick_a"].to_numpy(dtype=int)
    lgb_mk = eval_mk["lgbm_pick_a"].to_numpy(dtype=int)
    lgb_full = eval_full["lgbm_pick_a"].to_numpy(dtype=int)

    print(f"=== Walk-Forward Benchmark (>= {min_games}g, n={len(actuals)}) ===")
    print(f"  6-State Markov Sim         : {float((mk_picks == actuals).mean()):.2%}")
    print(
        f"  LightGBM (Markov features) : {float((lgb_mk == actuals).mean()):.2%} | "
        f"LogLoss {log_loss(actuals, eval_mk['lgbm_prob_a']):.4f} | AUC {roc_auc_score(actuals, eval_mk['lgbm_prob_a']):.4f}"
    )
    print(
        f"  LightGBM (+ win% & home)   : {float((lgb_full == actuals).mean()):.2%} | "
        f"LogLoss {log_loss(actuals, eval_full['lgbm_prob_a']):.4f} | AUC {roc_auc_score(actuals, eval_full['lgbm_prob_a']):.4f}"
    )
    return {
        "n_games": float(len(actuals)),
        "markov_acc": float((mk_picks == actuals).mean()),
        "lgbm_markov_acc": float((lgb_mk == actuals).mean()),
        "lgbm_full_acc": float((lgb_full == actuals).mean()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Walk-forward LightGBM vs Markov benchmark.")
    parser.add_argument("--csv", type=Path, default=MATCHUPS_PREGAME_CSV)
    parser.add_argument("--min-games", type=int, default=10)
    args = parser.parse_args()
    run_comparison(matchups_csv=args.csv, min_games=args.min_games)
