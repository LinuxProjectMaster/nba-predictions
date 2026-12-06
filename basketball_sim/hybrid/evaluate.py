"""Walk-forward evaluation for multiplicative weight-regression + 6-state Markov hybrid."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

from basketball_sim.data.paths import (
    CURRENT_GAMES_CSV,
    CURRENT_STARTERS_CSV,
    GAMES_CSV,
    STARTERS_CSV,
)
from basketball_sim.features.context import add_contextual_columns
from basketball_sim.features.lineup import add_pregame_features, exponential_lineup_weights
from basketball_sim.hybrid.weight_regressor import (
    RATE_TARGETS,
    WeightModel,
    row_to_adjusted_team_stats,
    row_to_base_team_stats,
)
from basketball_sim.models import LeagueAverages
from basketball_sim.simulator import expected_points_per_possession, simulate_series


def run_hybrid_validation(
    decay: float = 0.60,
    prior_weight: float = 5.0,
    min_games: int = 10,
    retrain_every_dates: int = 5,
    ridge_alpha: float = 150.0,
    mc_games: int = 0,
    games_csv: Path = GAMES_CSV,
    starters_csv: Path = STARTERS_CSV,
    prior_train_games_csv: Path | None = None,
    prior_train_starters_csv: Path | None = None,
) -> Dict[str, float]:
    raw_df = pd.read_csv(games_csv)
    starters_df = pd.read_csv(starters_csv)
    weights = None if decay == 1.0 else exponential_lineup_weights(decay)
    df_pre = add_pregame_features(
        raw_df, window=None, prior_weight=prior_weight, starters_df=starters_df, lineup_weights=weights
    )
    df = add_contextual_columns(df_pre)
    df["min_games_played"] = df.groupby("game_id")["pre_games_played"].transform("min")
    eval_dates = sorted(df.loc[df["min_games_played"] >= min_games, "date"].unique())

    prior_train_df: pd.DataFrame | None = None
    if prior_train_games_csv is not None and prior_train_starters_csv is not None:
        p_raw = pd.read_csv(prior_train_games_csv)
        p_starters = pd.read_csv(prior_train_starters_csv)
        p_pre = add_pregame_features(
            p_raw, window=None, prior_weight=prior_weight, starters_df=p_starters, lineup_weights=weights
        )
        p_ctx = add_contextual_columns(p_pre)
        prior_train_df = p_ctx[p_ctx["pre_games_played"] >= 5].copy()

    adj_cols = [t[0] for t in RATE_TARGETS]
    pred_adjusted: Dict[str, np.ndarray] = {c: df[t[1]].to_numpy(dtype=float).copy() for c, t in zip(adj_cols, RATE_TARGETS)}
    final_model: WeightModel | None = None

    for start in range(0, len(eval_dates), retrain_every_dates):
        block_dates = eval_dates[start : start + retrain_every_dates]
        first_date = block_dates[0]
        train_mask = (df["date"] < first_date) & (df["pre_games_played"] >= 5)
        test_mask = (df["min_games_played"] >= min_games) & df["date"].isin(block_dates)

        train_df = df.loc[train_mask]
        if prior_train_df is not None:
            train_df = pd.concat([prior_train_df, train_df], ignore_index=True)

        wm = WeightModel(ridge_alpha=ridge_alpha).fit(train_df)
        adj_block = wm.apply_weights(df.loc[test_mask])
        for col in adj_cols:
            pred_adjusted[col][test_mask] = adj_block[col]
        if start + retrain_every_dates >= len(eval_dates):
            final_model = wm

    eval_df = df[df["min_games_played"] >= min_games].copy()
    for c in adj_cols:
        eval_df[f"adj_{c}"] = pred_adjusted[c][df["min_games_played"] >= min_games]
    eval_df = eval_df.sort_values(["date", "game_id", "is_home", "team"], ascending=[True, True, False, True]).reset_index(drop=True)
    rows_a = eval_df.groupby("game_id", sort=False).nth(0).reset_index(drop=True)
    rows_b = eval_df.groupby("game_id", sort=False).nth(1).reset_index(drop=True)

    actuals = rows_a["win"].to_numpy(dtype=int)
    actual_margins = (rows_a["pts"] - rows_b["pts"]).to_numpy(dtype=float)
    n = len(rows_a)

    base_epp_diff = np.zeros(n, dtype=float)
    hyb_epp_diff = np.zeros(n, dtype=float)
    base_margin_pred = np.zeros(n, dtype=float)
    hyb_margin_pred = np.zeros(n, dtype=float)
    mc_picks = np.zeros(n, dtype=int)

    for i in range(n):
        ra, rb = rows_a.iloc[i], rows_b.iloc[i]
        lg = LeagueAverages(
            orb_pct=float(ra["lg_orb_pct"]),
            transition_to_pct=float(ra["lg_tov_pct"]),
            two_pt_pct=float(ra["lg_two_pt_pct"]),
            three_pt_pct=float(ra["lg_three_pt_pct"]),
            two_pt_foul_rate=float(ra["lg_two_pt_foul_rate"]),
            three_pt_foul_rate=float(ra["lg_three_pt_foul_rate"]),
        )
        base_a, base_b = row_to_base_team_stats(ra), row_to_base_team_stats(rb)
        adj_a = row_to_adjusted_team_stats(ra, {c: float(ra[f"adj_{c}"]) for c in adj_cols})
        adj_b = row_to_adjusted_team_stats(rb, {c: float(rb[f"adj_{c}"]) for c in adj_cols})

        base_epp_diff[i] = expected_points_per_possession(base_a, base_b, lg) - expected_points_per_possession(base_b, base_a, lg)
        hyb_epp_diff[i] = expected_points_per_possession(adj_a, adj_b, lg) - expected_points_per_possession(adj_b, adj_a, lg)
        base_margin_pred[i] = base_epp_diff[i] * ((base_a.pace + base_b.pace) / 2.0)
        hyb_margin_pred[i] = hyb_epp_diff[i] * ((adj_a.pace + adj_b.pace) / 2.0)

        if mc_games > 0:
            sim = simulate_series(adj_a, adj_b, n_games=mc_games, seed=42 + i, league=lg)
            mc_picks[i] = int(sim["win_prob_a"] > 0.5)

    game_dates = sorted(rows_a["date"].unique())
    calib_probs = np.full(n, np.nan, dtype=float)
    for start in range(10, len(game_dates), retrain_every_dates):
        block = game_dates[start : start + retrain_every_dates]
        tr_m = (rows_a["date"] < block[0]).to_numpy()
        te_m = rows_a["date"].isin(block).to_numpy()
        lr = LogisticRegression(C=1.0, solver="liblinear")
        lr.fit(hyb_margin_pred[tr_m].reshape(-1, 1), actuals[tr_m])
        calib_probs[te_m] = lr.predict_proba(hyb_margin_pred[te_m].reshape(-1, 1))[:, 1]

    base_picks, hyb_picks = (base_epp_diff > 0).astype(int), (hyb_epp_diff > 0).astype(int)
    base_acc, hyb_acc = float((base_picks == actuals).mean()), float((hyb_picks == actuals).mean())
    base_r = float(pd.Series(base_margin_pred).corr(pd.Series(actual_margins)))
    hyb_r = float(pd.Series(hyb_margin_pred).corr(pd.Series(actual_margins)))

    print(f"=== Multiplicative Weight Regression -> 6-State Markov (decay={decay}, >= {min_games}g, n={n}) ===")
    print(f"  Base 6-State Markov         : {base_acc:.2%} ({int((base_picks == actuals).sum())}/{n}) | margin r={base_r:.3f}")
    print(f"  Weight-Adjusted Hybrid      : {hyb_acc:.2%} ({int((hyb_picks == actuals).sum())}/{n}) | margin r={hyb_r:.3f}")

    flips = [(hp == act, bp == act) for hp, bp, act in zip(hyb_picks, base_picks, actuals) if hp != bp]
    if flips:
        h_ok = sum(1 for h, _ in flips if h)
        b_ok = sum(1 for _, b in flips if b)
        print(f"  Flips vs Base ({len(flips)} games) : Hybrid {h_ok}/{len(flips)} ({h_ok/len(flips):.1%}) vs Base {b_ok}/{len(flips)} ({b_ok/len(flips):.1%})")

    valid_cal = ~np.isnan(calib_probs)
    if valid_cal.any():
        cal_acc = float(((calib_probs[valid_cal] > 0.5).astype(int) == actuals[valid_cal]).mean())
        print(
            f"  Calibrated Prob (n={int(valid_cal.sum())})   : {cal_acc:.2%} | "
            f"LogLoss {log_loss(actuals[valid_cal], calib_probs[valid_cal]):.4f} | "
            f"AUC {roc_auc_score(actuals[valid_cal], calib_probs[valid_cal]):.4f}"
        )
    if mc_games > 0:
        print(f"  Hybrid Monte Carlo ({mc_games} sims) : {float((mc_picks == actuals).mean()):.2%} | agree {float((mc_picks == hyb_picks).mean()):.2%}")

    if final_model is not None:
        print("\n=== Learned Multiplicative Weight Multipliers (1.000 = neutral) ===")
        for target in ["two_pt_pct", "three_pt_pct", "orb_pct", "tov_pct", "game_foul_rate", "pace"]:
            c = final_model.unstandardized_weight_effects(target)
            print(
                f"  {target:<15}: home={1+c['is_home']:.3f}x | b2b={1+c['is_b2b']:.3f}x | "
                f"opp_b2b={1+c['opp_is_b2b']:.3f}x | lineup_chg={1+c['lineup_changed']:.3f}x"
            )

    return {"n_games": float(n), "base_acc": base_acc, "hybrid_acc": hyb_acc, "base_margin_r": base_r, "hybrid_margin_r": hyb_r}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate multiplicative weight regression + Markov hybrid.")
    parser.add_argument("--season", choices=["2025-26", "2026-27"], default="2026-27")
    parser.add_argument("--with-prior-season", action="store_true", help="Prepend 2025-26 training rows when evaluating 2026-27")
    parser.add_argument("--decay", type=float, default=0.60)
    parser.add_argument("--alpha", type=float, default=150.0)
    parser.add_argument("--min-games", type=int, default=10)
    parser.add_argument("--mc-games", type=int, default=0)
    args = parser.parse_args()
    is_cur = args.season == "2026-27"
    run_hybrid_validation(
        decay=args.decay,
        ridge_alpha=args.alpha,
        min_games=args.min_games,
        mc_games=args.mc_games,
        games_csv=CURRENT_GAMES_CSV if is_cur else GAMES_CSV,
        starters_csv=CURRENT_STARTERS_CSV if is_cur else STARTERS_CSV,
        prior_train_games_csv=GAMES_CSV if (is_cur and args.with_prior_season) else None,
        prior_train_starters_csv=STARTERS_CSV if (is_cur and args.with_prior_season) else None,
    )
