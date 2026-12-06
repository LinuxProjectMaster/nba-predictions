"""Walk-forward validation of the 6-state Markov model on 2025-26 NBA games."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd

from basketball_sim.data.loaders import row_to_league_averages, row_to_team_stats
from basketball_sim.data.paths import GAMES_CSV, STARTERS_CSV
from basketball_sim.features.lineup import add_pregame_features, build_matchup_dataset, exponential_lineup_weights
from basketball_sim.simulator import expected_points_per_possession, simulate_series


def evaluate_analytical(matchups: pd.DataFrame, min_games: int = 0) -> Dict[str, object]:
    sub = matchups[matchups["min_games_played"] >= min_games].copy()
    correct = 0
    home_correct = 0
    winpct_correct = 0
    margins_pred: List[float] = []
    margins_actual: List[float] = []
    picks: List[bool] = []

    for _, row in sub.iterrows():
        team_a, team_b = row_to_team_stats(row, "a"), row_to_team_stats(row, "b")
        league = row_to_league_averages(row)
        epp_a = expected_points_per_possession(team_a, team_b, league)
        epp_b = expected_points_per_possession(team_b, team_a, league)
        avg_poss = round((team_a.pace + team_b.pace) / 2.0)

        pick_a = bool(row["team_a_is_home"]) if abs(epp_a - epp_b) < 1e-12 else (epp_a > epp_b)
        picks.append(pick_a)
        actual_a = bool(row["team_a_won"])
        correct += int(pick_a == actual_a)
        home_correct += int(bool(row["team_a_is_home"]) == actual_a)

        pick_wp_a = bool(row["team_a_is_home"]) if row["a_win_pct"] == row["b_win_pct"] else (row["a_win_pct"] > row["b_win_pct"])
        winpct_correct += int(pick_wp_a == actual_a)
        margins_pred.append((epp_a - epp_b) * avg_poss)
        margins_actual.append(float(row["team_a_pts"] - row["team_b_pts"]))

    n = len(sub)
    corr = pd.Series(margins_pred).corr(pd.Series(margins_actual)) if n > 1 else 0.0
    return {
        "games": float(n),
        "markov_acc": correct / n if n else 0.0,
        "markov_correct": float(correct),
        "home_acc": home_correct / n if n else 0.0,
        "winpct_acc": winpct_correct / n if n else 0.0,
        "margin_corr": float(corr),
        "picks": picks,
        "actuals": [bool(x) for x in sub["team_a_won"]],
    }


def evaluate_monte_carlo(matchups: pd.DataFrame, min_games: int = 10, n_sim_games: int = 250, seed: int = 42) -> Dict[str, float]:
    sub = matchups[matchups["min_games_played"] >= min_games].copy()
    mc_correct = epp_correct = agree = 0
    for idx, (_, row) in enumerate(sub.iterrows()):
        team_a, team_b = row_to_team_stats(row, "a"), row_to_team_stats(row, "b")
        league = row_to_league_averages(row)
        pick_epp_a = expected_points_per_possession(team_a, team_b, league) > expected_points_per_possession(team_b, team_a, league)
        sim = simulate_series(team_a, team_b, n_games=n_sim_games, seed=seed + idx, league=league)
        pick_mc_a = sim["win_prob_a"] > 0.5
        actual_a = bool(row["team_a_won"])
        mc_correct += int(pick_mc_a == actual_a)
        epp_correct += int(pick_epp_a == actual_a)
        agree += int(pick_mc_a == pick_epp_a)
    n = len(sub)
    return {"games": float(n), "mc_acc": mc_correct / n if n else 0.0, "epp_acc": epp_correct / n if n else 0.0, "agreement": agree / n if n else 0.0}


def run_validation(games_csv: Path = GAMES_CSV, starters_csv: Path = STARTERS_CSV, prior_weight: float = 5.0, mc_games: int = 250) -> Tuple[str, Dict[str, object]]:
    raw_df = pd.read_csv(games_csv)
    starters_df = pd.read_csv(starters_csv)
    schedules: List[Tuple[str, Optional[Sequence[float]]]] = [
        ("uniform (1.0)", None),
        ("decay=0.80", exponential_lineup_weights(0.80)),
        ("decay=0.60", exponential_lineup_weights(0.60)),
        ("decay=0.50", exponential_lineup_weights(0.50)),
        ("linear", (0.10, 0.25, 0.40, 0.60, 0.80, 1.00)),
    ]

    print("=== Lineup-Similarity Weighting Comparison (2025-26 NBA) ===")
    best_name, best_acc, best_matchups, best_res_10 = "", -1.0, None, {}
    for name, weights in schedules:
        df_pre = add_pregame_features(raw_df, prior_weight=prior_weight, starters_df=starters_df, lineup_weights=weights)
        matchups = build_matchup_dataset(df_pre)
        r_all, r_10, r_20 = evaluate_analytical(matchups, 0), evaluate_analytical(matchups, 10), evaluate_analytical(matchups, 20)
        print(
            f"  {name:<15} | all 1230: {r_all['markov_acc']:.2%} | >=10g (1075): {r_10['markov_acc']:.2%} "
            f"| >=20g (921): {r_20['markov_acc']:.2%} | margin r={r_10['margin_corr']:.3f}"
        )
        if float(r_10["markov_acc"]) > best_acc:  # type: ignore[arg-type]
            best_acc, best_name, best_matchups, best_res_10 = float(r_10["markov_acc"]), name, matchups, r_10  # type: ignore[arg-type]

    if mc_games > 0 and best_matchups is not None:
        mc_res = evaluate_monte_carlo(best_matchups, min_games=10, n_sim_games=mc_games)
        print(f"\nMonte Carlo ({mc_games} sims, {best_name}): {mc_res['mc_acc']:.2%} (agree {mc_res['agreement']:.2%})")
    return best_name, best_res_10


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate 6-state Markov model.")
    parser.add_argument("--prior", type=float, default=5.0)
    parser.add_argument("--mc-games", type=int, default=0)
    args = parser.parse_args()
    run_validation(prior_weight=args.prior, mc_games=args.mc_games)
