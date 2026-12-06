"""CLI to simulate 2025-26 NBA matchups using the 6-state Markov simulator."""

from __future__ import annotations

import argparse
from typing import Any, Dict

from basketball_sim.data.loaders import load_nba_data, resolve_team
from basketball_sim.models import LeagueAverages, TeamStats
from basketball_sim.simulator import build_transition_matrix, format_matrix, simulate_series


def print_matchup(
    team_a: TeamStats,
    team_b: TeamStats,
    meta: Dict[str, Dict[str, Any]],
    league: LeagueAverages,
    n_games: int = 5000,
) -> None:
    ma, mb = meta[team_a.name], meta[team_b.name]
    print(
        f"{team_a.name} ({ma['wins']}-{ma['losses']}, NetRtg {ma['net_rtg']:+.1f}) "
        f"vs {team_b.name} ({mb['wins']}-{mb['losses']}, NetRtg {mb['net_rtg']:+.1f})\n"
    )
    print(format_matrix(build_transition_matrix(team_a, team_b, league=league)))
    summary = simulate_series(team_a, team_b, n_games=n_games, seed=42, league=league)
    avg_poss = round((team_a.pace + team_b.pace) / 2.0)
    print(f"\nMonte Carlo ({n_games:,} games, ~{avg_poss} possessions/team, with fouls & free throws):")
    print(f"  {team_a.name}: {summary['win_prob_a']:.1%} win | avg {summary['avg_score_a']:.1f} pts")
    print(f"  {team_b.name}: {summary['win_prob_b']:.1%} win | avg {summary['avg_score_b']:.1f} pts")
    print(f"  Projected margin ({team_a.name}): {summary['avg_margin_a']:+.2f} pts | OT rate: {summary['ot_rate']:.1%}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate 2025-26 NBA matchups.")
    parser.add_argument("team_a", nargs="?", help="Team A name or substring (e.g. Thunder)")
    parser.add_argument("team_b", nargs="?", help="Team B name or substring (e.g. Celtics)")
    parser.add_argument("--games", type=int, default=5000, help="Number of Monte Carlo games")
    args = parser.parse_args()

    teams, meta, league = load_nba_data()
    if args.team_a and args.team_b:
        print_matchup(resolve_team(args.team_a, teams), resolve_team(args.team_b, teams), meta, league, n_games=args.games)
    else:
        top = sorted(teams.values(), key=lambda t: meta[t.name]["net_rtg"], reverse=True)
        print_matchup(top[0], top[1], meta, league, n_games=args.games)


if __name__ == "__main__":
    main()
