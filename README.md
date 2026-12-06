# NBA Predictions (`basketball_sim`)

6-state Markov possession simulator + contextual Ridge multiplicative weight regression for NBA game predictions, currently running on the **2026–27 NBA season** (trained on `2025–26` + `2026–27`).

- **Live Static Webpage (GitHub Pages)**: served from `docs/`
- **Model Parameters & Benchmarks**: see [MODEL_PARAMETERS.md](MODEL_PARAMETERS.md)

## Quick Start

```bash
# Run all unit tests
python3 -m unittest discover -s tests -v

# Refresh 2026-27 team stats, game logs, and starting lineups
python3 -m basketball_sim.data.fetch_teams --season-end-year 2027
python3 -m basketball_sim.data.fetch_gamelogs --season-end-year 2027
python3 -m basketball_sim.data.fetch_starters --season-end-year 2027

# Evaluate on 2026-27 season
python3 -m basketball_sim.hybrid.evaluate --season 2026-27 --with-prior-season --min-games 10

# Rebuild static site in docs/
python3 -m basketball_sim.web.export_static

# Run local Flask web server
python3 -m basketball_sim.web
```
