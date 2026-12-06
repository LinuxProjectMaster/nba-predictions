# Best Model Parameters & Empirical Configuration Guide

This document summarizes the current best-performing parameters for the 6-state Markov + Multiplicative Weight-Regression Hybrid NBA prediction model in `basketball_sim`, along with empirical results across the 2025–26 NBA regular season (1,230 games) and postseason (85 games).

---

## 1. Quick Reference: Recommended Parameters

| Layer | Parameter | Best Value | Where Defined | Notes |
|---|---|---|---|---|
| **Lineup Weighting** | `decay` | **`0.60`** | `basketball_sim/features/lineup.py` | Weights prior games as $0.60^{5-m}$ for $m \in \{0..5\}$ shared starters (`5/5 = 1.0`). |
| **Lookback Window** | `window` | **`None`** (Reg. Season)<br>**`20`** (Postseason) | `basketball_sim/features/lineup.py` | Full-season prior (`None`) maximizes regular-season accuracy; `20` games captures playoff form without R1 rest noise. |
| **Bayesian Smoothing** | `prior_weight` | **`5.0`** | `basketball_sim/features/lineup.py` | Equivalent games of league-average prior (`PRIOR_PER_GAME`) blended into team rates. |
| **League Prior Weight** | `lg_w` | **`50.0`** | `basketball_sim/features/lineup.py` | Smoothing weight for strictly causal daily expanding league averages (`lg_*`). |
| **Ridge Regularization** | `ridge_alpha` | **`150.0`** (or `75.0`) | `basketball_sim/hybrid/weight_regressor.py` | Stable plateau from `75.0` (`70.05%`) to `150.0` (`69.77%`, higher $r=0.485$). |
| **Weight Clipping** | `min_weight` / `max_weight` | **`0.70`** / **`1.35`** | `basketball_sim/hybrid/weight_regressor.py` | Bounds predicted multiplicative rate multipliers $w \approx 1.0$. |
| **Training Floor** | `pre_games_played` | **`>= 5`** | `basketball_sim/hybrid/evaluate.py` | Excludes noisy Games 1–5 from fitting contextual Ridge weights. |
| **Evaluation Floor** | `min_games` | **`10`** | `basketball_sim/hybrid/evaluate.py` | Both teams must have $\ge 10$ prior games; contextual Ridge lags Base Markov in `10–19g` before surpassing it later. |
| **Walk-Forward Cadence** | `retrain_every_dates` | **`5`** | `basketball_sim/hybrid/evaluate.py` | Refits `WeightModel` and `LogisticRegression` every 5 calendar game dates strictly on prior dates. |
| **Foul Split Ratio** | `two_to_three_ratio` | **`9.0`** | `basketball_sim/blending.py` | Splits overall foul rate $(0.44 \cdot \text{FTA}) / (\text{FGA} + 0.44 \cdot \text{FTA})$ between 2PT and 3PT attempts. |
| **Probability Calibrator** | `LogisticRegression` | **`C=1.0, solver="liblinear"`** | `basketball_sim/hybrid/evaluate.py` | Maps projected point margin to calibrated win probability (starts after first 10 eval dates). |

---

## 2. Parameter Details & Rationale

### A. Lineup-Similarity & Rolling Features (`basketball_sim/features/lineup.py`)

- **`decay = 0.60`** (`exponential_lineup_weights(0.60)`):
  Assigns weights `(0.0778, 0.1296, 0.2160, 0.3600, 0.6000, 1.0000)` for `0..5` overlapping starters with tonight's starting five.
  - Outperforms uniform weighting (`decay=1.0`), softer decay (`0.80`), sharper decay (`0.50`, `0.35`, `0.20`), and linear schedules on both regular-season pick accuracy (`68.37%` vs. `67.16%` uniform at `>= 10g`) and margin correlation ($r = 0.482$ vs. $0.461$).
  - *Caveat in Games 0–9*: Before teams reach 10 games (`0–9g`, $n=155$), uniform weighting (`63.23%`) outperforms `decay=0.60` (`60.00%`) because down-weighting non-identical lineups shrinks the effective sample size too aggressively early on.

- **`window = None` (Regular Season) vs. `window = 20` (Postseason)**:
  - **Regular season (`window=None`)**: Keeping all prior season games maximizes rate stability, raising Hybrid accuracy (`>= 10g`) to **`69.77%`** (`78.50%` at `>= 60g`) vs. `68.37%` (`window=30`), `67.35%` (`window=20`), `66.88%` (`window=15`), and `65.95%` (`window=10`).
  - **Postseason (`window=20`)**: Full-season history (`window=None`) lags behind late-season/playoff surges (e.g., picking `SAS` over `NYK` in the 2026 Finals, `1/5`), whereas `window=20` captures recent form and raises postseason accuracy from **`67.06%` (57/85)** to **`69.41%` (59/85)** walk-forward (**`70.59%` / 60/85** using the regular-season-fit `WeightModel`) and flips the Finals to **`4/5` (`80.0%`)**.
  - **Avoid `window=10`**: Too noisy in both regular season (`65.95%`) and First Round playoffs (`58.33%` Hybrid R1 accuracy, distorted by late-regular-season starter rest).

- **`prior_weight = 5.0`**:
  Adds 5 games of league-average volume (`PRIOR_PER_GAME`) to every numerator/denominator so teams with few matching-lineup games regress smoothly toward league average instead of overfitting small-sample shooting splits.

---

### B. Contextual Feature Engineering & Weight Regression (`basketball_sim/features/context.py`, `basketball_sim/hybrid/weight_regressor.py`)

- **9 Contextual Features (`CONTEXT_COLS`)**:
  `is_home`, `is_neutral`, `is_b2b`, `rest_days` (capped to `[0, 4]`), `opp_is_b2b`, `opp_rest_days`, `lineup_changed`, `prev_overlap`, `mean_hist_overlap`.
- **12 Adjusted Markov Targets (`RATE_TARGETS`)**:
  Predicts multiplicative shifts $w = \text{actual}/\text{base} \approx 1.0$ (with sample weights $\text{vol} \cdot \text{base}^2$) across `two_pt_pct`, `three_pt_pct`, `opp_two_pt_pct`, `opp_three_pt_pct`, `orb_pct`, `drb_pct`, `tov_pct`, `opp_tov_pct`, `ft_pct`, `game_foul_rate`, `opp_game_foul_rate`, and `pace`, clipped to realistic rate bounds (`[lo, hi]`) and `[0.70, 1.35]` multiplier bounds.
- **`ridge_alpha = 150.0`** (with `StandardScaler`):
  Strong L2 regularization keeps multipliers tight around `1.000x` (e.g., `home=1.013x` on 2PT%, `1.018x` on 3PT%, `1.017x` on foul rate; `lineup_changed=0.984x` on 3PT%).
  - Regular-season grid at `decay=0.60`: `alpha=75.0` reaches `70.05%` ($r=0.483$), `alpha=150.0` achieves `69.77%` ($r=0.485$), and `alpha=300.0` reaches `69.58%` ($r=0.488$).
  - Postseason (`85` games): `alpha=75.0`, `150.0`, and `300.0` all produce identical pick accuracy (`67.06%` at `window=None`, `69.41%` at `window=20`).

---

### C. 6-State Markov Simulator & Calibration (`basketball_sim/simulator.py`, `basketball_sim/blending.py`, `basketball_sim/hybrid/evaluate.py`)

- **Closed-Form Expected Points Per Possession (`expected_points_per_possession`)**:
  Combines offensive and defensive rates via `log5`, splits fouls (`two_to_three_ratio=9.0`, `0.44` FT possession coefficient), and computes exact analytical scoring expectation across the 6 states (`ON_SIDE_1`, `FREE_THROWS_1`, `TRANSITION_1_TO_2`, `ON_SIDE_2`, `FREE_THROWS_2`, `TRANSITION_2_TO_1`).
- **Analytical EPP vs. Monte Carlo (`simulate_series`)**:
  Use analytical `expected_points_per_possession` for fast, deterministic game picks and margin estimates (`epp_diff * avg_pace`). Use `simulate_series(..., n_games=250..500)` when score distributions, overtime rates (`ot_rate`), or Monte Carlo win probabilities are needed.
- **Walk-Forward Probability Calibration**:
  `LogisticRegression(C=1.0, solver="liblinear")` maps Hybrid projected margin (`hyb_margin_pred`) to calibrated win probabilities (`LogLoss 0.5927`, `AUC 0.7509` on regular season $n=1,017$).

---

## 3. Empirical Benchmark Summary (2025–26 NBA)

### Regular Season (`window=None`, `decay=0.60`, `ridge_alpha=150.0`)

| Segment | Games | Base Markov | Weight-Adj Hybrid | Pre-game Win% | LightGBM (Full) |
|---|---:|---:|---:|---:|---:|
| **All `>= 10g`** | 1,075 | 68.37% | **69.77%** ($r=0.485$) | 68.09% | 67.07% |
| **Early (`10–19g`)** | 154 | **74.03%** | 70.78% | 70.78% | 70.78% |
| **Mid (`20–39g`)** | 303 | **61.39%** | 61.06% | 59.41% | 57.43% |
| **Mid-Late (`40–59g`)** | 297 | 66.33% | **68.69%** | 66.67% | 63.97% |
| **Late (`>= 60g`)** | 321 | 74.14% | **78.50%** | 75.08% | 77.26% |

*(Note: Hybrid contextual weights require ~20+ games of training residuals to beat Base Markov reliably—flips win `40.0%` (10/25) in `10–19g` vs. `67.5%` (27/40) in `60–81g`.)*

### Postseason ($n = 85$ games, `2026-04-18` to `2026-06-13`)

| Configuration | Base Markov | Weight-Adj Hybrid (WF) | Hybrid (Reg-Fit Only) | Win% Baseline | LightGBM (Full) |
|---|---:|---:|---:|---:|---:|
| **`window=None` (default)** | 58.82% (50/85) | **67.06% (57/85)** | 65.88% (56/85) | 60.00% (51/85) | 63.53% (54/85) |
| **`window=20` (recommended PO)** | 62.35% (53/85) | **69.41% (59/85)** | **70.59% (60/85)** | 63.53% (54/85) | 62.35% (53/85) |
| **`window=10`** | 57.65% (49/85) | 64.71% (55/85) | 64.71% (55/85) | 56.47% (48/85) | 62.35% (53/85) |

---

## 3b. Current Season-to-Date Benchmark (2026–27 NBA, `2026-10-20` to `2026-12-05`)

Across the first **329 games** of 2026–27 (`decay=0.60`, `window=None`, `prior_weight=5.0`):

| Segment | Games | Base Markov (`decay=0.60`) | Weight-Adj Hybrid (+ 2025–26 Prior) | Pre-game Win% | LightGBM (Full) |
|---|---:|---:|---:|---:|---:|
| **All Games** | 329 | **64.74%** (213/329) | 62.01% (204/329) · Calibrated: 63.57% | — | — |
| **At `>= 10g`** | 173 | **63.58%** (110/173, $r=0.312$) | 58.38% (101/173, $r=0.314$) · Calibrated: 60.75% | 61.85% | 61.85% |

---

## 4. Reproducing the Default Benchmarks

Run from the repository root:

```bash
# Fetch / refresh 2026-27 season teams, game logs, and starters
python3 -m basketball_sim.data.fetch_teams --season-end-year 2027
python3 -m basketball_sim.data.fetch_gamelogs --season-end-year 2027
python3 -m basketball_sim.data.fetch_starters --season-end-year 2027

# Multiplicative Weight-Regression + 6-State Markov Hybrid (2026-27 with 2025-26 prior, or 2025-26)
python3 -m basketball_sim.hybrid.evaluate --season 2026-27 --with-prior-season --min-games 10
python3 -m basketball_sim.hybrid.evaluate --season 2025-26 --decay 0.60 --alpha 150.0 --min-games 10

# Export static GitHub Pages site to docs/ and run live Flask web UI
python3 -m basketball_sim.web.export_static
python3 -m basketball_sim.web
```
