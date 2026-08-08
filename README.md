# 2026 Fantasy Football Rookie Rankings

A data science project that predicts rookie fantasy football performance (PPR points per game) for incoming NFL running backs and wide receivers, using historical draft capital, combine metrics, and — the key twist — **each rookie's most relevant teammate's prior-season production** as a proxy for offensive opportunity.

The project is organized as three sequential notebooks: scrape & clean data, model running backs, and model wide receivers.

The full memo with takeaways can be found [here](https://docs.google.com/document/d/1poHeUex4p59jH5oC4s9fO3SmYjqCwORB/edit?usp=sharing&ouid=117233643725020281980&rtpof=true&sd=true).

## Project Motivation

Predicting rookie fantasy production is notoriously hard — rookies have no NFL stats of their own yet. Instead of guessing blind, this project uses two categories of signal that *are* available before a rookie ever plays a snap:

- **Player-specific factors**: height, weight, 40-yard dash time, and draft pick.
- **Situational opportunity**: the per-game production of the rookie's most relevant teammate (e.g., the lead back or WR1) from the *previous* season — a stand-in for how much opportunity might be available in that offense.

## Repository Structure

```
├── inputs/
│   ├── NFL Rookie Running Backs 2017-2026.csv   # manually researched draft/combine data
│   └── NFL Rookie Wide Receivers 2017-2026.csv  # manually researched draft/combine data
├── outputs/
│   ├── season_stats_2017_2025.csv
│   ├── final_rbs_model_data_2017_2026.csv
│   └── final_wrs_model_data_2017_2026.csv
└── scripts/
    ├── 1_Fantasy_Rookie_RBs-WRs_Data_Scraping_and_Cleaning.ipynb
    ├── 2_Fantasy_Rookie_RBs.ipynb
    └── 3_Fantasy_Rookie_WRs.ipynb
```

## Notebooks

### 1. Data Scraping and Cleaning
- Pulls weekly player statistics for 2017–2025 using [`nflreadpy`](https://github.com/nflverse/nflreadpy).
- Filters to regular-season games and standardizes player names (removing Jr., Sr., II, III, etc.).
- Aggregates weekly stats into **per-game season averages** for each player.
- Builds a parallel "teammate" dataset — the same per-game stats, relabeled — so each rookie can be merged against a teammate's prior-year production.
- Merges manually compiled rookie data (name, team, draft year, height, weight, 40 time, draft pick, and each rookie's designated teammate + teammate's reference year) with:
  - The rookie's own season stats (used only as the modeling *target*, since a rookie's own future stats aren't known at prediction time).
  - The teammate's prior-year stats (used as *predictors*, since that data is known before the rookie's season begins).
- Outputs two model-ready CSVs — one for running backs, one for wide receivers.

### 2. Running Backs
- Iterates through several modeling approaches to predict `fantasy_points_ppr_pg`:
  - **Linear Regression** (full feature set → narrowed feature set → improved train/test split), reaching an R² of ~0.30 with the narrowed feature set.
  - **Ridge Regression** — comparable performance to the optimized linear model.
  - **XGBoost** — outperforms linear regression, especially with the narrowed feature set (R² ~0.365).
- Analyzes feature importance/significance across models: draft pick is consistently the strongest predictor, with teammate receiving stats (targets, receptions) mattering more than teammate rushing volume — likely because the target is PPR scoring.
- Runs a 1,000-iteration bootstrap simulation on the XG Boost model, buckets players into **Must Draft / Sleeper / Not Relevant** tiers, and identifies the clear standouts across every model tested: **Jeremiyah Love** and **Jadarian Price**.

### 3. Wide Receivers
- Follows the same overall workflow as the RB notebook, with a few differences:
  - The **full feature set consistently outperforms the narrowed set** (more WR data points reduces overfitting risk).
  - Linear Regression reaches R² ~0.36; 
  - XGBoost (tuned via `RandomizedSearchCV`) reaches R² ~0.48.
  - An **ensemble model** (30% linear regression + 70% XGBoost) outperforms both individual models, reaching R² ~0.50.
- Runs a 1,000-iteration bootstrap simulation on the ensemble model to generate final 2026 WR projections, tiers, and probability breakdowns, flagging **De'Zhaun Stribling** and **KC Concepcion** as strong value picks.

## Methodology Notes

- **Train/test split**: Models are trained on earlier draft classes and tested on the most recent complete season (2025), then used to project the upcoming rookie class (2026) — mimicking how the model would actually be used in practice.
- **Bootstrapping**: Both the WR and RB notebook uses bootstrap resampling of the training data to produce a distribution of predictions per rookie, giving a sense of projection uncertainty (mean, median, 5th/95th percentiles) and the probability a player falls into each fantasy tier. 
- **Feature selection**: Both notebooks test a full feature set against a narrowed one; the "winning" set differs between positions, which is called out explicitly in each notebook.

## Installation

Clone the repo and install the required packages:

```bash
git clone https://github.com/kevinkietle/2026-Fantasy-Football-Rookie-Rankings.git
cd 2026-Fantasy-Football-Rookie-Rankings
pip install -r requirements.txt
```

## Tech Stack

- **Data**: `pandas`, `numpy`, `nflreadpy`
- **Modeling**: `scikit-learn` (Linear Regression, Ridge, `RandomizedSearchCV`), `xgboost`, `statsmodels`
- **Visualization**: `matplotlib`, `seaborn`

## Output

The final deliverables are ranked 2026 rookie RB and WR fantasy football projections, tiered by expected PPR points per game, with visualized confidence intervals and tier probabilities to help guide dynasty and redraft rookie draft strategy.

## Author

Kevin Le

- Growth Marketing Analyst
- M.S. Data Science Candidate at UT Austin
- Aspiring Sports Data Scientist


Feel free to contact me with any questions or inquiries.

LinkedIn - <https://www.linkedin.com/in/kevinkietle/><br>
Email - <kevinkietle@gmail.com>
