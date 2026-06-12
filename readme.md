# 2026 FIFA World Cup prediction
 
A machine learning project that predicts match outcomes (win/draw/loss) for international football matches, and uses those predictions to simulate the 2026 FIFA World Cup via Monte Carlo simulation.
 
## Overview
 
This project builds a match predictor trained on international football results since 2014. Then propagates those probabilities through the full 2026 World Cup bracket (group stage -> round of 32 -> knockout rounds -> winner!!) to estimate each team's probability of winning the tournament.
 
## Data Sources
 
- **`results.csv`** — International match results since 1872 (date, home/away teams, scores, tournament, neutral). -> https://www.kaggle.com/datasets/martj42/international-football-results-from-1872-to-2017
- **`WC_2026.xlsx`** — 2026 World Cup group stage draw, including each team's group, previous World Cup appearances/titles/finals/semifinals, current FIFA ranking, and group stage opponents.
## Feature Engineering
 
| Feature | Description |
|---|---|
| `elo_difference` | Difference between home and away team Elo ratings at match time, computed by running an Elo update algorithm chronologically over the dataset (initialized from 2013 final elo ratings(external->Scraping: https://www.eloratings.net/2013)) |
| `combined_weight` | Weighted combination of tournament importance (0.6) and recency (0.4) |
| `neutral` | Whether the match was played at a neutral place |
| `previous_appearances`, `previous_titles`, `previous_finals`, `previous_semifinals` | Historical World Cup pedigree for each team (home and away) |
| `fifa_rank` | Current FIFA ranking for each team |
 
### Tournament Importance Scale
 
Each tournament type is assigned a weight from 0 to 1 reflecting its competitive importance and difficulty (e.g., FIFA World Cup = 1.00, Friendly = 0.16).
 
### Elo Rating System
 
- Initialized from external 2013 ratings.
- K-factor scales linearly with tournament importance — higher-stakes matches move ratings more.
- Updated chronologically match-by-match across the full dataset through 2025.
## Modeling Approach
 
- **Problem type:** Multiclass classification (0 = away win, 1 = draw, 2 = home win), output as probabilities.
- **Model:** XGBoost (`XGBClassifier`, `multi:softprob`, `mlogloss`).
- **Validation:** Trained on all matches prior to the 2022 World Cup, validated on 2022 World Cup matches.
- **Final model:** Retrained on the full dataset before generating 2026 World Cup predictions.
- **Baseline:** "Always pick the higher-Elo team in case of tie in the group stage" — used as a reference point for both accuracy and log loss.
## Tournament Simulation
 
Because the 2026 bracket includes 8 "best third-placed teams" whose knockout matchups depend on which groups they come from, the tournament cannot be resolved deterministically. Instead:
 
1. Each group stage match is simulated by sampling an outcome from the model's predicted probabilities.
2. Group standings are computed from simulated results (ties broken by Elo rating).
3. Group winners, runners-up, and the 8 best third-placed teams are determined, and the knockout bracket is built according to FIFA's pairing rules.
4. Knockout matches are simulated with draw probability redistributed between win/loss (no draws in knockout stages).
5. Steps 1–4 are repeated thousands of times (Monte Carlo simulation) to estimate each team's probability of reaching each stage and winning the tournament.
## Project Structure
 
```
.
├── data_processing/
│   └── WC_2026.xlsx           # 2026 World Cup draw and team metadata
├   └── results.csv            # Historicla football data
├── maps.py                    # Year map(Value assigned to each year), tournament_map(value assigned to each tournament), elo_ratings_2013
├── load_process.py            # feature engineering pipeline
├── train_model.py             # XGBoost training
└── sim.py                     # Monte Carlo tournament simulation
```


This is a project focused on learning and building ML intuition around feature engineering, temporal validation, and probabilistic tournament simulation — not a production deployment.
 
## Disclaimer
 
Predictions are probabilistic estimates based on historical data and should not be interpreted as guarantees of real-world outcomes. Football has inherent randomness that no model can fully capture.