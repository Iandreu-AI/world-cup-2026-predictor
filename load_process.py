import pandas as pd
from maps import year_map, tournament_map, elo_ratings_2013

# -------------------------------------------------
# Core functions
# -------------------------------------------------

def load_preprocess_data(file_path: str) -> pd.DataFrame:
    """Loads the dataset and computes features"""
    ds = pd.read_csv(file_path, sep=';')

    # Convert dates (01/01/2020) -> (01-01-2020)
    ds["date"] = pd.to_datetime(ds["date"], dayfirst = True)
    ds["year"] = ds["date"].dt.year

    # Map weights
    ds["year_weight"] = ds["year"].map(year_map) 
    ds["tournament_weight"] = ds["tournament"].map(tournament_map)

    # Dropping NaNs to avoid errors
    ds = ds.dropna()

    # Importance of game calculation
    ds["importance_game"] = (ds["tournament_weight"] * 0.6) + (ds["year_weight"] * 0.4) 

    # Target creation
    targets = []

    for home_score, away_score in zip(ds["home_score"], ds["away_score"]):
        if home_score > away_score:
            targets.append(2)
        elif home_score < away_score:
            targets.append(0)
        else:
            targets.append(1)

    ds["targets"] = targets

    # Map outputs for ELO formula
    ds["out_home"] = ds["targets"].map({0:0, 1:0.5, 2:1})
    ds["out_away"] = ds["targets"].map({0:1, 1:0.5, 2:0})

    # ELO scaling factor
    ds["K"] = ds["tournament_weight"] * 55 + 5

    return ds

def compute_elo_ratings(ds, elo_ratings_2013):
    current_elo = elo_ratings_2013.copy()

    home_elos_history = []
    away_elos_history = []

    # Extract to numpy arrays for much faster looping
    home_teams = ds["home_team"].values
    away_teams = ds["away_team"].values
    ks = ds["K"].values
    out_homes = ds["out_home"].values
    out_aways = ds["out_away"].values

    for ht, at, k, out_h, out_a in zip(home_teams, away_teams, ks, out_homes, out_aways):

        # Look up current ELO ratings. 1000 if not found
        home_elo = current_elo.get(ht, 1000)
        away_elo = current_elo.get(at, 1000)

        # Store pre-game ELOs
        home_elos_history.append(home_elo)
        away_elos_history.append(away_elo)

        # Expected results
        expected_home = 1/(1+10**((away_elo - home_elo)/400))
        expected_away = 1/(1+10**((home_elo - away_elo)/400))
        
        # Calculate new ELOs
        new_home_elo = home_elo + k*(out_h - expected_home)
        new_away_elo = away_elo + k*(out_a - expected_away)

        # Update ELOs
        current_elo[ht] = new_home_elo
        current_elo[at] = new_away_elo

    # Assign lists back to the dataframe
    ds["home_elo"] = home_elos_history
    ds["away_elo"] = away_elos_history

    # Difference in ELOs
    ds["elo_difference"] = ds["home_elo"] - ds["away_elo"]

    return ds, current_elo


def cleaning_2026_wc(file_path2, current_elo):

    dw = pd.read_excel(file_path2)

    match_rows = dw.melt(
    id_vars=["Team", "Group"], 
    value_vars=["First match against", "Second match against", "Third match against"],
    value_name='Opponent'
)

    # Deduplicate using alphabetical sorting
    # We create home_team and away_team to find unique pairs
    match_rows["home_team"] = match_rows[["Team", "Opponent"]].min(axis=1)
    match_rows["away_team"] = match_rows[["Team", "Opponent"]].max(axis=1)
    match_rows = match_rows[["home_team", "away_team", "Group"]].drop_duplicates()

    # Neutral is False only if a host is the home team
    hosts = ["United States", "Canada", "Mexico"]
    match_rows["neutral"] = ~match_rows["home_team"].isin(hosts)

    # Elo Ratings and calculate difference
    match_rows["home_elo"] = match_rows["home_team"].map(current_elo)
    match_rows["away_elo"] = match_rows["away_team"].map(current_elo)
    match_rows["elo_difference"] = match_rows["home_elo"] - match_rows["away_elo"]

    # Set combined_weight to always 1 because recency and tournament is 1
    match_rows["combined_weight"] = 1.0

    # Define features required by the model
    features = ["home_team", "away_team", "Group", "neutral", "elo_difference", "combined_weight"]
    final_matches = match_rows[features].reset_index(drop=True)

    # Lookup table from dw with only the necessary stats
    stats_cols = [
        "Team", "Previous appearances", "Previous titles", 
        "Previous finals", "Previous semifinals", "Current FIFA rank"
    ]
    team_stats = dw[stats_cols]

    # Merge stats for the home team
    final_matches = final_matches.merge(
        team_stats, left_on="home_team", right_on="Team", how="left"
    ).drop(columns=["Team"])

    # Rename the columns with 'home_'
    final_matches = final_matches.rename(columns={
        "Previous appearances": "home_prev_appearances",
        "Previous titles": "home_prev_titles",
        "Previous finals": "home_prev_finals",
        "Previous semifinals": "home_prev_semifinals",
        "Current FIFA rank": "home_fifa_rank"
    })

    # Merge stats for the away team
    final_matches = final_matches.merge(
        team_stats, left_on="away_team", right_on="Team", how="left"
    ).drop(columns=["Team"])

    # Rename the new columns with 'away_' 
    final_matches = final_matches.rename(columns={
        "Previous appearances": "away_prev_appearances",
        "Previous titles": "away_prev_titles",
        "Previous finals": "away_prev_finals",
        "Previous semifinals": "away_prev_semifinals",
        "Current FIFA rank": "away_fifa_rank"
    })

    # Feature list
    new_features = [
        "home_prev_appearances", "home_prev_titles", "home_prev_finals",
        "home_prev_semifinals", "home_fifa_rank",
        "away_prev_appearances", "away_prev_titles", "away_prev_finals",
        "away_prev_semifinals", "away_fifa_rank"
    ]

    final_features = ["home_team", "away_team", "Group", "neutral", "elo_difference", "combined_weight"] + new_features
    final_matches = final_matches[final_features]

    return final_matches

def build_datasets(file_path, file_path2):
    df = load_preprocess_data(file_path)
    df, current_elo = compute_elo_ratings(df, elo_ratings_2013)
    dw = cleaning_2026_wc(file_path2, current_elo)

    train1 = df[df['date'] < '20-11-2022']
    val1 = df[(df["tournament"] == "FIFA World Cup") & (df["year"] == 2022)].copy()
    train2 = df.copy()
    test = dw.copy()

    return train1, val1, train2, test, current_elo

if __name__ == "__main__":
    train1, val1, train2, test, current_elo = build_datasets("datasets\\results.csv", "datasets\\WC_2026.xlsx")