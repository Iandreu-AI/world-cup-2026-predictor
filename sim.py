import numpy as np
import pandas as pd
import joblib

test_sim_df = pd.read_csv("outputs/group_stage_preds.csv")
current_elo = joblib.load("models/current_elo.joblib")

def get_elo_win_prob(team_a, team_b):
    elo_a = current_elo.get(team_a, 1000) # Team's A ELO
    elo_b = current_elo.get(team_b, 1000) # Team's B ELO
    return 1/(1+10**((elo_b - elo_a)/400))  

N_sims = 10000 # Number of simulations we want to run
world_cup_champs = [] # Stores the winning team from each simulation

group_letters = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L'] # Different groups of the World Cup

for sim in range(N_sims):
    group_tables = {letter: {} for letter in group_letters} # For each group_letter creates a dict

    for idx, match in test_sim_df.iterrows(): 
        grp = match["Group"]
        t1,  t2 = match["home_team"], match["away_team"]
        # Checking if the teams have played yet. If they haven't, the points initialize at 0 
        if t1 not in group_tables[grp]: group_tables[grp][t1] = 0
        if t2 not in group_tables[grp]: group_tables[grp][t2] = 0

        roll = np.random.random() # Generates a random number [0-1]
        if roll < match["prob_2"]:
            group_tables[grp][t1] += 3 # Home wins
        elif roll < (match["prob_2"] + match["prob_1"]):
            group_tables[grp][t1] += 1 # Tie
            group_tables[grp][t2] += 1
        else:
            group_tables[grp][t2] += 3 # Away wins
    
    # Prepares dicts for teams in 1st, 2nd and 3rd place
    advanced_1st = {}
    advanced_2nd = {}
    all_3rds = []

    for grp, teams in group_tables.items():
        sorted_teams = sorted(teams.items(), key=lambda x: (x[1], current_elo.get(x[0], 1000)), reverse=True)
        advanced_1st[grp] = sorted_teams[0][0]
        advanced_2nd[grp] = sorted_teams[1][0]
        all_3rds.append(sorted_teams[2][0])
    
    top_3rd_teams = sorted(all_3rds, key=lambda x: current_elo.get(x,1000), reverse=True)[:8]
    
    r32_winners = {}
    match_counter = 1

    # Computes
    special_1sts = ['A', 'B', 'D', 'E', 'G', 'I', 'K', 'L'] # 1st teams from these groups get to play the best 3rds
    for i, grp in enumerate(special_1sts):
        t1 = advanced_1st[grp]
        t2 = top_3rd_teams[i]
        prob = get_elo_win_prob(t1, t2)
        r32_winners[f"M{match_counter}"] = t1 if np.random.random() < prob else t2
        match_counter += 1

    remaining_winners = [('A', 'C'), ('F', 'B'), ('H', 'D'), ('J', 'E')]
    for g1, g2 in remaining_winners:
        t1 = advanced_1st[g1] # 1st team from the left group
        t2 = advanced_2nd[g2] # 2nd team from the right group
        prob = get_elo_win_prob(t1, t2)
        r32_winners[f"M{match_counter}"] = t1 if np.random.random() < prob else t2
        match_counter += 1

    remaining_seconds = [('C', 'F'), ('G', 'H'), ('I', 'J'), ('K', 'L')]
    for g1, g2 in remaining_seconds:
        t1 = advanced_2nd[g1] # 2nd team from the left group
        t2 = advanced_2nd[g2] # 2nd team from the right group
        prob = get_elo_win_prob(t1, t2)
        r32_winners[f"M{match_counter}"] = t1 if np.random.random() < prob else t2
        match_counter += 1

    knockout_bracket = [
        r32_winners["M1"],  r32_winners["M9"],   # Upper Left
        r32_winners["M5"],  r32_winners["M13"],  
        r32_winners["M3"],  r32_winners["M11"],  # Lower Left
        r32_winners["M7"],  r32_winners["M15"],  
        r32_winners["M2"],  r32_winners["M10"],  # Upper Right
        r32_winners["M6"],  r32_winners["M14"],  
        r32_winners["M4"],  r32_winners["M12"],  # Lower Right
        r32_winners["M8"],  r32_winners["M16"]   
    ]

    # Remaining tournament (Rd 16 -> Quarters -> Semis -> Final)
    while len(knockout_bracket) > 1:
        next_round = []
        for i in range(0, len(knockout_bracket), 2): # Iterate through the knockout_bracket with a step_size of 2, pairing up adjacent teams
            team_a = knockout_bracket[i]
            team_b = knockout_bracket[i+1]
            prob_a = get_elo_win_prob(team_a, team_b)
            next_round.append(team_a if np.random.random() < prob_a else team_b)

        knockout_bracket = next_round # Update the knockout_bracket

    world_cup_champs.append(knockout_bracket[0]) # Winner of current simulation

results = pd.Series(world_cup_champs).value_counts(normalize=True) * 100
print("\n--- 2026 WORLD CUP SIMULATION RESULTS ---")
print(results.head(15).round(2).astype(str) + '%')