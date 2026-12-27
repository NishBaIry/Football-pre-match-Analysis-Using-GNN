from dataclasses import dataclass,field
import json
import pandas as pd
@dataclass
class Team:
    team_name : str
    matches: list[dict] = field(default_factory=list)

teams={}
home =0
away = 1

competion_id = 55
season_id = 282

with open(f'./open-data/data/matches/{competion_id}/{season_id}.json','r') as file:
    matches_data = json.load(file)
    matches_df = pd.json_normalize(matches_data)
    matches_df = matches_df.rename(columns={
        "home_team.home_team_id": "home_team_id",
        "home_team.home_team_name": "home_team_name",
        "away_team.away_team_id": "away_team_id",
        "away_team.away_team_name": "away_team_name"
    })

    matches_df = matches_df[["match_id","home_team_id","home_team_name","away_team_id","away_team_name"]]

    for row in matches_df.itertuples():
        with open(f'./open-data/data/events/{row.match_id}.json','r') as file:
            events_raw = json.load(file)
    
            # Starting XI is always the first or second event
            for event in events_raw[:5]:  # only check first 5 events
                if event['type']['name'] == 'Starting XI':
                    if event['team']['name'] == row.home_team_name:
                        home_formation = str(event['tactics']['formation'])
                    elif event['team']['name'] == row.away_team_name:
                        away_formation = str(event['tactics']['formation'])
            

        if row.home_team_id not in teams:
            teams[row.home_team_id] = Team(team_name = row.home_team_name,matches = [{"match_id": row.match_id, "is_home": home, "formation": home_formation}])
        else:
            teams[row.home_team_id].matches.append({
    "match_id": row.match_id,
    "is_home": home,
    "formation": home_formation
})
        
        if row.away_team_id not in teams:
            teams[row.away_team_id] = Team(team_name = row.away_team_name,matches = [{"match_id": row.match_id, "is_home": away, "formation": away_formation}])
        else:
            teams[row.away_team_id].matches.append({
    "match_id": row.match_id,
    "is_home": away,
    "formation": away_formation
})
user_team = input("Enter your team ID: ")
opp_team = input("Enter the team ID you want to view: ")
opp_formation = input()

adj_mat = [[0 for _ in range(11)] for _ in range(11)]
opp_players = {}
userteam_players = {}


for match in teams[int(opp_team)].matches:
    if match["formation"] == opp_formation:

        match_id = match["match_id"]

        with open(f'./open-data/data/events/{match_id}.json','r') as file:
            events_data = json.load(file)
            events_df = pd.json_normalize(events_data)

            starting_xi = events_df[events_df['type.name'] == 'Starting XI'][
    ['team.name', 'tactics.lineup']]

            if starting_xi.iloc[0]['team.name'] == teams[int(opp_team)].team_name:
                opp_lineup = starting_xi.iloc[0]['tactics.lineup']
                user_lineup = starting_xi.iloc[1]['tactics.lineup']
            else:
                opp_lineup = starting_xi.iloc[1]['tactics.lineup']
                user_lineup = starting_xi.iloc[0]['tactics.lineup']
            
            position_to_idx = {}

            for idx, player in enumerate(opp_lineup):
                position_to_idx[player['position']['id']] = idx

            passes_df = events_df[
                    (events_df['type.name'] == 'Pass') &
                    (events_df['team.name'] == teams[int(opp_team)].team_name) &
                    (events_df['pass.outcome.name'].isna())
                ][['position.id', 'position.name', 'pass.recipient.position.id', 'pass.recipient.position.name']]
            
            for row in passes_df.itertuples():
                passer_pos_id = row.position_id
                recipient_pos_id = row.pass_recipient_position_id

                adj_mat[position_to_idx[passer_pos_id]][position_to_idx[recipient_pos_id]] += 1

            
            



                                                       



            

            




        

         




        

