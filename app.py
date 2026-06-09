import os
import math
import requests
import pytz
import numpy as np
import pandas as pd
import streamlit as st
from datetime import datetime

# ==========================================
# Configuration & Styling
# ==========================================
st.set_page_config(page_title="World Cup 2026 Simulator", layout="wide")

US_CITIES = ["New York/New Jersey", "Dallas", "Kansas City", "Houston", "Atlanta", "Los Angeles", "Philadelphia", "Seattle", "San Francisco Bay Area", "Boston", "Miami", "New York"]
CAN_CITIES = ["Toronto", "Vancouver"]
MEX_CITIES = ["Mexico City", "Guadalajara", "Monterrey"]

CITY_TZ_MAP = {
    "New York/New Jersey": "US/Eastern", "New York": "US/Eastern", "Boston": "US/Eastern", "Philadelphia": "US/Eastern", "Miami": "US/Eastern", "Atlanta": "US/Eastern", "Toronto": "US/Eastern",
    "Dallas": "US/Central", "Houston": "US/Central", "Kansas City": "US/Central", 
    "Mexico City": "America/Mexico_City", "Monterrey": "America/Monterrey", "Guadalajara": "America/Mexico_City",
    "Los Angeles": "US/Pacific", "San Francisco Bay Area": "US/Pacific", "Seattle": "US/Pacific", "Vancouver": "America/Vancouver"
}

# ==========================================
# Core Mathematical Models & Data Ingestion
# ==========================================
def load_jack_elos():
    """Loads custom fallback ratings from the local data folder if available."""
    jack_file = os.path.join("data", "jack_elos.csv")
    if os.path.exists(jack_file):
        try:
            df = pd.read_csv(jack_file)
            # Standardise column names to ensure matching
            df.columns = [c.strip().title() for c in df.columns]
            if "Team" in df.columns and "Elo" in df.columns:
                return dict(zip(df["Team"].astype(str).str.strip(), df["Elo"].astype(float)))
        except Exception as e:
            st.sidebar.error(f"Error loading jack_elos.csv: {e}")
    return {}

@st.cache_data(ttl=86400)
def get_elo_ratings():
    """Fetches Elo ratings using a two-step mapping process to ensure clean data extraction."""
    teams_url = "https://www.eloratings.net/en.teams.tsv"
    ratings_url = "https://www.eloratings.net/World.tsv"
    elo_dict = {}
    
    try:
        ts = int(datetime.now().timestamp() * 1000)
        
        # 1. Download and process the country codes mapping
        req_teams = requests.get(f"{teams_url}?_={ts}", headers={'User-Agent': 'Mozilla/5.0'})
        req_teams.raise_for_status()
        teams_data = req_teams.text.splitlines()
        
        country_map = {}
        for line in teams_data:
            parts = line.split('\t')
            if len(parts) >= 2:
                code = parts[0].strip()
                name = parts[1].strip()
                country_map[code] = name

        # 2. Download and process the ratings data
        req_ratings = requests.get(f"{ratings_url}?_={ts}", headers={'User-Agent': 'Mozilla/5.0'})
        req_ratings.raise_for_status()
        ratings_data = req_ratings.text.splitlines()

        for line in ratings_data:
            parts = line.split('\t')
            if len(parts) >= 4:
                code = parts[2].strip()
                try:
                    rating = float(parts[3].strip())
                    if code in country_map:
                        country_name = country_map[code]
                        elo_dict[country_name] = rating
                except ValueError:
                    continue

    except Exception as e:
        st.warning(f"Could not load live Elo ratings: {e}. Utilising custom/standard fallback data.")
        
    return elo_dict

def p_draw_calc(elo_diff):
    logit = -0.8861 - 0.000004918 * (elo_diff**2)
    e_val = math.exp(logit)
    return e_val / (1.0 + e_val)

def apply_home_field_advantage(team, elo, city):
    if team in ["United States", "USA"] and city in US_CITIES:
        return elo + 50
    if team == "Canada" and city in CAN_CITIES:
        return elo + 50
    if team == "Mexico" and city in MEX_CITIES:
        return elo + 50
    return elo

def get_match_probabilities(home, away, city, elo_dict, is_group_stage=True):
    base_home = elo_dict.get(home, 1500)
    base_away = elo_dict.get(away, 1500)
    
    adj_home = apply_home_field_advantage(home, base_home, city)
    adj_away = apply_home_field_advantage(away, base_away, city)
    
    elo_diff = adj_home - adj_away
    p_wq = 1.0 / (1.0 + 10.0**(-elo_diff / 400.0))
    
    if is_group_stage:
        p_draw = p_draw_calc(elo_diff)
        p_home = p_wq - 0.5 * p_draw
        p_away = 1.0 - p_home - p_draw
    else:
        p_draw = 0.0
        p_home = p_wq
        p_away = 1.0 - p_home
        
    return p_home, p_draw, p_away

def simulate_scoreline(p_home, p_draw, p_away):
    rand_val = np.random.random()
    if rand_val < p_home:
        res = 'H'
    elif rand_val < p_home + p_draw:
        res = 'D'
    else:
        res = 'A'
        
    if res == 'D':
        goals = np.random.choice([0, 1, 2, 3], p=[0.35, 0.45, 0.15, 0.05])
        return goals, goals
    elif res == 'H':
        hg = np.random.choice([1, 2, 3, 4, 5], p=[0.3, 0.35, 0.2, 0.1, 0.05])
        ag = np.random.choice([0, 1, 2, 3], p=[0.5, 0.3, 0.15, 0.05])
        if hg <= ag: hg = ag + 1
        return hg, ag
    else:
        ag = np.random.choice([1, 2, 3, 4, 5], p=[0.3, 0.35, 0.2, 0.1, 0.05])
        hg = np.random.choice([0, 1, 2, 3], p=[0.5, 0.3, 0.15, 0.05])
        if ag <= hg: ag = hg + 1
        return hg, ag

# ==========================================
# Fast Monte Carlo Execution Engine
# ==========================================
def run_monte_carlo(n_sims, group_matches, knockout_matches, third_lookup, team_groups, elo_dict):
    all_teams = list(team_groups.keys())
    
    reach_counts = {t: {'R32': 0, 'R16': 0, 'QF': 0, 'SF': 0, 'Final': 0, 'Runner-up': 0, 'Winner': 0} for t in all_teams}
    
    group_positions = {t: {1: 0, 2: 0, 3: 0, 4: 0} for t in all_teams}
    third_advances = {t: 0 for t in all_teams}
    
    precalc_group_probs = []
    for m in group_matches:
        ph, pd, pa = get_match_probabilities(m['home'], m['away'], m['venue'], elo_dict, True)
        precalc_group_probs.append((ph, pd, pa))

    progress_bar = st.progress(0)
    
    for sim in range(n_sims):
        if sim % 2000 == 0 or sim == n_sims - 1:
            progress_bar.progress((sim + 1) / n_sims)
            
        pts = {t: 0 for t in all_teams}
        gd = {t: 0 for t in all_teams}
        gf = {t: 0 for t in all_teams}
        
        # 1. Simulate Group Stage
        for i, m in enumerate(group_matches):
            ph, pd, pa = precalc_group_probs[i]
            hg, ag = simulate_scoreline(ph, pd, pa)
            
            gf[m['home']] += hg
            gf[m['away']] += ag
            gd[m['home']] += (hg - ag)
            gd[m['away']] += (ag - hg)
            
            if hg > ag:
                pts[m['home']] += 3
            elif hg == ag:
                pts[m['home']] += 1
                pts[m['away']] += 1
            else:
                pts[m['away']] += 3

        # 2. Group Standings
        standings = {g: [] for g in 'ABCDEFGHIJKL'}
        for t in all_teams:
            standings[team_groups[t]].append(t)
            
        for g in standings:
            standings[g].sort(key=lambda x: (pts[x], gd[x], gf[x]), reverse=True)
            
            group_positions[standings[g][0]][1] += 1
            group_positions[standings[g][1]][2] += 1
            group_positions[standings[g][2]][3] += 1
            group_positions[standings[g][3]][4] += 1
            
        # 3. Third-place Logic
        thirds = [standings[g][2] for g in 'ABCDEFGHIJKL']
        thirds.sort(key=lambda x: (pts[x], gd[x], gf[x]), reverse=True)
        top_8_thirds = thirds[:8]
        
        third_group_letters = [team_groups[t] for t in top_8_thirds]
        third_group_letters.sort()
        combo_str = "".join(third_group_letters)
        
        for g in standings:
            reach_counts[standings[g][0]]['R32'] += 1
            reach_counts[standings[g][1]]['R32'] += 1
        for t in top_8_thirds:
            reach_counts[t]['R32'] += 1
            third_advances[t] += 1
            
        # 4. Simulate Knockouts
        match_results = {}
        
        for k_match in knockout_matches:
            t1_code = str(k_match['t1'])
            if t1_code.startswith('W') or t1_code.startswith('RU'):
                t1 = match_results[t1_code]
            elif '-' in t1_code:
                grp_req = third_lookup[combo_str][t1_code]
                t1 = standings[grp_req][2]
            else:
                pos = int(t1_code[0]) - 1
                grp = t1_code[1]
                t1 = standings[grp][pos]
                
            t2_code = str(k_match['t2'])
            if t2_code.startswith('W') or t2_code.startswith('RU'):
                t2 = match_results[t2_code]
            elif '-' in t2_code:
                grp_req = third_lookup[combo_str][t2_code]
                t2 = standings[grp_req][2]
            else:
                pos = int(t2_code[0]) - 1
                grp = t2_code[1]
                t2 = standings[grp][pos]
                
            ph, pd, pa = get_match_probabilities(t1, t2, k_match['venue'], elo_dict, False)
            hg, ag = simulate_scoreline(ph, pd, pa)
            
            winner = t1 if hg > ag else t2
            loser = t2 if hg > ag else t1
            
            match_str_no = str(k_match['match_no'])
            match_results['W' + match_str_no] = winner
            match_results['RU' + match_str_no] = loser
            
            if match_str_no in map(str, range(73, 89)):
                reach_counts[winner]['R16'] += 1
            elif match_str_no in map(str, range(89, 97)):
                reach_counts[winner]['QF'] += 1
            elif match_str_no in map(str, range(97, 101)):
                reach_counts[winner]['SF'] += 1
            elif match_str_no in map(str, range(101, 103)):
                reach_counts[winner]['Final'] += 1
            elif match_str_no == '104':
                reach_counts[winner]['Winner'] += 1
                reach_counts[loser]['Runner-up'] += 1

    progress_bar.empty()
    return reach_counts, group_positions, third_advances

# ==========================================
# UI & Main Flow
# ==========================================
st.title("🏆 World Cup 2026 Monte Carlo Simulator")

st.sidebar.header("Simulation Settings")
n_sims = st.sidebar.number_input("Number of Simulations", min_value=1000, max_value=100000, value=10000, step=1000)
tz_choice = st.sidebar.radio("Timezone Format", ["Local / BST", "CEST", "UTC"])

file_path = os.path.join("data", "fixtures.xlsx")

if os.path.exists(file_path):
    xls = pd.ExcelFile(file_path)
    df_group = pd.read_excel(xls, sheet_name="GroupStage")
    df_knock = pd.read_excel(xls, sheet_name="KnockoutStage")
    
    df_third = pd.read_excel(xls, sheet_name="AssignThird", header=1)
    df_third = df_third.set_index('Group combination:')
    third_lookup = df_third.to_dict(orient='index')
    
    group_matches = []
    team_groups = {}
    for _, row in df_group.iterrows():
        t1, t2 = str(row['Team 1']).strip(), str(row['Team 2']).strip()
        group_matches.append({'home': t1, 'away': t2, 'venue': str(row['Venue'])})
        team_groups[t1] = str(row['team1code']).strip()[0]
        team_groups[t2] = str(row['team2code']).strip()[0]
        
    knockout_matches = []
    for _, row in df_knock.iterrows():
        knockout_matches.append({
            'match_no': row['Match No.'],
            't1': str(row['team1code']).strip(),
            't2': str(row['team2code']).strip(),
            'venue': str(row['Venue'])
        })
        
    knockout_matches.sort(key=lambda x: int(x['match_no']))
    
    # 1. Load Data Sources
    jack_elo_data = load_jack_elos()
    scraped_elo_data = get_elo_ratings()
    
    # 2. Sidebar Configuration for Data Strategy
    st.sidebar.subheader("Data Strategy")
    if jack_elo_data:
        data_mode = st.sidebar.radio(
            "Primary Base Ratings:",
            ["Live Elo Ratings (eloratings.net)", "Jack ELOs (Local File)"]
        )
    else:
        st.sidebar.info("Pro-Tip: Save a data_editor export as 'jack_elos.csv' inside your data folder to unlock local profile loading.")
        data_mode = "Live Elo Ratings (eloratings.net)"

    # Editable Elo Table Assembly
    st.subheader("📊 Starting Elo Ratings")
    st.info("Adjust the 'Elo' values below to test hypothetical updates. If you choose 'Live Elo Ratings', any team missing from the scrape automatically falls back to your local records before using 1500.")
    
    team_list = sorted(list(team_groups.keys()))
    elo_list = []
    
    for t in team_list:
        # Resolve initial seeding based on selected strategy and structured fallbacks
        if data_mode == "Jack ELOs (Local File)":
            inferred_rating = jack_elo_data.get(t, 1500)
        else:
            # Live Scrape Mode with prioritized local fallback before a hard baseline
            inferred_rating = scraped_elo_data.get(t, jack_elo_data.get(t, 1500))
            
        elo_list.append({
            "Team": t,
            "Group": team_groups[t],
            "Elo": int(inferred_rating)
        })
        
    df_elos = pd.DataFrame(elo_list)
    
    edited_df_elos = st.data_editor(
        df_elos, 
        disabled=["Team", "Group"], 
        hide_index=True, 
        use_container_width=True
    )
    
    active_elo_dict = dict(zip(edited_df_elos["Team"], edited_df_elos["Elo"]))
    st.divider()

    # Run Simulation Trigger
    if st.sidebar.button("Run Monte Carlo", type="primary"):
        with st.spinner(f"Simulating {n_sims:,} tournaments..."):
            
            raw_results, group_positions, third_advances = run_monte_carlo(
                n_sims, group_matches, knockout_matches, third_lookup, team_groups, active_elo_dict
            )
            
            # Format Output Probability Matrix
            prob_data = []
            for team, counts in raw_results.items():
                prob_data.append({
                    "Team": team,
                    "Group": team_groups.get(team, "?"),
                    "Elo": active_elo_dict.get(team, 1500),
                    "R32": counts['R32'] / n_sims,
                    "R16": counts['R16'] / n_sims,
                    "QF": counts['QF'] / n_sims,
                    "SF": counts['SF'] / n_sims,
                    "Final": counts['Final'] / n_sims,
                    "Runner-up": counts['Runner-up'] / n_sims,
                    "Winner": counts['Winner'] / n_sims,
                })
                
            df_probs = pd.DataFrame(prob_data)
            df_probs = df_probs.sort_values(by="Winner", ascending=False).reset_index(drop=True)
            
            st.subheader("🏆 Tournament Advancement Probabilities")
            st.dataframe(df_probs.style.format({
                "Elo": "{:.0f}",
                "R32": "{:.1%}", "R16": "{:.1%}", "QF": "{:.1%}", 
                "SF": "{:.1%}", "Final": "{:.1%}", "Runner-up": "{:.1%}", "Winner": "{:.1%}"
            }), use_container_width=True, height=600)
            
            # ==========================================
            # Optimal Bracket Picks Section
            # ==========================================
            st.divider()
            st.header("📋 Optimal Bracket Picks")
            st.markdown("Maximising expected points for the office pool requires assigning ranks based on aggregated simulation weights. The groups below are sorted mathematically by their expected finishing position.")
            
            # Stage 1: Group Picks
            st.subheader("Stage 1: Group Stage (1st - 4th)")
            optimal_groups = []
            for g in sorted(list(set(team_groups.values()))):
                g_teams = [t for t, grp in team_groups.items() if grp == g]
                g_teams.sort(key=lambda x: (
                    group_positions[x][1]*4 + group_positions[x][2]*3 + 
                    group_positions[x][3]*2 + group_positions[x][4]*1
                ), reverse=True)
                
                optimal_groups.append({
                    "Group": g, "1st": g_teams[0], "2nd": g_teams[1], 
                    "3rd": g_teams[2], "4th": g_teams[3]
                })
            st.dataframe(pd.DataFrame(optimal_groups), hide_index=True, use_container_width=True)
            
            # Stage 2: 3rd Place Teams
            st.subheader("Stage 2: Advancing 3rd Place Teams")
            top_thirds = sorted(active_elo_dict.keys(), key=lambda x: third_advances.get(x, 0), reverse=True)[:8]
            st.info("**The 8 teams most likely to advance from 3rd place:** " + ", ".join(top_thirds))
            
            # Stage 3: Knockouts
            st.subheader("Stage 3: Knockout Rounds (Highest Probability Path)")
            st.markdown("Fill out your bracket by advancing these teams as deeply as possible.")
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.write("**Round of 16**")
                for t in df_probs.nlargest(16, 'R16')['Team']: st.write(f"- {t}")
            with col2:
                st.write("**Quarter-Finals**")
                for t in df_probs.nlargest(8, 'QF')['Team']: st.write(f"- {t}")
            with col3:
                st.write("**Semi-Finals**")
                for t in df_probs.nlargest(4, 'SF')['Team']: st.write(f"- {t}")
            with col4:
                st.write("**Finalists & Champion**")
                st.write(f"🏆 **{df_probs.iloc[0]['Team']}**")
                st.write(f"🥈 {df_probs.iloc[1]['Team']}")
            
else:
    st.error(f"Could not find fixtures spreadsheet at target path: `{file_path}`. Please verify your folder and file are inside 'data/fixtures.xlsx'.")