import streamlit as st
import pandas as pd
import requests
import joblib
import os
from dotenv import load_dotenv

# --- 1. CONFIGURATION & API KEY ---
load_dotenv()

# Option A: Reads from .env file
API_TOKEN = os.getenv("API_TOKEN")

# Option B: If your .env file isn't loading, uncomment the line below to hardcode it:
# API_TOKEN = "5fa9cc0987e54d07ba63f4bb42da6d3f"

if not API_TOKEN:
    st.error("Error: API_TOKEN not found! Check your .env file or uncomment the hardcoded option.")

st.set_page_config(page_title="Momentum V2", layout="wide")
st.title("⚽ Momentum V2: Automated Live Predictor")

TEAM_DATA = {
    "Arsenal FC": {"id": 57, "elo": 1950},
    "Aston Villa FC": {"id": 58, "elo": 1820},
    "Chelsea FC": {"id": 61, "elo": 1810},
    "Everton FC": {"id": 62, "elo": 1650},
    "Liverpool FC": {"id": 64, "elo": 1960},
    "Manchester City FC": {"id": 65, "elo": 2040},
    "Manchester United FC": {"id": 66, "elo": 1780},
    "Newcastle United FC": {"id": 67, "elo": 1830},
    "Tottenham Hotspur FC": {"id": 73, "elo": 1800},
    "Wolverhampton Wanderers FC": {"id": 76, "elo": 1680}
}

# --- 2. LOAD MODEL ---
@st.cache_resource
def load_model():
    return joblib.load('xgboost_momentum_model.pkl')

model = load_model()

# --- 3. DIAGNOSTIC DATA FETCHER ---
@st.cache_data(ttl=3600) 
def get_live_form(team_id, team_name):
    url = f"https://api.football-data.org/v4/teams/{team_id}/matches?status=FINISHED&limit=10"
    headers = {"X-Auth-Token": API_TOKEN}
    
    try:
        response = requests.get(url, headers=headers)
        if response.status_code != 200:
            # Captures the explicit reason from the API
            return None, f"HTTP {response.status_code} - {response.text}"
    except Exception as e:
        return None, f"Connection Error: {str(e)}"
            
    matches = response.json().get('matches', [])
    if not matches:
        return (0.0, 0.0), None
        
    points = []
    for m in matches:
        winner = m['score']['winner'] 
        is_home = (m['homeTeam']['id'] == team_id)
        
        if winner == 'DRAW':
            points.append(1)
        elif (winner == 'HOME_TEAM' and is_home) or (winner == 'AWAY_TEAM' and not is_home):
            points.append(3)
        else:
            points.append(0)
            
    points_3 = points[:3]
    points_5 = points[:5]
    
    form3 = sum(points_3) / len(points_3) if points_3 else 0.0
    form5 = sum(points_5) / len(points_5) if points_5 else 0.0
    
    return (round(form3, 2), round(form5, 2)), None

# --- 4. UI ---
col1, col2 = st.columns(2)
with col1:
    home_team_name = st.selectbox("Select Home Team", list(TEAM_DATA.keys()), key="home_select")
    home_elo = TEAM_DATA[home_team_name]["elo"]
    st.write(f"Auto-filled Elo: {home_elo}")

with col2:
    away_team_name = st.selectbox("Select Away Team", list(TEAM_DATA.keys()), key="away_select")
    away_elo = TEAM_DATA[away_team_name]["elo"]
    st.write(f"Auto-filled Elo: {away_elo}")

# --- 5. THE PREDICTION ENGINE ---
if st.button("Fetch Live Data & Predict!", type="primary"):
    with st.spinner("Analyzing momentum..."):
        home_res, home_err = get_live_form(TEAM_DATA[home_team_name]["id"], home_team_name)
        away_res, away_err = get_live_form(TEAM_DATA[away_team_name]["id"], away_team_name)
        
        # Display the real error if one occurred
        if home_err:
            st.error(f"❌ Home Team Fetch Failed: {home_err}")
        elif away_err:
            st.error(f"❌ Away Team Fetch Failed: {away_err}")
        elif home_res is None or away_res is None:
            st.warning("⚠️ No match data returned from the API.")
        else:
            h_f3, h_f5 = home_res
            a_f3, a_f5 = away_res
            
            input_df = pd.DataFrame([{
                "HomeElo": home_elo, 
                "AwayElo": away_elo, 
                "Form3Home": h_f3, 
                "Form5Home": h_f5, 
                "Form3Away": a_f3, 
                "Form5Away": a_f5
            }])
            
            probs = model.predict_proba(input_df)[0]
            
            away_win_prob = round(float(probs[0]) * 100, 2)
            draw_prob = round(float(probs[1]) * 100, 2)
            home_win_prob = round(float(probs[2]) * 100, 2)
            
            st.success("Analysis Complete!")
            
            res_col1, res_col2, res_col3 = st.columns(3)
            res_col1.metric(f"{home_team_name} Win", f"{home_win_prob}%")
            res_col2.metric("Draw", f"{draw_prob}%")
            res_col3.metric(f"{away_team_name} Win", f"{away_win_prob}%")
            
            chart_data = pd.DataFrame(
                [home_win_prob, draw_prob, away_win_prob],
                index=["Home Win", "Draw", "Away Win"],
                columns=["Probability %"]
            )
            st.bar_chart(chart_data)
