import streamlit as st
import pandas as pd
import joblib

# 1. Page Configuration
st.set_page_config(page_title="Momentum Predictor", layout="wide")

st.title("⚽ Momentum: Live Sports Win-Probability Predictor")
st.markdown("Enter the current match statistics to get real-time win probabilities.")

# 2. Load the Model (The 'Brain')
# We use st.cache_resource so the website only loads the model once, making it fast!
@st.cache_resource
def load_model():
    return joblib.load('xgboost_momentum_model.pkl')

model = load_model()

# 3. Setup the User Interface
col1, col2 = st.columns(2)

with col1:
    st.header("Home Team")
    home_elo = st.number_input("Home Elo Rating", value=1500, step=10)
    form3_home = st.number_input("Home Form (Last 3 Games)", value=1.5, step=0.1)
    form5_home = st.number_input("Home Form (Last 5 Games)", value=2.0, step=0.1)

with col2:
    st.header("Away Team")
    away_elo = st.number_input("Away Elo Rating", value=1500, step=10)
    form3_away = st.number_input("Away Form (Last 3 Games)", value=1.5, step=0.1)
    form5_away = st.number_input("Away Form (Last 5 Games)", value=2.0, step=0.1)

# 4. Create the Prediction Button
if st.button("Calculate Live Probability"):
    with st.spinner("Analyzing Momentum..."):
        # Format the user inputs exactly how the model expects them
        input_data = pd.DataFrame([{
            "HomeElo": home_elo,
            "AwayElo": away_elo,
            "Form3Home": form3_home,
            "Form5Home": form5_home,
            "Form3Away": form3_away,
            "Form5Away": form5_away
        }])
        
        # Make the prediction directly inside Streamlit
        probabilities = model.predict_proba(input_data)[0]
        
        home_win_prob = round(float(probabilities[2]) * 100, 2)
        draw_prob = round(float(probabilities[1]) * 100, 2)
        away_win_prob = round(float(probabilities[0]) * 100, 2)
        
        st.success("Prediction Complete!")
        
        # Display the Results
        res_col1, res_col2, res_col3 = st.columns(3)
        res_col1.metric("Home Win", f"{home_win_prob}%")
        res_col2.metric("Draw", f"{draw_prob}%")
        res_col3.metric("Away Win", f"{away_win_prob}%")
        
        # Create a simple bar chart
        chart_data = pd.DataFrame(
            [home_win_prob, draw_prob, away_win_prob],
            index=["Home Win", "Draw", "Away Win"],
            columns=["Probability %"]
        )
        st.bar_chart(chart_data)