import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import poisson
from tensorflow import keras

ROOT = Path(__file__).resolve().parents[1]
M, D = ROOT / "models" / "saved", ROOT / "app" / "data"
L_FC, L_AE = 12, 8
NAMES = ["Low", "Medium", "High"]
INK, PAPER, CARD, BRICK, TEAL, OCHRE, GRID = "#1E2B33", "#F5F0E6", "#FBF8F1", "#A8472A", "#2F6B6B", "#C28A2C", "#E4DCCB"
SEV_COL = [TEAL, OCHRE, BRICK]

st.set_page_config(page_title="Karachi Crime Analysis", page_icon="🧭", layout="wide")
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:wght@500;700&family=IBM+Plex+Sans:wght@400;500;600&display=swap');
html, body, [class*="css"] {{ font-family: 'IBM Plex Sans', sans-serif; }}
h1, h2, h3 {{ font-family: 'Source Serif 4', serif !important; color: {INK}; letter-spacing: -0.01em; }}
#MainMenu, footer {{ visibility: hidden; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 2rem; max-width: 1150px; }}
[data-testid="stSidebar"] {{ background: {INK}; }}
[data-testid="stSidebar"] * {{ color: #EDE6D6 !important; }}
[data-testid="stMetric"] {{ background: {CARD}; border: 1px solid #D9CFBB; border-left: 5px solid {BRICK};
                            padding: 14px 18px; border-radius: 6px; }}
.kicker {{ text-transform: uppercase; letter-spacing: .14em; font-size: .75rem; color: {BRICK}; font-weight: 600; margin-bottom: -.4rem; }}
.badge {{ display: inline-block; border: 2px solid; border-radius: 4px; padding: 6px 18px; font-family: 'Source Serif 4', serif;
          font-size: 2rem; font-weight: 700; margin: .2rem 0 .8rem 0; background: {CARD}; }}
.note {{ color: #5B6870; font-size: .86rem; border-top: 1px solid {GRID}; padding-top: .6rem; margin-top: .4rem; }}
</style>
""", unsafe_allow_html=True)


def header(kicker, title):
    st.markdown(f"<div class='kicker'>{kicker}</div>", unsafe_allow_html=True)
    st.header(title)


def style(fig, h=400):
    fig.update_layout(height=h, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=CARD,
                      font=dict(family="IBM Plex Sans", color=INK), margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(orientation="h", y=1.12, x=0))
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor="#CFC4AE")
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor="#CFC4AE")
    return fig


@st.cache_resource
def load_models():
    return {"sev": [keras.models.load_model(M / f"severity_mlp_seed{i}.keras") for i in range(3)],
            "gru": keras.models.load_model(M / "GRU.keras"),
            "ae": keras.models.load_model(M / "autoencoder.keras"),
            "scaler": joblib.load(M / "weekly_scaler.joblib")}


@st.cache_data
def load_data():
    return (pd.read_csv(D / "subdivisions.csv"),
            pd.read_csv(D / "weekly_counts.csv", index_col=0, parse_dates=True))


models, (sub, w) = load_models(), load_data()
thr_file = M / "anomaly_threshold.json"
THR = json.load(open(thr_file))["threshold"] if thr_file.exists() else 1.691

st.sidebar.markdown("## Karachi Crime Analysis")
st.sidebar.caption("Deep learning for crime pattern analysis and forecasting")
page = st.sidebar.radio("Navigate", ["Severity predictor", "Weekly forecast", "Anomaly check", "About and limits"],
                        label_visibility="collapsed")
st.sidebar.markdown("---")
st.sidebar.caption("Data: Karachi Synthetic Crime Dataset 2020-2025 (Kaggle, MIT). "
                   "The data is synthetic: nothing here describes real crime.")

if page == "Severity predictor":
    header("Classification", "Incident severity by location")
    c1, c2 = st.columns(2)
    town = c1.selectbox("Town", sorted(sub.TOWN.unique()))
    area = sub[sub.TOWN == town]
    name = c2.selectbox("Subdivision", area.SUBDIVISION)
    r = area[area.SUBDIVISION == name].iloc[0]
    x = [np.array([r.TOWN_ID], dtype="int32"), np.array([r.SUBDIVISION_ID], dtype="int32"),
         np.array([[r.LAT_Z, r.LON_Z]], dtype="float32")]
    p = np.mean([m.predict(x, verbose=0)[0] for m in models["sev"]], axis=0)
    k = int(p.argmax())
    st.markdown(f"<div class='badge' style='color:{SEV_COL[k]}; border-color:{SEV_COL[k]}'>{NAMES[k]} severity</div>",
                unsafe_allow_html=True)
    left, right = st.columns([1, 1])
    fig = go.Figure(go.Bar(y=NAMES, x=p, orientation="h", marker_color=SEV_COL,
                           text=[f"{v:.0%}" for v in p], textposition="outside"))
    fig.update_xaxes(range=[0, 1], title="Probability")
    fig.update_yaxes(autorange="reversed")
    left.plotly_chart(style(fig, 330))
    mp = go.Figure(go.Scattermap(lat=[r.LATITUDE], lon=[r.LONGITUDE], mode="markers",
                                 marker=dict(size=18, color=BRICK), text=[name]))
    mp.update_layout(map=dict(style="carto-positron", center=dict(lat=r.LATITUDE, lon=r.LONGITUDE), zoom=11),
                     height=330, margin=dict(l=0, r=0, t=0, b=0))
    right.plotly_chart(mp)
    st.markdown("<div class='note'>Average of 3 MLPs trained with class weights (test macro-F1 about 0.58). "
                "It describes neighbourhood averages, not individual incidents.</div>", unsafe_allow_html=True)

elif page == "Weekly forecast":
    header("Forecasting", "Next-week incident count")
    towns = list(w.columns)
    town = st.selectbox("Town", towns)
    mu, sd = models["scaler"].loc[town, "mean"], models["scaler"].loc[town, "std"]
    last = ((w[town].values[-L_FC:] - mu) / sd).astype("float32").reshape(1, L_FC, 1)
    pred = float(models["gru"].predict([last, np.array([[towns.index(town)]])], verbose=0)[0, 0] * sd + mu)
    lo, hi = poisson.interval(0.9, max(pred, 0.1))
    nxt = w.index[-1] + pd.Timedelta(days=7)
    c1, c2, c3 = st.columns(3)
    c1.metric(f"Forecast, week ending {nxt.date()}", f"{pred:.1f}")
    c2.metric("90% range (random variation)", f"{int(lo)} to {int(hi)}")
    c3.metric("Town average (training years)", f"{mu:.1f}")
    hist = w[town].iloc[-26:]
    fig = go.Figure()
    fig.add_scatter(x=hist.index, y=hist.values, name="actual", line=dict(color=INK, width=2))
    fig.add_scatter(x=[nxt], y=[pred], name="forecast", mode="markers", marker=dict(size=13, color=BRICK),
                    error_y=dict(type="data", symmetric=False, array=[hi - pred], arrayminus=[pred - lo], color=BRICK))
    fig.add_hline(y=mu, line_dash="dash", line_color=TEAL, annotation_text="town average", annotation_font_color=TEAL)
    fig.update_yaxes(title="Incidents per week")
    st.plotly_chart(style(fig, 420))
    st.markdown("<div class='note'>The GRU matches the town average: weekly counts behave like random Poisson noise, "
                "so no model can predict the week-to-week swings.</div>", unsafe_allow_html=True)

elif page == "Anomaly check":
    header("Anomaly detection", "Unusual-week check")
    town = st.selectbox("Town", list(w.columns))
    mu, sd = models["scaler"].loc[town, "mean"], models["scaler"].loc[town, "std"]
    z = ((w[town].values - mu) / sd).astype("float32")
    win = np.lib.stride_tricks.sliding_window_view(z, L_AE)
    score = ((win - models["ae"].predict(win, verbose=0)) ** 2).mean(axis=1)
    weeks, flagged = w.index[L_AE - 1:], score > THR
    c1, c2 = st.columns(2)
    c1.metric("Flagged windows", f"{int(flagged.sum())} of {len(score)}")
    c2.metric("Threshold (99th percentile of training)", f"{THR:.3f}")
    fig = go.Figure()
    fig.add_scatter(x=weeks, y=score, name="anomaly score", line=dict(color=INK, width=1.8))
    fig.add_scatter(x=weeks[flagged], y=score[flagged], mode="markers", name="flagged",
                    marker=dict(color=BRICK, size=10))
    fig.add_hline(y=THR, line_dash="dash", line_color=BRICK)
    fig.update_yaxes(title="Reconstruction error")
    st.plotly_chart(style(fig, 420))
    st.markdown("<div class='note'>Real data is flagged no more often than simulated random noise "
                "(KS test p = 0.30), so flagged weeks are random fluctuations, not real events.</div>",
                unsafe_allow_html=True)

else:
    header("Summary", "About and limits")
    st.markdown("**Project:** Deep Learning for Crime Pattern Analysis and Forecasting in Karachi (ANN course, Iqra University).")
    res = pd.DataFrame({
        "Task": ["Forecast next-week count", "Severity (Low / Medium / High)", "Crime family (10 classes)",
                 "Crime type (14 common classes)", "Anomaly detection"],
        "Best model": ["GRU = town average", "MLP with embeddings", "Logistic regression", "Logistic regression",
                       "Autoencoder"],
        "Key result": ["Test MAE 3.77 = baseline", "Test macro-F1 0.58 (chance 0.29)", "Test macro-F1 0.23 (chance 0.07)",
                       "Test macro-F1 0.16 (chance 0.05)", "Flag rate same as random noise"]})
    st.dataframe(res, hide_index=True)
    st.markdown("""
**Limitations**
- The dataset is synthetic; weekly counts are consistent with random Poisson noise, so forecasts cannot beat the town average.
- 13 rare crime types each occur in only 1 to 2 subdivisions, which inflates all-class scores.
- Models describe place averages. Using them to direct policing would reinforce place-based bias and must not be done.
""")