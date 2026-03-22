import time, json
import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

st.set_page_config(
    page_title="ISA Mission Control",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
  .main { background: #0a0f1e; }
  .stApp { background: #0a0f1e; color: #e0e6f0; }
  h1,h2,h3 { color: #4fc3f7 !important; }
  .metric-card {
    background: #121929; border: 1px solid #1e3a5f;
    border-radius: 10px; padding: 16px; text-align: center;
  }
  .risk-LOW      { color: #1D9E75; font-weight: 700; font-size: 1.8rem; }
  .risk-MEDIUM   { color: #EF9F27; font-weight: 700; font-size: 1.8rem; }
  .risk-HIGH     { color: #E24B4A; font-weight: 700; font-size: 1.8rem; }
  .risk-CRITICAL { color: #ff1744; font-weight: 700; font-size: 1.8rem;
                   animation: pulse 0.8s infinite alternate; }
  @keyframes pulse { from{opacity:1} to{opacity:0.5} }
  .decision-box {
    background: #121929; border-left: 4px solid #4fc3f7;
    padding: 10px 14px; border-radius: 6px;
    font-family: monospace; font-size: 0.9rem;
  }
  div[data-testid="stMetricValue"] { color: #4fc3f7 !important; }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    df = pd.read_csv("test_results.csv")
    with open("metrics.json") as f:
        metrics = json.load(f)
    return df, metrics

df, metrics = load_data()

SENSOR_COLS = [c for c in df.columns
               if c.startswith("s") and c not in
               ["s1","s5","s6","s10","s16","s18","s19"]]

st.sidebar.image("https://upload.wikimedia.org/wikipedia/commons/thumb/b/b9/ISA-Badge.svg/200px-ISA-Badge.svg.png",
                 width=80, caption="India Space Academy")
st.sidebar.title("🛰️ Mission Control")
st.sidebar.markdown("---")

units = sorted(df["unit"].unique())
sel_unit = st.sidebar.selectbox("Select Engine Unit", units)
replay_mode = st.sidebar.toggle("▶ Replay mode (simulate live)", value=False)
replay_speed = st.sidebar.slider("Replay speed", 0.02, 0.3, 0.08, 0.01)

st.sidebar.markdown("---")
st.sidebar.markdown("**Communication delay:** 5 min (Mars-like)")
st.sidebar.markdown("**Dataset:** NASA CMAPSS FD001")
st.sidebar.markdown("**Sensors active:** 14 / 21")

st.title("🛰️ ISA Deep Space Mission Control")
st.caption("AI-Based Real-Time Anomaly Detection & Autonomous Decision Support")
st.markdown("---")

c1,c2,c3,c4,c5 = st.columns(5)
unit_df = df[df["unit"] == sel_unit]
last_row = unit_df.iloc[-1]

c1.metric("Engine Unit",   f"#{sel_unit}")
c2.metric("Total Cycles",  int(unit_df["cycle"].max()))
c3.metric("LSTM RUL",      f"{last_row['lstm_rul']:.0f} cycles")
c4.metric("Risk Score",    f"{last_row['risk_score']:.3f}")
c5.metric("Risk Level",    last_row["risk_level"])

st.markdown("---")

col_left, col_right = st.columns([2,1])

with col_left:
    tab1, tab2, tab3 = st.tabs(["📉 Sensor Feed","🔍 Anomaly Score","⚠️ Risk Score"])

    with tab1:
        sel_sensors = st.multiselect(
            "Sensors", SENSOR_COLS,
            default=SENSOR_COLS[:4]
        )
        if sel_sensors:
            fig = go.Figure()
            for s in sel_sensors:
                fig.add_trace(go.Scatter(
                    x=unit_df["cycle"], y=unit_df[s],
                    name=s, mode="lines", line=dict(width=1.2)
                ))
            fig.update_layout(
                template="plotly_dark", height=300,
                plot_bgcolor="#0a0f1e", paper_bgcolor="#0a0f1e",
                margin=dict(t=20,b=30,l=40,r=20),
                legend=dict(orientation="h",y=-0.3)
            )
            st.plotly_chart(fig, use_container_width=True)

    with tab2:
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=unit_df["cycle"], y=unit_df["iso_score"],
            name="Isolation Forest", line=dict(color="#4fc3f7",width=1.5)
        ))
        fig2.add_trace(go.Scatter(
            x=unit_df["cycle"], y=unit_df["ae_score"],
            name="Autoencoder", line=dict(color="#ef9a9a",width=1.5)
        ))
        fig2.add_hline(y=0.6, line_dash="dash",
                       line_color="#EF9F27", annotation_text="Alert threshold")
        fig2.update_layout(
            template="plotly_dark", height=300,
            plot_bgcolor="#0a0f1e", paper_bgcolor="#0a0f1e",
            margin=dict(t=20,b=30,l=40,r=20)
        )
        st.plotly_chart(fig2, use_container_width=True)

    with tab3:
        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(
            x=unit_df["cycle"], y=unit_df["risk_score"],
            fill="tozeroy",
            line=dict(color="#E24B4A",width=1.5)
        ))
        for y_val, col, lbl in [(0.30,"#1D9E75","LOW"),
                                 (0.60,"#EF9F27","MEDIUM"),
                                 (0.80,"#E24B4A","HIGH")]:
            fig3.add_hline(y=y_val, line_dash="dot",
                           line_color=col, annotation_text=lbl)
        fig3.update_layout(
            template="plotly_dark", height=300,
            plot_bgcolor="#0a0f1e", paper_bgcolor="#0a0f1e",
            margin=dict(t=20,b=30,l=40,r=20)
        )
        st.plotly_chart(fig3, use_container_width=True)

with col_right:
    st.subheader("🎯 RUL Gauge")
    rul_val = float(last_row["lstm_rul"])
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=rul_val,
        number={"suffix":" cycles","font":{"color":"#4fc3f7","size":24}},
        gauge={
            "axis":{"range":[0,125],"tickcolor":"#e0e6f0"},
            "bar":{"color":"#4fc3f7"},
            "steps":[
                {"range":[0,30],  "color":"#3d0000"},
                {"range":[30,80], "color":"#2d2500"},
                {"range":[80,125],"color":"#002d1a"},
            ],
            "threshold":{
                "line":{"color":"#E24B4A","width":3},
                "thickness":0.75,"value":30
            }
        }
    ))
    fig_gauge.update_layout(
        template="plotly_dark", height=220,
        plot_bgcolor="#0a0f1e", paper_bgcolor="#0a0f1e",
        margin=dict(t=20,b=10,l=20,r=20)
    )
    st.plotly_chart(fig_gauge, use_container_width=True)

    st.subheader("🤖 AI Decision")
    risk_lv = last_row["risk_level"]
    risk_sc = last_row["risk_score"]
    st.markdown(f'<div class="risk-{risk_lv}">{risk_lv}  ({risk_sc:.3f})</div>',
                unsafe_allow_html=True)
    st.markdown(f'<div class="decision-box">→ {last_row["decision"]}</div>',
                unsafe_allow_html=True)

    st.markdown("")
    st.subheader("📊 Risk Distribution")
    risk_counts = df["risk_level"].value_counts().reset_index()
    fig_pie = px.pie(risk_counts, names="risk_level", values="count",
                     color="risk_level",
                     color_discrete_map={"LOW":"#1D9E75","MEDIUM":"#EF9F27",
                                         "HIGH":"#E24B4A","CRITICAL":"#A32D2D"})
    fig_pie.update_layout(
        template="plotly_dark", height=230,
        plot_bgcolor="#0a0f1e", paper_bgcolor="#0a0f1e",
        margin=dict(t=10,b=10,l=10,r=10),
        showlegend=True,
        legend=dict(font=dict(size=10))
    )
    st.plotly_chart(fig_pie, use_container_width=True)

st.markdown("---")

st.subheader("📈 Model Performance Metrics")
rows = []
for model, m in metrics.items():
    rows.append({
        "Model": model,
        "ROC-AUC": m.get("ROC-AUC","—"),
        "F1": m.get("F1","—"),
        "Precision": m.get("Precision","—"),
        "Recall": m.get("Recall","—"),
        "False Alarm Rate": m.get("False Alarm Rate","—"),
        "RMSE": m.get("RMSE","—"),
    })
st.dataframe(pd.DataFrame(rows).set_index("Model"), use_container_width=True)

st.markdown("---")
st.subheader("📋 Decision Log (last 20 critical/high events)")
critical_df = df[(df["unit"]==sel_unit) &
                 (df["risk_level"].isin(["HIGH","CRITICAL"]))].tail(20)
if len(critical_df):
    st.dataframe(
        critical_df[["cycle","risk_score","risk_level","decision"]
                   ].rename(columns={"cycle":"Cycle","risk_score":"Risk",
                                      "risk_level":"Level","decision":"AI Decision"}),
        use_container_width=True
    )
else:
    st.info("No HIGH/CRITICAL events for this engine unit.")

if replay_mode:
    st.markdown("---")
    st.subheader("▶ Live Replay — Simulating Deep Space Telemetry Feed")
    replay_ph = st.empty()
    log_ph    = st.empty()
    rows_unit = df[df["unit"]==sel_unit].reset_index(drop=True)
    log_lines = []
    for i in range(len(rows_unit)):
        row = rows_unit.iloc[i]
        lvl = row["risk_level"]
        color = {"LOW":"🟢","MEDIUM":"🟡","HIGH":"🔴","CRITICAL":"🔴🔴"}[lvl]
        log_lines.append(
            f"{color} Cycle {int(row.cycle):4d} | "
            f"Risk={row.risk_score:.3f} | {lvl:8s} | RUL≈{row.lstm_rul:.0f}"
        )
        if len(log_lines) > 15:
            log_lines = log_lines[-15:]
        replay_ph.metric(
            f"Cycle {int(row.cycle)}",
            f"Risk: {row.risk_score:.3f}  |  {lvl}",
            f"RUL ≈ {row.lstm_rul:.0f} cycles"
        )
        log_ph.code("\n".join(log_lines), language=None)
        time.sleep(replay_speed)
    st.success("Replay complete!")
