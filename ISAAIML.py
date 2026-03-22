import os, sys, warnings, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (classification_report, confusion_matrix,
                              roc_auc_score, precision_recall_curve,
                              f1_score, precision_score, recall_score)
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

warnings.filterwarnings("ignore")
tf.get_logger().setLevel("ERROR")

DATA_DIR   = "archive/CMaps"
RESULTS    = "results"
WINDOW     = 30
MAX_RUL    = 125
EPOCHS_AE  = 30
EPOCHS_LSTM= 20
SEED       = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

os.makedirs(RESULTS, exist_ok=True)

COLS = (["unit","cycle"] +
        [f"op{i}" for i in range(1,4)] +
        [f"s{i}"  for i in range(1,22)])

DROP_SENSORS = ["s1","s5","s6","s10","s16","s18","s19"]

SENSOR_COLS = [c for c in [f"s{i}" for i in range(1,22)]
               if c not in DROP_SENSORS]


print("\n" + "="*60)
print("  STEP 1 — Loading & preprocessing CMAPSS FD001")
print("="*60)

def load_cmapss(split="train"):
    path = os.path.join(DATA_DIR, f"{split}_FD001.txt")
    df = pd.read_csv(path, sep=r"\s+", header=None, names=COLS)
    df.drop(columns=DROP_SENSORS + ["op1","op2","op3"], inplace=True)
    return df

train_df = load_cmapss("train")
test_df  = load_cmapss("test")

rul_path = os.path.join(DATA_DIR, "RUL_FD001.txt")
rul_true = pd.read_csv(rul_path, header=None, names=["RUL_true"])

max_cycle = train_df.groupby("unit")["cycle"].max().reset_index()
max_cycle.columns = ["unit","max_cycle"]
train_df  = train_df.merge(max_cycle, on="unit")
train_df["RUL"] = (train_df["max_cycle"] - train_df["cycle"]).clip(upper=MAX_RUL)
train_df.drop(columns=["max_cycle"], inplace=True)

max_cycle_test = test_df.groupby("unit")["cycle"].max().reset_index()
max_cycle_test.columns = ["unit","max_cycle"]
test_df = test_df.merge(max_cycle_test, on="unit")
test_df["RUL_to_end"] = test_df["max_cycle"] - test_df["cycle"]
rul_true["unit"] = range(1, len(rul_true)+1)
test_df = test_df.merge(rul_true, on="unit")
test_df["RUL"] = (test_df["RUL_to_end"] + test_df["RUL_true"]).clip(upper=MAX_RUL)
test_df.drop(columns=["max_cycle","RUL_to_end","RUL_true"], inplace=True)

scaler = MinMaxScaler()
train_df[SENSOR_COLS] = scaler.fit_transform(train_df[SENSOR_COLS])
test_df[SENSOR_COLS]  = scaler.transform(test_df[SENSOR_COLS])

train_df["anomaly"] = (train_df["RUL"] < 30).astype(int)
test_df["anomaly"]  = (test_df["RUL"]  < 30).astype(int)

print(f"  Train rows : {len(train_df):,}  |  Anomaly % : "
      f"{train_df['anomaly'].mean()*100:.1f}%")
print(f"  Test  rows : {len(test_df):,}   |  Anomaly % : "
      f"{test_df['anomaly'].mean()*100:.1f}%")
print("  Preprocessing complete ✓")


print("\n" + "="*60)
print("  STEP 2 — Isolation Forest (anomaly detection)")
print("="*60)

X_train_if = train_df[SENSOR_COLS].values
X_test_if  = test_df[SENSOR_COLS].values
y_test     = test_df["anomaly"].values

iso = IsolationForest(n_estimators=200, contamination=0.05,
                      random_state=SEED, n_jobs=-1)
iso.fit(X_train_if)

iso_scores = -iso.score_samples(X_test_if)
iso_scores_norm = (iso_scores - iso_scores.min()) / (iso_scores.max() - iso_scores.min())

iso_preds  = (iso.predict(X_test_if) == -1).astype(int)

iso_roc  = roc_auc_score(y_test, iso_scores)
iso_f1   = f1_score(y_test, iso_preds)
iso_prec = precision_score(y_test, iso_preds)
iso_rec  = recall_score(y_test, iso_preds)
cm_iso   = confusion_matrix(y_test, iso_preds)
tn,fp,fn,tp = cm_iso.ravel()
iso_far  = fp / (fp + tn) if (fp+tn) > 0 else 0

print(f"  ROC-AUC : {iso_roc:.4f}")
print(f"  F1      : {iso_f1:.4f}  |  Precision : {iso_prec:.4f}  "
      f"|  Recall : {iso_rec:.4f}")
print(f"  False Alarm Rate : {iso_far:.4f}")

sample_unit = test_df["unit"].unique()[0]
mask = test_df["unit"] == sample_unit
fig, ax = plt.subplots(figsize=(10,4))
cycles = test_df.loc[mask,"cycle"].values
scores = iso_scores_norm[mask]
ax.plot(cycles, scores, color="#185FA5", lw=1.5, label="Anomaly score")
ax.axhline(0.6, color="#E24B4A", lw=1, ls="--", label="Alert threshold")
ax.fill_between(cycles, scores, 0.6,
                where=(scores > 0.6), alpha=0.25, color="#E24B4A")
ax.set_xlabel("Engine cycle", fontsize=11)
ax.set_ylabel("Normalised anomaly score", fontsize=11)
ax.set_title(f"Isolation Forest — Anomaly Score (Engine #{sample_unit})",
             fontsize=12, fontweight="bold")
ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{RESULTS}/01_isolation_forest_score.png", dpi=150)
plt.close()
print("  Plot saved → results/01_isolation_forest_score.png")


print("\n" + "="*60)
print("  STEP 3 — Autoencoder (deep anomaly detection)")
print("="*60)

X_train_normal = train_df.loc[train_df["anomaly"]==0, SENSOR_COLS].values
n_features = X_train_normal.shape[1]

def build_autoencoder(n_feat):
    inp = keras.Input(shape=(n_feat,))
    x = layers.Dense(10, activation="relu")(inp)
    x = layers.Dense(6,  activation="relu")(x)
    x = layers.Dense(4,  activation="relu")(x)
    x = layers.Dense(6,  activation="relu")(x)
    x = layers.Dense(10, activation="relu")(x)
    out = layers.Dense(n_feat, activation="sigmoid")(x)
    m = keras.Model(inp, out)
    m.compile(optimizer="adam", loss="mse")
    return m

ae = build_autoencoder(n_features)
history_ae = ae.fit(
    X_train_normal, X_train_normal,
    epochs=EPOCHS_AE, batch_size=256,
    validation_split=0.1,
    verbose=0,
    callbacks=[keras.callbacks.EarlyStopping(patience=5,
               restore_best_weights=True)]
)

recon   = ae.predict(X_test_if, verbose=0)
ae_mse  = np.mean((X_test_if - recon)**2, axis=1)

recon_train = ae.predict(X_train_normal, verbose=0)
ae_mse_train = np.mean((X_train_normal - recon_train)**2, axis=1)
ae_threshold = np.percentile(ae_mse_train, 95)

ae_preds = (ae_mse > ae_threshold).astype(int)
ae_mse_norm = (ae_mse - ae_mse.min()) / (ae_mse.max() - ae_mse.min())

ae_roc  = roc_auc_score(y_test, ae_mse)
ae_f1   = f1_score(y_test, ae_preds)
ae_prec = precision_score(y_test, ae_preds)
ae_rec  = recall_score(y_test, ae_preds)
cm_ae   = confusion_matrix(y_test, ae_preds)
tn2,fp2,fn2,tp2 = cm_ae.ravel()
ae_far  = fp2 / (fp2+tn2) if (fp2+tn2) > 0 else 0

print(f"  Threshold (95th pct) : {ae_threshold:.6f}")
print(f"  ROC-AUC : {ae_roc:.4f}")
print(f"  F1      : {ae_f1:.4f}  |  Precision : {ae_prec:.4f}  "
      f"|  Recall : {ae_rec:.4f}")
print(f"  False Alarm Rate : {ae_far:.4f}")

fig, axes = plt.subplots(1,2, figsize=(12,4))
axes[0].plot(history_ae.history["loss"],     label="Train loss", color="#185FA5")
axes[0].plot(history_ae.history["val_loss"], label="Val loss",   color="#E24B4A")
axes[0].set_title("Autoencoder Training Loss"); axes[0].legend(); axes[0].grid(alpha=0.3)

axes[1].hist(ae_mse_train, bins=60, color="#1D9E75", alpha=0.7, label="Normal")
axes[1].hist(ae_mse[y_test==1], bins=60, color="#E24B4A", alpha=0.6, label="Anomaly")
axes[1].axvline(ae_threshold, color="black", lw=1.5, ls="--", label=f"Threshold={ae_threshold:.4f}")
axes[1].set_title("Reconstruction Error Distribution")
axes[1].set_xlabel("MSE"); axes[1].legend(); axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(f"{RESULTS}/02_autoencoder.png", dpi=150)
plt.close()
print("  Plot saved → results/02_autoencoder.png")


print("\n" + "="*60)
print("  STEP 4 — LSTM (Remaining Useful Life prediction)")
print("="*60)

def make_sequences(df, window=WINDOW):
    X, y = [], []
    for unit in df["unit"].unique():
        u = df[df["unit"]==unit][SENSOR_COLS + ["RUL"]].values
        for i in range(len(u) - window):
            X.append(u[i:i+window, :len(SENSOR_COLS)])
            y.append(u[i+window, -1])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

print("  Building sequences (may take ~30 sec) …")
X_tr, y_tr = make_sequences(train_df)
X_te, y_te = make_sequences(test_df)
print(f"  Train sequences : {X_tr.shape}  |  Test : {X_te.shape}")

def build_lstm(n_feat, window):
    inp = keras.Input(shape=(window, n_feat))
    x = layers.LSTM(64, return_sequences=True)(inp)
    x = layers.Dropout(0.2)(x)
    x = layers.LSTM(32)(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(16, activation="relu")(x)
    out = layers.Dense(1)(x)
    m = keras.Model(inp, out)
    m.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return m

lstm = build_lstm(n_features, WINDOW)
history_lstm = lstm.fit(
    X_tr, y_tr,
    epochs=EPOCHS_LSTM, batch_size=256,
    validation_split=0.1,
    verbose=0,
    callbacks=[keras.callbacks.EarlyStopping(patience=5,
               restore_best_weights=True)]
)

y_pred = lstm.predict(X_te, verbose=0).flatten()
y_pred = np.clip(y_pred, 0, MAX_RUL)

lstm_rmse = np.sqrt(np.mean((y_te - y_pred)**2))
lstm_mae  = np.mean(np.abs(y_te - y_pred))
print(f"  RMSE : {lstm_rmse:.2f}  |  MAE : {lstm_mae:.2f}")

test_units = test_df["unit"].unique()
fig, axes = plt.subplots(2,2, figsize=(14,8))
axes = axes.flatten()
ptr = 0
for i, unit in enumerate(test_units[:4]):
    mask = (test_df["unit"]==unit).values
    seq_mask = mask[WINDOW:]
    n = min(seq_mask.sum(), len(y_pred)-ptr)
    actual = y_te[ptr:ptr+n]
    predicted = y_pred[ptr:ptr+n]
    axes[i].plot(actual,    label="True RUL",      color="#185FA5", lw=1.5)
    axes[i].plot(predicted, label="Predicted RUL", color="#E24B4A", lw=1.5, ls="--")
    axes[i].axhline(30, color="#EF9F27", lw=1, ls=":", label="Alert zone (<30)")
    axes[i].set_title(f"Engine #{unit}")
    axes[i].set_xlabel("Step"); axes[i].set_ylabel("RUL (cycles)")
    axes[i].legend(fontsize=8); axes[i].grid(alpha=0.3)
    ptr += n

plt.suptitle(f"LSTM RUL Prediction  |  RMSE={lstm_rmse:.2f}",
             fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{RESULTS}/03_lstm_rul.png", dpi=150)
plt.close()
print("  Plot saved → results/03_lstm_rul.png")


print("\n" + "="*60)
print("  STEP 5 — Risk scoring & autonomous decision logic")
print("="*60)

n_test_rows = len(test_df)
rul_col = test_df["RUL"].values

lstm_rul_map = {}
ptr = 0
for unit in test_df["unit"].unique():
    mask = (test_df["unit"]==unit).values
    seq_mask = mask[WINDOW:]
    n = seq_mask.sum()
    if n > 0:
        preds_unit = y_pred[ptr:ptr+n]
        idxs = np.where(mask)[0][WINDOW:]
        for j, idx in enumerate(idxs):
            if j < len(preds_unit):
                lstm_rul_map[idx] = preds_unit[j]
    ptr += n

lstm_rul_arr = np.array([lstm_rul_map.get(i, rul_col[i]) for i in range(n_test_rows)])

def compute_risk(anomaly_score_norm, predicted_rul, max_rul=MAX_RUL):
    rul_factor = 1.0 - (predicted_rul / max_rul)
    risk = 0.5 * anomaly_score_norm + 0.5 * rul_factor
    return float(np.clip(risk, 0, 1))

def risk_level(score):
    if score < 0.30: return "LOW",      "#1D9E75"
    if score < 0.60: return "MEDIUM",   "#EF9F27"
    if score < 0.80: return "HIGH",     "#E24B4A"
    return             "CRITICAL",      "#A32D2D"

def decide_action(level):
    actions = {
        "LOW":      "Continue normal operation. Log sensor data.",
        "MEDIUM":   "Increase monitoring frequency. Run diagnostics.",
        "HIGH":     "Switch to redundant subsystem. Alert ground station.",
        "CRITICAL": "Shutdown primary subsystem. Activate backup. "
                    "Emergency transmission to ground (5-min comm delay).",
    }
    return actions[level]

ensemble_score = 0.5*iso_scores_norm + 0.5*ae_mse_norm

risk_scores = np.array([
    compute_risk(ensemble_score[i], lstm_rul_arr[i])
    for i in range(n_test_rows)
])
test_df["risk_score"]      = risk_scores
test_df["iso_score"]       = iso_scores_norm
test_df["ae_score"]        = ae_mse_norm
test_df["lstm_rul"]        = lstm_rul_arr
test_df["ensemble_score"]  = ensemble_score
test_df["risk_level"]      = [risk_level(r)[0] for r in risk_scores]
test_df["decision"]        = [decide_action(risk_level(r)[0]) for r in risk_scores]

counts = test_df["risk_level"].value_counts()
print("  Risk level distribution:")
for lvl in ["LOW","MEDIUM","HIGH","CRITICAL"]:
    print(f"    {lvl:10s}: {counts.get(lvl,0):>6,} rows")

fig, axes = plt.subplots(1,2, figsize=(13,5))
colors = {"LOW":"#1D9E75","MEDIUM":"#EF9F27","HIGH":"#E24B4A","CRITICAL":"#A32D2D"}
lvls = [l for l in ["LOW","MEDIUM","HIGH","CRITICAL"] if l in counts]
axes[0].bar(lvls, [counts[l] for l in lvls],
            color=[colors[l] for l in lvls], edgecolor="white", width=0.5)
axes[0].set_title("Risk Level Distribution (test set)")
axes[0].set_ylabel("Number of time steps"); axes[0].grid(axis="y", alpha=0.3)

sample_unit2 = test_df["unit"].unique()[2]
mask2 = test_df["unit"] == sample_unit2
sub = test_df[mask2]
axes[1].plot(sub["cycle"].values, sub["risk_score"].values,
             color="#185FA5", lw=1.5)
for thr, col in [(0.30,"#1D9E75"),(0.60,"#EF9F27"),(0.80,"#E24B4A")]:
    axes[1].axhline(thr, color=col, lw=0.8, ls="--")
axes[1].set_title(f"Risk Score over Time — Engine #{sample_unit2}")
axes[1].set_xlabel("Cycle"); axes[1].set_ylabel("Risk score")
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(f"{RESULTS}/04_risk_scoring.png", dpi=150)
plt.close()
print("  Plot saved → results/04_risk_scoring.png")


print("\n" + "="*60)
print("  STEP 6 — Confusion matrices & final metrics table")
print("="*60)

risk_preds = (test_df["risk_score"] > 0.60).astype(int).values

fig, axes = plt.subplots(1,3, figsize=(15,5))
for ax, cm, title in zip(axes,
        [cm_iso, cm_ae, confusion_matrix(y_test, risk_preds)],
        ["Isolation Forest","Autoencoder","Risk Ensemble"]):
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0,1]); ax.set_yticks([0,1])
    ax.set_xticklabels(["Normal","Anomaly"]); ax.set_yticklabels(["Normal","Anomaly"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(title, fontweight="bold")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i,j]), ha="center", va="center",
                    fontsize=14, fontweight="bold",
                    color="white" if cm[i,j] > cm.max()/2 else "black")

plt.suptitle("Confusion Matrices — All Models", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{RESULTS}/05_confusion_matrices.png", dpi=150)
plt.close()
print("  Plot saved → results/05_confusion_matrices.png")

ens_f1   = f1_score(y_test, risk_preds)
ens_prec = precision_score(y_test, risk_preds)
ens_rec  = recall_score(y_test, risk_preds)
ens_roc  = roc_auc_score(y_test, risk_scores)
tn3,fp3,fn3,tp3 = confusion_matrix(y_test, risk_preds).ravel()
ens_far  = fp3/(fp3+tn3) if (fp3+tn3)>0 else 0

metrics = {
    "Isolation Forest": {"ROC-AUC":iso_roc, "F1":iso_f1,
                          "Precision":iso_prec, "Recall":iso_rec,
                          "False Alarm Rate":iso_far},
    "Autoencoder":      {"ROC-AUC":ae_roc,  "F1":ae_f1,
                          "Precision":ae_prec, "Recall":ae_rec,
                          "False Alarm Rate":ae_far},
    "Risk Ensemble":    {"ROC-AUC":ens_roc, "F1":ens_f1,
                          "Precision":ens_prec, "Recall":ens_rec,
                          "False Alarm Rate":ens_far},
    "LSTM (RUL)":       {"RMSE":lstm_rmse, "MAE":lstm_mae,
                          "ROC-AUC":"—","F1":"—","Precision":"—",
                          "Recall":"—","False Alarm Rate":"—"},
}

print("\n  ─── FINAL METRICS TABLE ───")
print(f"  {'Model':<22} {'ROC-AUC':>8} {'F1':>7} {'Precision':>10} "
      f"{'Recall':>8} {'FAR':>8}")
print("  " + "─"*68)
for model, m in metrics.items():
    roc = f"{m['ROC-AUC']:.4f}" if isinstance(m['ROC-AUC'], float) else m['ROC-AUC']
    f1  = f"{m['F1']:.4f}"      if isinstance(m['F1'], float)      else m['F1']
    pr  = f"{m['Precision']:.4f}" if isinstance(m['Precision'],float) else m['Precision']
    re  = f"{m['Recall']:.4f}"  if isinstance(m['Recall'], float)  else m['Recall']
    fa  = f"{m['False Alarm Rate']:.4f}" if isinstance(m['False Alarm Rate'],float) else m['False Alarm Rate']
    if model == "LSTM (RUL)":
        print(f"  {model:<22} {'—':>8} {'—':>7} {'—':>10} {'—':>8} {'—':>8}"
              f"   RMSE={m['RMSE']:.2f}  MAE={m['MAE']:.2f}")
    else:
        print(f"  {model:<22} {roc:>8} {f1:>7} {pr:>10} {re:>8} {fa:>8}")

def to_py(v):
    if isinstance(v, (float, int, np.floating, np.integer)):
        return round(float(v), 4)
    return v

with open("metrics.json","w") as f:
    json.dump({k: {kk: to_py(vv) for kk,vv in v.items()}
               for k,v in metrics.items()}, f, indent=2)

test_df.to_csv("test_results.csv", index=False)
print("\n  metrics.json  saved ✓")
print("  test_results.csv saved ✓")


print("\n" + "="*60)
print("  STEP 7 — Generating Streamlit dashboard (app.py)")
print("="*60)

APP_CODE = '''import time, json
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
c3.metric("LSTM RUL",      f"{last_row[\'lstm_rul\']:.0f} cycles")
c4.metric("Risk Score",    f"{last_row[\'risk_score\']:.3f}")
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
    st.markdown(f\'<div class="risk-{risk_lv}">{risk_lv}  ({risk_sc:.3f})</div>\',
                unsafe_allow_html=True)
    st.markdown(f\'<div class="decision-box">→ {last_row["decision"]}</div>\',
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
        log_ph.code("\\n".join(log_lines), language=None)
        time.sleep(replay_speed)
    st.success("Replay complete!")
'''

with open("app.py","w", encoding="utf-8") as f:
    f.write(APP_CODE)

print("  app.py generated ✓")
print("  Launch with:  streamlit run app.py")


print("\n" + "="*60)
print("  ALL DONE! Summary of generated files:")
print("="*60)
print(f"""
  results/
    01_isolation_forest_score.png
    02_autoencoder.png
    03_lstm_rul.png
    04_risk_scoring.png
    05_confusion_matrices.png

  test_results.csv
  metrics.json
  app.py

  Isolation Forest  ROC-AUC={iso_roc:.4f}  F1={iso_f1:.4f}  FAR={iso_far:.4f}
  Autoencoder       ROC-AUC={ae_roc:.4f}  F1={ae_f1:.4f}  FAR={ae_far:.4f}
  Risk Ensemble     ROC-AUC={ens_roc:.4f}  F1={ens_f1:.4f}  FAR={ens_far:.4f}
  LSTM RUL          RMSE={lstm_rmse:.2f}  MAE={lstm_mae:.2f}
""")