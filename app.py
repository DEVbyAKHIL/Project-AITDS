import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
import shap

st.set_page_config(page_title="AI Threat Detection Dashboard", layout="wide")

# =========================================================
# Load model, scaler, feature columns, and dashboard data
# =========================================================
@st.cache_resource
def load_assets():
    model = joblib.load("rf_model.joblib")
    scaler = joblib.load("scaler.joblib")
    feature_cols = joblib.load("feature_cols.joblib")
    df = pd.read_csv("dashboard_data.csv")
    base_cols = [c for c in df.columns if c not in ["true_label", "predicted"]]
    return model, scaler, feature_cols, df, base_cols

model, scaler, feature_cols, df_base, base_cols = load_assets()

# =========================================================
# Sidebar
# =========================================================
st.sidebar.header("Controls")

sim_count = st.sidebar.slider(
    "Attack Simulation: add sampled attack records",
    min_value=0,
    max_value=200,
    value=0,
    step=1
)

st.sidebar.caption(
    "This simulates additional attack cases by sampling existing attack rows "
    "from the dataset, so you can observe how the dashboard metrics change."
)

# =========================================================
# Attack simulation function
# =========================================================
def simulate_attacks(df, n):
    if n <= 0 or not (df["true_label"] == 1).any():
        return df.copy()

    attack_rows = df[df["true_label"] == 1]
    sample_size = min(n, len(attack_rows))

    sampled = attack_rows.sample(sample_size, random_state=42).copy()
    sampled_features = sampled[base_cols].copy()
    sampled_pred = model.predict(sampled_features)

    sim_block = sampled_features.copy()
    sim_block["true_label"] = 1
    sim_block["predicted"] = sampled_pred

    return pd.concat([df, sim_block], ignore_index=True)

df_dash = simulate_attacks(df_base, sim_count)

# =========================================================
# Title and summary metrics
# =========================================================
st.title("AI-Based Network Intrusion Detection Dashboard")

total = int(len(df_dash))
attacks = int((df_dash["true_label"] == 1).sum())
normals = int((df_dash["true_label"] == 0).sum())
accuracy = float((df_dash["true_label"] == df_dash["predicted"]).mean())
precision = precision_score(df_dash["true_label"], df_dash["predicted"], zero_division=0)
recall = recall_score(df_dash["true_label"], df_dash["predicted"], zero_division=0)
f1 = f1_score(df_dash["true_label"], df_dash["predicted"], zero_division=0)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Connections", total)
c2.metric("Attack Records", attacks)
c3.metric("Normal Records", normals)
c4.metric("Accuracy", f"{accuracy:.2%}")

c5, c6, c7 = st.columns(3)
c5.metric("Precision", f"{precision:.2%}")
c6.metric("Recall", f"{recall:.2%}")
c7.metric("F1-Score", f"{f1:.2%}")

# =========================================================
# Recent alerts
# =========================================================
st.subheader("Latest Predicted Alerts (by record order)")
recent_alerts = df_dash[df_dash["predicted"] == 1].tail(10)
st.dataframe(recent_alerts, use_container_width=True, height=260)

# =========================================================
# Confusion matrix
# =========================================================
st.subheader("Confusion Matrix")

cm = confusion_matrix(df_dash["true_label"], df_dash["predicted"])

fig_cm, ax = plt.subplots(figsize=(4, 3))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Normal", "Attack"],
    yticklabels=["Normal", "Attack"],
    ax=ax
)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
st.pyplot(fig_cm)
plt.close(fig_cm)

# =========================================================
# Attack vs normal distribution
# =========================================================
st.subheader("Attack vs Normal Distribution")

counts = df_dash["true_label"].replace({0: "Normal", 1: "Attack"}).value_counts()

fig_pie = px.pie(
    names=counts.index,
    values=counts.values,
    title=""
)
st.plotly_chart(fig_pie, use_container_width=True)

# =========================================================
# Top feature importances
# =========================================================
st.subheader("Top Feature Importances")

importances = getattr(model, "feature_importances_", None)

if importances is not None and len(importances) == len(base_cols):
    idx = np.argsort(importances)[-10:]
    fig_imp, ax_imp = plt.subplots(figsize=(8, 4))
    ax_imp.barh(range(len(idx)), importances[idx], color="steelblue")
    ax_imp.set_yticks(range(len(idx)))
    ax_imp.set_yticklabels([base_cols[i] for i in idx])
    ax_imp.set_xlabel("Importance")
    ax_imp.set_title("Top 10 Features")
    st.pyplot(fig_imp)
    plt.close(fig_imp)
else:
    st.info("Feature importances are not available for this model.")

# =========================================================
# Attack rate trend
# =========================================================
st.subheader("Attack Rate Trend")

df_t = df_dash.reset_index(drop=True).copy()
df_t["attack_rate"] = df_t["true_label"].rolling(500, min_periods=1).mean()

fig_trend = go.Figure()
fig_trend.add_trace(
    go.Scatter(
        y=df_t["attack_rate"],
        mode="lines",
        name="Attack Rate"
    )
)
fig_trend.update_layout(
    height=300,
    xaxis_title="Record Index",
    yaxis_title="Attack Rate"
)
st.plotly_chart(fig_trend, use_container_width=True)

# =========================================================
# Real-time traffic prediction
# =========================================================
st.subheader("Real-Time Traffic Prediction")

st.write(
    "Upload a CSV file with NSL-KDD formatted network records "
    "(41 features, or 42 columns including label). "
    "The dashboard will apply the same preprocessing and predict normal vs attack."
)

uploaded_file = st.file_uploader(
    "Upload CSV with new connections",
    type=["csv"],
    key="realtime_upload"
)

RAW_FEATURE_COLUMNS = [
    'duration','protocol_type','service','flag','src_bytes','dst_bytes','land','wrong_fragment','urgent',
    'hot','num_failed_logins','logged_in','num_compromised','root_shell','su_attempted','num_root',
    'num_file_creations','num_shells','num_access_files','num_outbound_cmds','is_host_login',
    'is_guest_login','count','srv_count','serror_rate','srv_serror_rate','rerror_rate','srv_rerror_rate',
    'same_srv_rate','diff_srv_rate','srv_diff_host_rate','dst_host_count','dst_host_srv_count',
    'dst_host_same_srv_rate','dst_host_diff_srv_rate','dst_host_same_src_port_rate','dst_host_srv_diff_host_rate',
    'dst_host_serror_rate','dst_host_srv_serror_rate','dst_host_rerror_rate','dst_host_srv_rerror_rate'
]

if uploaded_file is not None:
    try:
        df_new = pd.read_csv(uploaded_file, header=None)
        st.write(f"Uploaded shape: {df_new.shape}")

        if df_new.shape[1] == 42:
            df_new.columns = RAW_FEATURE_COLUMNS + ['label']
        elif df_new.shape[1] == 41:
            df_new.columns = RAW_FEATURE_COLUMNS
        else:
            st.error("Unexpected number of columns. Expected 41 or 42 columns in NSL-KDD order.")
            df_new = None

        if df_new is not None:
            if 'label' in df_new.columns:
                df_new['label_binary'] = df_new['label'].astype(str).str.strip().apply(
                    lambda x: 0 if x == 'normal' else 1
                )

            cat_cols = ['protocol_type', 'service', 'flag']
            df_new_enc = pd.get_dummies(df_new, columns=cat_cols)

            for col in ['label', 'label_binary', 'true_label', 'predicted']:
                if col in df_new_enc.columns:
                    df_new_enc = df_new_enc.drop(columns=[col])

            for col in feature_cols:
                if col not in df_new_enc.columns:
                    df_new_enc[col] = 0.0

            df_new_enc = df_new_enc[feature_cols]
            df_new_enc = df_new_enc.apply(pd.to_numeric, errors='coerce').fillna(0)

            X_new_scaled = scaler.transform(df_new_enc)

            y_new_pred = model.predict(X_new_scaled)
            y_new_prob = model.predict_proba(X_new_scaled)[:, 1]

            result_df = pd.DataFrame({
                "prediction": np.where(y_new_pred == 1, "Attack", "Normal"),
                "attack_probability": y_new_prob
            })

            if 'label' in df_new.columns:
                result_df["true_label"] = df_new["label"].values

            st.write("Prediction results:")
            st.dataframe(result_df, use_container_width=True)

    except Exception as e:
        st.error(f"Error while processing uploaded file: {e}")

# =========================================================
# SHAP explainability
# =========================================================
st.subheader("Explainable AI (SHAP Summary)")

try:
    X_sample = df_dash[base_cols].iloc[:200].copy()
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    if isinstance(shap_values, list):
        shap.summary_plot(shap_values[1], X_sample, plot_type="bar", show=False)
    else:
        shap.summary_plot(shap_values, X_sample, plot_type="bar", show=False)

    st.pyplot(plt.gcf())
    plt.close()

except Exception as e:
    st.info(f"SHAP explanation not available: {e}")

st.caption(
    "Use the sidebar to simulate additional attack cases and observe how the "
    "metrics and visualizations respond."
)