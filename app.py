from pathlib import Path
import json
import streamlit as st
import pandas as pd
import plotly.express as px

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="EEG Cognitive Load Monitor", page_icon="🧠", layout="wide")
st.title("🧠 EEG Cognitive Load Monitor")
st.caption("Offline research prototype based on the STEW EEG project presentation.")

metrics_file = ROOT / "models" / "metrics.json"
if metrics_file.exists():
    metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
    st.subheader("Model evaluation")
    st.caption(f"Evaluation method: {metrics.get('split', 'Not specified')}")
    a, b, c, d = st.columns(4)
    a.metric("Accuracy", f"{metrics['accuracy']:.3f}")
    b.metric("Precision", f"{metrics['precision_weighted']:.3f}")
    c.metric("Recall", f"{metrics['recall_weighted']:.3f}")
    d.metric("F1-score", f"{metrics['f1_weighted']:.3f}")
    st.write("Classes:", ", ".join(metrics.get("class_names", [])))
else:
    st.info("No trained model metrics found. Prepare the STEW dataset in the CSV format described in README.md, then run `python -m src.train`.")

uploaded = st.file_uploader("Optional: upload a prepared EEG window CSV to inspect signal trends", type=["csv"])
if uploaded:
    df = pd.read_csv(uploaded)
    required = {"timestamp", "channel", "value"}
    if required.issubset(df.columns):
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        fig = px.line(df, x="timestamp", y="value", color="channel", title="EEG signal trend")
        st.plotly_chart(fig)
    else:
        st.error("CSV needs timestamp, channel, and value columns for signal plotting.")

st.warning("Research prototype only. It is not a medical or diagnostic tool. No real-time EEG hardware input is implemented.")
