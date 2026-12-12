"""Dashboard: flagged transactions and why each was flagged. Run: streamlit run app.py"""
import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

OUT = Path("artifacts")
BLUE, RED, GREY = "#3b82f6", "#ef4444", "#94a3b8"

st.set_page_config(page_title="FraudGuard", page_icon="🛡️", layout="wide")
st.markdown("""<style>
.block-container {padding-top: 4rem; max-width: 1300px;}
.hero {padding: 1.4rem 1.8rem; border-radius: 16px; margin-bottom: 1rem; color: white;
       background: linear-gradient(120deg, #1e3a8a, #2563eb 55%, #0891b2);}
.hero h1 {color: white; margin: 0; padding: 0; font-size: 2rem;}
.hero p {margin: .3rem 0 0; opacity: .9;}
[data-testid="stMetric"] {background: rgba(59,130,246,.08); border-radius: 14px;}
[data-testid="stMetricValue"] {font-size: 1.6rem;}
</style>
<div class="hero"><h1>🛡️ FraudGuard</h1>
<p>Unsupervised fraud detection: an autoencoder trained on normal transactions only</p></div>
""", unsafe_allow_html=True)

if not (OUT / "meta.json").exists():
    st.error("No trained model found. Run `python train.py` first.")
    st.stop()


@st.cache_data
def load(version):
    meta = json.loads((OUT / "meta.json").read_text())
    return (meta, pd.read_csv(OUT / "scored_test.csv"),
            pd.read_csv(OUT / "model_comparison.csv"),
            pd.read_csv(OUT / "threshold_tradeoff.csv"))


meta, data, models, sweep = load((OUT / "meta.json").stat().st_mtime)

# ---------- sidebar ----------
with st.sidebar:
    st.header("⚙️ Detection settings")
    options = {f"{q * 100:g}th percentile": t for q, t in zip(sweep["quantile"], sweep.threshold)}
    options = {f"Trained ({meta['quantile'] * 100:g}th percentile)": meta["threshold"], **options,
               "Custom": None}
    choice = st.selectbox("Sensitivity", list(options))
    threshold = options[choice]
    if threshold is None:
        threshold = st.number_input("Threshold", min_value=0.001,
                                    value=float(meta["threshold"]), step=0.5)
    st.caption(f"Flag when score > **{threshold:.3f}**")
    st.caption("Lower threshold: more fraud caught, more false alarms.")

is_flag = data.score > threshold
is_fraud = data.Class == 1
tp = int((is_flag & is_fraud).sum())
fp = int((is_flag & ~is_fraud).sum())
fn = int((~is_flag & is_fraud).sum())
tn = int((~is_flag & ~is_fraud).sum())
precision = tp / max(tp + fp, 1)
recall = tp / max(tp + fn, 1)
f1 = 2 * precision * recall / max(precision + recall, 1e-12)

cards = [("Transactions tested", f"{len(data):,}"), ("Flagged", f"{tp + fp:,}"),
         ("Fraud caught", f"{tp} / {tp + fn}"), ("Precision", f"{precision:.1%}"),
         ("Recall", f"{recall:.1%}"), ("F1 score", f"{f1:.3f}")]
for col, (label, value) in zip(st.columns(len(cards)), cards):
    col.metric(label, value, border=True)

overview, investigate, compare, about = st.tabs(
    ["📊 Overview", "🔍 Investigate", "⚖️ Model comparison", "ℹ️ How it works"])

# ---------- overview ----------
with overview:
    left, right = st.columns([2, 1])
    with left:
        st.subheader("Anomaly score distribution")
        edges = np.logspace(np.log10(max(data.score.min(), 1e-4)),
                            np.log10(data.score.max() * 1.01), 50)
        hist = pd.concat(pd.DataFrame({
            "low": edges[:-1], "high": edges[1:], "type": name,
            "share": np.histogram(data.score[mask], edges)[0] / max(mask.sum(), 1)})
            for name, mask in (("Normal", ~is_fraud), ("Fraud", is_fraud)))
        bars = alt.Chart(hist[hist.share > 0]).mark_bar(opacity=0.6).encode(
            x=alt.X("low:Q", scale=alt.Scale(type="log"), title="Reconstruction error (log scale)"),
            x2="high:Q",
            y=alt.Y("share:Q", stack=None, axis=alt.Axis(format="%"), title="Share of each group"),
            y2=alt.datum(0),
            color=alt.Color("type:N", scale=alt.Scale(domain=["Normal", "Fraud"],
                                                      range=[BLUE, RED]), title=None))
        rule = alt.Chart(pd.DataFrame({"t": [threshold]})).mark_rule(
            strokeDash=[6, 4], strokeWidth=2, color=GREY).encode(x="t:Q")
        st.altair_chart((bars + rule).properties(height=340), width="stretch")
        st.caption("Dashed line = threshold. Everything to its right is flagged.")
    with right:
        st.subheader("Outcome")
        st.dataframe(pd.DataFrame(
            {"Flagged": [f"✅ {tp:,} caught", f"⚠️ {fp:,} false alarms"],
             "Not flagged": [f"❌ {fn:,} missed", f"✅ {tn:,} cleared"]},
            index=["Actual fraud", "Actual normal"]), width="stretch")
        st.info(f"Out of every 10 flagged transactions, about **{precision * 10:.0f}** are "
                f"real fraud. The system catches **{recall:.0%}** of all fraud.")

# ---------- investigate ----------
with investigate:
    flagged = data[is_flag].sort_values("score", ascending=False)
    if flagged.empty:
        st.info("Nothing is above this threshold.")
    else:
        ratio = flagged.score / threshold
        table = pd.DataFrame({
            "ID": flagged.index,
            "Risk": np.select([ratio >= 5, ratio >= 2], ["🔴 High", "🟠 Medium"], "🟡 Low"),
            "Amount": flagged.Amount, "Score": flagged.score,
            "Actual (test label)": np.where(flagged.Class == 1, "Fraud", "Normal")})
        risk = st.multiselect("Risk level", ["🔴 High", "🟠 Medium", "🟡 Low"],
                              default=["🔴 High", "🟠 Medium", "🟡 Low"])
        table = table[table.Risk.isin(risk)]
        st.caption(f"{len(table):,} transactions. Risk = how far the score is above the threshold "
                   "(High 5x or more, Medium 2x or more).")
        st.dataframe(table, hide_index=True, width="stretch", height=320, column_config={
            "Amount": st.column_config.NumberColumn(format="%.2f"),
            "Score": st.column_config.NumberColumn(format="%.2f")})
        st.download_button("⬇️ Download flagged list (CSV)", table.to_csv(index=False),
                           "flagged_transactions.csv", "text/csv")

        st.divider()
        st.subheader("Why was it flagged?")
        if table.empty:
            st.info("Select a risk level to inspect a transaction.")
        else:
            tid = st.selectbox("Transaction ID", table.ID)
            row = data.loc[tid]
            names = meta["features"]
            err = row[[f"err_{n}" for n in names]].to_numpy(dtype=float)
            values = np.array([np.log1p(row[n]) if n == "Amount" else row[n] for n in names],
                              dtype=float)
            why = pd.DataFrame({
                "Feature": names, "Share of error": err / err.sum(),
                "Times typical error": err / np.array(meta["typical_error"]),
                "Std devs from normal": (values - np.array(meta["mean"])) / np.array(meta["std"]),
            }).sort_values("Share of error", ascending=False).head(5)
            a, b, c = st.columns(3)
            a.metric("Amount", f"{row.Amount:,.2f}", border=True)
            b.metric("Score vs threshold", f"{row.score / threshold:.1f}x", border=True)
            c.metric("Actual (test label)", "Fraud" if row.Class == 1 else "Normal", border=True)
            top = why.iloc[0]
            st.warning(f"The model could not rebuild this transaction well. **{top.Feature}** "
                       f"alone causes **{top['Share of error']:.0%}** of the error and is "
                       f"**{abs(top['Std devs from normal']):.1f}** standard deviations from normal.")
            chart_col, table_col = st.columns(2)
            chart_col.altair_chart(alt.Chart(why).mark_bar(color=RED, cornerRadiusEnd=5).encode(
                x=alt.X("Share of error:Q", axis=alt.Axis(format="%"),
                        scale=alt.Scale(domain=[0, 1])),
                y=alt.Y("Feature:N", sort="-x", title=None)).properties(height=230),
                width="stretch")
            table_col.dataframe(why.round(3), hide_index=True, width="stretch")
            st.caption("V1-V28 are anonymised PCA components, so they have no business meaning.")

# ---------- comparison ----------
with compare:
    st.subheader("Autoencoder vs baselines")
    st.caption(f"All at the trained threshold rule ({meta['quantile'] * 100:g}th percentile); "
               "the sidebar setting does not change this tab.")
    long = models.melt("model", ["precision", "recall", "f1", "pr_auc"], "metric", "value")
    st.altair_chart(alt.Chart(long).mark_bar().encode(
        x=alt.X("metric:N", title=None, axis=alt.Axis(labelAngle=0)), xOffset="model:N",
        y=alt.Y("value:Q", scale=alt.Scale(domain=[0, 1]), title=None),
        color=alt.Color("model:N", title=None), tooltip=["model", "metric", "value"],
    ).properties(height=340), width="stretch")
    st.dataframe(models.round(3), hide_index=True, width="stretch")
    st.success(f"Best F1 score: **{models.loc[models.f1.idxmax(), 'model']}**")
    st.subheader("Autoencoder threshold trade-off")
    st.dataframe(sweep[["quantile", "threshold", "precision", "recall", "f1",
                        "fraud_caught", "false_alarms"]].round(4),
                 hide_index=True, width="stretch")

# ---------- about ----------
with about:
    for col, (title, text) in zip(st.columns(4), [
            ("1️⃣ Learn normal", "The autoencoder is trained only on normal transactions."),
            ("2️⃣ Rebuild", "Each new transaction is compressed and rebuilt."),
            ("3️⃣ Score", "A large rebuilding error means the transaction is unusual."),
            ("4️⃣ Flag", "Scores above the threshold are flagged with the top reasons.")]):
        with col.container(border=True):
            st.markdown(f"**{title}**")
            st.write(text)
    st.write("Fraud labels are used to separate out the training data and to measure results. "
             "No model or threshold is fitted on fraud examples.")
