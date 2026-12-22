import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

HERE = Path(__file__).parent
BANDS = ["A", "B", "C", "D", "E"]
DECISIONS = {
    "A": ("Approve", "Auto-Approve", "green"),
    "B": ("Approve", "Standard Approve", "green"),
    "C": ("Price", "Risk-Based Price / Refer", "orange"),
    "D": ("Price", "Conditional Offer", "orange"),
    "E": ("Decline", "Auto-Decline", "red"),
}

st.set_page_config(page_title="Credit Scorecard", page_icon="💳", layout="wide")


@st.cache_resource
def load_artifacts():
    sc = joblib.load(HERE / "scorecard_model.pkl")
    meta = json.loads((HERE / "scorecard_meta.json").read_text())
    return sc, sc.table(style="detailed"), meta


def points_by_feature(sc, tbl, X, features):
    out = {}
    for f in features:
        idx = sc.binning_process_.get_binned_variable(f).transform(
            X[f], metric="indices").astype(int)
        pts = tbl.loc[tbl["Variable"] == f, "Points"].to_numpy()
        out[f] = float(pts[idx][0])
    return out


def get_band(score, cuts):
    return BANDS[int(sum(score < c for c in cuts))]


try:
    scorecard, table, meta = load_artifacts()
except FileNotFoundError:
    st.error("scorecard_model.pkl and scorecard_meta.json must sit next to app.py.")
    st.stop()

features = list(meta["features"])
cuts = meta["band_cutoffs"]

st.title("💳 Credit Scorecard Simulator")
st.caption("Adjust the applicant's details in the sidebar. Results update instantly.")

# Inputs
values = {}
st.sidebar.header("Applicant details")
for f in features:
    m = meta["features"][f]
    unavailable = m["has_missing"] and st.sidebar.checkbox(
        f"{f}: not available", key=f"na_{f}")
    if m["is_int"]:
        v = st.sidebar.slider(f, int(m["min"]), int(m["max"]), int(m["median"]),
                              step=1, key=f, disabled=unavailable)
    else:
        step = round((m["max"] - m["min"]) / 200, 4) or 0.01
        v = st.sidebar.slider(f, float(m["min"]), float(m["max"]),
                              float(m["median"]), step=float(step), key=f,
                              disabled=unavailable)
    values[f] = np.nan if unavailable else v

X = pd.DataFrame([values], columns=features).astype(float)

# Scoring
score = float(scorecard.score(X)[0])
pd_hat = float(scorecard.predict_proba(X)[0, 1])
band = get_band(score, cuts)
decision, policy, colour = DECISIONS[band]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Credit Score", f"{score:.0f}")
c2.metric("Risk Band", f"Band {band}")
c3.metric("Probability of Default", f"{pd_hat:.1%}")
c4.metric("Decision", decision)
st.markdown(f"**Policy:** :{colour}[{policy}]")

# Points breakdown vs the average training applicant
pts = points_by_feature(scorecard, table, X, features)
breakdown = pd.DataFrame({
    "Feature": features,
    "Input": ["Not available" if np.isnan(values[f]) else f"{values[f]:g}" for f in features],
    "Points": [pts[f] for f in features],
    "Average applicant": [meta["features"][f]["ref_points"] for f in features],
})
breakdown["Difference"] = breakdown["Points"] - breakdown["Average applicant"]
breakdown = breakdown.sort_values("Difference", ascending=False).reset_index(drop=True)

st.subheader("What moved the score?")
up, down = breakdown.iloc[0], breakdown.iloc[-1]
left, right = st.columns(2)
left.success(f"Biggest boost: **{up['Feature']}** ({up['Difference']:+.1f} points)")
right.error(f"Biggest drag: **{down['Feature']}** ({down['Difference']:+.1f} points)")

fig, ax = plt.subplots(figsize=(8, max(2.5, 0.6 * len(features))))
plot = breakdown.iloc[::-1]
ax.barh(plot["Feature"], plot["Difference"],
        color=["tab:green" if d >= 0 else "tab:red" for d in plot["Difference"]])
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("Points vs average training applicant")
ax.grid(axis="x", alpha=0.3)
st.pyplot(fig)

st.dataframe(
    breakdown.style.format({"Points": "{:.1f}", "Average applicant": "{:.1f}",
                            "Difference": "{:+.1f}"}),
    hide_index=True)

with st.expander("Risk band cutoffs"):
    a, b, c, d = cuts
    st.table(pd.DataFrame({
        "Band": [f"Band {x}" for x in BANDS],
        "Score": [f">= {a}", f"{b} to < {a}", f"{c} to < {b}", f"{d} to < {c}", f"< {d}"],
        "Decision": [DECISIONS[x][1] for x in BANDS],
    }))
