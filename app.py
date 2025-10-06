
# app.py — Hit Predictor Dashboard (with dataset toggle + SHAP explain panel)
import pandas as pd, numpy as np
import streamlit as st
from pathlib import Path

# ---------- Page / CSS ----------
import pandas as pd, numpy as np
import streamlit as st

from pathlib import Path

# Use the repository folder (works on Streamlit Cloud)
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "exports"

available = {
    "Pre-release model": DATA_DIR / "predictions_with_flags.csv",
    "Week-1 model":      DATA_DIR / "latest_predictions.csv",
}



# ⇩⇩ ADD THESE LINES ⇩⇩
@st.cache_data
def load_df(path: str) -> pd.DataFrame:
    """Read the predictions CSV once and reuse it across reruns."""
    return pd.read_csv(path, parse_dates=["first_week_id"])
# ⇧⇧ ADD THESE LINES ⇧⇧

# ---------- Page / CSS ----------
st.set_page_config(page_title="Hit Predictor", layout="wide")

st.set_page_config(page_title="Hit Predictor", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 1.2rem; padding-bottom: 2rem;}
.small-muted {color:#6b7280; font-size:0.9rem;}
.badge {display:inline-block; padding:.18rem .5rem; border-radius:999px; font-weight:600;}
.badge-green {background:#E6F4EA; color:#137333;}
.badge-amber {background:#FFF4E5; color:#92400E;}
.stMetricValue {font-variant-numeric: tabular-nums;}
tbody tr.flagged {background: #FFF9E6 !important;}
</style>
""", unsafe_allow_html=True)

# ---------- Data loading with DATASET TOGGLE ----------
DATA_DIR = Path("/Users/priyankayadav")

available = {
    "Week-1 model (enriched)": DATA_DIR / "predictions_test_for_dashboard_enriched.csv",
    "Week-1 model":            DATA_DIR / "predictions_test_for_dashboard.csv",
    "Pre-release model":       DATA_DIR / "predictions_test_prerelease.csv",  # create when you train the no-chart model
}

with st.sidebar:
    st.header("Dataset")
    choices = [k for k, v in available.items() if v.exists()]
    if not choices:
        st.error(f"No predictions files found in {DATA_DIR}. Place one of: "
                 f"{', '.join(p.name for p in available.values())}")
        st.stop()
    pick = st.selectbox("Choose file", choices)

p = available[pick]
df = pd.read_csv(p, parse_dates=["first_week_id"])
if "hit_within_8w" in df.columns:
    df["hit_within_8w"] = df["hit_within_8w"].astype(int)
loaded_path = str(p)

# ---------- Prep ----------
df = df.sort_values("score", ascending=False).reset_index(drop=True)
if "rank" not in df.columns:
    df["rank"] = df.index + 1

# ---------- Sidebar (filters + flagging) ----------
with st.sidebar:
    st.header("Filters")
    year_min, year_max = int(df.first_week_id.dt.year.min()), int(df.first_week_id.dt.year.max())
    yr_range = st.slider("First week (year range)", year_min, year_max, (max(2000, year_min), year_max))
    only_emerging = st.checkbox("Emerging artists only", value=False)
    
        # Text search (song/artist)
    q = st.text_input("Search song/artist", "")

    # Genre multiselect (if available)
    pick_genres = []
    if "spotify_genre" in df.columns:
        # build a light options list
        top_g = (df["spotify_genre"].dropna().astype(str)
                    .str.split(",").explode().str.strip()
                    .replace("", np.nan).dropna()
                    .value_counts().head(100))
        pick_genres = st.multiselect("Genres (top)", top_g.index.tolist(), [])


    st.header("Flagging")
    flag_mode = st.selectbox("Mode", ["95th percentile", "Exact top-5%"])
    if flag_mode == "95th percentile":
        pct = st.slider("Percentile", 80, 99, 95)

    top_k = st.number_input("Show top K", min_value=10, max_value=500, value=50, step=10)
    st.caption(f"<span class='small-muted'>Loaded: {loaded_path}</span>", unsafe_allow_html=True)

# ---------- Filtered view ----------
view = df[df.first_week_id.dt.year.between(*yr_range)].copy()
if only_emerging and "emerging_flag" in view.columns:
    view = view[view["emerging_flag"] == 1]
    
    # Apply text search
if q:
    qlow = q.lower()
    view = view[(view["song"].str.lower().str.contains(qlow, na=False)) |
                (view["performer"].str.lower().str.contains(qlow, na=False))]

# Apply genre filter
if pick_genres and "spotify_genre" in view.columns:
    view = view[view["spotify_genre"].str.contains("|".join(pick_genres), case=False, na=False)]


# ---------- Flagging ----------
if flag_mode == "95th percentile":
    tau = float(np.quantile(view["score"], pct / 100))
    view["is_hit_pred"] = (view["score"] >= tau).astype(int)
else:
    k = max(1, int(0.05 * len(view)))
    view = view.sort_values(["score", "first_week_id"], ascending=[False, True]).reset_index(drop=True)
    view["is_hit_pred"] = 0
    if len(view) > 0:
        view.loc[:k - 1, "is_hit_pred"] = 1
        tau = view.loc[k - 1, "score"]
    else:
        tau = np.nan

# ---------- KPIs ----------
prev = view["hit_within_8w"].mean() if "hit_within_8w" in view else np.nan
prec = view.loc[view["is_hit_pred"] == 1, "hit_within_8w"].mean() if "hit_within_8w" in view and view["is_hit_pred"].sum() else np.nan
rec  = view.loc[view["hit_within_8w"] == 1, "is_hit_pred"].mean() if "hit_within_8w" in view else np.nan
lift = (prec / prev) if (prev and pd.notna(prec)) else np.nan

st.title("🎧 Hit Predictor Dashboard")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Songs (filtered)", f"{len(view):,}")
c2.metric("Prevalence", f"{prev:.2%}" if pd.notna(prev) else "—")
c3.metric("Precision (flagged)", f"{prec:.2%}" if pd.notna(prec) else "—",
          delta=f"Lift ×{lift:.2f}" if pd.notna(lift) else None)
c4.metric("Recall (flagged)", f"{rec:.2%}" if pd.notna(rec) else "—")
if pd.notna(prec) and pd.notna(prev) and prec < prev:
    st.caption("⚠️ Precision is below baseline prevalence for this filter. Try a higher percentile or revisit features.")

st.caption(f"Threshold: {tau:.4f}" if pd.notna(tau) else "Threshold: —")

# ---------- Charts (optional if Altair available) ----------
try:
    import altair as alt
    st.subheader("Distributions")
    left, right = st.columns(2)
    with left:
        bins = np.linspace(view["score"].min(), view["score"].max(), 31)
        hist_df = pd.DataFrame({"bin": pd.cut(view["score"], bins=bins)}).value_counts().reset_index(name="count")
        hist_df["mid"] = hist_df["bin"].apply(lambda iv: iv.mid)
        chart = alt.Chart(hist_df).mark_bar().encode(
            x=alt.X('mid:Q', title='score (mid-bin)'), y='count:Q', tooltip=['count']
        )
        st.altair_chart(chart, use_container_width=True)
    with right:
        ts = np.quantile(view["score"], np.linspace(0.80, 0.995, 40))
        precs, counts = [], []
        y_true = view["hit_within_8w"].values if "hit_within_8w" in view else None
        for t in ts:
            sel = view["score"].values >= t
            counts.append(int(sel.sum()))
            if y_true is not None and sel.sum() > 0:
                precs.append(float(y_true[sel].mean()))
            else:
                precs.append(np.nan)
        df_curve = pd.DataFrame({"threshold": ts, "precision": precs, "flagged": counts})
        line = alt.Chart(df_curve).mark_line(point=True).encode(
            x=alt.X('threshold:Q', title='threshold'),
            y=alt.Y('precision:Q', title='precision'),
            tooltip=['threshold:Q', 'precision:Q', 'flagged:Q']
        )
        st.altair_chart(line, use_container_width=True)
except Exception:
    st.info("Install `altair` for charts:  `%pip install altair` (in Jupyter) or `python -m pip install altair` (Terminal).", icon="ℹ️")

# ---------- Styled table (pandas-safe) ----------
# ---- Calibration (predicted vs observed) ----
try:
    import altair as alt
    if "hit_within_8w" in view.columns and len(view) > 50:
        st.subheader("Calibration")
        probs = view["score"].clip(0, 1).values
        y = view["hit_within_8w"].astype(float).values
        bins = np.linspace(0, 1, 11)
        idx = np.digitize(probs, bins) - 1
        cal = (pd.DataFrame({"bin": idx, "p": probs, "y": y})
                 .groupby("bin").agg(mean_pred=("p","mean"),
                                     frac_pos=("y","mean"),
                                     count=("y","size"))
                 .dropna().reset_index())
        base = alt.Chart(cal).mark_line(point=True).encode(
            x=alt.X("mean_pred:Q", title="predicted probability"),
            y=alt.Y("frac_pos:Q", title="observed frequency"),
            tooltip=["count:Q","mean_pred:Q","frac_pos:Q"]
        )
        diag = alt.Chart(pd.DataFrame({"x":[0,1],"y":[0,1]})).mark_rule().encode(x="x", y="y")
        st.altair_chart(base + diag, use_container_width=True)
except Exception:
    pass

def _style(df_show):
    sty = (df_show.style
           .format({"score": "{:.3f}", "first_week_id": "{:%Y-%m-%d}"})
           .background_gradient(subset=["score"], cmap="Blues"))
    try: 
        sty = sty.hide(axis="index")
    except Exception:
        try: sty = sty.hide_index()
        except Exception: pass
    def hi(r): 
        return ['background-color: #FFF6D6' if r.get("is_hit_pred",0)==1 else '' for _ in r]
    try: 
        sty = sty.apply(hi, axis=1)
    except Exception: 
        pass
    return sty


# ---------- Downloads ----------
st.download_button("⬇️ Download filtered predictions", data=view.to_csv(index=False),
                   file_name="predictions_filtered.csv", mime="text/csv")
st.download_button("⬇️ Download flagged shortlist", data=view[view["is_hit_pred"] == 1].to_csv(index=False),
                   file_name="shortlist_flagged.csv", mime="text/csv")

# ---------- EXPLAINABILITY PANEL (uses shap_top10_week1.csv if present) ----------
st.subheader("Explain a song's score")
colA, colB = st.columns([1, 2])

choices = (view.sort_values("score", ascending=False)
              .assign(label=lambda d: d["song"] + " — " + d["performer"])
              [["label", "song_id"]].drop_duplicates().head(500))
if len(choices) == 0:
    colA.info("No rows in current view.")
else:
    pick_label = colA.selectbox("Pick a song", options=choices["label"].tolist())
    sel_id = choices.set_index("label").loc[pick_label, "song_id"]
    sel_row = view.loc[view["song_id"] == sel_id].iloc[0]

    shap_path = Path("shap_top10_week1.csv")
    if shap_path.exists():
        s = pd.read_csv(shap_path)
        s = s[s["song_id"] == sel_id].sort_values("abs_contribution", ascending=True).tail(10)
        s["dir"] = s["contribution"].apply(lambda x: "↑" if x > 0 else "↓")

        colB.write(f"**{sel_row['song']}** — {sel_row['performer']}  |  score={sel_row['score']:.3f}  |  first_week={sel_row['first_week_id'].date()}")
        try:
            import altair as alt
            chart = alt.Chart(s).mark_bar().encode(
                x=alt.X("abs_contribution:Q", title="|contribution|"),
                y=alt.Y("feature:N", sort="-x", title="feature"),
                color=alt.Color("contribution:Q", scale=alt.Scale(scheme="redblue"), legend=None),
                tooltip=["feature", "contribution", "abs_contribution"]
            )
            colB.altair_chart(chart, use_container_width=True)
        except Exception:
            colB.dataframe(s[["feature", "contribution", "abs_contribution"]].iloc[::-1], width="stretch")
    else:
        colB.info("SHAP file not found. Run your SHAP script to create **shap_top10_week1.csv**.")
        
# ---------- Badges ----------
hits = int(view.loc[view["is_hit_pred"] == 1, "hit_within_8w"].sum()) if "hit_within_8w" in view else 0
flagged = int(view["is_hit_pred"].sum())
st.markdown(
    f"<span class='badge badge-green'>Flagged: {flagged:,}</span> "
    f"<span class='badge badge-amber'>True hits in flagged: {hits:,}</span>",
    unsafe_allow_html=True
)
