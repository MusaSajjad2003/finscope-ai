import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app_common as common
from app_common import safe

from finscope import brief, config, divergence

st.set_page_config(page_title="Peers and alerts | FinScope AI", layout="wide")
common.require_data()
data = common.load_data()
fin, sent, themes = data["fin"], data["sent"], data["themes"]

st.title("Peer comparison and narrative-to-numbers alerts")

st.header("Peer comparison")
years = sorted(int(y) for y in fin[fin["in_manifest"]]["fiscal_year"].unique())
year = st.selectbox("Fiscal year", years, index=len(years) - 1)
peers = divergence.peer_comparison(fin, sent, year)
ranks = divergence.peer_ranks(peers)
pt = brief.peers_table(peers, ranks)
st.dataframe(pd.DataFrame(pt["rows"], columns=pt["headers"]), hide_index=True)
ends = ", ".join(f"{r['ticker']}: {r['period_end']}" for r in peers.to_dict("records"))
st.caption(f"Rank 1 is best among the three companies. Fiscal periods end on different dates ({ends}).")

a, b = st.columns(2)
m = peers.melt(id_vars="ticker", value_vars=["operating_margin", "net_margin", "fcf_margin"],
               var_name="Metric", value_name="share")
m["Metric"] = m["Metric"].map({"operating_margin": "Operating margin", "net_margin": "Net margin",
                               "fcf_margin": "Free cash flow margin"})
m["share"] = m["share"] * 100
fig = px.bar(m, x="ticker", y="share", color="Metric", barmode="group", title="Profitability")
fig.update_yaxes(title="% of revenue")
a.plotly_chart(fig)

tone = peers.melt(id_vars="ticker", value_vars=["mdna_tone", "risk_tone"], var_name="Section",
                  value_name="net sentiment")
tone["Section"] = tone["Section"].map({"mdna_tone": "MD&A", "risk_tone": "Risk Factors"})
fig = px.bar(tone, x="ticker", y="net sentiment", color="Section", barmode="group",
             title="Average tone of management commentary")
b.plotly_chart(fig)

st.header("Narrative-to-numbers alerts")
st.write("The MD&A tone shift is compared with financial momentum across six indicators. "
         "Alerts are prompts for human review, not evidence of misrepresentation.")
t1, t2 = st.columns(2)
tone_thr = t1.slider("Tone change that counts as a real shift", 0.0, 0.10,
                     float(divergence.TONE_THRESHOLD), 0.005)
fin_thr = t2.slider("Financial score needed for improving or deteriorating",
                    0.1, 1.0, float(divergence.FIN_THRESHOLD), 0.05)
alerts = divergence.build_alerts(fin, sent, tone_thr, fin_thr)

flagged = alerts[alerts["alert"]]
if flagged.empty:
    st.success("No comparison is flagged at these thresholds.")
else:
    st.warning(f"{len(flagged)} of {len(alerts)} comparisons are flagged for review.")
    for r in flagged.to_dict("records"):
        st.warning(safe(r["summary"]))

show = alerts[["ticker", "fiscal_year", "tone_direction", "mdna_tone_change", "financial_direction",
               "financial_score", "indicators_used", "status"]].copy()
show.columns = ["Company", "Fiscal year", "MD&A tone", "Tone change", "Numbers", "Financial score",
                "Indicators", "Verdict"]
show["Tone change"] = pd.to_numeric(show["Tone change"], errors="coerce").round(3)
show["Financial score"] = pd.to_numeric(show["Financial score"], errors="coerce").round(2)
st.dataframe(show, hide_index=True)
with st.expander("Explanations for every comparison"):
    for r in alerts.to_dict("records"):
        st.write(safe(r["summary"]))

st.header("Risk themes")
st.caption("Share of each filing's risk-factor passages that mention a theme (keyword-based).")
ticker = st.selectbox("Company", list(config.COMPANIES),
                      format_func=lambda t: f"{t} - {config.COMPANIES[t]['name']}", key="theme_company")
th = themes[themes["ticker"] == ticker].copy()
th["Fiscal year"] = th["fiscal_year"].astype(str)
th["% of risk passages"] = th["share"] * 100
fig = px.bar(th, x="% of risk passages", y="theme", color="Fiscal year", barmode="group",
             orientation="h", height=600)
fig.update_yaxes(title="")
st.plotly_chart(fig)

shifts = divergence.theme_shifts(themes, ticker, year, n=3)
if shifts.empty:
    st.info("No earlier filing is available for this fiscal year, so no theme shifts are shown.")
else:
    st.subheader(f"Biggest theme shifts, FY{year} versus the previous filing")
    out = pd.DataFrame({"Theme": shifts["theme"],
                        "Previous": (shifts["prior_share"] * 100).round(0).astype(int).astype(str) + "%",
                        "Current": (shifts["share"] * 100).round(0).astype(int).astype(str) + "%",
                        "Change (pp)": (shifts["change"] * 100).round(0).astype(int)})
    st.dataframe(out, hide_index=True)

common.sidebar_footer()
