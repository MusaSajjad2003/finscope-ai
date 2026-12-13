import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app_common as common
from app_common import safe

from finscope import brief, config, sentiment

st.set_page_config(page_title="Financials and tone | FinScope AI", layout="wide")
common.require_data()
data = common.load_data()
fin, sent, sent_chunks = data["fin"], data["sent"], data["sent_chunks"]
SECTIONS = common.SECTION_NAMES

st.title("Financials and management tone")
ticker = st.selectbox("Company", list(config.COMPANIES),
                      format_func=lambda t: f"{t} - {config.COMPANIES[t]['name']}")

f = fin[fin["ticker"] == ticker].sort_values("fiscal_year").copy()
f["fy"] = f["fiscal_year"].astype(str)
filed = f[f["in_manifest"]]
cur = filed.iloc[-1]
prev = f[f["fiscal_year"] == cur["fiscal_year"] - 1].iloc[0] if \
    len(f[f["fiscal_year"] == cur["fiscal_year"] - 1]) else None


def pct_change(a, b):
    if b is None or pd.isna(a) or pd.isna(b) or b <= 0:
        return None
    return f"{(a / b - 1) * 100:+.1f}%"


def pp_change(a, b):
    if b is None or pd.isna(a) or pd.isna(b):
        return None
    return f"{(a - b) * 100:+.1f} pp"


fy = int(cur["fiscal_year"])
k1, k2, k3, k4 = st.columns(4)
k1.metric(f"Revenue FY{fy}", f"USD {cur['revenue'] / 1e9:,.1f}B",
          delta=None if pd.isna(cur["revenue_growth"]) else f"{cur['revenue_growth'] * 100:+.1f}% YoY")
k2.metric("Operating margin", f"{cur['operating_margin'] * 100:.1f}%",
          delta=pp_change(cur["operating_margin"], None if prev is None else prev["operating_margin"]))
k3.metric("Net income", f"USD {cur['net_income'] / 1e9:,.1f}B",
          delta=pct_change(cur["net_income"], None if prev is None else prev["net_income"]))
k4.metric("Free cash flow", f"USD {cur['fcf'] / 1e9:,.1f}B",
          delta=pct_change(cur["fcf"], None if prev is None else prev["fcf"]))

tab_fin, tab_tone, tab_quality = st.tabs(["Financials", "Management tone", "Data quality"])

with tab_fin:
    st.caption("The oldest base year is taken from comparatives in the oldest filing.")
    a, b = st.columns(2)
    long = f.assign(**{"Revenue": f["revenue"] / 1e9,
                       "Net income": f["net_income"] / 1e9}).melt(
        id_vars="fy", value_vars=["Revenue", "Net income"], var_name="Metric", value_name="USD billions")
    fig = px.bar(long, x="fy", y="USD billions", color="Metric", barmode="group",
                 title="Revenue and net income")
    fig.update_xaxes(title="Fiscal year", type="category")
    a.plotly_chart(fig)

    m = f.melt(id_vars="fy", value_vars=["gross_margin", "operating_margin", "net_margin"],
               var_name="Margin", value_name="share")
    m["Margin"] = m["Margin"].map({"gross_margin": "Gross", "operating_margin": "Operating",
                                   "net_margin": "Net"})
    m["share"] = m["share"] * 100
    fig = px.line(m, x="fy", y="share", color="Margin", markers=True, title="Margins")
    fig.update_xaxes(title="Fiscal year", type="category")
    fig.update_yaxes(title="% of revenue")
    b.plotly_chart(fig)

    c, d = st.columns(2)
    cash = f.assign(**{"Operating cash flow": f["ocf"] / 1e9,
                       "Free cash flow": f["fcf"] / 1e9}).melt(
        id_vars="fy", value_vars=["Operating cash flow", "Free cash flow"], var_name="Metric",
        value_name="USD billions")
    fig = px.bar(cash, x="fy", y="USD billions", color="Metric", barmode="group", title="Cash flow")
    fig.update_xaxes(title="Fiscal year", type="category")
    c.plotly_chart(fig)

    fig = px.line(f, x="fy", y="debt_to_equity", markers=True, title="Debt-to-equity")
    fig.update_xaxes(title="Fiscal year", type="category")
    fig.update_yaxes(title="Ratio")
    d.plotly_chart(fig)

    st.subheader("Key metrics by fiscal year")
    mt = brief.metrics_table(fin, ticker, fy)
    st.dataframe(pd.DataFrame(mt["rows"], columns=mt["headers"]), hide_index=True)

    prov = common.load_csv("financial_provenance.csv")
    if prov is not None:
        with st.expander("Where do these numbers come from?"):
            year = st.selectbox("Fiscal year", sorted(int(y) for y in filed["fiscal_year"]),
                                index=len(filed) - 1, key="prov_year")
            rows = prov[(prov["ticker"] == ticker) & (prov["fiscal_year"] == year)]
            st.dataframe(rows[["metric", "xbrl_concept", "source_accession", "value"]], hide_index=True)

with tab_tone:
    st.caption("Net sentiment ranges from -1 to +1. Compare one section across years.")
    s = sent[sent["ticker"] == ticker].copy()
    s["fy"] = s["fiscal_year"].astype(str)
    s["Section"] = s["section"].map(SECTIONS)
    sub = s[s["section"].isin(["mdna", "risk_factors"])]
    a, b = st.columns(2)
    fig = px.line(sub, x="fy", y="mean_net_sentiment", color="Section", markers=True,
                  title="Average net sentiment")
    fig.update_xaxes(title="Fiscal year", type="category")
    fig.update_yaxes(title="Net sentiment (-1 to +1)")
    a.plotly_chart(fig)

    mix = s[s["section"] == "mdna"].melt(
        id_vars="fy", value_vars=["pct_positive", "pct_neutral", "pct_negative"],
        var_name="Label", value_name="share")
    mix["Label"] = mix["Label"].map({"pct_positive": "Positive", "pct_neutral": "Neutral",
                                     "pct_negative": "Negative"})
    mix["share"] = mix["share"] * 100
    fig = px.bar(mix, x="fy", y="share", color="Label", title="MD&A passages by tone label",
                 color_discrete_map={"Positive": "#2e8b57", "Neutral": "#b0b0b0", "Negative": "#c0392b"})
    fig.update_xaxes(title="Fiscal year", type="category")
    fig.update_yaxes(title="% of passages")
    b.plotly_chart(fig)

    tt = brief.tone_table(sent, ticker, fy)
    st.dataframe(pd.DataFrame(tt["rows"], columns=tt["headers"]), hide_index=True)

    st.subheader("Most positive and most negative passages")
    years = sorted(int(y) for y in sent_chunks[sent_chunks["ticker"] == ticker]["fiscal_year"].unique())
    p1, p2 = st.columns(2)
    sel_year = p1.selectbox("Fiscal year", years, index=len(years) - 1, key="tone_year")
    sel_sec = p2.selectbox("Section", list(SECTIONS), format_func=SECTIONS.get, index=2, key="tone_section")
    kp = sentiment.key_passages(sent_chunks, ticker, int(sel_year), sel_sec, n=3)
    for kind, title in (("positive", "Most positive passages"), ("negative", "Most negative passages")):
        st.markdown(f"**{title}**")
        for r in kp[kind].to_dict("records"):
            st.markdown("> " + safe(" ".join(str(r["text"]).split())))
            link = f" - [source]({r['source_url']})" if r.get("source_url") else ""
            st.caption(f"{r['chunk_id']}, net sentiment {r['net_sentiment']:+.2f}{link}")

with tab_quality:
    val = common.load_csv("validation_report.csv")
    if val is None:
        st.info("validation_report.csv not found.")
    else:
        v = val[val["ticker"] == ticker]
        st.dataframe(v.groupby(["check", "status"]).size().unstack(fill_value=0))
        st.write(f"Failed checks across all companies: {int((val['status'] == 'fail').sum())}")
    diag = common.load_csv("sections_diagnostics.csv")
    if diag is not None:
        with st.expander("How the filing sections were extracted"):
            st.dataframe(diag[diag["ticker"] == ticker], hide_index=True)

common.sidebar_footer()
