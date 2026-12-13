import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app_common as common
from app_common import safe

from finscope import brief, config

st.set_page_config(page_title="Research brief | FinScope AI", layout="wide")
common.require_data()
data = common.load_data()
fin = data["fin"]

st.title("Research brief")
st.write("Generate a one-company report with findings, financial tables, tone, peers and risk themes.")

c1, c2 = st.columns(2)
ticker = c1.selectbox("Company", list(config.COMPANIES),
                      format_func=lambda t: f"{t} - {config.COMPANIES[t]['name']}")
years = sorted(int(y) for y in fin[(fin["ticker"] == ticker) & fin["in_manifest"]]["fiscal_year"].unique())
year = c2.selectbox("Fiscal year", years, index=len(years) - 1)
use_ai = st.checkbox("Add an AI-assisted executive summary (uses one Gemini request)", value=False,
                     disabled=not config.GEMINI_API_KEY,
                     help="The summary is grounded in the brief findings and checked for citations.")

if st.button("Generate brief", type="primary"):
    if use_ai and common.ai_calls_left() <= 0:
        st.error("This session has used all of its AI requests.")
    else:
        with st.spinner("Building the brief..."):
            result = brief.build_brief(ticker, year, data, use_llm=use_ai)
        if use_ai:
            common.use_ai_call()
        st.session_state["brief"] = result

b = st.session_state.get("brief")
if b:
    md = brief.render_markdown(b)
    html = brief.render_html(b)
    stem = f"{b['ticker']}_FY{b['fiscal_year']}_brief"
    d1, d2 = st.columns(2)
    d1.download_button("Download HTML", html, file_name=f"{stem}.html", mime="text/html")
    d2.download_button("Download Markdown", md, file_name=f"{stem}.md", mime="text/markdown")
    ai = b.get("ai_summary")
    if ai is not None and not ai["text"]:
        st.warning(f"The AI summary could not be written ({ai['error']}). The rest of the brief is complete.")
    st.divider()
    st.markdown(safe(md))

common.sidebar_footer()
