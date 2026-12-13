import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import app_common as common

from finscope import config

st.set_page_config(page_title="FinScope AI", layout="wide")
common.require_data()
data = common.load_data()
retriever = common.get_retriever()
chunks, fin = data["chunks"], data["fin"]
manifest = pd.DataFrame(json.loads((common.PROCESSED / "manifest.json").read_text(encoding="utf-8")))

st.title("FinScope AI")
st.subheader("Evidence-based financial research and intelligence platform")
st.write(
    "FinScope AI connects what companies say in their annual reports with what their reported numbers "
    "show. It reads the SEC 10-K filings of Apple, Microsoft and NVIDIA, calculates financial indicators "
    "from SEC XBRL data, measures the tone of management's commentary with FinBERT, and answers "
    "questions with citations to the filing text."
)

filed = fin[fin["in_manifest"]]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Companies", manifest["ticker"].nunique())
c2.metric("10-K filings", len(manifest))
c3.metric("Searchable passages", f"{len(chunks):,}")
c4.metric("Fiscal years", f"{int(filed['fiscal_year'].min())} to {int(filed['fiscal_year'].max())}")

st.markdown(
    """
### What you can do
- **Ask the filings:** type a question and get a cited answer. Hybrid search (keyword plus semantic)
  finds the passages and Gemini writes the answer using only that evidence.
- **Financials and tone:** revenue, margins, cash flow and leverage by year, plus the tone of
  Management's Discussion and Risk Factors sections.
- **Peers and alerts:** side-by-side company comparison and narrative-to-numbers review flags.
- **Research brief:** a downloadable one-company report in HTML or Markdown.

Use the pages in the sidebar.
"""
)

st.subheader("Filings in the dataset")
view = manifest[["ticker", "company", "report_date", "filing_date", "url"]]
st.dataframe(view, hide_index=True,
             column_config={"url": st.column_config.LinkColumn("SEC filing", display_text="Open")})

with st.expander("System status"):
    st.write(f"Gemini API key configured: {'yes' if config.GEMINI_API_KEY else 'no'}")
    st.write(f"Answer model: {config.GEMINI_MODEL}")
    st.write(f"Retrieval: {retriever.note}")
    files = common.REQUIRED_FILES + ["embeddings.npy", "embeddings_manifest.json"]
    st.write("Data files present: " + ", ".join(
        f"{f} ({'yes' if (common.PROCESSED / f).exists() else 'NO'})" for f in files))

common.sidebar_footer()