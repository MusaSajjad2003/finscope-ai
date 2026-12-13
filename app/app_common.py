"""Shared setup for Streamlit pages."""
import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def _bridge_secrets():
    try:
        for key in ("GEMINI_API_KEY", "GEMINI_MODEL", "GEMINI_EMBED_MODEL"):
            if key in st.secrets and not os.environ.get(key):
                os.environ[key] = str(st.secrets[key])
    except Exception:
        pass


_bridge_secrets()

import pandas as pd

from finscope import brief, config, retrieval

PROCESSED = config.DATA_PROCESSED
REQUIRED_FILES = ["chunks.parquet", "financials.parquet", "sentiment_summary.parquet",
                  "sentiment_chunks.parquet", "manifest.json"]
MAX_AI_CALLS = 15
SECTION_NAMES = {"business": "Business", "risk_factors": "Risk Factors",
                 "mdna": "MD&A", "market_risk": "Market Risk"}
DISCLAIMER = ("FinScope AI is an academic research-support prototype, not investment advice. "
              "Outputs are preliminary and should be checked against the source filings.")


def require_data():
    missing = [f for f in REQUIRED_FILES if not (PROCESSED / f).exists()]
    if missing:
        st.error("Missing data files: " + ", ".join(missing) +
                 ". Run the pipeline scripts and commit data/processed.")
        st.stop()


@st.cache_resource(show_spinner="Loading filings, metrics and sentiment...")
def load_data() -> dict:
    return brief.load_data()


@st.cache_resource(show_spinner="Building the search index...")
def get_retriever():
    return retrieval.build_retriever()


@st.cache_data
def load_csv(name: str):
    path = PROCESSED / name
    return pd.read_csv(path) if path.exists() else None


def safe(text) -> str:
    return str(text).replace("$", "\\$")


def ai_calls_left() -> int:
    return MAX_AI_CALLS - st.session_state.get("ai_calls", 0)


def use_ai_call():
    st.session_state["ai_calls"] = st.session_state.get("ai_calls", 0) + 1


def sidebar_footer():
    with st.sidebar:
        st.divider()
        st.caption(f"AI requests left in this session: {ai_calls_left()}")
        st.caption(DISCLAIMER)
