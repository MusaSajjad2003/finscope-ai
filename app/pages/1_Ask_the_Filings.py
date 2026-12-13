import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app_common as common
from app_common import safe

from finscope import config, rag

st.set_page_config(page_title="Ask the filings | FinScope AI", layout="wide")
common.require_data()
data = common.load_data()
retriever = common.get_retriever()

EXAMPLES = [
    "What risks does Apple describe about tariffs and trade restrictions?",
    "What was Microsoft's revenue growth in FY2025 and what does it say about Azure?",
    "How concentrated is NVIDIA's revenue among its largest customers?",
    "What export control restrictions affect NVIDIA's data center products?",
    "How does Microsoft describe its capital expenditures and data center investments?",
]
MODES = {"hybrid": "Hybrid (keyword + semantic)", "bm25": "Keyword only", "dense": "Semantic only"}
SECTIONS = common.SECTION_NAMES


def set_question(text: str):
    st.session_state["question"] = text


def show_result(result: dict):
    st.subheader("Answer")
    if result["error"]:
        st.error(f"Gemini could not write the answer: {result['error']}")
        st.info("The evidence that was retrieved is shown below.")
    elif result["refused"]:
        st.info(result["answer"])
    else:
        st.markdown(safe(result["answer"]))

    f = result["filters"]
    bits = [f"Search used: {result['mode_used']}"]
    if f["tickers"]:
        bits.append("Companies: " + ", ".join(f["tickers"]))
    if f["years"]:
        bits.append("Fiscal years: " + ", ".join(str(y) for y in f["years"]))
    if f["sections"]:
        bits.append("Sections: " + ", ".join(SECTIONS.get(s, s) for s in f["sections"]))
    st.caption(" | ".join(bits))

    dense_error = result["hits"].attrs.get("dense_error")
    if dense_error:
        st.caption("Semantic search was unavailable for this question, so keyword search was used. "
                   f"({dense_error[:150]})")

    check = result["citation_check"]
    cited = set()
    if check and not check["refused"]:
        cited = set(check["valid_citations"])
        c1, c2, c3 = st.columns(3)
        c1.metric("Evidence items cited", len(cited))
        c2.metric("Invalid citations", len(check["invalid_citations"]))
        c3.metric("Uncited factual sentences", len(check["uncited_sentences"]))
        if result["unverified_numbers"]:
            st.warning("These numbers appear in the answer but not in the evidence, so please verify them: "
                       + ", ".join(result["unverified_numbers"]))

    if result["evidence"]:
        st.subheader("Evidence")
        for e in result["evidence"]:
            tag = "  (cited in the answer)" if int(e["label"][1:]) in cited else ""
            with st.expander(f"[{e['label']}] {e['title']}{tag}"):
                st.markdown(safe(e["text"]))
                st.caption(f"id: {e['chunk_id']}")
                if e.get("source_url"):
                    st.markdown(f"[Open the source]({e['source_url']})")


st.title("Ask the filings")
st.caption("Answers use only passages retrieved from the 10-K filings and calculated metrics for number "
           "questions. Every statement should carry a citation such as [E1].")

with st.sidebar:
    st.header("Search settings")
    sel_t = st.multiselect("Company", list(config.COMPANIES),
                           format_func=lambda t: f"{t} - {config.COMPANIES[t]['name']}",
                           help="Leave empty to detect companies named in the question.")
    years = sorted(int(y) for y in data["fin"].loc[data["fin"]["in_manifest"], "fiscal_year"].unique())
    sel_y = st.multiselect("Fiscal year", years, help="Leave empty to search all years.")
    sel_s = st.multiselect("Section", list(SECTIONS), format_func=SECTIONS.get,
                           help="Leave empty to search all sections.")
    mode = st.selectbox("Search method", list(MODES), format_func=MODES.get)
    k = st.slider("Passages to retrieve", 3, 8, 5)
    st.caption(retriever.note)

with st.expander("Example questions"):
    for i, ex in enumerate(EXAMPLES):
        st.button(ex, key=f"example_{i}", on_click=set_question, args=(ex,))

question = st.text_area("Your question", key="question", height=90, max_chars=500,
                        placeholder="For example: What does Apple say about tariffs?")
if not config.GEMINI_API_KEY:
    st.warning("No Gemini API key is configured, so answers cannot be written. "
               "Retrieved evidence is still shown.")

if st.button("Ask", type="primary"):
    q = question.strip()
    if not q:
        st.warning("Type a question first.")
    elif common.ai_calls_left() <= 0:
        st.error("This session has used all of its AI requests. Reload the page to start a new session.")
    else:
        with st.spinner("Searching the filings and writing a cited answer..."):
            result = rag.answer_question(
                q, retriever, k=k, mode=mode,
                tickers=sel_t or None, years=sel_y or None, sections=sel_s or None,
                financials=data["fin"])
        common.use_ai_call()
        st.session_state["last_result"] = result

if st.session_state.get("last_result"):
    show_result(st.session_state["last_result"])

common.sidebar_footer()
