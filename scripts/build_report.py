"""Phase 9: assemble the evaluation report from saved result files."""
import argparse
import datetime
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from finscope import config

P = config.DATA_PROCESSED
D = config.ROOT / "docs"


def read(path):
    return pd.read_csv(path) if path.exists() else None


def md_table(df, digits=3):
    if df is None or len(df) == 0:
        return "_Not available._"
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda x: "" if pd.isna(x) else f"{x:.{digits}f}")
    head = "| " + " | ".join(map(str, d.columns)) + " |"
    sep = "|" + "|".join(["---"] * len(d.columns)) + "|"
    rows = ["| " + " | ".join(str(v).replace("|", "\\|") for v in r) + " |"
            for r in d.itertuples(index=False)]
    return "\n".join([head, sep, *rows])


def test_result(run: bool) -> str:
    if not run:
        return "Run `pytest -q` and record the result here."
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q"],
                          capture_output=True, text=True, cwd=config.ROOT)
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    return f"`pytest -q`: {lines[-1] if lines else 'no output'}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-tests", action="store_true")
    args = parser.parse_args()

    manifest = pd.read_json(P / "manifest.json")
    chunks = pd.read_parquet(P / "chunks.parquet")
    diag = read(P / "sections_diagnostics.csv")
    val = read(P / "validation_report.csv")
    sent_chunks = pd.read_parquet(P / "sentiment_chunks.parquet")
    sent = pd.read_parquet(P / "sentiment_summary.parquet")
    retr = read(D / "retrieval_evaluation.csv")
    rag_sum = read(D / "rag_evaluation_summary.csv")
    sent_eval = read(D / "sentiment_evaluation.csv")
    sent_cm = read(D / "sentiment_confusion_matrix.csv")
    alerts = read(D / "divergence_alerts.csv")

    L = ["# FinScope AI: evaluation report",
         f"*Generated {datetime.date.today().isoformat()} from the saved result files.*", "",
         "## 1. Scope and data",
         f"{manifest['ticker'].nunique()} companies, {len(manifest)} annual reports (Form 10-K), "
         f"{len(chunks):,} text passages after parsing.", "",
         md_table(chunks.groupby(["ticker", "section"]).size().unstack(fill_value=0).reset_index()), "",
         "## 2. Section extraction"]
    if diag is not None:
        core_missing = int(((diag["method"] == "MISSING") &
                            diag["section"].isin(["business", "risk_factors", "mdna"])).sum())
        L += ["Method used to find each section:", "",
              md_table(diag.groupby(["section", "method"]).size().rename("filings").reset_index()), "",
              f"Missing core sections: {core_missing}."]
    else:
        L.append("_Not available._")

    L += ["", "## 3. Financial data validation",
          "Each filing-year is checked for balance sheet identity, gross profit identity, plausible margins, "
          "core metrics and whether extracted figures appear in filing text.", ""]
    if val is not None:
        L += [md_table(val.groupby(["check", "status"]).size().unstack(fill_value=0).reset_index()), "",
              f"Failed checks: {int((val['status'] == 'fail').sum())}."]
    else:
        L.append("_Not available._")

    L += ["", "## 4. Sentiment analysis (FinBERT)",
          f"{len(sent_chunks):,} narrative passages scored (table-like passages excluded). "
          "Label distribution:", "",
          md_table(sent_chunks["label"].value_counts(normalize=True).rename("share")
                   .rename_axis("label").reset_index()), "",
          "Average MD&A net sentiment:", "",
          md_table(sent[sent["section"] == "mdna"]
                   [["ticker", "fiscal_year", "mean_net_sentiment", "pct_negative"]]), ""]
    if sent_eval is not None:
        L += ["Human evaluation:", "", md_table(sent_eval), "",
              "Confusion matrix (rows: human label, columns: FinBERT):", "", md_table(sent_cm)]
    else:
        L.append("Human evaluation: not completed. "
                 "State the sample size and reason in the final version of this report.")

    L += ["", "## 5. Retrieval evaluation",
          "18 manually written questions. Recall@5 is the share of questions with at least one relevant "
          "passage in the top 5. Precision@5 is the relevant share of the top 5. MRR is the mean reciprocal "
          "rank of the first relevant passage.", "",
          md_table(retr), "",
          "## 6. Answer quality (RAG)"]
    if rag_sum is not None:
        L += ["Automatic checks:", "", md_table(rag_sum), "",
              "Manual check: _record here how many of 5 inspected answers were fully supported by evidence._"]
    else:
        L.append("_Run `python scripts/evaluate_rag.py` first._")

    L += ["", "## 7. Narrative-to-numbers alerts"]
    if alerts is not None:
        L += [f"{int(alerts['alert'].sum())} of {len(alerts)} year-over-year comparisons were flagged.",
              "",
              md_table(alerts[["ticker", "fiscal_year", "tone_direction", "mdna_tone_change",
                               "financial_direction", "financial_score", "status"]])]
    else:
        L.append("_Not available._")

    L += ["", "## 8. Software tests", test_result(args.run_tests), "",
          "## 9. Differences from the proposal and why",
          "| Proposal | Implemented | Reason |", "|---|---|---|",
          "| PostgreSQL | Parquet files committed with the app | No database server needed and deployment stays simple |",
          "| FAISS or ChromaDB | NumPy cosine similarity plus BM25 | Small corpus; fewer deployment dependencies |",
          "| FinBERT at query time | FinBERT offline, saved outputs | Keeps deployment memory and startup light |",
          "| FastAPI backend | Streamlit calls the Python package directly | Fewer moving parts |", "",
          "## 10. Limitations",
          "- Three technology companies and three filings each.",
          "- Alert thresholds are heuristics, not statistically validated.",
          "- Retrieval relevance is judged by keyword patterns.",
          "- Risk Factors language is negative by convention.",
          "- Peers compare fiscal periods ending in different calendar months.",
          "- Debt excludes lease liabilities."]
    D.mkdir(exist_ok=True)
    out = D / "EVALUATION_REPORT.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"Wrote {out.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
