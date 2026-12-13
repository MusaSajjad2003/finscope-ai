# FinScope AI: evaluation report
*Generated 2026-12-13 from the saved result files.*

## 1. Scope and data
3 companies, 9 annual reports (Form 10-K), 1,366 text passages after parsing.

| ticker | business | market_risk | mdna | risk_factors |
|---|---|---|---|---|
| AAPL | 45 | 9 | 47 | 211 |
| MSFT | 150 | 6 | 135 | 211 |
| NVDA | 138 | 12 | 101 | 301 |

## 2. Section extraction
Method used to find each section:

| section | method | filings |
|---|---|---|
| business | item_heading | 9 |
| market_risk | item_heading | 9 |
| mdna | item_heading | 9 |
| risk_factors | item_heading | 9 |

Missing core sections: 0.

## 3. Financial data validation
Each filing-year is checked for balance sheet identity, gross profit identity, plausible margins, core metrics and whether extracted figures appear in filing text.

| check | pass | warn |
|---|---|---|
| balance_sheet_identity | 12 | 0 |
| capex_non_negative | 12 | 0 |
| core_metrics_present | 12 | 0 |
| current_assets_le_total | 12 | 0 |
| gross_profit_found_in_filing_text | 6 | 3 |
| gross_profit_identity | 12 | 0 |
| margins_plausible | 12 | 0 |
| operating_income_found_in_filing_text | 6 | 3 |
| revenue_found_in_filing_text | 9 | 0 |
| revenue_positive | 12 | 0 |

Failed checks: 0.

## 4. Sentiment analysis (FinBERT)
1,322 narrative passages scored (table-like passages excluded). Label distribution:

| label | share |
|---|---|
| neutral | 0.491 |
| negative | 0.449 |
| positive | 0.060 |

Average MD&A net sentiment:

| ticker | fiscal_year | mean_net_sentiment | pct_negative |
|---|---|---|---|
| AAPL | 2024 | 0.091 | 0.000 |
| AAPL | 2025 | -0.011 | 0.000 |
| AAPL | 2026 | -0.124 | 0.182 |
| MSFT | 2024 | 0.065 | 0.111 |
| MSFT | 2025 | 0.047 | 0.140 |
| MSFT | 2026 | 0.017 | 0.191 |
| NVDA | 2024 | -0.123 | 0.333 |
| NVDA | 2025 | -0.058 | 0.160 |
| NVDA | 2026 | -0.126 | 0.208 |

Human evaluation: not completed. State the sample size and reason in the final version of this report.

## 5. Retrieval evaluation
18 manually written questions. Recall@5 is the share of questions with at least one relevant passage in the top 5. Precision@5 is the relevant share of the top 5. MRR is the mean reciprocal rank of the first relevant passage.

| auto_filter | mode | recall_at_5 | precision_at_5 | mrr | questions |
|---|---|---|---|---|---|
| False | bm25 | 0.889 | 0.644 | 0.708 | 18 |
| False | dense | 1.000 | 0.711 | 0.861 | 18 |
| False | hybrid | 1.000 | 0.778 | 0.944 | 18 |
| True | bm25 | 1.000 | 0.956 | 0.935 | 18 |
| True | dense | 1.000 | 0.789 | 0.907 | 18 |
| True | hybrid | 1.000 | 0.922 | 1.000 | 18 |

## 6. Answer quality (RAG)
_Run `python scripts/evaluate_rag.py` first._

## 7. Narrative-to-numbers alerts
2 of 6 year-over-year comparisons were flagged.

| ticker | fiscal_year | tone_direction | mdna_tone_change | financial_direction | financial_score | status |
|---|---|---|---|---|---|---|
| AAPL | 2025 | more negative | -0.102 | mixed | 0.000 | No clear signal |
| AAPL | 2026 | more negative | -0.113 | improving | 0.833 | Cautious tone, stronger numbers |
| MSFT | 2025 | little changed | -0.018 | mixed | 0.167 | No clear signal |
| MSFT | 2026 | more negative | -0.030 | improving | 0.500 | Cautious tone, stronger numbers |
| NVDA | 2025 | more positive | 0.065 | improving | 0.667 | Aligned |
| NVDA | 2026 | more negative | -0.068 | mixed | -0.167 | No clear signal |

## 8. Software tests
`pytest -q`: 119 passed, 3 warnings in 91.26s (0:01:31)

## 9. Differences from the proposal and why
| Proposal | Implemented | Reason |
|---|---|---|
| PostgreSQL | Parquet files committed with the app | No database server needed and deployment stays simple |
| FAISS or ChromaDB | NumPy cosine similarity plus BM25 | Small corpus; fewer deployment dependencies |
| FinBERT at query time | FinBERT offline, saved outputs | Keeps deployment memory and startup light |
| FastAPI backend | Streamlit calls the Python package directly | Fewer moving parts |

## 10. Limitations
- Three technology companies and three filings each.
- Alert thresholds are heuristics, not statistically validated.
- Retrieval relevance is judged by keyword patterns.
- Risk Factors language is negative by convention.
- Peers compare fiscal periods ending in different calendar months.
- Debt excludes lease liabilities.
