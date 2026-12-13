# FinScope AI

Evidence-based financial research and intelligence platform. It reads SEC 10-K filings of Apple,
Microsoft and NVIDIA, calculates financial indicators from SEC XBRL data, measures management tone with
FinBERT, answers questions with citations, and flags places where commentary tone and financial momentum disagree.

**Live demo:**(https://finscope-ai-musa.streamlit.app/)

Academic research-support prototype (COMSATS University Islamabad). Not investment advice.

## What it does

| Module | What it does |
|---|---|
| Document Q&A | BM25 plus Gemini embeddings fused with Reciprocal Rank Fusion; cited Gemini answers with citation and number checks |
| Financial analysis | Revenue, margins, cash flow and leverage calculated from SEC XBRL company facts |
| Management tone | FinBERT sentiment for filing sections, per filing and year |
| Peer comparison | Side-by-side metrics and ranks for the three companies |
| Narrative-to-numbers review | Flags opposing tone and financial momentum for human review |
| Research brief | Downloadable HTML/Markdown report with findings, tables, evidence and limitations |

## Architecture

```text
SEC EDGAR -> 10-K HTML + XBRL facts
  -> parsed sections and chunks -> chunks.parquet
  -> financial metrics -> financials.parquet
chunks -> FinBERT (offline) -> sentiment chunks and summary
chunks -> Gemini embeddings (offline) -> embeddings.npy
processed data -> alerts, peers, risk themes and briefs
Streamlit app -> saved data locally, Gemini live for answers and query embeddings
```

Heavy models run offline. The deployed app reads saved processed data.

## Run locally

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
copy .env.example .env
# Add a real GEMINI_API_KEY and SEC_USER_AGENT to .env
streamlit run app/Home.py
```

For app-only use with a separate environment:

```powershell
py -3.12 -m venv .venv-app
.venv-app\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app/Home.py
```

## Rebuild data

```powershell
pip install -r requirements-nlp.txt
python scripts/ingest.py
python scripts/build_chunks.py
python scripts/build_financials.py
python scripts/build_sentiment.py
python scripts/build_divergence.py
python scripts/make_brief.py --all
```

Embeddings are optional and require Gemini quota:

```powershell
python scripts/build_embeddings.py --batch-size 20 --pause 15
```

## Tests and evaluation

```powershell
pytest -q
python scripts/evaluate_retrieval.py
python scripts/evaluate_rag.py
python scripts/build_report.py --run-tests
```

Evaluation results are written to `docs/`.

## Deployment

Deploy to Streamlit Community Cloud with:

- Repository: this repository
- Branch: `main`
- Main file: `app/Home.py`
- Python: `3.12`
- Gemini settings: Streamlit Community Cloud Secrets

Example secrets:

```toml
GEMINI_API_KEY = "your-separate-deployed-app-key"
GEMINI_MODEL = "gemini-3.5-flash"
GEMINI_EMBED_MODEL = "gemini-embedding-001"
```

Never commit `.env`, `GEMINI_API_KEY`, or `.streamlit/secrets.toml`.

## Limitations

- Coverage is limited to three U.S. technology companies and three recent 10-K filings each.
- Fiscal years end in different months.
- FinBERT tone is a model estimate, not a legal or investment judgment.
- Risk-theme shares are keyword-based.
- Retrieval evaluation uses automatic keyword relevance patterns rather than human passage review.
- Divergence alerts use fixed thresholds and only two comparisons per company.
- Debt excludes lease liabilities.

## Data sources

SEC EDGAR filings and XBRL company facts, Hugging Face ProsusAI/finbert, and Google Gemini.
