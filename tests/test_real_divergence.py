import pandas as pd
import pytest

from finscope import brief, config, divergence


P = config.DATA_PROCESSED
needs_data = pytest.mark.skipif(
    not all((P / f).exists() for f in ("financials.parquet", "sentiment_summary.parquet",
                                        "chunks.parquet", "sentiment_chunks.parquet")),
    reason="run the earlier phases first")
KNOWN = {divergence.STATUS_OPTIMISTIC, divergence.STATUS_CAUTIOUS, divergence.STATUS_ALIGNED,
         divergence.STATUS_NONE, divergence.STATUS_NODATA}


@needs_data
def test_alerts_cover_every_company_transition():
    fin = pd.read_parquet(P / "financials.parquet")
    sent = pd.read_parquet(P / "sentiment_summary.parquet")
    alerts = divergence.build_alerts(fin, sent)
    assert len(alerts) >= 6
    assert set(alerts["ticker"]) == {"AAPL", "MSFT", "NVDA"}
    assert set(alerts["status"]) <= KNOWN
    assert alerts["mdna_tone_change"].notna().all()
    assert (alerts["status"] != divergence.STATUS_NODATA).all()


@needs_data
def test_peer_comparison_has_all_companies_each_year():
    fin = pd.read_parquet(P / "financials.parquet")
    sent = pd.read_parquet(P / "sentiment_summary.parquet")
    for fy in (2024, 2025, 2026):
        assert len(divergence.peer_comparison(fin, sent, fy)) == 3


@needs_data
def test_theme_shares_are_valid():
    themes = divergence.theme_prevalence(pd.read_parquet(P / "chunks.parquet"))
    assert themes["share"].between(0, 1).all()
    per_filing = themes.groupby(["ticker", "fiscal_year"])
    assert (per_filing["theme"].nunique() == len(divergence.RISK_THEMES)).all()
    assert (per_filing["share"].max() > 0).all()


@needs_data
def test_a_brief_builds_for_every_company_without_the_llm():
    data = brief.load_data()
    filed = data["fin"][data["fin"]["in_manifest"]]
    for ticker, g in filed.groupby("ticker"):
        b = brief.build_brief(ticker, int(g["fiscal_year"].max()), data)
        assert b["company"] in brief.render_markdown(b)
        assert b["company"] in brief.render_html(b)
