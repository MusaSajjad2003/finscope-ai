import numpy as np
import pandas as pd
import pytest

from finscope import divergence

from .synthetic import make_chunks, make_fin, make_sent


def alerts_by_key(**kw):
    alerts = divergence.build_alerts(make_fin(), make_sent(), **kw)
    return alerts, alerts.set_index(["ticker", "fiscal_year"])


def test_financial_changes_and_score():
    ch = divergence.financial_changes(make_fin()).set_index(["ticker", "fiscal_year"])
    assert ch.loc[("X", 2025), "chg_gross_margin"] == pytest.approx(0.02)
    assert ch.loc[("X", 2025), "chg_fcf"] == pytest.approx(0.10)
    assert pd.isna(ch.loc[("X", 2023), "chg_gross_margin"])
    score, parts = divergence.financial_score(ch.loc[("X", 2025)].to_dict())
    assert score == pytest.approx(1.0) and len(parts) == 6
    score, _ = divergence.financial_score(ch.loc[("X", 2026)].to_dict())
    assert score == pytest.approx(-1.0)


@pytest.mark.parametrize("tone,fin,expected", [
    ("more positive", "deteriorating", divergence.STATUS_OPTIMISTIC),
    ("more negative", "improving", divergence.STATUS_CAUTIOUS),
    ("more positive", "improving", divergence.STATUS_ALIGNED),
    ("more negative", "deteriorating", divergence.STATUS_ALIGNED),
    ("little changed", "improving", divergence.STATUS_NONE),
    ("more positive", "mixed", divergence.STATUS_NONE),
    ("n/a", "improving", divergence.STATUS_NODATA),
    ("more positive", "n/a", divergence.STATUS_NODATA),
])
def test_classify(tone, fin, expected):
    assert divergence.classify(tone, fin) == expected


def test_build_alerts_statuses():
    alerts, by = alerts_by_key()
    assert len(alerts) == 4
    assert by.loc[("X", 2025), "status"] == divergence.STATUS_CAUTIOUS
    assert by.loc[("X", 2026), "status"] == divergence.STATUS_OPTIMISTIC
    assert by.loc[("Y", 2025), "status"] == divergence.STATUS_ALIGNED
    assert by.loc[("Y", 2026), "status"] == divergence.STATUS_NONE
    assert int(alerts["alert"].sum()) == 2
    assert list(alerts.columns) == divergence.ALERT_COLUMNS


def test_alert_summary_mentions_company_drivers_and_verdict():
    _, by = alerts_by_key()
    text = by.loc[("X", 2025), "summary"]
    assert "X Corp FY2025 vs FY2024" in text
    assert "gross margin rose 2.0 pp" in text
    assert "free cash flow rose 10%" in text
    assert divergence.STATUS_CAUTIOUS in text


def test_thresholds_are_adjustable():
    _, by = alerts_by_key(tone_threshold=0.07)
    assert by.loc[("X", 2026), "status"] == divergence.STATUS_NONE
    assert not by.loc[("X", 2026), "alert"]


def test_too_few_indicators_gives_insufficient_data():
    fin = make_fin()
    mask = (fin["ticker"] == "X") & (fin["fiscal_year"] == 2025)
    fin.loc[mask, ["gross_margin", "operating_margin", "net_margin", "revenue_growth"]] = np.nan
    by = divergence.build_alerts(fin, make_sent()).set_index(["ticker", "fiscal_year"])
    assert by.loc[("X", 2025), "status"] == divergence.STATUS_NODATA


def test_peer_comparison_and_ranks():
    peers = divergence.peer_comparison(make_fin(), make_sent(), 2025)
    assert peers["ticker"].tolist() == ["X", "Y"]
    assert peers.loc[peers["ticker"] == "X", "revenue_bn"].iloc[0] == pytest.approx(120.0)
    assert peers.loc[peers["ticker"] == "X", "mdna_tone"].iloc[0] == pytest.approx(0.05)
    table = pd.DataFrame({"ticker": ["A", "B", "C"], "debt_to_equity": [1.0, 0.5, 2.0],
                          "revenue_growth": [.1, .3, .2], "mdna_tone": [np.nan] * 3})
    r = divergence.peer_ranks(table).set_index("ticker")
    assert r["debt_to_equity"].tolist() == [2.0, 1.0, 3.0]
    assert r["revenue_growth"].tolist() == [3.0, 1.0, 2.0]
    assert "mdna_tone" not in r.columns


def test_theme_prevalence_and_shifts():
    themes = divergence.theme_prevalence(make_chunks())
    tariff = "Trade, tariffs and export controls"
    row = themes[(themes["fiscal_year"] == 2025) & (themes["theme"] == tariff)].iloc[0]
    assert row["risk_chunks"] == 4 and row["share"] == pytest.approx(0.5)
    cyber = themes[(themes["fiscal_year"] == 2025) & (themes["theme"] == "Cybersecurity and data privacy")]
    assert cyber["share"].iloc[0] == pytest.approx(0.25)
    shifts = divergence.theme_shifts(themes, "X", 2026, n=1)
    assert shifts["theme"].tolist() == [tariff]
    assert shifts["change"].iloc[0] == pytest.approx(0.25)
    assert divergence.theme_shifts(themes, "X", 2025).empty
