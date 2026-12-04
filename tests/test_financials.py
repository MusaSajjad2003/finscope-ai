import json
from datetime import date

import pandas as pd
import pytest

from finscope import config, financials


def usd(entries):
    return {"units": {"USD": entries}}


def dur(start, end, val, filed="2025-01-01", accn="acc"):
    return {"start": start, "end": end, "val": val, "filed": filed, "accn": accn}


def inst(end, val, filed="2025-01-01", accn="acc"):
    return {"end": end, "val": val, "filed": filed, "accn": accn}


def wrap(**concepts):
    return {"facts": {"us-gaap": concepts}}


# ---------- extraction ----------

def test_series_excludes_quarterly_and_prefers_latest_filing():
    facts = wrap(Revenues=usd([
        dur("2023-10-01", "2024-09-28", 1000, "2024-11-01", "a1"),
        dur("2024-06-30", "2024-09-28", 300, "2024-11-01", "a1"),   # quarter -> excluded
        dur("2023-10-01", "2024-09-28", 1010, "2025-11-01", "a2"),  # restated -> wins
    ]))
    s = financials.FactStore(facts).series("Revenues", instant=False)
    assert list(s) == [date(2024, 9, 28)]
    assert s[date(2024, 9, 28)]["val"] == 1010


def test_lookup_tolerates_small_date_gap():
    series = financials.FactStore(wrap(Assets=usd([inst("2024-09-28", 5)]))).series("Assets", True)
    assert financials._nearest(series, date(2024, 9, 30))[1]["val"] == 5
    assert financials._nearest(series, date(2024, 10, 15)) == (None, None)


def test_get_falls_back_to_second_concept():
    facts = wrap(SalesRevenueNet=usd([dur("2023-10-01", "2024-09-28", 700, accn="z9")]))
    val, concept, accn = financials.FactStore(facts).get("revenue", date(2024, 9, 28))
    assert (val, concept, accn) == (700, "SalesRevenueNet", "z9")


def test_debt_sums_current_and_commercial_paper():
    facts = wrap(
        LongTermDebtNoncurrent=usd([inst("2024-09-28", 100)]),
        LongTermDebtCurrent=usd([inst("2024-09-28", 10)]),
        CommercialPaper=usd([inst("2024-09-28", 5)]),
    )
    val, concept, _ = financials.FactStore(facts).get_debt(date(2024, 9, 28))
    assert val == 115
    assert concept == "LongTermDebtNoncurrent+LongTermDebtCurrent+CommercialPaper"


def test_debt_falls_back_to_total_when_no_noncurrent():
    facts = wrap(LongTermDebt=usd([inst("2024-09-28", 90)]))
    val, concept, _ = financials.FactStore(facts).get_debt(date(2024, 9, 28))
    assert (val, concept) == (90, "LongTermDebt")


def test_prior_end_finds_previous_fiscal_year():
    facts = wrap(Revenues=usd([
        dur("2022-10-01", "2023-09-30", 800),
        dur("2023-10-01", "2024-09-28", 1000),
    ]))
    store = financials.FactStore(facts)
    assert store.prior_end(date(2024, 9, 28)) == date(2023, 9, 30)


# ---------- ratios ----------

def two_year_frame(**over):
    base = {
        "ticker": ["X", "X"], "period_end": ["2023-12-31", "2024-12-31"],
        "revenue": [100.0, 150.0], "gross_profit": [40.0, 75.0],
        "operating_income": [20.0, 45.0], "net_income": [10.0, 30.0],
        "rd_expense": [8.0, 12.0], "ocf": [20.0, 50.0], "capex": [5.0, 10.0],
        "equity": [50.0, 100.0], "debt": [25.0, 50.0], "cash": [5.0, 10.0],
        "total_assets": [200.0, 300.0], "total_liabilities": [150.0, 200.0],
        "current_assets": [80.0, 90.0], "current_liabilities": [40.0, 45.0],
    }
    base.update(over)
    return pd.DataFrame(base)


def test_ratio_math():
    out = financials.add_ratios(two_year_frame())
    r = out.iloc[1]
    assert r["revenue_growth"] == pytest.approx(0.5)
    assert r["net_income_growth"] == pytest.approx(2.0)
    assert r["gross_margin"] == pytest.approx(0.5)
    assert r["net_margin"] == pytest.approx(0.2)
    assert r["fcf"] == pytest.approx(40.0)
    assert r["fcf_margin"] == pytest.approx(40 / 150)
    assert r["debt_to_equity"] == pytest.approx(0.5)
    assert r["current_ratio"] == pytest.approx(2.0)
    assert r["net_debt"] == pytest.approx(40.0)
    assert pd.isna(out.iloc[0]["revenue_growth"])


def test_growth_is_nan_when_prior_is_not_positive():
    out = financials.add_ratios(two_year_frame(net_income=[-5.0, 30.0]))
    assert pd.isna(out.iloc[1]["net_income_growth"])
    assert out.iloc[1]["revenue_growth"] == pytest.approx(0.5)


def test_growth_is_nan_when_years_not_adjacent():
    out = financials.add_ratios(two_year_frame(period_end=["2022-12-31", "2024-12-31"]))
    assert pd.isna(out.iloc[1]["revenue_growth"])


def test_build_financials_adds_base_year_and_growth():
    facts = wrap(
        Revenues=usd([dur("2022-10-01", "2023-09-30", 800),
                      dur("2023-10-01", "2024-09-28", 1000),
                      dur("2024-09-29", "2025-09-27", 1200)]),
        NetIncomeLoss=usd([dur("2022-10-01", "2023-09-30", 80),
                           dur("2023-10-01", "2024-09-28", 100),
                           dur("2024-09-29", "2025-09-27", 150)]),
    )
    manifest = [
        {"ticker": "AAPL", "report_date": "2024-09-28", "accession": "a24"},
        {"ticker": "AAPL", "report_date": "2025-09-27", "accession": "a25"},
    ]
    df, prov = financials.build_financials(manifest, facts_loader=lambda t: facts)
    assert df["fiscal_year"].tolist() == [2023, 2024, 2025]
    assert df["in_manifest"].tolist() == [False, True, True]
    assert pd.isna(df.iloc[0]["revenue_growth"])
    assert df.iloc[1]["revenue_growth"] == pytest.approx(0.25)
    assert df.iloc[2]["revenue_growth"] == pytest.approx(0.2)
    assert "revenue" in set(prov["metric"])


# ---------- validation ----------

def good_row(**over):
    r = dict(ticker="X", fiscal_year=2024, liabilities_derived=False,
             gross_profit_derived=False, revenue=1000.0, cost_of_revenue=600.0,
             gross_profit=400.0, operating_income=200.0, net_income=150.0,
             total_assets=500.0, total_liabilities=300.0, equity=200.0, ocf=220.0,
             current_assets=250.0, capex=30.0, gross_margin=0.4, operating_margin=0.2,
             net_margin=0.15)
    r.update(over)
    return pd.DataFrame([r])


def test_validate_flags_broken_balance_sheet():
    res = financials.validate(good_row(total_liabilities=10.0))
    status = res[res["check"] == "balance_sheet_identity"]["status"].iloc[0]
    assert status == "fail"


def test_validate_passes_consistent_row():
    res = financials.validate(good_row())
    assert "fail" not in set(res["status"])


def test_number_in_text_matching():
    text = "Total net sales | $391,035 | 2 %"
    assert financials._number_in_text(391_035_000_000, text) is True
    assert financials._number_in_text(391_036_000_000, text) is False
    assert financials._number_in_text(1_391_035_000_000, "Sales 1,391,035 total") is True
    assert financials._number_in_text(391_035_000_000, "Sales 1,391,035 total") is False


# ---------- real data (skipped until build_financials.py has run) ----------

PARQUET = config.DATA_PROCESSED / "financials.parquet"
REPORT = config.DATA_PROCESSED / "validation_report.csv"
needs_data = pytest.mark.skipif(not (PARQUET.exists() and REPORT.exists()),
                                reason="run scripts/build_financials.py first")

# Published figures in $ millions: (revenue, net income)
GOLDEN = {
    ("AAPL", 2024): (391_035, 93_736),
    ("AAPL", 2025): (416_161, 112_010),
    ("MSFT", 2024): (245_122, 88_136),
    ("MSFT", 2025): (281_724, 101_832),
    ("NVDA", 2024): (60_922, 29_760),
    ("NVDA", 2025): (130_497, 72_880),
}


@pytest.fixture(scope="module")
def fin():
    return pd.read_parquet(PARQUET)


@needs_data
def test_all_manifest_periods_present(fin):
    manifest = json.loads((config.DATA_PROCESSED / "manifest.json").read_text(encoding="utf-8"))
    expected = {(m["ticker"], int(m["report_date"][:4])) for m in manifest}
    got = {(r.ticker, r.fiscal_year) for r in fin[fin["in_manifest"]].itertuples()}
    assert got == expected


@needs_data
def test_core_metrics_present(fin):
    core = fin[fin["in_manifest"]][financials.CORE_METRICS]
    assert not core.isna().any().any(), core.isna().sum().to_dict()


@needs_data
def test_published_revenue_and_net_income_match(fin):
    for (ticker, fy), (rev, ni) in GOLDEN.items():
        row = fin[(fin["ticker"] == ticker) & (fin["fiscal_year"] == fy)]
        assert len(row) == 1, f"{ticker} FY{fy} missing"
        assert row["revenue"].iloc[0] / 1e6 == pytest.approx(rev, rel=1e-3), f"{ticker} FY{fy} revenue"
        assert row["net_income"].iloc[0] / 1e6 == pytest.approx(ni, rel=1e-3), f"{ticker} FY{fy} net income"


@needs_data
def test_no_failed_validation_checks():
    report = pd.read_csv(REPORT)
    failed = report[report["status"] == "fail"]
    assert failed.empty, failed.to_string(index=False)