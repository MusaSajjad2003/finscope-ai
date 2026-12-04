"""Phase 3: SEC XBRL company facts -> annual metrics, ratios, validation."""
import json
import re
from datetime import date, datetime

import numpy as np
import pandas as pd

from . import config

# Priority list of us-gaap tags per metric (first tag that has data wins).
CONCEPTS = {
    "revenue": ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues",
                "SalesRevenueNet", "RevenueFromContractWithCustomerIncludingAssessedTax"],
    "cost_of_revenue": ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"],
    "gross_profit": ["GrossProfit"],
    "operating_income": ["OperatingIncomeLoss"],
    "net_income": ["NetIncomeLoss", "ProfitLoss"],
    "rd_expense": ["ResearchAndDevelopmentExpense"],
    "ocf": ["NetCashProvidedByUsedInOperatingActivities"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"],
    "total_assets": ["Assets"],
    "total_liabilities": ["Liabilities"],
    "equity": ["StockholdersEquity",
               "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "current_assets": ["AssetsCurrent"],
    "current_liabilities": ["LiabilitiesCurrent"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue",
             "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"],
}
INSTANT_KEYS = {"total_assets", "total_liabilities", "equity", "current_assets",
                "current_liabilities", "cash"}
CORE_METRICS = ["revenue", "operating_income", "net_income", "total_assets", "equity", "ocf"]


def _d(s: str) -> date:
    return datetime.strptime(s, "%Y-%m-%d").date()


def load_facts(ticker: str) -> dict:
    path = config.DATA_RAW / ticker / "companyfacts.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _nearest(series: dict, end: date, tol: int = 5):
    """Exact period-end match, else the closest one within `tol` days."""
    if end in series:
        return end, series[end]
    best = None
    for d in series:
        gap = abs((d - end).days)
        if gap <= tol and (best is None or gap < best[0]):
            best = (gap, d)
    return (best[1], series[best[1]]) if best else (None, None)


class FactStore:
    """Annual values from one company's SEC 'company facts' JSON."""

    def __init__(self, facts: dict):
        self.gaap = facts.get("facts", {}).get("us-gaap", {})
        self._cache = {}

    def series(self, concept: str, instant: bool) -> dict:
        """{period_end_date: {val, accn, filed}} keeping annual durations only."""
        key = (concept, instant)
        if key in self._cache:
            return self._cache[key]
        out = {}
        for e in self.gaap.get(concept, {}).get("units", {}).get("USD", []):
            if "end" not in e or e.get("val") is None:
                continue
            end = _d(e["end"])
            if instant:
                if "start" in e:
                    continue
            else:
                if "start" not in e:
                    continue
                days = (end - _d(e["start"])).days
                if not 350 <= days <= 380:
                    continue
            filed = e.get("filed", "")
            cur = out.get(end)
            if cur is None or filed >= cur["filed"]:  # latest filing = restated value
                out[end] = {"val": float(e["val"]), "accn": e.get("accn", ""), "filed": filed}
        self._cache[key] = out
        return out

    def _first(self, concepts: list, end: date, instant: bool):
        for concept in concepts:
            _, rec = _nearest(self.series(concept, instant), end)
            if rec:
                return rec["val"], concept, rec["accn"]
        return None

    def get(self, key: str, end: date):
        hit = self._first(CONCEPTS[key], end, key in INSTANT_KEYS)
        return hit if hit else (None, None, None)

    def get_debt(self, end: date):
        """Long-term debt (noncurrent) + current portion + commercial paper, when tagged."""
        nc = self._first(["LongTermDebtNoncurrent"], end, True)
        if nc is None:
            total = self._first(["LongTermDebt"], end, True)
            return (total[0], "LongTermDebt", total[2]) if total else (None, None, None)
        value, used = nc[0], ["LongTermDebtNoncurrent"]
        for names in (["LongTermDebtCurrent", "DebtCurrent"], ["CommercialPaper"]):
            part = self._first(names, end, True)
            if part:
                value += part[0]
                used.append(part[1])
        return value, "+".join(used), nc[2]

    def prior_end(self, end: date):
        """Period end of the fiscal year before `end` (found via the revenue series)."""
        cands = []
        for concept in CONCEPTS["revenue"]:
            for d in self.series(concept, False):
                gap = (end - d).days
                if 350 <= gap <= 380:
                    cands.append((abs(gap - 365), d))
        return min(cands)[1] if cands else None


def build_financials(manifest: list, facts_loader=load_facts):
    """Return (metrics_df with ratios, provenance_df) for every filing + one base year."""
    rows, prov = [], []
    by_ticker = {}
    for m in manifest:
        by_ticker.setdefault(m["ticker"], []).append(m)

    for ticker, filings in by_ticker.items():
        store = FactStore(facts_loader(ticker))
        ends = sorted({_d(f["report_date"]) for f in filings})
        base = store.prior_end(ends[0])  # lets the oldest filing have a growth rate
        targets = ([(base, False)] if base else []) + [(e, True) for e in ends]
        name = config.COMPANIES.get(ticker, {}).get("name", ticker)

        for end, in_manifest in targets:
            row = {"ticker": ticker, "company": name, "fiscal_year": end.year,
                   "period_end": end.isoformat(), "in_manifest": in_manifest}

            def note(metric, concept, accn, value):
                prov.append({"ticker": ticker, "fiscal_year": end.year, "metric": metric,
                             "xbrl_concept": concept, "source_accession": accn, "value": value})

            for key in CONCEPTS:
                val, concept, accn = store.get(key, end)
                row[key] = np.nan if val is None else val
                if val is not None:
                    note(key, concept, accn, val)

            val, concept, accn = store.get_debt(end)
            row["debt"] = np.nan if val is None else val
            if val is not None:
                note("debt", concept, accn, val)

            row["gross_profit_derived"] = False
            if pd.isna(row["gross_profit"]) and pd.notna(row["revenue"]) \
                    and pd.notna(row["cost_of_revenue"]):
                row["gross_profit"] = row["revenue"] - row["cost_of_revenue"]
                row["gross_profit_derived"] = True
                note("gross_profit", "derived: revenue - cost_of_revenue", "", row["gross_profit"])

            row["liabilities_derived"] = False
            if pd.isna(row["total_liabilities"]) and pd.notna(row["total_assets"]) \
                    and pd.notna(row["equity"]):
                row["total_liabilities"] = row["total_assets"] - row["equity"]
                row["liabilities_derived"] = True
                note("total_liabilities", "derived: assets - equity", "", row["total_liabilities"])

            rows.append(row)

    return add_ratios(pd.DataFrame(rows)), pd.DataFrame(prov)


def _pos(s: pd.Series) -> pd.Series:
    """Keep only positive values (ratios with a zero/negative denominator become NaN)."""
    return s.where(s > 0)


def add_ratios(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["ticker", "period_end"]).reset_index(drop=True).copy()

    def num(col):
        return pd.to_numeric(df[col], errors="coerce")

    rev = _pos(num("revenue"))
    df["gross_margin"] = num("gross_profit") / rev
    df["operating_margin"] = num("operating_income") / rev
    df["net_margin"] = num("net_income") / rev
    df["rd_pct_revenue"] = num("rd_expense") / rev
    df["ocf_margin"] = num("ocf") / rev
    df["fcf"] = num("ocf") - num("capex")
    df["fcf_margin"] = df["fcf"] / rev
    df["fcf_conversion"] = df["fcf"] / _pos(num("net_income"))
    df["roe"] = num("net_income") / _pos(num("equity"))
    df["roa"] = num("net_income") / _pos(num("total_assets"))
    df["debt_to_equity"] = num("debt") / _pos(num("equity"))
    df["liabilities_to_assets"] = num("total_liabilities") / _pos(num("total_assets"))
    df["net_debt"] = num("debt") - num("cash")
    df["current_ratio"] = num("current_assets") / _pos(num("current_liabilities"))

    pe = pd.to_datetime(df["period_end"])
    prev_end = pe.groupby(df["ticker"]).shift(1)
    adjacent = (pe - prev_end).dt.days.between(350, 380)
    for col, name in [("revenue", "revenue_growth"),
                      ("operating_income", "operating_income_growth"),
                      ("net_income", "net_income_growth"),
                      ("ocf", "ocf_growth"), ("fcf", "fcf_growth")]:
        cur = pd.to_numeric(df[col], errors="coerce")
        prev = cur.groupby(df["ticker"]).shift(1)
        df[name] = (cur / prev - 1).where(adjacent & (prev > 0))
    return df


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Internal consistency checks. status is pass / fail / skip."""
    rows = []

    def add(r, check, status, detail=""):
        rows.append({"ticker": r["ticker"], "fiscal_year": r["fiscal_year"],
                     "check": check, "status": status, "detail": detail})

    for _, r in df.iterrows():
        need = ("total_assets", "total_liabilities", "equity")
        if r["liabilities_derived"] or any(pd.isna(r[c]) for c in need):
            add(r, "balance_sheet_identity", "skip", "liabilities derived or missing")
        else:
            gap = abs(r["total_assets"] - r["total_liabilities"] - r["equity"]) / r["total_assets"]
            add(r, "balance_sheet_identity", "pass" if gap <= 0.01 else "fail", f"gap={gap:.4%}")

        need = ("revenue", "cost_of_revenue", "gross_profit")
        if r["gross_profit_derived"] or any(pd.isna(r[c]) for c in need):
            add(r, "gross_profit_identity", "skip", "derived or missing")
        else:
            gap = abs(r["gross_profit"] - (r["revenue"] - r["cost_of_revenue"])) / r["revenue"]
            add(r, "gross_profit_identity", "pass" if gap <= 0.001 else "fail", f"gap={gap:.4%}")

        add(r, "revenue_positive", "pass" if pd.notna(r["revenue"]) and r["revenue"] > 0
            else "fail", "")

        gm, om, nm = r["gross_margin"], r["operating_margin"], r["net_margin"]
        if any(pd.isna(x) for x in (gm, om, nm)):
            add(r, "margins_plausible", "fail", "a margin is missing")
        else:
            ok = 0 <= gm <= 1 and -1 <= om <= 1 and -1 <= nm <= 1
            add(r, "margins_plausible", "pass" if ok else "fail",
                f"gross={gm:.1%} op={om:.1%} net={nm:.1%}")

        if pd.isna(r["current_assets"]) or pd.isna(r["total_assets"]):
            add(r, "current_assets_le_total", "skip", "missing")
        else:
            add(r, "current_assets_le_total",
                "pass" if r["current_assets"] <= r["total_assets"] else "fail", "")

        if pd.isna(r["capex"]):
            add(r, "capex_non_negative", "skip", "missing")
        else:
            add(r, "capex_non_negative", "pass" if r["capex"] >= 0 else "fail", "")

        missing = [c for c in CORE_METRICS if pd.isna(r[c])]
        add(r, "core_metrics_present", "fail" if missing else "pass", ",".join(missing))

    return pd.DataFrame(rows)


def _number_in_text(value_usd: float, text: str) -> bool:
    """Is the value (in $ millions, with thousands commas) present as a standalone number?"""
    millions = f"{int(round(abs(value_usd) / 1e6)):,}"
    return re.search(rf"(?<![\d,]){re.escape(millions)}(?![\d,])", text) is not None


def crosscheck_filing_text(df: pd.DataFrame, chunks: pd.DataFrame) -> pd.DataFrame:
    """Independent check: do extracted figures appear in the filing's own MD&A text?"""
    texts = {k: " ".join(g["text"]) for k, g in chunks.groupby(["ticker", "fiscal_year"])}
    rows = []
    for _, r in df[df["in_manifest"]].iterrows():
        text = texts.get((r["ticker"], r["fiscal_year"]))
        for key in ("revenue", "gross_profit", "operating_income"):
            if text is None or pd.isna(r[key]):
                status = "skip"
            else:
                status = "pass" if _number_in_text(r[key], text) else "warn"
            rows.append({"ticker": r["ticker"], "fiscal_year": r["fiscal_year"],
                         "check": f"{key}_found_in_filing_text", "status": status,
                         "detail": "informational: tables may show the figure differently"})
    return pd.DataFrame(rows)