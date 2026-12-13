"""Phase 6: narrative-to-numbers divergence alerts, peer comparison and risk themes."""
import pandas as pd

TONE_THRESHOLD = 0.03
FIN_THRESHOLD = 0.30
MIN_INDICATORS = 4

INDICATORS = [
    ("gross_margin", "gross margin", "pp", 0.01),
    ("operating_margin", "operating margin", "pp", 0.01),
    ("net_margin", "net margin", "pp", 0.01),
    ("revenue_growth", "revenue growth rate", "pp", 0.02),
    ("fcf", "free cash flow", "pct", 0.05),
    ("ocf", "operating cash flow", "pct", 0.05),
]

STATUS_OPTIMISTIC = "Optimistic tone, weaker numbers"
STATUS_CAUTIOUS = "Cautious tone, stronger numbers"
STATUS_ALIGNED = "Aligned"
STATUS_NONE = "No clear signal"
STATUS_NODATA = "Insufficient data"
ALERT_STATUSES = {STATUS_OPTIMISTIC, STATUS_CAUTIOUS}

ALERT_COLUMNS = ["ticker", "company", "fiscal_year", "prior_fiscal_year", "mdna_tone", "mdna_tone_change",
                 "tone_direction", "risk_tone_change", "financial_score", "financial_direction",
                 "indicators_used", "drivers", "status", "alert", "summary"]

HIGHER_IS_BETTER = {
    "revenue_bn": True, "revenue_growth": True, "gross_margin": True,
    "operating_margin": True, "net_margin": True, "fcf_margin": True, "roe": True,
    "debt_to_equity": False, "mdna_tone": True,
}

RISK_THEMES = {
    "Supply chain and manufacturing": r"supply chain|supplier|sole[- ]source|single[- ]source|manufactur",
    "Trade, tariffs and export controls": r"tariff|export control|trade restriction|sanction|trade (?:dispute|war|polic)",
    "Geopolitics (China / Taiwan)": r"china|taiwan|geopolitic|military conflict",
    "Cybersecurity and data privacy": r"cyber|data breach|security breach|ransomware|malware|unauthorized access|privacy",
    "Competition": r"compet",
    "Regulation and antitrust": r"antitrust|regulat|digital markets act|legislat",
    "Artificial intelligence": r"artificial intelligence|\bAI\b|machine learning|generative",
    "Macroeconomic conditions": r"inflation|recession|interest rates?|macroeconomic|economic (?:condition|downturn|uncertaint)|consumer spending",
    "Intellectual property and litigation": r"intellectual property|patent|litigation|infring|legal proceeding",
    "Currency exchange": r"foreign currenc|exchange rates?|currency",
    "Talent": r"personnel|talent|key employees|retain|workforce",
}


def financial_changes(fin: pd.DataFrame) -> pd.DataFrame:
    """Calculate each adjacent fiscal-year indicator change per company."""
    df = fin.sort_values(["ticker", "period_end"]).reset_index(drop=True)
    pe = pd.to_datetime(df["period_end"])
    prev_end = pe.groupby(df["ticker"]).shift(1)
    adjacent = (pe - prev_end).dt.days.between(350, 380)
    out = df[["ticker", "company", "fiscal_year", "period_end"]].copy()
    out["prior_fiscal_year"] = df["fiscal_year"].groupby(df["ticker"]).shift(1).where(adjacent)
    for col, _label, kind, _thr in INDICATORS:
        cur = pd.to_numeric(df[col], errors="coerce")
        prev = cur.groupby(df["ticker"]).shift(1)
        change = cur - prev if kind == "pp" else (cur / prev - 1).where(prev > 0)
        out[f"chg_{col}"] = change.where(adjacent)
    return out


def financial_score(row: dict):
    parts = []
    for col, label, kind, thr in INDICATORS:
        v = row.get(f"chg_{col}")
        if v is None or pd.isna(v):
            continue
        signal = 1 if v >= thr else (-1 if v <= -thr else 0)
        parts.append({"metric": col, "label": label, "kind": kind, "change": float(v), "signal": signal})
    if len(parts) < MIN_INDICATORS:
        return None, parts
    return sum(p["signal"] for p in parts) / len(parts), parts


def describe_change(p: dict) -> str:
    v = p["change"]
    if p["kind"] == "pp":
        if p["metric"] == "revenue_growth":
            return f"revenue growth {'accelerated' if v > 0 else 'slowed'} by {abs(v) * 100:.1f} pp"
        return f"{p['label']} {'rose' if v > 0 else 'fell'} {abs(v) * 100:.1f} pp"
    return f"{p['label']} {'rose' if v > 0 else 'fell'} {abs(v) * 100:.0f}%"


def tone_direction(change, threshold: float) -> str:
    if change is None or pd.isna(change):
        return "n/a"
    if change >= threshold:
        return "more positive"
    if change <= -threshold:
        return "more negative"
    return "little changed"


def financial_direction(score, threshold: float) -> str:
    if score is None or pd.isna(score):
        return "n/a"
    if score >= threshold:
        return "improving"
    if score <= -threshold:
        return "deteriorating"
    return "mixed"


def classify(tone_dir: str, fin_dir: str) -> str:
    if "n/a" in (tone_dir, fin_dir):
        return STATUS_NODATA
    if tone_dir == "more positive" and fin_dir == "deteriorating":
        return STATUS_OPTIMISTIC
    if tone_dir == "more negative" and fin_dir == "improving":
        return STATUS_CAUTIOUS
    if ((tone_dir == "more positive" and fin_dir == "improving") or
            (tone_dir == "more negative" and fin_dir == "deteriorating")):
        return STATUS_ALIGNED
    return STATUS_NONE


def _summary(r: dict) -> str:
    name = r["company"] if isinstance(r["company"], str) else r["ticker"]
    prior = f"FY{r['prior_fiscal_year']}" if r["prior_fiscal_year"] else "the prior year"
    score = "n/a" if r["financial_score"] is None or pd.isna(r["financial_score"]) \
        else f"{r['financial_score']:+.2f}"
    return (f"{name} FY{r['fiscal_year']} vs {prior}: MD&A tone {r['tone_direction']} "
            f"({r['mdna_tone_change']:+.3f}); numbers {r['financial_direction']} "
            f"(score {score}: {r['drivers']}). Verdict: {r['status']}.")


def build_alerts(fin: pd.DataFrame, sent: pd.DataFrame, tone_threshold: float = TONE_THRESHOLD,
                 fin_threshold: float = FIN_THRESHOLD) -> pd.DataFrame:
    changes = financial_changes(fin)
    mdna = (sent[sent["section"] == "mdna"]
            [["ticker", "fiscal_year", "mean_net_sentiment", "tone_change"]]
            .rename(columns={"mean_net_sentiment": "mdna_tone", "tone_change": "mdna_tone_change"}))
    risk = (sent[sent["section"] == "risk_factors"]
            [["ticker", "fiscal_year", "mean_net_sentiment", "tone_change"]]
            .rename(columns={"mean_net_sentiment": "risk_tone", "tone_change": "risk_tone_change"}))
    merged = (mdna.merge(risk, on=["ticker", "fiscal_year"], how="left")
                  .merge(changes, on=["ticker", "fiscal_year"], how="left"))
    rows = []
    for r in merged.sort_values(["ticker", "fiscal_year"]).to_dict("records"):
        if pd.isna(r["mdna_tone_change"]):
            continue
        score, parts = financial_score(r)
        t_dir = tone_direction(r["mdna_tone_change"], tone_threshold)
        f_dir = financial_direction(score, fin_threshold)
        status = classify(t_dir, f_dir)
        prior = r.get("prior_fiscal_year")
        row = {
            "ticker": r["ticker"], "company": r.get("company"), "fiscal_year": int(r["fiscal_year"]),
            "prior_fiscal_year": None if prior is None or pd.isna(prior) else int(prior),
            "mdna_tone": r["mdna_tone"], "mdna_tone_change": r["mdna_tone_change"],
            "tone_direction": t_dir, "risk_tone_change": r.get("risk_tone_change"),
            "financial_score": score, "financial_direction": f_dir, "indicators_used": len(parts),
            "drivers": "; ".join(describe_change(p) for p in parts if p["signal"] != 0)
                       or "no material change in the tracked metrics",
            "status": status, "alert": status in ALERT_STATUSES,
        }
        row["summary"] = _summary(row)
        rows.append(row)
    return pd.DataFrame(rows, columns=ALERT_COLUMNS)


def peer_comparison(fin: pd.DataFrame, sent: pd.DataFrame, fiscal_year: int) -> pd.DataFrame:
    f = fin[fin["in_manifest"] & (fin["fiscal_year"] == fiscal_year)]
    out = pd.DataFrame({
        "ticker": f["ticker"].values, "company": f["company"].values,
        "fiscal_year": f["fiscal_year"].values, "period_end": f["period_end"].values,
        "revenue_bn": (f["revenue"] / 1e9).values,
        "revenue_growth": f["revenue_growth"].values, "gross_margin": f["gross_margin"].values,
        "operating_margin": f["operating_margin"].values, "net_margin": f["net_margin"].values,
        "fcf_margin": f["fcf_margin"].values, "roe": f["roe"].values,
        "debt_to_equity": f["debt_to_equity"].values,
    })
    for section, prefix in (("mdna", "mdna"), ("risk_factors", "risk")):
        s = (sent[(sent["section"] == section) & (sent["fiscal_year"] == fiscal_year)]
             [["ticker", "mean_net_sentiment", "pct_negative"]]
             .rename(columns={"mean_net_sentiment": f"{prefix}_tone",
                              "pct_negative": f"{prefix}_pct_negative"}))
        out = out.merge(s, on="ticker", how="left")
    return out.sort_values("ticker").reset_index(drop=True)


def peer_ranks(peers: pd.DataFrame) -> pd.DataFrame:
    ranks = peers[["ticker"]].copy()
    for col, higher in HIGHER_IS_BETTER.items():
        if col in peers.columns and peers[col].notna().sum() >= 2:
            ranks[col] = peers[col].rank(ascending=not higher, method="min")
    return ranks


def theme_prevalence(chunks: pd.DataFrame) -> pd.DataFrame:
    rc = chunks[(chunks["section"] == "risk_factors") & (~chunks["is_table"])]
    rows = []
    for (ticker, fy), g in rc.groupby(["ticker", "fiscal_year"]):
        n = len(g)
        for theme, pattern in RISK_THEMES.items():
            hits = int(g["text"].str.contains(pattern, case=False, regex=True).sum())
            rows.append({"ticker": ticker, "fiscal_year": int(fy), "theme": theme,
                         "chunks_with_theme": hits, "risk_chunks": n,
                         "share": hits / n if n else float("nan")})
    return pd.DataFrame(rows, columns=["ticker", "fiscal_year", "theme", "chunks_with_theme",
                                       "risk_chunks", "share"])


def theme_shifts(themes: pd.DataFrame, ticker: str, fiscal_year: int, n: int = 3) -> pd.DataFrame:
    cols = ["theme", "share", "prior_share", "change"]
    t = themes[themes["ticker"] == ticker]
    earlier = sorted(t.loc[t["fiscal_year"] < fiscal_year, "fiscal_year"].unique())
    if not earlier:
        return pd.DataFrame(columns=cols)
    cur = t[t["fiscal_year"] == fiscal_year].set_index("theme")["share"]
    prev = t[t["fiscal_year"] == earlier[-1]].set_index("theme")["share"]
    df = pd.DataFrame({"share": cur, "prior_share": prev}).dropna()
    df["change"] = df["share"] - df["prior_share"]
    df = df.reindex(df["change"].abs().sort_values(ascending=False).index).head(n)
    return df.reset_index().rename(columns={"index": "theme"})[cols]