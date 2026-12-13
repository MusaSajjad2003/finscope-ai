"""Phase 7: downloadable research brief with an optional Gemini executive summary."""
import datetime
import html

import pandas as pd

from . import config, divergence, llm, rag, sentiment

DISCLAIMER = ("FinScope AI is an academic research-support prototype, not investment advice. Figures are "
              "calculated from SEC XBRL data and filing text. Divergence alerts flag items for human review "
              "and are not evidence of misrepresentation.")

LIMITATIONS = [
    "Coverage is limited to three U.S. technology companies and the three most recent 10-K filings of each.",
    "Fiscal years end in different months (Apple: September, Microsoft: June, NVIDIA: January), so peers are "
    "compared by the calendar year in which each fiscal year ends.",
    "Tone is measured with FinBERT on narrative passages. Risk-factor language is negative by convention, so "
    "tone is compared within a section across years, not across sections.",
    "Divergence alerts use fixed thresholds on a small sample (two year-over-year comparisons per company). "
    "They are prompts for human investigation.",
    "Financial metrics come from SEC XBRL company facts. Debt excludes lease liabilities.",
]

TABLE_METRICS = [
    ("Revenue ($B)", "revenue", "usd_b"), ("Revenue growth", "revenue_growth", "pct"),
    ("Gross margin", "gross_margin", "pct"), ("Operating margin", "operating_margin", "pct"),
    ("Net margin", "net_margin", "pct"), ("Net income ($B)", "net_income", "usd_b"),
    ("Operating cash flow ($B)", "ocf", "usd_b"), ("Free cash flow ($B)", "fcf", "usd_b"),
    ("Debt-to-equity", "debt_to_equity", "ratio"), ("Return on equity", "roe", "pct"),
]

PEER_ROWS = [
    ("Revenue ($B)", "revenue_bn", "num1"), ("Revenue growth", "revenue_growth", "pct"),
    ("Operating margin", "operating_margin", "pct"), ("Net margin", "net_margin", "pct"),
    ("Free cash flow margin", "fcf_margin", "pct"), ("Debt-to-equity", "debt_to_equity", "ratio"),
    ("MD&A tone (net sentiment)", "mdna_tone", "tone"),
]


def _num(x) -> bool:
    return x is not None and not pd.isna(x)


def fmt(value, kind: str) -> str:
    if not _num(value):
        return "n/a"
    if kind == "usd_b":
        return f"{value / 1e9:,.1f}"
    if kind == "pct":
        return f"{value * 100:.1f}%"
    if kind == "ratio":
        return f"{value:.2f}"
    if kind == "num1":
        return f"{value:,.1f}"
    if kind == "tone":
        return f"{value:+.3f}"
    return str(value)


def _trim(text: str, limit: int = 450) -> str:
    text = " ".join(str(text).split())
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0] + " ..."


def load_data(processed=None) -> dict:
    p = processed or config.DATA_PROCESSED
    fin = pd.read_parquet(p / "financials.parquet")
    sent = pd.read_parquet(p / "sentiment_summary.parquet")
    chunks = pd.read_parquet(p / "chunks.parquet")
    return {"fin": fin, "sent": sent, "chunks": chunks,
            "sent_chunks": pd.read_parquet(p / "sentiment_chunks.parquet"),
            "alerts": divergence.build_alerts(fin, sent),
            "themes": divergence.theme_prevalence(chunks)}


def metrics_table(fin, ticker, fiscal_year) -> dict:
    rows = fin[(fin["ticker"] == ticker) & fin["in_manifest"] & (fin["fiscal_year"] <= fiscal_year)]
    rows = rows.sort_values("fiscal_year")
    headers = ["Metric"] + [f"FY{y}" for y in rows["fiscal_year"]]
    body = [[label] + [fmt(v, kind) for v in rows[col]] for label, col, kind in TABLE_METRICS]
    return {"headers": headers, "rows": body}


def tone_table(sent, ticker, fiscal_year) -> dict:
    df = sent[(sent["ticker"] == ticker) & (sent["fiscal_year"] <= fiscal_year)]
    years = sorted(df["fiscal_year"].unique())
    rows = []
    for section, label in (("mdna", "MD&A"), ("risk_factors", "Risk Factors")):
        d = df[df["section"] == section].set_index("fiscal_year")
        rows.append([f"{label}: mean net sentiment"] +
                    [fmt(d.loc[y, "mean_net_sentiment"], "tone") if y in d.index else "n/a" for y in years])
        rows.append([f"{label}: share of negative passages"] +
                    [fmt(d.loc[y, "pct_negative"], "pct") if y in d.index else "n/a" for y in years])
    return {"headers": ["Measure"] + [f"FY{y}" for y in years], "rows": rows}


def peers_table(peers, ranks) -> dict:
    tickers = peers["ticker"].tolist()
    rows = []
    for label, col, kind in PEER_ROWS:
        cells = []
        for t in tickers:
            value = peers.loc[peers["ticker"] == t, col].iloc[0]
            rank = ranks.loc[ranks["ticker"] == t, col].iloc[0] if col in ranks.columns else None
            cells.append(fmt(value, kind) + (f" (#{int(rank)})" if _num(rank) else ""))
        rows.append([label] + cells)
    return {"headers": ["Metric (rank, 1 = best)"] + tickers, "rows": rows}


def _passages(sent_chunks, ticker, fiscal_year, n=2) -> dict:
    kp = sentiment.key_passages(sent_chunks, ticker, fiscal_year, "mdna", n=n)
    return {kind: [{"chunk_id": r["chunk_id"], "net_sentiment": float(r["net_sentiment"]),
                    "text": _trim(r["text"]), "source_url": r.get("source_url", "")}
                   for r in df.to_dict("records")]
            for kind, df in kp.items()}


def _themes(themes, ticker, fiscal_year) -> dict:
    cur = (themes[(themes["ticker"] == ticker) & (themes["fiscal_year"] == fiscal_year)]
           .sort_values("share", ascending=False).head(5))
    shifts = divergence.theme_shifts(themes, ticker, fiscal_year, n=3)
    return {"top": [{"theme": r["theme"], "share": float(r["share"])} for r in cur.to_dict("records")],
            "shifts": [{"theme": r["theme"], "share": float(r["share"]),
                        "prior_share": float(r["prior_share"]), "change": float(r["change"])}
                       for r in shifts.to_dict("records")]}


def headline_findings(cur: dict, prev, alert, fiscal_year: int) -> list:
    out = []
    if _num(cur.get("revenue")):
        s = f"Revenue was ${cur['revenue'] / 1e9:,.1f} billion in FY{fiscal_year}"
        g = cur.get("revenue_growth")
        if _num(g):
            s += f", {'up' if g >= 0 else 'down'} {abs(g) * 100:.1f}% from FY{fiscal_year - 1}"
        out.append(s + ".")
    for label, col in (("Operating margin", "operating_margin"), ("Net margin", "net_margin")):
        v = cur.get(col)
        if _num(v):
            s = f"{label} was {v * 100:.1f}%"
            if prev and _num(prev.get(col)):
                s += f" ({(v - prev[col]) * 100:+.1f} pp vs FY{fiscal_year - 1})"
            out.append(s + ".")
    if _num(cur.get("fcf")):
        s = f"Free cash flow was ${cur['fcf'] / 1e9:,.1f} billion"
        if prev and _num(prev.get("fcf")) and prev["fcf"] > 0:
            s += f" ({(cur['fcf'] / prev['fcf'] - 1) * 100:+.0f}% vs FY{fiscal_year - 1})"
        out.append(s + ".")
    if _num(cur.get("debt_to_equity")):
        out.append(f"Debt-to-equity was {cur['debt_to_equity']:.2f}.")
    if alert:
        out.append(f"Narrative-to-numbers review: MD&A tone {alert['tone_direction']} "
                   f"({alert['mdna_tone_change']:+.3f}) while the numbers were "
                   f"{alert['financial_direction']}. Verdict: {alert['status']}.")
    else:
        out.append("There is no prior-year filing in the dataset, so no tone comparison is available "
                   "for this fiscal year.")
    return out


def _ai_evidence(b: dict) -> list:
    items = []

    def add(title, text, chunk_id=None, url=""):
        n = len(items) + 1
        items.append({"label": f"E{n}", "title": title, "chunk_id": chunk_id or f"FACT-{n}",
                      "text": text, "source_url": url})

    for s in b["headline"]:
        add("Calculated finding", s)
    for kind in ("positive", "negative"):
        for p in b["passages"][kind]:
            add(f"MD&A passage ({kind} tone)", p["text"], p["chunk_id"], p["source_url"])
    for s in b["themes"]["shifts"]:
        add("Risk theme shift",
            f"Share of {b['company']} risk-factor passages mentioning '{s['theme']}' moved from "
            f"{s['prior_share'] * 100:.0f}% to {s['share'] * 100:.0f}%.")
    return items


def ai_summary(b: dict, generate_fn=None) -> dict:
    generate_fn = generate_fn or llm.generate
    evidence = _ai_evidence(b)
    query = (f"Write an executive summary (at most 150 words) of {b['company']}'s fiscal {b['fiscal_year']} "
             "for a financial analyst: performance, the tone of management commentary, and anything the "
             "analyst should double-check. Mention the narrative-versus-numbers verdict if one is given.")
    try:
        text = generate_fn(rag.build_prompt(query, evidence), system=rag.SYSTEM_PROMPT)
    except llm.LLMError as exc:
        return {"text": None, "error": str(exc), "evidence": evidence,
                "citation_check": None, "unverified_numbers": []}
    return {"text": text, "error": None, "evidence": evidence,
            "citation_check": rag.check_citations(text, len(evidence)),
            "unverified_numbers": rag.numbers_not_in_evidence(text, [e["text"] for e in evidence])}


def build_brief(ticker: str, fiscal_year: int, data: dict, use_llm: bool = False,
                generate_fn=None, today: str = None) -> dict:
    fin = data["fin"]
    cur_rows = fin[(fin["ticker"] == ticker) & (fin["fiscal_year"] == fiscal_year) & fin["in_manifest"]]
    if cur_rows.empty:
        raise ValueError(f"No filing found for {ticker} FY{fiscal_year}")
    cur = cur_rows.iloc[0].to_dict()
    prev_rows = fin[(fin["ticker"] == ticker) & (fin["fiscal_year"] == fiscal_year - 1)]
    prev = prev_rows.iloc[0].to_dict() if len(prev_rows) else None

    company_alerts = data["alerts"][(data["alerts"]["ticker"] == ticker) &
                                    (data["alerts"]["fiscal_year"] <= fiscal_year)]
    this_alert = company_alerts[company_alerts["fiscal_year"] == fiscal_year]
    this_alert = this_alert.iloc[0].to_dict() if len(this_alert) else None

    peers = divergence.peer_comparison(fin, data["sent"], fiscal_year)
    ranks = divergence.peer_ranks(peers)
    filing = data["chunks"][(data["chunks"]["ticker"] == ticker) &
                            (data["chunks"]["fiscal_year"] == fiscal_year)]
    b = {
        "ticker": ticker, "company": cur["company"], "fiscal_year": int(fiscal_year),
        "period_end": str(cur["period_end"]),
        "filing_url": filing["source_url"].iloc[0] if len(filing) else "",
        "generated": today or datetime.date.today().isoformat(),
        "headline": headline_findings(cur, prev, this_alert, fiscal_year),
        "metrics": metrics_table(fin, ticker, fiscal_year),
        "tone": tone_table(data["sent"], ticker, fiscal_year),
        "alerts": company_alerts.to_dict("records"),
        "passages": _passages(data["sent_chunks"], ticker, fiscal_year),
        "peers": peers_table(peers, ranks),
        "peer_period_ends": {r["ticker"]: str(r["period_end"]) for r in peers.to_dict("records")},
        "themes": _themes(data["themes"], ticker, fiscal_year),
        "ai_summary": None,
        "limitations": LIMITATIONS,
    }
    if use_llm:
        b["ai_summary"] = ai_summary(b, generate_fn)
    return b


def _md_table(table: dict) -> str:
    def cell(x):
        return str(x).replace("|", "\\|").replace("\n", " ")

    head = "| " + " | ".join(cell(h) for h in table["headers"]) + " |"
    sep = "|" + "|".join(["---"] * len(table["headers"])) + "|"
    body = ["| " + " | ".join(cell(c) for c in row) + " |" for row in table["rows"]]
    return "\n".join([head, sep, *body])


def render_markdown(b: dict) -> str:
    L = [f"# {b['company']} ({b['ticker']}): research brief, fiscal year {b['fiscal_year']}",
         f"*Period ending {b['period_end']}. Generated {b['generated']}. Source: {b['filing_url']}*", "",
         f"> {DISCLAIMER}", "", "## Key findings"]
    L += [f"- {s}" for s in b["headline"]]
    L += ["", "## Financial snapshot", _md_table(b["metrics"]), "", "## Management tone (FinBERT)",
          _md_table(b["tone"]), "", "## Narrative-to-numbers review"]
    if b["alerts"]:
        for a in b["alerts"]:
            L.append(f"- **FY{a['fiscal_year']}**{' [REVIEW]' if a['alert'] else ''}: {a['summary']}")
    else:
        L.append("- No year-over-year tone comparison is available for this company and year.")
    for kind, title in (("positive", "Most positive MD&A passages"), ("negative", "Most negative MD&A passages")):
        L += ["", f"### {title}"]
        for p in b["passages"][kind]:
            L.append(f"> {p['text']}  \n> *{p['chunk_id']}, net sentiment {p['net_sentiment']:+.2f}*")
    notes = "; ".join(f"{t}: {d}" for t, d in b["peer_period_ends"].items())
    L += ["", f"## Peer comparison, fiscal year {b['fiscal_year']}", _md_table(b["peers"]), "",
          f"*Fiscal periods end on different dates ({notes}).*", "", "## Risk themes",
          "Share of risk-factor passages mentioning each theme (keyword-based):"]
    L += [f"- {t['theme']}: {t['share'] * 100:.0f}%" for t in b["themes"]["top"]]
    if b["themes"]["shifts"]:
        L.append("")
        L.append("Biggest shifts versus the previous filing:")
        L += [f"- {s['theme']}: {s['prior_share'] * 100:.0f}% to {s['share'] * 100:.0f}% "
              f"({s['change'] * 100:+.0f} pp)" for s in b["themes"]["shifts"]]
    ai = b["ai_summary"]
    if ai is not None:
        L += ["", "## AI-assisted summary (Gemini, grounded in the findings above)"]
        if ai["text"]:
            L.append(ai["text"])
            chk = ai["citation_check"]
            L += ["", f"*Checks: valid citations {chk['valid_citations']}, invalid {chk['invalid_citations']}, "
                      f"numbers not found in the evidence: {ai['unverified_numbers'] or 'none'}.*", "",
                  "Evidence used:"]
            L += [f"- {e['label']}: {e['title']} ({e['chunk_id']})" for e in ai["evidence"]]
        else:
            L.append(f"AI summary unavailable: {ai['error']}")
    L += ["", "## Limitations"] + [f"- {s}" for s in b["limitations"]]
    return "\n".join(L) + "\n"


def _html_table(table: dict) -> str:
    head = "".join(f"<th>{html.escape(str(h))}</th>" for h in table["headers"])
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in row) + "</tr>"
                   for row in table["rows"])
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def render_html(b: dict) -> str:
    esc = html.escape
    h = [f"<h1>{esc(b['company'])} ({esc(b['ticker'])}): research brief, fiscal year {b['fiscal_year']}</h1>",
         f"<p class='meta'>Period ending {esc(b['period_end'])}. Generated {esc(b['generated'])}."]
    if b["filing_url"].startswith("https://"):
        h.append(f" <a href='{esc(b['filing_url'])}'>SEC filing</a>")
    h += ["</p>", f"<p class='note'>{esc(DISCLAIMER)}</p>", "<h2>Key findings</h2><ul>"]
    h += [f"<li>{esc(s)}</li>" for s in b["headline"]]
    h += ["</ul>", "<h2>Financial snapshot</h2>", _html_table(b["metrics"]),
          "<h2>Management tone (FinBERT)</h2>", _html_table(b["tone"]),
          "<h2>Narrative-to-numbers review</h2><ul>"]
    if b["alerts"]:
        for a in b["alerts"]:
            flag = "<strong>[REVIEW]</strong> " if a["alert"] else ""
            h.append(f"<li><strong>FY{a['fiscal_year']}</strong> {flag}{esc(a['summary'])}</li>")
    else:
        h.append("<li>No year-over-year tone comparison is available for this company and year.</li>")
    h.append("</ul>")
    for kind, title in (("positive", "Most positive MD&A passages"), ("negative", "Most negative MD&A passages")):
        h.append(f"<h3>{title}</h3>")
        for p in b["passages"][kind]:
            h.append(f"<blockquote>{esc(p['text'])}<br><small>{esc(p['chunk_id'])}, "
                     f"net sentiment {p['net_sentiment']:+.2f}</small></blockquote>")
    notes = "; ".join(f"{t}: {d}" for t, d in b["peer_period_ends"].items())
    h += [f"<h2>Peer comparison, fiscal year {b['fiscal_year']}</h2>", _html_table(b["peers"]),
          f"<p class='note'>Fiscal periods end on different dates ({esc(notes)}).</p>",
          "<h2>Risk themes</h2><p>Share of risk-factor passages mentioning each theme (keyword-based):</p><ul>"]
    h += [f"<li>{esc(t['theme'])}: {t['share'] * 100:.0f}%</li>" for t in b["themes"]["top"]]
    h.append("</ul>")
    if b["themes"]["shifts"]:
        h.append("<p>Biggest shifts versus the previous filing:</p><ul>")
        h += [f"<li>{esc(s['theme'])}: {s['prior_share'] * 100:.0f}% to {s['share'] * 100:.0f}% "
              f"({s['change'] * 100:+.0f} pp)</li>" for s in b["themes"]["shifts"]]
        h.append("</ul>")
    ai = b["ai_summary"]
    if ai is not None:
        h.append("<h2>AI-assisted summary (Gemini, grounded in the findings above)</h2>")
        if ai["text"]:
            chk = ai["citation_check"]
            h.append(f"<p>{esc(ai['text'])}</p><p class='note'>Checks: valid citations "
                     f"{esc(str(chk['valid_citations']))}, invalid {esc(str(chk['invalid_citations']))}, "
                     f"numbers not found in the evidence: {esc(str(ai['unverified_numbers'] or 'none'))}.</p><ul>")
            h += [f"<li>{esc(e['label'])}: {esc(e['title'])} ({esc(e['chunk_id'])})</li>" for e in ai["evidence"]]
            h.append("</ul>")
        else:
            h.append(f"<p>AI summary unavailable: {esc(str(ai['error']))}</p>")
    h += ["<h2>Limitations</h2><ul>"] + [f"<li>{esc(s)}</li>" for s in b["limitations"]] + ["</ul>"]
    css = ("body{font-family:Segoe UI,Arial,sans-serif;max-width:900px;margin:2rem auto;padding:0 1rem;"
           "line-height:1.5;color:#1b1b1b}table{border-collapse:collapse;width:100%;margin:.5rem 0}"
           "th,td{border:1px solid #ccc;padding:6px 10px;text-align:right}th:first-child,td:first-child"
           "{text-align:left}th{background:#f2f2f2}blockquote{border-left:4px solid #bbb;margin:1rem 0;"
           "padding:.2rem 1rem;color:#333}.note,.meta{color:#555;font-size:.9rem}")
    return (f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
            f"<title>{esc(b['company'])} FY{b['fiscal_year']} brief</title><style>{css}</style></head>"
            f"<body>{''.join(h)}</body></html>")