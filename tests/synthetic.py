import numpy as np
import pandas as pd

YEARS = [2023, 2024, 2025, 2026]
SERIES = {
    "X": {"gm": [.40, .40, .42, .40], "om": [.20, .20, .22, .20], "nm": [.15, .15, .17, .15],
          "rg": [np.nan, .10, .13, .08], "fcf": [100, 100, 110, 99], "ocf": [120, 120, 132, 119]},
    "Y": {"gm": [.40, .40, .42, .42], "om": [.20, .20, .22, .22], "nm": [.15, .15, .17, .17],
          "rg": [np.nan, .10, .13, .13], "fcf": [100, 100, 110, 110], "ocf": [120, 120, 132, 132]},
}


def make_fin():
    rows = []
    for t, s in SERIES.items():
        for i, fy in enumerate(YEARS):
            rows.append({
                "ticker": t, "company": f"{t} Corp", "fiscal_year": fy, "period_end": f"{fy}-12-31",
                "in_manifest": fy != 2023, "revenue": 100e9 * (1 + i * 0.1), "revenue_growth": s["rg"][i],
                "gross_margin": s["gm"][i], "operating_margin": s["om"][i], "net_margin": s["nm"][i],
                "net_income": 15e9, "ocf": s["ocf"][i] * 1e9, "fcf": s["fcf"][i] * 1e9,
                "fcf_margin": 0.1, "roe": 0.3, "debt_to_equity": 0.5,
            })
    return pd.DataFrame(rows)


def make_sent():
    tones = {"X": {"mdna": [.10, .05, .11], "risk": [-.40, -.42, -.45]},
             "Y": {"mdna": [.00, .05, .05], "risk": [-.30, -.30, -.31]}}
    rows = []
    for t, s in tones.items():
        for section, key in (("mdna", "mdna"), ("risk_factors", "risk")):
            prev = None
            for fy, v in zip([2024, 2025, 2026], s[key]):
                rows.append({"ticker": t, "fiscal_year": fy, "section": section, "n_chunks": 20,
                             "mean_net_sentiment": v, "tone_change": np.nan if prev is None else v - prev,
                             "pct_negative": 0.2})
                prev = v
    return pd.DataFrame(rows)


def make_chunks():
    rows = []

    def add(fy, i, text, table=False):
        rows.append({"chunk_id": f"X-FY{fy}-risk_factors-{i:04d}", "ticker": "X", "fiscal_year": fy,
                     "section": "risk_factors", "text": text, "is_table": table,
                     "source_url": f"https://sec.example/X/{fy}"})

    add(2025, 0, "New tariffs could raise our costs.")
    add(2025, 1, "Tariffs and export controls may limit sales.")
    add(2025, 2, "A cyberattack could disrupt our operations.")
    add(2025, 3, "We rely on a few customers.")
    add(2025, 4, "cyber | cyber | cyber | cyber", table=True)
    add(2026, 0, "Tariffs may rise further.")
    add(2026, 1, "Tariff exposure remains high.")
    add(2026, 2, "New tariffs were announced.")
    add(2026, 3, "A cyberattack could disrupt our operations.")
    return pd.DataFrame(rows)


def make_sent_chunks():
    items = [(0.9, "Strong demand drove record results."),
             (0.5, "<script>alert(1)</script> margins expanded."),
             (-0.6, "Costs rose sharply."),
             (-0.8, "Supply constraints hurt results.")]
    rows = [{"chunk_id": f"X-FY2025-mdna-{i:04d}", "ticker": "X", "company": "X Corp",
             "fiscal_year": 2025, "section": "mdna", "net_sentiment": net, "text": text,
             "source_url": "https://sec.example/X/2025"}
            for i, (net, text) in enumerate(items)]
    return pd.DataFrame(rows)
