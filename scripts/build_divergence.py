"""Phase 6: build alerts, peer comparison and risk-theme tables."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from finscope import config, divergence


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tone-threshold", type=float, default=divergence.TONE_THRESHOLD)
    parser.add_argument("--fin-threshold", type=float, default=divergence.FIN_THRESHOLD)
    args = parser.parse_args()

    p = config.DATA_PROCESSED
    fin = pd.read_parquet(p / "financials.parquet")
    sent = pd.read_parquet(p / "sentiment_summary.parquet")
    chunks = pd.read_parquet(p / "chunks.parquet")

    print("MD&A tone by filing (use this to judge whether the tone threshold suits your data):")
    mdna = sent[sent["section"] == "mdna"][["ticker", "fiscal_year", "mean_net_sentiment", "tone_change"]]
    print(mdna.round(3).to_string(index=False))

    alerts = divergence.build_alerts(fin, sent, args.tone_threshold, args.fin_threshold)
    cols = ["ticker", "fiscal_year", "tone_direction", "mdna_tone_change", "financial_direction",
            "financial_score", "status"]
    print(f"\nNARRATIVE-TO-NUMBERS REVIEW (tone threshold {args.tone_threshold}, "
          f"financial threshold {args.fin_threshold}):")
    print(alerts[cols].round(3).to_string(index=False))
    print(f"\n{int(alerts['alert'].sum())} of {len(alerts)} comparisons flagged for review.")
    for r in alerts[alerts["alert"]].to_dict("records"):
        print(f"  - {r['summary']}")

    years = sorted(fin[fin["in_manifest"]]["fiscal_year"].unique())
    peers = pd.concat([divergence.peer_comparison(fin, sent, int(y)) for y in years], ignore_index=True)
    latest = int(max(years))
    show = ["ticker", "period_end", "revenue_bn", "revenue_growth", "operating_margin", "net_margin",
            "fcf_margin", "debt_to_equity", "mdna_tone"]
    print(f"\nPEER COMPARISON, FY{latest}:")
    print(peers[peers["fiscal_year"] == latest][show].round(3).to_string(index=False))

    themes = divergence.theme_prevalence(chunks)
    print(f"\nTOP RISK-THEME SHIFTS, FY{latest} vs previous filing:")
    for t in sorted(themes["ticker"].unique()):
        shifts = divergence.theme_shifts(themes, t, latest, n=2)
        for r in shifts.to_dict("records"):
            print(f"  {t}: {r['theme']}  {r['prior_share'] * 100:.0f}% -> {r['share'] * 100:.0f}%")

    alerts.to_parquet(p / "alerts.parquet", index=False)
    peers.to_parquet(p / "peer_comparison.parquet", index=False)
    themes.to_parquet(p / "risk_themes.parquet", index=False)
    docs = config.ROOT / "docs"
    docs.mkdir(exist_ok=True)
    alerts.to_csv(docs / "divergence_alerts.csv", index=False)
    peers.to_csv(docs / "peer_comparison.csv", index=False)
    themes.to_csv(docs / "risk_theme_prevalence.csv", index=False)
    print("\nSaved alerts.parquet, peer_comparison.parquet, risk_themes.parquet (data/processed) "
          "and CSV copies in docs/")


if __name__ == "__main__":
    main()
