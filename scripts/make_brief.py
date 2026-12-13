"""Phase 7: write research briefs (Markdown + HTML) into docs/briefs."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finscope import brief, config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ticker", nargs="?", help="AAPL, MSFT or NVDA (leave out when using --all)")
    parser.add_argument("--year", type=int, help="fiscal year (default: latest)")
    parser.add_argument("--all", action="store_true", help="latest fiscal year of every company")
    parser.add_argument("--ai", action="store_true", help="add the Gemini executive summary")
    args = parser.parse_args()

    data = brief.load_data()
    filed = data["fin"][data["fin"]["in_manifest"]]
    if args.all:
        targets = [(t, int(g["fiscal_year"].max())) for t, g in filed.groupby("ticker")]
    elif args.ticker:
        ticker = args.ticker.upper()
        years = filed[filed["ticker"] == ticker]["fiscal_year"]
        if years.empty:
            sys.exit(f"Unknown ticker {ticker}. Choose from {sorted(filed['ticker'].unique())}")
        targets = [(ticker, args.year or int(years.max()))]
    else:
        sys.exit("Give a ticker (for example AAPL) or use --all.")

    out_dir = config.ROOT / "docs" / "briefs"
    out_dir.mkdir(parents=True, exist_ok=True)
    for ticker, year in targets:
        b = brief.build_brief(ticker, year, data, use_llm=args.ai)
        stem = out_dir / f"{ticker}_FY{year}_brief"
        stem.with_suffix(".md").write_text(brief.render_markdown(b), encoding="utf-8")
        stem.with_suffix(".html").write_text(brief.render_html(b), encoding="utf-8")
        print(f"{ticker} FY{year}: wrote {stem.with_suffix('.html').relative_to(config.ROOT)} (+ .md)")
        if args.ai:
            ai = b["ai_summary"]
            print("  AI summary:", "ok" if ai["text"] else f"unavailable ({ai['error']})")


if __name__ == "__main__":
    main()
