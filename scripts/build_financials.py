"""Phase 3: build annual financial metrics, ratios and validation report."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from finscope import config, financials  # noqa: E402


def main():
    manifest = json.loads((config.DATA_PROCESSED / "manifest.json").read_text(encoding="utf-8"))
    df, prov = financials.build_financials(manifest)
    chunks = pd.read_parquet(config.DATA_PROCESSED / "chunks.parquet")
    report = pd.concat([financials.validate(df), financials.crosscheck_filing_text(df, chunks)],
                       ignore_index=True)

    df.to_parquet(config.DATA_PROCESSED / "financials.parquet", index=False)
    prov.to_csv(config.DATA_PROCESSED / "financial_provenance.csv", index=False)
    report.to_csv(config.DATA_PROCESSED / "validation_report.csv", index=False)

    show = df.copy()
    show["revenue_bn"] = show["revenue"] / 1e9
    show["net_income_bn"] = show["net_income"] / 1e9
    show["fcf_bn"] = show["fcf"] / 1e9
    for c in ("gross_margin", "operating_margin", "net_margin", "revenue_growth"):
        show[c + "_pct"] = show[c] * 100
    cols = ["ticker", "fiscal_year", "in_manifest", "revenue_bn", "net_income_bn", "fcf_bn",
            "gross_margin_pct", "operating_margin_pct", "net_margin_pct",
            "revenue_growth_pct", "debt_to_equity"]
    print(show[cols].round(2).to_string(index=False))

    print("\nVALIDATION SUMMARY (rows = checks, columns = status)")
    print(report.groupby(["check", "status"]).size().unstack(fill_value=0).to_string())

    fails = report[report["status"] == "fail"]
    if len(fails):
        print("\nFAILED CHECKS:")
        print(fails.to_string(index=False))
    warns = report[report["status"] == "warn"]
    if len(warns):
        print("\nNOT FOUND IN FILING TEXT (informational):")
        print(warns[["ticker", "fiscal_year", "check"]].to_string(index=False))

    print(f"\nSaved {len(df)} rows -> data/processed/financials.parquet "
          f"(+ financial_provenance.csv, validation_report.csv)")


if __name__ == "__main__":
    main()