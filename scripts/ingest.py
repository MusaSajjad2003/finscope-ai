"""Phase 1: download 10-K filings + XBRL company facts for all companies."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finscope import config, sec_client  # noqa: E402


def main():
    manifest = []
    for ticker, info in config.COMPANIES.items():
        cik = info["cik"]
        print(f"\n=== {ticker} ({info['name']}) ===")
        out_dir = config.DATA_RAW / ticker

        subs = sec_client.get_submissions(cik)
        filings = sec_client.select_10k_filings(subs, config.FILINGS_PER_COMPANY)

        for f in filings:
            path = sec_client.download_filing(cik, f, out_dir)
            size_mb = path.stat().st_size / 1e6
            print(f"  10-K FY ending {f['report_date']} -> {path.name} ({size_mb:.1f} MB)")
            manifest.append({
                "ticker": ticker, "company": info["name"], "cik": cik,
                "report_date": f["report_date"], "filing_date": f["filing_date"],
                "accession": f["accession"], "file": str(path.relative_to(config.ROOT)),
                "url": sec_client.filing_url(cik, f["accession"], f["primary_document"]),
            })

        facts = sec_client.get_company_facts(cik)
        sec_client.save_json(facts, config.DATA_RAW / ticker / "companyfacts.json")
        n_concepts = len(facts.get("facts", {}).get("us-gaap", {}))
        print(f"  XBRL company facts saved ({n_concepts} us-gaap concepts)")

    (config.DATA_PROCESSED / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nDone. {len(manifest)} filings in manifest.")


if __name__ == "__main__":
    main() 