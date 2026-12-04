"""Phase 2: parse every downloaded 10-K, extract sections, chunk, save to Parquet."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from finscope import chunk, config, parse  # noqa: E402

CORE = ("business", "risk_factors", "mdna")


def main():
    manifest = json.loads((config.DATA_PROCESSED / "manifest.json").read_text(encoding="utf-8"))
    chunk_rows, diag_rows = [], []

    for meta in manifest:
        print(f"Parsing {meta['ticker']} {meta['report_date']} ...", flush=True)
        html = (config.ROOT / meta["file"]).read_text(encoding="utf-8", errors="ignore")
        text = parse.html_to_text(html)
        sections = parse.extract_sections(text)
        rows = chunk.chunks_for_filing(meta, sections)
        chunk_rows.extend(rows)

        fiscal_year = int(meta["report_date"][:4])
        for key in parse.SECTION_ITEMS:
            sec = sections.get(key)
            sec_rows = [r for r in rows if r["section"] == key]
            diag_rows.append({
                "ticker": meta["ticker"],
                "fiscal_year": fiscal_year,
                "section": key,
                "method": sec.method if sec else "MISSING",
                "chars": len(sec.text) if sec else 0,
                "chunks": len(sec_rows),
                "table_chunks": sum(r["is_table"] for r in sec_rows),
            })

    df = pd.DataFrame(chunk_rows)
    df.to_parquet(config.DATA_PROCESSED / "chunks.parquet", index=False)
    diag = pd.DataFrame(diag_rows)
    diag.to_csv(config.DATA_PROCESSED / "sections_diagnostics.csv", index=False)

    print("\n" + diag.to_string(index=False))
    print(f"\nSaved {len(df)} chunks from {len(manifest)} filings -> data/processed/chunks.parquet")

    bad = diag[diag["section"].isin(CORE) & (diag["method"] == "MISSING")]
    if len(bad):
        print("\nWARNING: core sections missing:")
        print(bad.to_string(index=False))


if __name__ == "__main__":
    main()