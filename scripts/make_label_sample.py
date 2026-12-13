"""Phase 4: create the blind labelling sheet (60 chunks) for the human evaluation."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from finscope import config, sentiment  # noqa: E402


def main():
    path = config.DATA_PROCESSED / "sentiment_label_sample.csv"
    if path.exists() and "--force" not in sys.argv:
        sys.exit(f"{path.name} already exists, so your labels are safe. "
                 "Use --force only if you really want to recreate it.")
    scored = pd.read_parquet(config.DATA_PROCESSED / "sentiment_chunks.parquet")
    sample = sentiment.make_label_sample(scored)
    sample.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"Created {path} with {len(sample)} chunks.\n")
    print("NEXT: open it, and fill the human_label column with exactly one of:")
    print("      positive / negative / neutral")
    print("      Label how the passage reads to an investor about the company's prospects:")
    print("      positive = good news or strength, negative = bad news or adverse risk,")
    print("      neutral  = factual or descriptive with no clear direction.")
    print("      Judge the text itself. Do not try to guess what FinBERT would say.")
    print("      Save it as CSV (not .xlsx), then run scripts/evaluate_sentiment.py")


if __name__ == "__main__":
    main()