"""Phase 4: score every narrative chunk with FinBERT and aggregate by filing/section."""
import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from finscope import config, sentiment  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0,
                        help="quick test: score only N random chunks, save nothing")
    args = parser.parse_args()

    chunks = pd.read_parquet(config.DATA_PROCESSED / "chunks.parquet")
    if args.limit:
        chunks = chunks[~chunks["is_table"]].sample(args.limit, random_state=1)

    print("Loading FinBERT (the first run downloads about 440 MB) ...", flush=True)
    scorer = sentiment.load_finbert()

    start = time.time()

    def progress(done, total):
        if done == total or done % 160 == 0:
            print(f"  scored {done}/{total} chunks ({time.time() - start:.0f}s)", flush=True)

    scored = sentiment.score_chunks(chunks, scorer=scorer, progress=progress)

    if args.limit:
        print("\nQUICK TEST (nothing saved):")
        for _, r in scored.iterrows():
            print(f"  {r['label']:<8} net={r['net_sentiment']:+.2f}  "
                  f"[{r['ticker']} {r['section']}] {r['text'][:90]!r}")
        return

    summary = sentiment.add_tone_change(sentiment.aggregate(scored))
    scored.to_parquet(config.DATA_PROCESSED / "sentiment_chunks.parquet", index=False)
    summary.to_parquet(config.DATA_PROCESSED / "sentiment_summary.parquet", index=False)
    summary.to_csv(config.DATA_PROCESSED / "sentiment_summary.csv", index=False)

    print("\nOverall label distribution:")
    print(scored["label"].value_counts(normalize=True).round(3).to_string())

    view = summary[summary["section"].isin(["mdna", "risk_factors"])]
    cols = ["ticker", "fiscal_year", "section", "n_chunks", "mean_net_sentiment",
            "tone_change", "pct_positive", "pct_negative"]
    print("\nTONE BY FILING (net sentiment runs from -1 to +1; pct_* are shares of chunks):")
    print(view[cols].round(3).to_string(index=False))
    print(f"\nSaved {len(scored)} scored chunks -> data/processed/sentiment_chunks.parquet "
          f"(+ sentiment_summary.parquet / .csv)")


if __name__ == "__main__":
    main()