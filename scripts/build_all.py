"""Rebuild processed artifacts; embeddings are skipped unless explicitly requested."""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS = [
    ("Download SEC filings", ["scripts/ingest.py"]),
    ("Parse and chunk", ["scripts/build_chunks.py"]),
    ("Financial metrics", ["scripts/build_financials.py"]),
    ("FinBERT sentiment", ["scripts/build_sentiment.py"]),
    ("Alerts, peers and risk themes", ["scripts/build_divergence.py"]),
    ("Research briefs", ["scripts/make_brief.py", "--all"]),
]
EMBEDDINGS = ("Gemini embeddings", ["scripts/build_embeddings.py", "--batch-size", "20", "--pause", "15"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-embeddings", action="store_true")
    args = parser.parse_args()
    steps = list(STEPS)
    if args.with_embeddings:
        steps.insert(4, EMBEDDINGS)
    for name, cmd in steps:
        print(f"\n=== {name} ===", flush=True)
        subprocess.run([sys.executable, *cmd], cwd=ROOT, check=True)
    print("\nDone.")


if __name__ == "__main__":
    main()