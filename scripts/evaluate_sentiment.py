"""Phase 4: compare FinBERT with your hand labels (precision / recall / F1)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from finscope import config, sentiment  # noqa: E402


def main():
    path = config.DATA_PROCESSED / "sentiment_label_sample.csv"
    if not path.exists():
        sys.exit("Run scripts/make_label_sample.py first, then fill in the human_label column.")

    labeled = pd.read_csv(path, encoding="utf-8-sig", encoding_errors="replace")
    labeled["human"] = labeled["human_label"].map(sentiment.normalize_label)

    unrecognised = labeled[labeled["human_label"].notna() & labeled["human"].isna()]
    if len(unrecognised):
        print("Not recognised (use positive / negative / neutral), so these rows are skipped:")
        print(unrecognised[["chunk_id", "human_label"]].to_string(index=False))

    scored = pd.read_parquet(config.DATA_PROCESSED / "sentiment_chunks.parquet")[["chunk_id", "label"]]
    df = labeled.merge(scored, on="chunk_id", how="left")
    done = df[df["human"].notna() & df["label"].notna()]
    if done.empty:
        sys.exit("No labelled rows found. Fill in the human_label column and save as CSV.")
    if len(done) < len(df):
        print(f"WARNING: only {len(done)} of {len(df)} rows are labelled. "
              "Label them all for a stronger evaluation.\n")

    report = sentiment.classification_report(done["human"], done["label"])
    cm = sentiment.confusion(done["human"], done["label"])
    acc = sentiment.accuracy(done["human"], done["label"])
    by_section = (done.assign(match=done["human"] == done["label"])
                      .groupby("section")["match"].agg(agreement="mean", n="size"))

    print(f"Chunks evaluated: {len(done)}   Accuracy: {acc:.1%}\n")
    print("Precision / recall / F1 per class:")
    print(report.round(3).to_string())
    print("\nConfusion matrix (rows = your label, columns = FinBERT):")
    print(cm.to_string())
    print("\nAgreement with you by section:")
    print(by_section.round(3).to_string())

    out_dir = config.ROOT / "docs"
    out_dir.mkdir(exist_ok=True)
    report.round(4).to_csv(out_dir / "sentiment_evaluation.csv")
    cm.to_csv(out_dir / "sentiment_confusion_matrix.csv")
    print("\nSaved docs/sentiment_evaluation.csv and docs/sentiment_confusion_matrix.csv")


if __name__ == "__main__":
    main()