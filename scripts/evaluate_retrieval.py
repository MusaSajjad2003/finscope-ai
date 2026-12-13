"""Evaluate Recall@5, Precision@5, and MRR."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
from finscope import config, retrieval


def main():
    questions = retrieval.load_questions(config.DATA_EVAL / "retrieval_questions.json")
    retriever = retrieval.build_retriever()
    print(f"[retrieval] {retriever.note}\n")
    empty = [q["id"] for q in questions if retrieval.count_gold(retriever.chunks, q) == 0]
    if empty:
        print(f"WARNING: no chunk in your filings matches the pattern of {empty}. "
              "Those questions cannot score. Send me this list.\n")
    modes = ["bm25"] + (["dense", "hybrid"] if retriever.dense_available else [])
    parts = []
    for auto_filter in (False, True):
        for mode in modes:
            parts.append(retrieval.evaluate_retrieval(retriever, questions, mode=mode, k=5,
                                                      auto_filter=auto_filter))
    details = pd.concat(parts, ignore_index=True)
    broken = details[details["mode"].isin(["dense", "hybrid"]) &
                     ~details["mode_used"].str.contains("dense", na=False)]
    if len(broken):
        print(f"WARNING: semantic search was unavailable for {len(broken)} runs (quota or API error, "
              f"last: {retriever.last_error}). Those rows used keyword search. Rerun later.\n")
    summary = (details.groupby(["auto_filter", "mode"])
               .agg(recall_at_5=("hit", "mean"), precision_at_5=("precision", "mean"),
                    mrr=("rr", "mean"), questions=("id", "size"))
               .round(3))
    print("Recall@5 = at least one relevant passage in the top 5.  "
          "Precision@5 = share of the top 5 that is relevant.")
    print("auto_filter=False: search over all companies.  "
          "auto_filter=True: company named in the question is applied.\n")
    print(summary.to_string())
    best = details[(details["auto_filter"]) & (details["mode"] == modes[-1])]
    missed = best[best["hit"] == 0]
    print(f"\nQuestions missed by '{modes[-1]}' with company filter: "
          f"{missed['id'].tolist() or 'none'}")
    out_dir = config.ROOT / "docs"
    out_dir.mkdir(exist_ok=True)
    summary.to_csv(out_dir / "retrieval_evaluation.csv")
    details.to_csv(out_dir / "retrieval_eval_details.csv", index=False)
    print("\nSaved docs/retrieval_evaluation.csv and docs/retrieval_eval_details.csv")


if __name__ == "__main__":
    main()
