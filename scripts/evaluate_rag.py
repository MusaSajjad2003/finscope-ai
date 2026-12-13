"""Phase 9: evaluate generated answer citations and unsupported numbers."""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from finscope import config, rag, retrieval


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=9)
    parser.add_argument("--pause", type=float, default=8.0)
    args = parser.parse_args()

    questions = retrieval.load_questions(config.DATA_EVAL / "retrieval_questions.json")[::2][:args.n]
    retriever = retrieval.build_retriever()
    print(f"[retrieval] {retriever.note}\n")
    fin = pd.read_parquet(config.DATA_PROCESSED / "financials.parquet")

    rows = []
    for q in questions:
        result = rag.answer_question(q["question"], retriever, k=5, financials=fin)
        check = result["citation_check"]
        passages = [e for e in rag.cited_sources(result) if e["kind"] == "passage"]
        relevant = [retrieval.is_relevant(e, q) for e in passages]
        answered = bool(result["answer"]) and not result["refused"]
        rows.append({
            "id": q["id"], "question": q["question"], "error": result["error"] or "",
            "answered": answered, "refused": result["refused"],
            "citations_valid": None if check is None else not check["invalid_citations"],
            "n_cited_passages": len(passages),
            "cited_passage_precision": (sum(relevant) / len(relevant)) if relevant else None,
            "factual_sentences": None if check is None else check["n_factual_sentences"],
            "uncited_sentences": None if check is None else len(check["uncited_sentences"]),
            "unverified_numbers": len(result["unverified_numbers"]),
            "answer": result["answer"],
        })
        status = "ERROR: " + result["error"][:80] if result["error"] else (
            "answered" if answered else "refused")
        print(f"{q['id']}: {status}")
        time.sleep(args.pause)

    df = pd.DataFrame(rows)
    ok = df[df["answered"]]
    summary = pd.Series({
        "questions": len(df),
        "answered": int(df["answered"].sum()),
        "api_errors": int((df["error"] != "").sum()),
        "answers_with_only_valid_citations": (
            float(ok["citations_valid"].astype(float).mean()) if len(ok) else None),
        "mean_share_of_cited_passages_relevant": (
            float(ok["cited_passage_precision"].mean()) if len(ok) else None),
        "answers_with_no_unverified_numbers": (
            float((ok["unverified_numbers"] == 0).mean()) if len(ok) else None),
        "mean_uncited_factual_sentences": (
            float(ok["uncited_sentences"].astype(float).mean()) if len(ok) else None),
    }, name="value")
    print("\n" + summary.to_string())

    out = config.ROOT / "docs"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "rag_evaluation.csv", index=False)
    summary.to_frame().to_csv(out / "rag_evaluation_summary.csv", index_label="measure")
    print("\nSaved docs/rag_evaluation.csv and docs/rag_evaluation_summary.csv")


if __name__ == "__main__":
    main()
