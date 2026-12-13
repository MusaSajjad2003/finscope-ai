"""Ask FinScope a question from the command line."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
from finscope import config, rag, retrieval


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--mode", default="hybrid", choices=["hybrid", "bm25", "dense"])
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()
    retriever = retrieval.build_retriever()
    print(f"[retrieval] {retriever.note}")
    fin_path = config.DATA_PROCESSED / "financials.parquet"
    fin = pd.read_parquet(fin_path) if fin_path.exists() else None
    result = rag.answer_question(args.question, retriever, k=args.k, mode=args.mode, financials=fin)
    print(f"[filters] {result['filters']}   [search used] {result['mode_used']}\n")
    if result["error"]:
        print(f"Gemini could not answer: {result['error']}\nShowing the retrieved evidence instead.\n")
    else:
        print("ANSWER\n" + result["answer"] + "\n")
    print("EVIDENCE")
    for e in result["evidence"]:
        snippet = e["text"][:300].replace("\n", " ")
        print(f"[{e['label']}] {e['title']}  ({e['chunk_id']})")
        print(f"    {snippet}{' ...' if len(e['text']) > 300 else ''}")
    check = result["citation_check"]
    if check and not check["refused"]:
        print(f"\n[checks] citations used: {check['valid_citations']}  "
              f"invalid: {check['invalid_citations']}  uncited factual sentences: "
              f"{len(check['uncited_sentences'])}")
        if result["unverified_numbers"]:
            print(f"[warning] numbers not found in the evidence: {result['unverified_numbers']}")


if __name__ == "__main__":
    main()
