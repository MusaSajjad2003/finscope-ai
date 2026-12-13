import pandas as pd
import pytest

from finscope import config, retrieval


CHUNKS = config.DATA_PROCESSED / "chunks.parquet"
QUESTIONS = config.DATA_EVAL / "retrieval_questions.json"
EMB = config.DATA_PROCESSED / "embeddings.npy"
needs_data = pytest.mark.skipif(not (CHUNKS.exists() and QUESTIONS.exists()),
                                reason="needs chunks.parquet and data/eval/retrieval_questions.json")


@needs_data
def test_every_eval_question_has_relevant_chunks():
    chunks = pd.read_parquet(CHUNKS)
    questions = retrieval.load_questions(QUESTIONS)
    assert len(questions) >= 15
    empty = [q["id"] for q in questions if retrieval.count_gold(chunks, q) == 0]
    assert not empty, f"no chunk matches the pattern of {empty}"


@needs_data
def test_keyword_recall_at_5():
    questions = retrieval.load_questions(QUESTIONS)
    retriever = retrieval.build_retriever(use_dense=False)
    res = retrieval.evaluate_retrieval(retriever, questions, mode="bm25", k=5, auto_filter=True)
    assert res["hit"].mean() >= 0.7, res[["id", "hit"]].to_string()


@pytest.mark.skipif(not (CHUNKS.exists() and EMB.exists()), reason="embeddings.npy not found")
def test_saved_embeddings_load_and_match_chunk_count():
    chunks = pd.read_parquet(CHUNKS).reset_index(drop=True)
    emb = retrieval.load_embeddings(chunks)
    assert emb is not None and emb["vectors"].shape[0] == len(chunks)
