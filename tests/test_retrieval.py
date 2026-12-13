import json

import numpy as np
import pandas as pd
import pytest

from finscope import retrieval


ROWS = [
    ("c1", "AAPL", 2025, "risk_factors", "Tariffs on imported components could raise our costs and reduce margins."),
    ("c2", "AAPL", 2025, "mdna", "Net sales increased due to higher iPhone sales and strong services growth."),
    ("c3", "MSFT", 2025, "risk_factors", "Cyberattacks and data breaches could harm our cloud services and reputation."),
    ("c4", "MSFT", 2024, "mdna", "Azure revenue grew as customers adopted artificial intelligence services."),
    ("c5", "NVDA", 2025, "risk_factors", "Export controls restrict sales of our data center GPUs to China."),
    ("c6", "NVDA", 2024, "business", "We design accelerated computing platforms for AI and graphics."),
]
VECS = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [.6, .8, 0], [0, .6, .8], [.8, 0, .6]], dtype=np.float32)


def corpus():
    df = pd.DataFrame(ROWS, columns=["chunk_id", "ticker", "fiscal_year", "section", "text"])
    df["company"] = df["ticker"].map({"AAPL": "Apple Inc.", "MSFT": "Microsoft Corporation",
                                      "NVDA": "NVIDIA Corporation"})
    df["source_url"] = "http://example.com"
    df["is_table"] = False
    return df


def retriever_with(embedder=None):
    return retrieval.HybridRetriever(corpus(), VECS if embedder else None, embedder)


def test_tokenize_stems_and_drops_stopwords():
    assert retrieval.tokenize("Apple's tariffs and policies") == ["apple", "tariff", "policy"]
    assert retrieval.tokenize("The 10-K of a company") == ["10", "company"]


def test_bm25_prefers_documents_matching_more_query_terms():
    idx = retrieval.BM25Index([retrieval.tokenize(t) for t in corpus()["text"]])
    s = idx.scores(retrieval.tokenize("azure"))
    assert s.argmax() == 3 and (s > 0).sum() == 1
    assert idx.scores(retrieval.tokenize("azure services")).argmax() == 3


def test_bm25_search_and_filters():
    res = retriever_with().search("export controls China GPUs", k=3)
    assert res.iloc[0]["chunk_id"] == "c5"
    assert res.attrs["mode_used"] == "bm25"
    assert list(res.columns) == retrieval.RESULT_COLUMNS
    r = retriever_with()
    assert set(r.search("revenue services", k=6, tickers=["MSFT"])["ticker"]) == {"MSFT"}
    assert set(r.search("revenue services", k=6, years=[2024])["fiscal_year"]) == {2024}


def test_hybrid_fuses_keyword_and_semantic_rankings():
    r = retriever_with(lambda q: VECS[1])
    res = r.search("tariffs", k=3)
    assert "c1" in res["chunk_id"].tolist() and "c2" in res["chunk_id"].tolist()
    assert res.attrs["mode_used"] == "bm25+dense"


def test_dense_find_fallback_and_cache():
    r = retriever_with(lambda q: VECS[5])
    assert r.search("semantic query", k=2).iloc[0]["chunk_id"] == "c6"

    def boom(q):
        raise RuntimeError("quota exceeded")

    res = retriever_with(boom).search("tariffs", k=3)
    assert res.iloc[0]["chunk_id"] == "c1"
    assert res.attrs["mode_used"] == "bm25"
    assert "quota" in res.attrs["dense_error"]
    res = retriever_with().search("tariffs", k=1, mode="dense")
    assert res.iloc[0]["chunk_id"] == "c1"


def test_query_embedding_is_cached():
    calls = []

    def counting(q):
        calls.append(q)
        return VECS[1]

    r = retriever_with(counting)
    r.search("tariffs")
    r.search("tariffs")
    assert calls == ["tariffs"]


def test_parse_query_filters():
    f = retrieval.parse_query_filters("How did Apple's revenue change in FY2025 versus 2024 and 2019?",
                                      available_years=[2024, 2025, 2026])
    assert f == {"tickers": ["AAPL"], "years": [2024, 2025]}
    f = retrieval.parse_query_filters("Compare NVIDIA and Microsoft cloud risk")
    assert f == {"tickers": ["MSFT", "NVDA"], "years": []}


def test_relevance_metrics_and_evaluation():
    spec = {"ticker": "AAPL", "sections": ["risk_factors"], "pattern": "tariff"}
    rows = corpus().to_dict("records")
    assert retrieval.is_relevant(rows[0], spec) is True
    assert retrieval.is_relevant(rows[1], spec) is False
    assert retrieval.is_relevant(rows[2], spec) is False
    flags = [False, True, False, True, False]
    assert retrieval.recall_at_k(flags, 5) == 1.0
    assert retrieval.precision_at_k(flags, 5) == pytest.approx(0.4)
    assert retrieval.reciprocal_rank(flags) == pytest.approx(0.5)
    qs = [{"id": "Q1", "question": "What are Apple's tariff risks?", "ticker": "AAPL", "pattern": "tariff"},
          {"id": "Q2", "question": "Does Microsoft grow Azure revenue?", "ticker": "MSFT", "pattern": "Azure"}]
    res = retrieval.evaluate_retrieval(retriever_with(), qs, mode="bm25", k=5, auto_filter=True)
    assert res["hit"].tolist() == [1.0, 1.0]


def test_load_embeddings_alignment(tmp_path):
    df = corpus()
    order = [5, 4, 3, 2, 1, 0]
    np.save(tmp_path / "e.npy", VECS[order])
    (tmp_path / "m.json").write_text(json.dumps(
        {"model": "models/test-model", "chunk_ids": [df.loc[i, "chunk_id"] for i in order]}))
    emb = retrieval.load_embeddings(df, tmp_path / "e.npy", tmp_path / "m.json")
    assert emb["model"] == "test-model" and emb["dim"] == 3
    assert np.allclose(emb["vectors"], VECS)
    np.save(tmp_path / "e.npy", VECS * 2)
    emb = retrieval.load_embeddings(df, tmp_path / "e.npy", tmp_path / "missing.json")
    assert "assumed" in emb["note"]
    np.save(tmp_path / "e.npy", VECS[:4])
    assert retrieval.load_embeddings(df, tmp_path / "e.npy", tmp_path / "none.json") is None
