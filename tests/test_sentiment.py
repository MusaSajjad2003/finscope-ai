import numpy as np
import pandas as pd
import pytest

from finscope import config, sentiment


def fake_scorer(texts):
    rows = []
    for t in texts:
        if "good" in t:
            rows.append([0.8, 0.1, 0.1])
        elif "bad" in t:
            rows.append([0.1, 0.8, 0.1])
        else:
            rows.append([0.1, 0.1, 0.8])
    return np.array(rows)


def fake_chunks():
    base = {"company": "Apple Inc.", "chunk_index": 0, "n_words": 40, "source_url": "u"}
    rows = [
        dict(chunk_id="a", ticker="AAPL", fiscal_year=2024, section="mdna",
             text="good result", is_table=False, **base),
        dict(chunk_id="b", ticker="AAPL", fiscal_year=2024, section="mdna",
             text="bad result", is_table=False, **base),
        dict(chunk_id="c", ticker="AAPL", fiscal_year=2025, section="mdna",
             text="good one", is_table=False, **base),
        dict(chunk_id="d", ticker="AAPL", fiscal_year=2025, section="mdna",
             text="good two", is_table=False, **base),
        dict(chunk_id="t", ticker="AAPL", fiscal_year=2025, section="mdna",
             text="good table", is_table=True, **base),
    ]
    return pd.DataFrame(rows)


def scored_fixture():
    return sentiment.score_chunks(fake_chunks(), scorer=fake_scorer)


# ---------- scoring ----------

def test_score_texts_restores_original_order_across_batches():
    texts = ["bad " + "x" * 40, "good", "plain text that is fairly long " * 2,
             "bad", "good " + "y" * 10]
    probs = sentiment.score_texts(texts, scorer=fake_scorer, batch_size=2)
    labels = [sentiment.LABELS[i] for i in probs.argmax(axis=1)]
    assert labels == ["negative", "positive", "neutral", "negative", "positive"]


def test_score_texts_empty_input():
    assert sentiment.score_texts([], scorer=fake_scorer).shape == (0, 3)


def test_score_chunks_skips_tables_and_computes_net():
    scored = scored_fixture()
    assert len(scored) == 4
    assert "t" not in set(scored["chunk_id"])
    row = scored[scored["chunk_id"] == "a"].iloc[0]
    assert row["label"] == "positive"
    assert row["net_sentiment"] == pytest.approx(0.7)
    neg = scored[scored["chunk_id"] == "b"].iloc[0]
    assert neg["net_sentiment"] == pytest.approx(-0.7)


# ---------- aggregation ----------

def test_aggregate_values():
    summary = sentiment.aggregate(scored_fixture())
    y24 = summary[summary["fiscal_year"] == 2024].iloc[0]
    y25 = summary[summary["fiscal_year"] == 2025].iloc[0]
    assert y24["n_chunks"] == 2
    assert y24["mean_net_sentiment"] == pytest.approx(0.0)
    assert y24["pct_positive"] == pytest.approx(0.5)
    assert y24["pct_negative"] == pytest.approx(0.5)
    assert y25["mean_net_sentiment"] == pytest.approx(0.7)
    assert y25["pct_positive"] == pytest.approx(1.0)


def test_add_tone_change_is_year_over_year():
    out = sentiment.add_tone_change(sentiment.aggregate(scored_fixture()))
    assert pd.isna(out.iloc[0]["tone_change"])
    assert out.iloc[1]["tone_change"] == pytest.approx(0.7)
    assert out.iloc[1]["neg_share_change"] == pytest.approx(-0.5)


def test_key_passages_returns_extremes():
    res = sentiment.key_passages(scored_fixture(), "AAPL", 2024, "mdna", n=1)
    assert res["positive"]["text"].iloc[0] == "good result"
    assert res["negative"]["text"].iloc[0] == "bad result"


# ---------- evaluation helpers ----------

Y_TRUE = ["positive", "positive", "negative", "neutral", "neutral", "neutral"]
Y_PRED = ["positive", "negative", "negative", "neutral", "neutral", "positive"]


def test_classification_report_values():
    rep = sentiment.classification_report(Y_TRUE, Y_PRED)
    assert rep.loc["positive", "f1"] == pytest.approx(0.5)
    assert rep.loc["negative", "recall"] == pytest.approx(1.0)
    assert rep.loc["neutral", "precision"] == pytest.approx(1.0)
    assert rep.loc["macro avg", "precision"] == pytest.approx(2 / 3)
    assert sentiment.accuracy(Y_TRUE, Y_PRED) == pytest.approx(4 / 6)


def test_confusion_matrix_layout():
    cm = sentiment.confusion(Y_TRUE, Y_PRED)
    assert cm.shape == (3, 3)
    assert int(cm.to_numpy().sum()) == 6
    assert cm.loc["positive", "negative"] == 1  # you said positive, FinBERT said negative


def test_normalize_label():
    assert sentiment.normalize_label("Pos ") == "positive"
    assert sentiment.normalize_label("NEGATIVE") == "negative"
    assert sentiment.normalize_label("neu") == "neutral"
    assert sentiment.normalize_label("") is None
    assert sentiment.normalize_label(None) is None
    assert sentiment.normalize_label(float("nan")) is None
    assert sentiment.normalize_label("maybe") is None


def test_make_label_sample_is_blind_stratified_and_skips_short_chunks():
    rows = []
    for sec in ("mdna", "risk_factors", "business"):
        for i in range(100):
            rows.append({"chunk_id": f"{sec}-{i}", "ticker": "AAPL", "fiscal_year": 2025,
                         "section": sec, "text": f"text {i}", "label": "neutral",
                         "p_positive": 0.1, "p_negative": 0.1, "p_neutral": 0.8,
                         "n_words": 10 if i % 10 == 0 else 50})
    scored = pd.DataFrame(rows)
    sample = sentiment.make_label_sample(scored)
    assert len(sample) == 60
    assert sample["section"].value_counts().to_dict() == {"mdna": 24, "risk_factors": 24, "business": 12}
    assert list(sample.columns) == ["chunk_id", "ticker", "fiscal_year", "section", "text", "human_label"]
    assert (sample["human_label"] == "").all()
    assert all(int(cid.split("-")[-1]) % 10 != 0 for cid in sample["chunk_id"])
    again = sentiment.make_label_sample(scored)
    assert sample["chunk_id"].tolist() == again["chunk_id"].tolist()


# ---------- real data (skipped until build_sentiment.py has run) ----------

CHUNKS = config.DATA_PROCESSED / "chunks.parquet"
SCORED = config.DATA_PROCESSED / "sentiment_chunks.parquet"
SUMMARY = config.DATA_PROCESSED / "sentiment_summary.parquet"
needs_data = pytest.mark.skipif(not (SCORED.exists() and SUMMARY.exists()),
                                reason="run scripts/build_sentiment.py first")


@needs_data
def test_every_non_table_chunk_is_scored():
    chunks = pd.read_parquet(CHUNKS)
    scored = pd.read_parquet(SCORED)
    expected = set(chunks.loc[~chunks["is_table"], "chunk_id"])
    assert set(scored["chunk_id"]) == expected
    assert scored["chunk_id"].is_unique


@needs_data
def test_probabilities_are_valid():
    scored = pd.read_parquet(SCORED)
    probs = scored[["p_positive", "p_negative", "p_neutral"]]
    assert ((probs.sum(axis=1) - 1).abs() < 1e-3).all()
    assert probs.min().min() >= 0


@needs_data
def test_summary_covers_every_filing_and_core_section():
    summary = pd.read_parquet(SUMMARY)
    filings = pd.read_parquet(CHUNKS)[["ticker", "fiscal_year"]].drop_duplicates()
    for r in filings.itertuples():
        for sec in ("mdna", "risk_factors"):
            hit = summary[(summary["ticker"] == r.ticker)
                          & (summary["fiscal_year"] == r.fiscal_year)
                          & (summary["section"] == sec)]
            assert len(hit) == 1 and hit["n_chunks"].iloc[0] > 0, f"{r.ticker} {r.fiscal_year} {sec}"


@needs_data
def test_risk_factors_read_more_negative_than_mdna_on_average():
    summary = pd.read_parquet(SUMMARY)
    risk = summary[summary["section"] == "risk_factors"]["mean_net_sentiment"].mean()
    mdna = summary[summary["section"] == "mdna"]["mean_net_sentiment"].mean()
    assert risk < mdna


@needs_data
def test_model_uses_more_than_one_label():
    assert pd.read_parquet(SCORED)["label"].nunique() >= 2