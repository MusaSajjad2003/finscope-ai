"""Phase 4: FinBERT sentiment scoring, aggregation and evaluation helpers."""
import numpy as np
import pandas as pd

MODEL_NAME = "ProsusAI/finbert"
LABELS = ["positive", "negative", "neutral"]  # column order used everywhere in this project

_ALIASES = {"positive": "positive", "pos": "positive",
            "negative": "negative", "neg": "negative",
            "neutral": "neutral", "neu": "neutral"}

SAMPLE_PER_SECTION = {"mdna": 24, "risk_factors": 24, "business": 12}
MIN_WORDS_FOR_LABELING = 25

OUTPUT_COLUMNS = ["chunk_id", "ticker", "company", "fiscal_year", "section", "chunk_index",
                  "label", "p_positive", "p_negative", "p_neutral", "net_sentiment",
                  "n_words", "text", "source_url"]


# ---------------------------------------------------------------- scoring

def load_finbert(max_length: int = 512):
    """Load ProsusAI/finbert once. Returns scorer(list[str]) -> array (n, 3) = [pos, neg, neu]."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    id2label = {int(i): str(name).lower() for i, name in model.config.id2label.items()}
    missing = [lab for lab in LABELS if lab not in id2label.values()]
    if missing:
        raise RuntimeError(f"Unexpected FinBERT labels {id2label}; missing {missing}")
    column_ids = [next(i for i, name in id2label.items() if name == lab) for lab in LABELS]

    def scorer(texts):
        enc = tokenizer(list(texts), padding=True, truncation=True,
                        max_length=max_length, return_tensors="pt").to(device)
        with torch.no_grad():
            logits = model(**enc).logits
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        return probs[:, column_ids]

    return scorer


def score_texts(texts, scorer=None, batch_size: int = 16, progress=None) -> np.ndarray:
    """Probabilities (n, 3) in LABELS order, in the same order as `texts`."""
    texts = list(texts)
    n = len(texts)
    if n == 0:
        return np.zeros((0, 3))
    scorer = scorer or load_finbert()
    order = np.argsort([len(t) for t in texts], kind="stable")  # similar lengths -> less padding
    out = np.zeros((n, 3))
    for start in range(0, n, batch_size):
        idx = order[start:start + batch_size]
        out[idx] = scorer([texts[i] for i in idx])
        if progress:
            progress(min(start + batch_size, n), n)
    return out


def score_chunks(chunks: pd.DataFrame, scorer=None, batch_size: int = 16,
                 progress=None) -> pd.DataFrame:
    """Score every non-table chunk. Adds label, p_positive/negative/neutral, net_sentiment."""
    df = chunks[~chunks["is_table"]].copy().reset_index(drop=True)
    probs = score_texts(df["text"].tolist(), scorer, batch_size, progress)
    df["p_positive"] = probs[:, 0]
    df["p_negative"] = probs[:, 1]
    df["p_neutral"] = probs[:, 2]
    df["label"] = [LABELS[i] for i in probs.argmax(axis=1)]
    df["net_sentiment"] = df["p_positive"] - df["p_negative"]
    return df[OUTPUT_COLUMNS]


# ------------------------------------------------------------ aggregation

def aggregate(scored: pd.DataFrame, by=("ticker", "fiscal_year", "section")) -> pd.DataFrame:
    df = scored.copy()
    for lab in LABELS:
        df[f"pct_{lab}"] = (df["label"] == lab).astype(float)
    return (df.groupby(list(by))
              .agg(n_chunks=("chunk_id", "size"),
                   mean_net_sentiment=("net_sentiment", "mean"),
                   mean_positive=("p_positive", "mean"),
                   mean_negative=("p_negative", "mean"),
                   pct_positive=("pct_positive", "mean"),
                   pct_negative=("pct_negative", "mean"),
                   pct_neutral=("pct_neutral", "mean"))
              .reset_index())


def add_tone_change(summary: pd.DataFrame) -> pd.DataFrame:
    """Year-over-year change in tone, within the same company and section."""
    out = summary.sort_values(["ticker", "section", "fiscal_year"]).reset_index(drop=True)
    grp = out.groupby(["ticker", "section"])
    out["tone_change"] = grp["mean_net_sentiment"].diff()
    out["neg_share_change"] = grp["pct_negative"].diff()
    return out


def key_passages(scored: pd.DataFrame, ticker: str, fiscal_year: int,
                 section: str = None, n: int = 3) -> dict:
    """Most positive and most negative passages of one filing (optionally one section)."""
    df = scored[(scored["ticker"] == ticker) & (scored["fiscal_year"] == fiscal_year)]
    if section:
        df = df[df["section"] == section]
    cols = ["chunk_id", "section", "net_sentiment", "text", "source_url"]
    return {"positive": df.nlargest(n, "net_sentiment")[cols],
            "negative": df.nsmallest(n, "net_sentiment")[cols]}


# ------------------------------------------------------------- evaluation

def normalize_label(value):
    """'Pos ' -> 'positive'. Anything unrecognised (or blank) -> None."""
    if not isinstance(value, str):
        return None
    return _ALIASES.get(value.strip().lower())


def make_label_sample(scored: pd.DataFrame, per_section: dict = None, seed: int = 42) -> pd.DataFrame:
    """Blind labelling sheet: shuffled chunks WITHOUT the model's prediction."""
    per_section = per_section or SAMPLE_PER_SECTION
    parts = []
    for section, n in per_section.items():
        pool = scored[(scored["section"] == section)
                      & (scored["n_words"] >= MIN_WORDS_FOR_LABELING)]
        if len(pool):
            parts.append(pool.sample(min(n, len(pool)), random_state=seed))
    sample = pd.concat(parts).sample(frac=1, random_state=seed)
    out = sample[["chunk_id", "ticker", "fiscal_year", "section", "text"]].copy()
    out["human_label"] = ""
    return out.reset_index(drop=True)


def accuracy(y_true, y_pred) -> float:
    return float((np.asarray(list(y_true)) == np.asarray(list(y_pred))).mean())


def classification_report(y_true, y_pred, labels=LABELS) -> pd.DataFrame:
    """Per-class precision / recall / F1 / support, plus a macro average row."""
    y_true = np.asarray(list(y_true))
    y_pred = np.asarray(list(y_pred))
    rows = []
    for lab in labels:
        tp = int(((y_true == lab) & (y_pred == lab)).sum())
        fp = int(((y_true != lab) & (y_pred == lab)).sum())
        fn = int(((y_true == lab) & (y_pred != lab)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        rows.append({"label": lab, "precision": p, "recall": r, "f1": f, "support": tp + fn})
    out = pd.DataFrame(rows).set_index("label")
    out.loc["macro avg"] = [out["precision"].mean(), out["recall"].mean(),
                            out["f1"].mean(), out["support"].sum()]
    return out


def confusion(y_true, y_pred, labels=LABELS) -> pd.DataFrame:
    """Rows = your label, columns = FinBERT's label."""
    cm = pd.crosstab(pd.Series(list(y_true), name="human"),
                     pd.Series(list(y_pred), name="finbert"))
    return cm.reindex(index=labels, columns=labels, fill_value=0)