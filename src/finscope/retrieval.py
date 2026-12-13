"""Hybrid retrieval with BM25, Gemini embeddings, and RRF."""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

SECTION_LABELS = {
    "business": "Business (Item 1)",
    "risk_factors": "Risk Factors (Item 1A)",
    "mdna": "Management's Discussion and Analysis (Item 7)",
    "market_risk": "Market Risk disclosures (Item 7A)",
}
STOPWORDS = frozenset(
    "a an and are as at be been by can could did do does for from had has have how if in into is it its "
    "may of on or our such than that the their them these they this those to was we were what when "
    "which who why will with would you your about also any not but other".split()
)
RESULT_COLUMNS = ["rank", "chunk_id", "ticker", "company", "fiscal_year", "section", "score",
                  "bm25_rank", "dense_rank", "text", "source_url"]
COMPANY_ALIASES = {
    "AAPL": ("apple", "aapl"),
    "MSFT": ("microsoft", "msft"),
    "NVDA": ("nvidia", "nvda"),
}
_TOKEN = re.compile(r"[a-z0-9]+")


def _stem(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def tokenize(text: str) -> list:
    out = []
    for tok in _TOKEN.findall(text.lower()):
        if tok in STOPWORDS:
            continue
        if len(tok) == 1 and not tok.isdigit():
            continue
        out.append(_stem(tok))
    return out


class BM25Index:
    def __init__(self, docs_tokens: list, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.n = len(docs_tokens)
        self.doc_len = np.array([len(d) for d in docs_tokens], dtype=float)
        self.avg_len = float(self.doc_len.mean()) if self.n else 0.0
        postings = defaultdict(list)
        for i, toks in enumerate(docs_tokens):
            for term, tf in Counter(toks).items():
                postings[term].append((i, tf))
        self.postings = {t: (np.array([i for i, _ in p]), np.array([f for _, f in p], dtype=float))
                         for t, p in postings.items()}
        self.idf = {t: float(np.log(1 + (self.n - len(p[0]) + 0.5) / (len(p[0]) + 0.5)))
                    for t, p in self.postings.items()}

    def scores(self, query_tokens: list) -> np.ndarray:
        out = np.zeros(self.n)
        if not self.n:
            return out
        norm = self.k1 * (1 - self.b + self.b * self.doc_len / (self.avg_len or 1.0))
        for term in set(query_tokens):
            if term not in self.postings:
                continue
            idx, tf = self.postings[term]
            out[idx] += self.idf[term] * tf * (self.k1 + 1) / (tf + norm[idx])
        return out


def _unit_rows(mat) -> np.ndarray:
    mat = np.asarray(mat, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


def _extract_ids(manifest):
    if isinstance(manifest, list):
        manifest = {"items": manifest}
    if not isinstance(manifest, dict):
        return None
    for key in ("chunk_ids", "ids", "chunk_id_order", "order"):
        v = manifest.get(key)
        if isinstance(v, list) and v and all(isinstance(x, str) for x in v):
            return v
    for key in ("chunks", "items", "records", "rows", "entries"):
        v = manifest.get(key)
        if isinstance(v, list) and v:
            if all(isinstance(x, str) for x in v):
                return v
            if all(isinstance(x, dict) and "chunk_id" in x for x in v):
                return [x["chunk_id"] for x in v]
    for key in ("id_to_index", "chunk_id_to_index", "index", "mapping"):
        v = manifest.get(key)
        if isinstance(v, dict) and v and all(isinstance(i, int) for i in v.values()):
            return [k for k, _ in sorted(v.items(), key=lambda kv: kv[1])]
    return None


def load_embeddings(chunks: pd.DataFrame, npy_path=None, manifest_path=None):
    npy_path = Path(npy_path or config.DATA_PROCESSED / "embeddings.npy")
    manifest_path = Path(manifest_path or config.DATA_PROCESSED / "embeddings_manifest.json")
    if not npy_path.exists():
        return None
    vectors = np.load(npy_path, allow_pickle=False)
    if vectors.ndim != 2:
        return None
    vectors = _unit_rows(vectors)
    manifest = {}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            manifest = {}
    model = "gemini-embedding-001"
    if isinstance(manifest, dict):
        for key in ("model", "embedding_model", "model_name"):
            if isinstance(manifest.get(key), str) and manifest[key].strip():
                model = manifest[key].strip().split("/")[-1]
                break
    chunk_ids = chunks["chunk_id"].tolist()
    ids = _extract_ids(manifest)
    if ids is not None and len(ids) == vectors.shape[0] and set(chunk_ids) <= set(ids):
        pos = {cid: i for i, cid in enumerate(ids)}
        vectors = vectors[[pos[c] for c in chunk_ids]]
        note = "vectors matched to chunks by the chunk ids in the manifest"
    elif vectors.shape[0] == len(chunk_ids):
        note = "manifest has no usable chunk ids, so the vectors are assumed to follow the row order of chunks.parquet"
    else:
        return None
    return {"vectors": vectors, "model": model, "dim": int(vectors.shape[1]), "note": note}


def parse_query_filters(query: str, available_years=None) -> dict:
    q = query.lower()
    tickers = [t for t, aliases in COMPANY_ALIASES.items()
               if any(re.search(rf"\b{re.escape(a)}\b", q) for a in aliases)]
    years = sorted({int(y) for y in re.findall(r"\b(?:fy\s?)?(20\d\d)\b", q)})
    if available_years is not None:
        allowed = {int(y) for y in available_years}
        years = [y for y in years if y in allowed]
    return {"tickers": tickers, "years": years}


class HybridRetriever:
    def __init__(self, chunks: pd.DataFrame, vectors=None, query_embedder=None):
        self.chunks = chunks.reset_index(drop=True)
        self.bm25 = BM25Index([tokenize(t) for t in self.chunks["text"]])
        self.vectors = vectors
        self.query_embedder = query_embedder
        self._qcache = {}
        self.last_error = None
        self.note = ""

    @property
    def dense_available(self) -> bool:
        return self.vectors is not None and self.query_embedder is not None

    def _dense_scores(self, query: str):
        if not self.dense_available:
            return None
        if query not in self._qcache:
            try:
                vec = np.asarray(self.query_embedder(query), dtype=np.float32)
            except Exception as exc:
                self.last_error = str(exc)
                return None
            if vec.ndim != 1 or vec.shape[0] != self.vectors.shape[1]:
                self.last_error = f"query embedding has {vec.shape} dims but the index has {self.vectors.shape[1]}"
                return None
            self._qcache[query] = vec
        return self.vectors @ self._qcache[query]

    def search(self, query: str, k: int = 5, mode: str = "hybrid", tickers=None, years=None,
               sections=None, candidates: int = 50, rrf_k: int = 60) -> pd.DataFrame:
        if mode not in ("hybrid", "bm25", "dense"):
            raise ValueError(f"unknown mode {mode!r}")
        self.last_error = None
        n = len(self.chunks)
        mask = np.ones(n, dtype=bool)
        if tickers:
            mask &= self.chunks["ticker"].isin(list(tickers)).to_numpy()
        if years:
            mask &= self.chunks["fiscal_year"].isin([int(y) for y in years]).to_numpy()
        if sections:
            mask &= self.chunks["section"].isin(list(sections)).to_numpy()
        dn = self._dense_scores(query) if mode in ("hybrid", "dense") else None
        want_bm = mode in ("hybrid", "bm25") or dn is None
        bm = self.bm25.scores(tokenize(query)) if want_bm else None
        used = (["bm25"] if bm is not None else []) + (["dense"] if dn is not None else [])

        def ranks(scores, positive_only):
            s = np.where(mask, scores, -np.inf)
            order = np.argsort(-s, kind="stable")[:candidates]
            out = {}
            for pos, i in enumerate(order, start=1):
                if not np.isfinite(s[i]) or (positive_only and s[i] <= 0):
                    break
                out[int(i)] = pos
            return out

        per = {}
        if bm is not None:
            per["bm25"] = ranks(bm, True)
        if dn is not None:
            per["dense"] = ranks(dn, False)
        fused = defaultdict(float)
        for r in per.values():
            for i, pos in r.items():
                fused[i] += 1.0 / (rrf_k + pos)
        order = sorted(fused, key=lambda i: (-fused[i], i))[:k]
        rows = []
        for pos, i in enumerate(order, start=1):
            rec = self.chunks.iloc[i]
            score = fused[i] if len(used) == 2 else float(bm[i] if used == ["bm25"] else dn[i])
            rows.append({
                "rank": pos, "chunk_id": rec["chunk_id"], "ticker": rec["ticker"],
                "company": rec.get("company", ""), "fiscal_year": int(rec["fiscal_year"]),
                "section": rec["section"], "score": float(score),
                "bm25_rank": per.get("bm25", {}).get(i), "dense_rank": per.get("dense", {}).get(i),
                "text": rec["text"], "source_url": rec.get("source_url", ""),
            })
        out = pd.DataFrame(rows, columns=RESULT_COLUMNS)
        out.attrs["mode_used"] = "+".join(used)
        out.attrs["dense_error"] = self.last_error if mode in ("hybrid", "dense") and dn is None else None
        return out


def build_retriever(use_dense: bool = True, chunks=None, npy_path=None, manifest_path=None) -> HybridRetriever:
    if chunks is None:
        chunks = pd.read_parquet(config.DATA_PROCESSED / "chunks.parquet")
    chunks = chunks.reset_index(drop=True)
    vectors, embedder = None, None
    note = "keyword search only (dense retrieval disabled)"
    if use_dense:
        emb = load_embeddings(chunks, npy_path, manifest_path)
        if emb is None:
            note = "keyword search only (embeddings missing or not matching chunks.parquet)"
        elif not config.GEMINI_API_KEY:
            note = "keyword search only (GEMINI_API_KEY not set, so queries cannot be embedded)"
        else:
            from . import llm
            vectors, model = emb["vectors"], emb["model"]
            dim = emb["dim"] if emb["dim"] != 3072 else None

            def embedder(query, _model=model, _dim=dim):
                return llm.embed_texts([query], task_type="RETRIEVAL_QUERY", model=_model,
                                       dim=_dim, pause=0)[0]

            note = f"hybrid search ({model}, {emb['dim']} dims): {emb['note']}"
    retriever = HybridRetriever(chunks, vectors, embedder)
    retriever.note = note
    return retriever


def load_questions(path) -> list:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def is_relevant(row, spec: dict) -> bool:
    if spec.get("ticker") and row["ticker"] != spec["ticker"]:
        return False
    if spec.get("sections") and row["section"] not in spec["sections"]:
        return False
    return re.search(spec["pattern"], row["text"], flags=re.I | re.S) is not None


def count_gold(chunks: pd.DataFrame, spec: dict) -> int:
    return sum(is_relevant(r, spec) for r in chunks.to_dict("records"))


def recall_at_k(flags: list, k: int = 5) -> float:
    return 1.0 if any(flags[:k]) else 0.0


def precision_at_k(flags: list, k: int = 5) -> float:
    return sum(bool(f) for f in flags[:k]) / k


def reciprocal_rank(flags: list) -> float:
    for i, f in enumerate(flags, start=1):
        if f:
            return 1.0 / i
    return 0.0


def evaluate_retrieval(retriever, questions: list, mode: str = "hybrid", k: int = 5,
                       auto_filter: bool = False) -> pd.DataFrame:
    rows = []
    for q in questions:
        kwargs = {}
        if auto_filter:
            kwargs["tickers"] = parse_query_filters(q["question"])["tickers"] or None
        res = retriever.search(q["question"], k=k, mode=mode, **kwargs)
        flags = [is_relevant(r, q) for r in res.to_dict("records")]
        rows.append({
            "id": q["id"], "question": q["question"], "mode": mode, "auto_filter": auto_filter,
            "mode_used": res.attrs.get("mode_used"), "hit": recall_at_k(flags, k),
            "precision": precision_at_k(flags, k), "rr": reciprocal_rank(flags),
            "top_chunks": " ; ".join(res["chunk_id"].tolist()),
        })
    return pd.DataFrame(rows)