"""Minimal Gemini REST client for text generation and embeddings."""
import re
import time

import numpy as np
import requests

from . import config

BASE = "https://generativelanguage.googleapis.com/v1beta"
_EMBED_FLAGS = {"options": True}
MAX_WAIT = 90.0


class LLMError(RuntimeError):
    """A safe-to-display Gemini API error."""


def _retry_delay(resp, attempt: int) -> float:
    match = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', resp.text or "")
    if match:
        return float(match.group(1)) + 1.0
    header = (getattr(resp, "headers", None) or {}).get("Retry-After")
    if header and str(header).replace(".", "", 1).isdigit():
        return float(header) + 1.0
    return float(min(2 ** (attempt + 1), 60))


def _post_json(url: str, payload: dict, timeout: int = 120, max_retries: int = 6) -> dict:
    key = config.GEMINI_API_KEY
    if not key:
        raise LLMError("GEMINI_API_KEY is not set (use .env locally, or Streamlit secrets when deployed).")
    headers = {"x-goog-api-key": key, "Content-Type": "application/json"}
    last = ""
    for attempt in range(max_retries):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
        except requests.RequestException as exc:
            last = f"network error: {exc}"
            time.sleep(min(2 ** attempt, 30))
            continue
        if resp.status_code == 200:
            return resp.json()
        last = f"HTTP {resp.status_code}: {(resp.text or '')[:300]}"
        if resp.status_code in (429, 500, 502, 503, 504):
            delay = _retry_delay(resp, attempt)
            if resp.status_code == 429 and delay > MAX_WAIT:
                raise LLMError("Gemini quota used up (free-tier daily limit). It resets at midnight "
                               "Pacific time, about 1 PM in Pakistan. " + last)
            if delay >= 5:
                print(f"  (Gemini rate limit: waiting {delay:.0f}s)", flush=True)
            time.sleep(delay)
            continue
        raise LLMError(last)
    raise LLMError(f"Gemini request failed after {max_retries} attempts. Last error: {last}")


def _extract_text(data: dict) -> str:
    candidates = data.get("candidates") or []
    if not candidates:
        reason = (data.get("promptFeedback") or {}).get("blockReason", "no candidates returned")
        raise LLMError(f"Gemini returned no answer ({reason}).")
    parts = (candidates[0].get("content") or {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
    if not text:
        raise LLMError(f"Gemini returned an empty answer (finishReason={candidates[0].get('finishReason')}).")
    return text


def generate(prompt: str, system: str = None, temperature: float = None,
             max_output_tokens: int = 8192, model: str = None) -> str:
    model = (model or config.GEMINI_MODEL).split("/")[-1]
    gen_config = {"maxOutputTokens": max_output_tokens}
    if temperature is not None:
        gen_config["temperature"] = temperature
    body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": gen_config}
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    data = _post_json(f"{BASE}/models/{model}:generateContent", body)
    return _extract_text(data)


def normalize_rows(mat) -> np.ndarray:
    mat = np.asarray(mat, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


def _embed_batch(batch: list, task_type: str, model: str, dim) -> list:
    model = model.split("/")[-1]

    def build(with_options: bool) -> dict:
        reqs = []
        for text in batch:
            req = {"model": f"models/{model}", "content": {"parts": [{"text": text}]}}
            if with_options:
                req["taskType"] = task_type
                if dim:
                    req["outputDimensionality"] = dim
            reqs.append(req)
        return {"requests": reqs}

    url = f"{BASE}/models/{model}:batchEmbedContents"
    try:
        data = _post_json(url, build(_EMBED_FLAGS["options"]))
    except LLMError as exc:
        if _EMBED_FLAGS["options"] and "HTTP 400" in str(exc):
            _EMBED_FLAGS["options"] = False
            data = _post_json(url, build(False))
        else:
            raise
    vectors = [e["values"] for e in data.get("embeddings", [])]
    if len(vectors) != len(batch):
        raise LLMError(f"Embedding API returned {len(vectors)} vectors for {len(batch)} texts.")
    return vectors


def embed_texts(texts, task_type: str = "RETRIEVAL_DOCUMENT", model: str = None, dim: int = None,
                batch_size: int = 32, pause: float = 0.2) -> np.ndarray:
    texts = [t if t and t.strip() else "." for t in texts]
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    model = model or config.GEMINI_EMBED_MODEL
    out = []
    for start in range(0, len(texts), batch_size):
        out.extend(_embed_batch(texts[start:start + batch_size], task_type, model, dim))
        if pause and start + batch_size < len(texts):
            time.sleep(pause)
    return normalize_rows(out)