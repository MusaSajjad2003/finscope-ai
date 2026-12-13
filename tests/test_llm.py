import json

import numpy as np
import pytest

from finscope import config, llm


class FakeResp:
    def __init__(self, status, payload=None, text=None, headers=None):
        self.status_code = status
        self._payload = payload if payload is not None else {}
        self.text = text if text is not None else json.dumps(self._payload)
        self.headers = headers or {}

    def json(self):
        return self._payload


def test_extract_text_skips_thought_parts():
    data = {"candidates": [{"content": {"parts": [
        {"text": "thinking...", "thought": True}, {"text": "Answer A"}, {"text": " B"}]}}]}
    assert llm._extract_text(data) == "Answer A B"


def test_extract_text_errors_on_blocked_or_empty():
    with pytest.raises(llm.LLMError, match="SAFETY"):
        llm._extract_text({"promptFeedback": {"blockReason": "SAFETY"}})
    with pytest.raises(llm.LLMError, match="empty"):
        llm._extract_text({"candidates": [{"content": {"parts": []}, "finishReason": "MAX_TOKENS"}]})


def test_retry_delay_reads_retry_info_and_has_backoff_default():
    assert llm._retry_delay(FakeResp(429, text='{"details": [{"retryDelay": "34s"}]}'), 0) == 35.0
    assert llm._retry_delay(FakeResp(503, text="x"), 1) == 4.0
    assert llm._retry_delay(FakeResp(503, text="x"), 10) == 60.0


def test_post_json_retries_then_succeeds(monkeypatch):
    monkeypatch.setattr(config, "GEMINI_API_KEY", "k")
    calls, sleeps = [], []
    responses = [FakeResp(429, text='{"retryDelay": "3s"}'), FakeResp(200, {"ok": True})]

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append(headers)
        return responses[len(calls) - 1]

    monkeypatch.setattr(llm.requests, "post", fake_post)
    monkeypatch.setattr(llm.time, "sleep", lambda s: sleeps.append(s))
    assert llm._post_json("http://x", {"a": 1}) == {"ok": True}
    assert sleeps == [4.0]
    assert calls[0]["x-goog-api-key"] == "k"


def test_post_json_does_not_retry_client_errors(monkeypatch):
    monkeypatch.setattr(config, "GEMINI_API_KEY", "k")
    calls = []

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append(1)
        return FakeResp(400, text="bad request")

    monkeypatch.setattr(llm.requests, "post", fake_post)
    with pytest.raises(llm.LLMError, match="HTTP 400"):
        llm._post_json("u", {})
    assert len(calls) == 1


def test_post_json_stops_immediately_when_daily_quota_is_used_up(monkeypatch):
    monkeypatch.setattr(config, "GEMINI_API_KEY", "k")
    calls, sleeps = [], []

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append(1)
        return FakeResp(429, text='{"retryDelay": "43968s"}')

    monkeypatch.setattr(llm.requests, "post", fake_post)
    monkeypatch.setattr(llm.time, "sleep", lambda s: sleeps.append(s))
    with pytest.raises(llm.LLMError, match="quota"):
        llm._post_json("u", {})
    assert len(calls) == 1 and sleeps == []


def test_post_json_requires_api_key(monkeypatch):
    monkeypatch.setattr(config, "GEMINI_API_KEY", "")
    with pytest.raises(llm.LLMError, match="GEMINI_API_KEY"):
        llm._post_json("u", {})


def test_embed_texts_batches_keep_order_and_normalise(monkeypatch):
    monkeypatch.setitem(llm._EMBED_FLAGS, "options", True)
    seen = []

    def fake_post_json(url, payload, **kw):
        reqs = payload["requests"]
        seen.append(reqs[0])
        return {"embeddings": [{"values": [float(r["content"]["parts"][0]["text"][1:]) + 1.0, 1.0]}
                               for r in reqs]}

    monkeypatch.setattr(llm, "_post_json", fake_post_json)
    mat = llm.embed_texts([f"t{i}" for i in range(5)], model="m", dim=2, batch_size=2, pause=0)
    assert mat.shape == (5, 2)
    assert np.allclose(np.linalg.norm(mat, axis=1), 1.0)
    assert np.allclose(mat[:, 0] / mat[:, 1], [1, 2, 3, 4, 5])
    assert seen[0]["taskType"] == "RETRIEVAL_DOCUMENT" and seen[0]["outputDimensionality"] == 2
    seen.clear()
    llm.embed_texts(["t0"], model="m", dim=None, pause=0)
    assert "outputDimensionality" not in seen[0]


def test_embed_batch_falls_back_when_optional_fields_rejected(monkeypatch):
    monkeypatch.setitem(llm._EMBED_FLAGS, "options", True)
    seen = []

    def fake_post_json(url, payload, **kw):
        has_task = "taskType" in payload["requests"][0]
        seen.append(has_task)
        if has_task:
            raise llm.LLMError("HTTP 400: Unknown name taskType")
        return {"embeddings": [{"values": [1.0, 0.0]} for _ in payload["requests"]]}

    monkeypatch.setattr(llm, "_post_json", fake_post_json)
    mat = llm.embed_texts(["a", "b"], model="m", dim=2, pause=0)
    assert seen == [True, False] and mat.shape == (2, 2)
    assert llm._EMBED_FLAGS["options"] is False


def test_generate_builds_request(monkeypatch):
    captured = {}

    def fake_post_json(url, payload, **kw):
        captured["url"], captured["payload"] = url, payload
        return {"candidates": [{"content": {"parts": [{"text": "hi"}]}}]}

    monkeypatch.setattr(llm, "_post_json", fake_post_json)
    assert llm.generate("question", system="be careful", model="m1") == "hi"
    assert captured["url"].endswith("/models/m1:generateContent")
    assert captured["payload"]["systemInstruction"]["parts"][0]["text"] == "be careful"
    assert "temperature" not in captured["payload"]["generationConfig"]
    assert captured["payload"]["contents"][0]["parts"][0]["text"] == "question"
