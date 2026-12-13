import pandas as pd

from finscope import llm, rag, retrieval


def make_retriever():
    df = pd.DataFrame([
        ("c1", "AAPL", 2025, "risk_factors", "Tariffs on imported components could raise our costs and reduce margins."),
        ("c2", "AAPL", 2025, "mdna", "Net sales increased due to higher iPhone sales and strong services growth."),
        ("c3", "MSFT", 2025, "risk_factors", "Cyberattacks and data breaches could harm our cloud services and reputation."),
    ], columns=["chunk_id", "ticker", "fiscal_year", "section", "text"])
    df["company"] = df["ticker"].map({"AAPL": "Apple Inc.", "MSFT": "Microsoft Corporation"})
    df["source_url"] = "http://example.com"
    return retrieval.HybridRetriever(df)


def make_fin():
    return pd.DataFrame([{
        "ticker": "AAPL", "company": "Apple Inc.", "fiscal_year": 2025, "period_end": "2025-09-27",
        "in_manifest": True, "revenue": 416.161e9, "revenue_growth": 0.0643, "gross_margin": 0.4691,
        "operating_margin": 0.3197, "net_income": 112.01e9, "net_margin": 0.2692, "ocf": 111.5e9,
        "fcf": 98.77e9, "debt_to_equity": 1.34,
    }])


def test_wants_numbers():
    assert rag.wants_numbers("What was Apple's revenue growth?") is True
    assert rag.wants_numbers("What is the debt-to-equity ratio?") is True
    assert rag.wants_numbers("Describe the risk of cyberattacks") is False
    assert rag.wants_numbers("operations in China") is False


def test_check_citations_accepts_citations_after_the_period():
    answer = "Revenue grew strongly during the fiscal year. [E1] Margins also expanded materially in the period [E2]."
    check = rag.check_citations(answer, 2)
    assert check["valid_citations"] == [1, 2]
    assert check["invalid_citations"] == [] and check["uncited_sentences"] == []


def test_check_citations_flags_invalid_references():
    check = rag.check_citations("Apple raised prices a lot this year [E9].", 3)
    assert check["invalid_citations"] == [9] and check["valid_citations"] == []


def test_check_citations_flags_uncited_sentences_and_detects_refusal():
    check = rag.check_citations(
        "The company faces many different risks across its global supply chain operations.", 2)
    assert len(check["uncited_sentences"]) == 1
    refusal = rag.check_citations(rag.REFUSAL, 2)
    assert refusal["refused"] is True and refusal["uncited_sentences"] == []


def test_numbers_not_in_evidence():
    evidence = ["Total net sales | $391,035 | 2%"]
    assert rag.numbers_not_in_evidence("Net sales were $391,035 million in fiscal 2024 [E1].", evidence) == []
    assert rag.numbers_not_in_evidence("Net sales were $999 million.", evidence) == ["999"]


def test_financial_evidence_formats_metrics():
    items = rag.financial_evidence(make_fin(), ["AAPL"], [2025])
    assert len(items) == 1 and items[0]["kind"] == "metrics"
    assert "$416.2 billion" in items[0]["text"] and "6.4%" in items[0]["text"]
    assert "0000320193" in items[0]["source_url"]
    assert rag.financial_evidence(make_fin(), ["MSFT"]) == []


def test_answer_question_builds_prompt_and_checks_citations():
    captured = {}

    def fake(prompt, system=None):
        captured["prompt"], captured["system"] = prompt, system
        return "Apple warns that tariffs on imported components could raise its costs [E1]."

    result = rag.answer_question("What does Apple say about tariffs?", make_retriever(), generate_fn=fake)
    assert result["filters"]["tickers"] == ["AAPL"]
    assert [e["chunk_id"] for e in result["evidence"]] == ["c1"]
    assert "[E1]" in captured["prompt"] and "Tariffs on imported components" in captured["prompt"]
    assert captured["system"] == rag.SYSTEM_PROMPT
    assert result["citation_check"]["invalid_citations"] == []
    assert [e["label"] for e in rag.cited_sources(result)] == ["E1"]


def test_answer_question_refuses_without_llm_for_empty_results():
    def must_not_run(prompt, system=None):
        raise AssertionError("the LLM must not be called")

    result = rag.answer_question("zzzz qqqq", make_retriever(), generate_fn=must_not_run)
    assert result["refused"] is True
    assert result["answer"] == rag.REFUSAL
    assert result["evidence"] == []


def test_answer_question_adds_metrics_evidence():
    captured = {}

    def fake(prompt, system=None):
        captured["prompt"] = prompt
        return "Apple's revenue growth was 6.4% in fiscal 2025 [E2]."

    result = rag.answer_question("What was Apple's revenue growth in FY2025?", make_retriever(),
                                 financials=make_fin(), generate_fn=fake)
    assert result["filters"] == {"tickers": ["AAPL"], "years": [2025], "sections": []}
    assert [e["kind"] for e in result["evidence"]] == ["passage", "metrics"]
    assert "revenue growth 6.4%" in captured["prompt"]
    assert result["unverified_numbers"] == []


def test_answer_question_survives_llm_failure():
    def boom(prompt, system=None):
        raise llm.LLMError("quota used up")

    result = rag.answer_question("What does Apple say about tariffs?", make_retriever(), generate_fn=boom)
    assert result["error"] == "quota used up"
    assert len(result["evidence"]) == 1
    assert rag.cited_sources(result) == []
