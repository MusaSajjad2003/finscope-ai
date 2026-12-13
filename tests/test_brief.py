import pytest

from finscope import brief, divergence, llm

from .synthetic import make_chunks, make_fin, make_sent, make_sent_chunks


def make_data():
    fin, sent, chunks = make_fin(), make_sent(), make_chunks()
    return {"fin": fin, "sent": sent, "chunks": chunks, "sent_chunks": make_sent_chunks(),
            "alerts": divergence.build_alerts(fin, sent), "themes": divergence.theme_prevalence(chunks)}


def test_build_brief_collects_expected_content():
    b = brief.build_brief("X", 2025, make_data(), today="2026-12-13")
    assert b["company"] == "X Corp" and b["fiscal_year"] == 2025
    assert b["headline"][0].startswith("Revenue was $120.0 billion in FY2025, up 13.0% from FY2024")
    assert divergence.STATUS_CAUTIOUS in b["headline"][-1]
    assert b["metrics"]["headers"] == ["Metric", "FY2024", "FY2025"]
    assert b["peers"]["headers"][1:] == ["X", "Y"]
    assert len(b["alerts"]) == 1 and b["alerts"][0]["fiscal_year"] == 2025
    assert b["ai_summary"] is None


def test_render_markdown_has_sections_and_disclaimer():
    md = brief.render_markdown(brief.build_brief("X", 2025, make_data(), today="2026-12-13"))
    for part in ("# X Corp (X)", "## Key findings", "## Financial snapshot", "## Narrative-to-numbers review",
                 "## Peer comparison", "## Risk themes", "## Limitations", "| Metric | FY2024 | FY2025 |",
                 brief.DISCLAIMER, "[REVIEW]"):
        assert part in md
    assert "AI-assisted summary" not in md


def test_render_html_escapes_untrusted_text():
    out = brief.render_html(brief.build_brief("X", 2025, make_data(), today="2026-12-13"))
    assert "<script>alert(1)</script>" not in out
    assert "&lt;script&gt;" in out
    assert out.startswith("<!DOCTYPE html>")


def test_ai_summary_is_checked_and_rendered():
    def fake(prompt, system=None):
        assert "[E1]" in prompt
        return "Revenue was $120.0 billion in FY2025, up 13.0% from FY2024 [E1]."

    b = brief.build_brief("X", 2025, make_data(), use_llm=True, generate_fn=fake)
    ai = b["ai_summary"]
    assert ai["text"] and ai["citation_check"]["invalid_citations"] == []
    assert ai["unverified_numbers"] == []
    assert "## AI-assisted summary" in brief.render_markdown(b)


def test_ai_failure_does_not_break_the_brief():
    def boom(prompt, system=None):
        raise llm.LLMError("quota used up")

    b = brief.build_brief("X", 2025, make_data(), use_llm=True, generate_fn=boom)
    assert b["ai_summary"]["text"] is None and "quota" in b["ai_summary"]["error"]
    assert "AI summary unavailable: quota used up" in brief.render_markdown(b)
    assert "AI summary unavailable" in brief.render_html(b)


def test_unknown_filing_is_rejected():
    with pytest.raises(ValueError):
        brief.build_brief("X", 2019, make_data())
