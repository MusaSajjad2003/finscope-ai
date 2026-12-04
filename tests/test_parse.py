from finscope import parse


def body(n=60):
    return "\n".join(
        f"This is sentence number {i} about revenue and risk factors in the business."
        for i in range(n))


def fake_10k_text():
    toc = "\n".join([
        "PART I",
        "Item 1. | Business | 3",
        "Item 1A. | Risk Factors | 9",
        "Item 1B. | Unresolved Staff Comments | 20",
        "Item 7. | Management's Discussion and Analysis | 25",
        "Item 7A. | Quantitative and Qualitative Disclosures About Market Risk | 40",
        "Item 8. | Financial Statements | 41",
    ])
    return "\n".join([
        toc,
        "Item 1. Business", body(60),
        "Item 1A. Risk Factors", body(120),
        "Item 1B. Unresolved Staff Comments", "None.",
        "Item 7. Management's Discussion and Analysis", body(100),
        "Item 7A. Quantitative and Qualitative Disclosures About Market Risk", body(5),
        "Item 8. Financial Statements", body(10),
        "Item 10. Directors", body(3),
    ])


def test_html_to_text_drops_script_style_and_hidden():
    html = ("<html><head><title>x</title><style>.a{}</style></head><body>"
            "<script>var a=1;</script><div style='display:none'>HIDDEN</div>"
            "<p>Visible text</p></body></html>")
    text = parse.html_to_text(html)
    assert "Visible text" in text
    assert "HIDDEN" not in text
    assert "var a" not in text


def test_html_to_text_keeps_paragraphs_on_separate_lines():
    text = parse.html_to_text("<p>First para</p><p>Second para</p>")
    assert text.split("\n") == ["First para", "Second para"]


def test_table_cells_joined_and_rows_split():
    html = ("<table><tr><td>Item 1A.</td><td>Risk Factors</td></tr>"
            "<tr><td>Net sales</td><td>$</td><td>391,035</td></tr></table>")
    assert parse.html_to_text(html).split("\n") == [
        "Item 1A. | Risk Factors", "Net sales | $391,035"]


def test_toc_entries_are_ignored_in_favour_of_real_sections():
    sections = parse.extract_sections(fake_10k_text())
    rf = sections["risk_factors"]
    first_line = rf.text.split("\n")[0]
    assert first_line.startswith("Item 1A. Risk Factors")
    assert "|" not in first_line
    assert len(rf.text) > 5000


def test_section_boundaries_stop_at_next_item():
    sections = parse.extract_sections(fake_10k_text())
    assert "Unresolved Staff" not in sections["risk_factors"].text
    assert "Quantitative and Qualitative" not in sections["mdna"].text
    assert "market_risk" in sections


def test_item_10_not_mistaken_for_item_1():
    heads = parse.find_item_headings("Item 10. Directors\nItem 1. Business")
    assert [h[1] for h in heads] == ["10", "1"]


def test_cross_reference_in_long_paragraph_is_not_a_heading():
    assert parse.find_item_headings("Item 7. " + "word " * 100) == []
    assert parse.find_item_headings("See Item 7. Management's Discussion for details") == []


def test_fallback_to_plain_titles_when_no_item_headings():
    text = "\n".join([
        "Risk Factors", body(200),
        "Management's Discussion and Analysis of Financial Condition and Results of Operations",
        body(200),
    ])
    sections = parse.extract_sections(text)
    assert sections["risk_factors"].method == "title_fallback"
    assert sections["mdna"].method == "title_fallback"
    assert len(sections["risk_factors"].text) > 8000