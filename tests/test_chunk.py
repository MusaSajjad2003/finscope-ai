from finscope import chunk, parse


def body(n=300):
    return "\n".join(
        f"This is sentence number {i} about revenue and risk factors in the business."
        for i in range(n))


def test_chunks_respect_max_size():
    chunks = chunk.chunk_text(body(300))
    assert len(chunks) > 5
    assert all(len(c) <= chunk.MAX_CHARS + chunk.MIN_CHARS for c in chunks)


def test_no_text_is_lost():
    text = body(300)
    chunks = chunk.chunk_text(text)
    assert " ".join("\n".join(chunks).split()) == " ".join(text.split())


def test_long_paragraph_is_split_on_sentence_boundaries():
    paragraph = " ".join(f"Sentence {i} is right here." for i in range(250))
    chunks = chunk.chunk_text(paragraph)
    assert len(chunks) > 1
    assert all(len(c) <= chunk.MAX_CHARS + chunk.MIN_CHARS for c in chunks)
    assert all(c.rstrip().endswith(".") for c in chunks)


def test_tiny_final_chunk_is_merged_into_previous():
    big = "x" * 1100
    chunks = chunk.chunk_text(big + "\nEnd.")
    assert chunks == [big + "\nEnd."]


def test_is_table_like():
    table = ("Net sales | $391,035 | $383,285 | $394,328\n"
             "Operating income | 123,216 | 114,301 | 119,437")
    narrative = "Net sales increased during the year due to higher demand for our products."
    assert chunk.is_table_like(table) is True
    assert chunk.is_table_like(narrative) is False


def test_chunks_for_filing_metadata_and_ids():
    meta = {"ticker": "AAPL", "company": "Apple Inc.", "report_date": "2025-09-27",
            "accession": "0000320193-25-000001", "url": "https://example.com/x.htm"}
    sec = parse.Section("risk_factors", "1a", 0, 10, body(60), "item_heading")
    rows = chunk.chunks_for_filing(meta, {"risk_factors": sec})
    assert rows[0]["chunk_id"] == "AAPL-FY2025-risk_factors-0000"
    assert len({r["chunk_id"] for r in rows}) == len(rows)
    assert all(r["fiscal_year"] == 2025 and r["section"] == "risk_factors" for r in rows)
    assert all(r["n_chars"] == len(r["text"]) for r in rows)