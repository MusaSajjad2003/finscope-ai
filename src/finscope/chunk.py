"""Phase 2b: split sections into retrievable, FinBERT-sized chunks."""
import re

TARGET_CHARS = 1000   # flush a chunk once it reaches this size
MAX_CHARS = 1500      # never build a chunk larger than this (tiny tail merge may add up to MIN_CHARS)
MIN_CHARS = 150       # a final chunk shorter than this is merged into the previous one

_SENT_SPLIT = re.compile(r"""(?<=[.!?])\s+(?=[A-Z0-9("'])""")


def _split_long(paragraph: str, max_chars: int) -> list:
    """Split an over-long paragraph on sentence boundaries."""
    out, buf = [], ""
    for s in _SENT_SPLIT.split(paragraph):
        while len(s) > max_chars:  # extremely rare: one giant sentence
            cut = s.rfind(" ", 0, max_chars)
            cut = cut if cut > 0 else max_chars
            if buf:
                out.append(buf)
                buf = ""
            out.append(s[:cut])
            s = s[cut:].lstrip()
        if buf and len(buf) + 1 + len(s) > max_chars:
            out.append(buf)
            buf = s
        else:
            buf = f"{buf} {s}".strip()
    if buf:
        out.append(buf)
    return out


def chunk_text(text: str, target: int = TARGET_CHARS, max_chars: int = MAX_CHARS) -> list:
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    pieces = []
    for p in paragraphs:
        pieces.extend(_split_long(p, max_chars) if len(p) > max_chars else [p])

    chunks, buf, size = [], [], 0
    for piece in pieces:
        if buf and (size >= target or size + len(piece) + 1 > max_chars):
            chunks.append("\n".join(buf))
            buf, size = [], 0
        buf.append(piece)
        size += len(piece) + 1
    if buf:
        chunks.append("\n".join(buf))

    if len(chunks) > 1 and len(chunks[-1]) < MIN_CHARS:
        tail = chunks.pop()
        chunks[-1] = chunks[-1] + "\n" + tail
    return chunks


def is_table_like(text: str) -> bool:
    """True for chunks that are mostly table rows / numbers (skipped by sentiment later)."""
    if not text:
        return False
    digits = sum(c.isdigit() for c in text)
    return text.count("|") >= 4 or digits / len(text) > 0.25


def chunks_for_filing(meta: dict, sections: dict) -> list:
    """Turn one filing's sections into chunk records (dicts) with full metadata."""
    fiscal_year = int(str(meta["report_date"])[:4])
    rows = []
    for key, sec in sections.items():
        for i, text in enumerate(chunk_text(sec.text)):
            rows.append({
                "chunk_id": f"{meta['ticker']}-FY{fiscal_year}-{key}-{i:04d}",
                "ticker": meta["ticker"],
                "company": meta["company"],
                "fiscal_year": fiscal_year,
                "report_date": meta["report_date"],
                "accession": meta["accession"],
                "section": key,
                "chunk_index": i,
                "text": text,
                "n_chars": len(text),
                "n_words": len(text.split()),
                "is_table": is_table_like(text),
                "extraction_method": sec.method,
                "source_url": meta["url"],
            })
            return rows