"""Phase 2a: turn raw 10-K HTML into clean text and locate the key Items."""
import re
import warnings
from dataclasses import dataclass

from bs4 import BeautifulSoup, NavigableString, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

SKIP_TAGS = {"script", "style", "head", "ix:header"}
BLOCK_TAGS = {"p", "div", "tr", "li", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6",
              "table", "section"}
CELL_TAGS = {"td", "th"}
_HIDDEN = re.compile(r"display\s*:\s*none", re.I)

# Lines that are page furniture, not content.
NOISE_LINE = re.compile(r"^(table of contents|\d{1,3}|.{0,60}form 10-k\s*\|\s*\d{1,3})$", re.I)

# Which Items we extract, and the minimum size we expect (0 = optional).
SECTION_ITEMS = {"business": "1", "risk_factors": "1a", "mdna": "7", "market_risk": "7a"}
MIN_CHARS = {"business": 3000, "risk_factors": 8000, "mdna": 5000, "market_risk": 0}

ITEM_RE = re.compile(r"^\s*item\s*(\d{1,2}[a-c]?)(?![0-9a-z])", re.I)
MAX_HEADING_LEN = 160
MAX_FALLBACK_CHARS = 250_000

TITLE_FALLBACKS = {
    "business": re.compile(r"^[ \t]*business[ \t]*$", re.I | re.M),
    "risk_factors": re.compile(r"^[ \t]*risk factors[ \t]*$", re.I | re.M),
    "mdna": re.compile(
        r"^[ \t]*management.s discussion and analysis of financial condition "
        r"and results of operations[ \t]*$", re.I | re.M),
    "market_risk": re.compile(
        r"^[ \t]*quantitative and qualitative disclosures? about market risk[ \t]*$",
        re.I | re.M),
}


@dataclass
class Section:
    key: str
    item: str
    start: int
    end: int
    text: str
    method: str  # "item_heading" or "title_fallback"


def _walk(node, out: list) -> None:
    for child in node.children:
        if type(child) is NavigableString:  # skips comments, doctype, CDATA
            out.append(str(child))
            continue
        name = getattr(child, "name", None)
        if name is None or name in SKIP_TAGS:
            continue
        style = child.get("style", "") if hasattr(child, "get") else ""
        if style and _HIDDEN.search(str(style)):
            continue
        if name == "br":
            out.append("\n")
            continue
        block = name in BLOCK_TAGS
        if block:
            out.append("\n")
        _walk(child, out)
        if block:
            out.append("\n")
        if name in CELL_TAGS:
            out.append(" | ")


def _clean(raw: str) -> str:
    raw = (raw.replace("\xa0", " ").replace("\u200b", "").replace("\u2009", " ")
              .replace("\u2019", "'").replace("\u2018", "'")
              .replace("\u201c", '"').replace("\u201d", '"'))
    lines = []
    for line in raw.split("\n"):
        line = re.sub(r"[ \t\r\f\v]+", " ", line).strip()
        line = re.sub(r"\$\s*\|\s*", "$", line)           # "$ | 5" -> "$5"
        line = re.sub(r"\s*\|\s*([)%])", r"\1", line)      # "5 | )" -> "5)"
        line = re.sub(r"(\|\s*){2,}", "| ", line)          # empty cells
        line = re.sub(r"^(\|\s*)+|(\s*\|)+\s*$", "", line).strip()
        if not line or NOISE_LINE.match(line):
            continue
        lines.append(line)
    return "\n".join(lines)


def html_to_text(html: str) -> str:
    """Convert 10-K HTML to clean text: one paragraph per line, table rows joined by ' | '."""
    soup = BeautifulSoup(html, "lxml")
    out: list = []
    _walk(soup, out)
    return _clean("".join(out))


def find_item_headings(text: str) -> list:
    """Return [(char_position, item_id)] for every line that looks like an 'Item X' heading."""
    heads, pos = [], 0
    for line in text.split("\n"):
        m = ITEM_RE.match(line)
        if m and len(line) <= MAX_HEADING_LEN:
            heads.append((pos, m.group(1).lower()))
        pos += len(line) + 1
    return heads


def _best_span(heads: list, item: str, text_len: int):
    """Longest span from a heading of `item` to the next heading of a different item."""
    best = None
    for i, (pos, it) in enumerate(heads):
        if it != item:
            continue
        end = text_len
        for pos2, it2 in heads[i + 1:]:
            if it2 != item:
                end = pos2
                break
        if best is None or end - pos > best[1] - best[0]:
            best = (pos, end)
    return best


def _fallback_span(text: str, heads: list, key: str):
    titles = []
    for k, rx in TITLE_FALLBACKS.items():
        titles.extend((m.start(), k) for m in rx.finditer(text))
    bounds = sorted(titles + [(p, "item:" + it) for p, it in heads])
    best = None
    for pos, k in titles:
        if k != key:
            continue
        end = min(len(text), pos + MAX_FALLBACK_CHARS)
        for pos2, k2 in bounds:
            if pos2 > pos and k2 != key:
                end = min(end, pos2)
                break
        if best is None or end - pos > best[1] - best[0]:
            best = (pos, end)
    return best


def extract_sections(text: str) -> dict:
    """Find Business, Risk Factors, MD&A and Market Risk in the cleaned 10-K text."""
    heads = find_item_headings(text)
    sections = {}
    for key, item in SECTION_ITEMS.items():
        sec = None
        span = _best_span(heads, item, len(text))
        if span:
            sec = Section(key, item, span[0], span[1],
                          text[span[0]:span[1]].strip(), "item_heading")
        if sec is None or len(sec.text) < MIN_CHARS[key]:
            fb = _fallback_span(text, heads, key)
            if fb and (sec is None or fb[1] - fb[0] > len(sec.text)):
                sec = Section(key, item, fb[0], fb[1],
                              text[fb[0]:fb[1]].strip(), "title_fallback")
        if sec:
            sections[key] = sec
    return sections