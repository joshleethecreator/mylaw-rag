"""PDF -> clean body text, with front matter and running headers removed.

AGC reprints have a fixed anatomy:

    pages 0..n     cover, publication notice, "ARRANGEMENT OF SECTIONS"
    page  n+1      long title ("An Act to define the law of evidence.")
    ...            the enacting text
    tail           schedules

The arrangement-of-sections table is the trap. It lists every section number
followed by its marginal note ("169.\tPublic servant unlawfully buying..."),
which is byte-for-byte the shape of a real section opening. Parsing it produces
a full set of plausible-looking sections whose bodies are empty, and those then
outrank the real provisions on title matches. So the body start is found first
and everything before it is discarded.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pymupdf

# The long title is the first sentence of every Malaysian Act's enacting text.
LONG_TITLE_RE = re.compile(
    r"^\s*An Act (to|relating to|for|which)\b", re.I | re.M
)
PAGE_NUM_RE = re.compile(r"^\s*\d{1,4}\s*$")

# Printer's imposition marks survive text extraction and, because they carry a
# per-page number and timestamp, are never constant enough for the running-header
# detector to catch:
#   "WJW23/0686 Act 265.indd   50    04/10/2023   5:25 PM"
# Left in, they get picked up as marginal notes.
PRINT_ARTIFACT_RE = re.compile(
    r"(\.indd\b|\b\d{1,2}/\d{1,2}/\d{2,4}\s+\d{1,2}:\d{2}\s*(AM|PM)\b)", re.I
)


def _normalise(text: str) -> str:
    # PDF extraction leaves tab-indented statutory numbering; collapse tabs and
    # non-breaking spaces but keep line structure, which the parser depends on.
    text = text.replace("\xa0", " ").replace(" ", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = "\n".join(
        line for line in text.splitlines() if not PRINT_ARTIFACT_RE.search(line)
    )
    return text


def _running_header_lines(pages: list[str]) -> set[str]:
    """Identify boilerplate that repeats at the top of most pages.

    Reprints stamp the Act's short name and the page number on every page
    ("Employment\n11\n"). Left in place, that phrase is injected into every
    chunk and skews both BM25 term stats and the embeddings.

    Reprints commonly alternate headers between recto and verso ("Contracts" on
    one side, "ACT 136" on the other), so each variant appears on only half the
    pages. The whole document is sampled and the threshold set below 50%
    accordingly.
    """
    heads: Counter[str] = Counter()
    for page in pages:
        for line in page.splitlines()[:3]:
            line = line.strip()
            if line and not PAGE_NUM_RE.match(line) and len(line) < 60:
                heads[line] += 1
    threshold = max(3, len(pages) * 0.15)
    return {line for line, n in heads.items() if n >= threshold}


def _strip_page_furniture(page: str, headers: set[str]) -> str:
    lines = page.splitlines()
    start = 0
    # Only strip from the top of the page, and only consecutive furniture, so a
    # legitimate mid-page line that happens to match a header is preserved.
    while start < len(lines):
        stripped = lines[start].strip()
        if not stripped or PAGE_NUM_RE.match(stripped) or stripped in headers:
            start += 1
        else:
            break
    return "\n".join(lines[start:])


def find_body_start(pages: list[str]) -> int:
    """Index of the first page of enacting text."""
    for i, page in enumerate(pages):
        if LONG_TITLE_RE.search(page):
            return i
    # Fallback: the page after the last mention of the arrangement table.
    last_toc = -1
    for i, page in enumerate(pages):
        if re.search(r"ARRANGEMENT OF (SECTIONS|RULES)", page, re.I):
            last_toc = i
    return last_toc + 1 if last_toc >= 0 else 0


class ParsedPdf:
    def __init__(self, pages: list[str], body_start: int, n_pages_raw: int):
        self.pages = pages  # cleaned, full document
        self.body_start = body_start
        self.n_pages_raw = n_pages_raw

    @property
    def body_pages(self) -> list[tuple[int, str]]:
        """(1-based printed page index, text) for enacting text only."""
        return [(i, self.pages[i]) for i in range(self.body_start, len(self.pages))]

    @property
    def body_text(self) -> str:
        return "\n".join(text for _, text in self.body_pages)


def extract(path: Path) -> ParsedPdf:
    doc = pymupdf.open(path)
    raw = [_normalise(page.get_text()) for page in doc]
    doc.close()

    headers = _running_header_lines(raw)
    cleaned = [_strip_page_furniture(p, headers) for p in raw]
    return ParsedPdf(cleaned, find_body_start(cleaned), len(raw))
