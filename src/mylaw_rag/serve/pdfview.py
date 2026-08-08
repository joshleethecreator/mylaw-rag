"""Trace a retrieved chunk back to the pixels it came from.

A citation the user cannot check is worth very little. The rest of this system
is built around never losing the section anchor; this module closes the last
gap — from the anchor back to the printed page, with the exact words the model
was shown highlighted on it.

The hard part is that the text the retriever holds is *not* the text on the
page. It has been through header stripping, whitespace collapsing, print-artifact
removal and (for later chunks of a long section) a synthetic lead-context
prefix. So character offsets are useless and a naive substring search fails.

What survives all of that is the **word sequence**. So the match is done on
normalised word tokens: the chunk's opening tokens are located in the page's
word list to fix the start, its closing tokens to fix the end, and everything
between is highlighted. PyMuPDF gives a rectangle per word, so the highlight
lands on the real glyphs regardless of how the text was cleaned.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import pymupdf

from ..config import CATALOGUE_DIR
from ..ingest import catalogue
from ..parse import pipeline
from ..schema import ActRecord, Chunk, SectionUnit

_WORD_RE = re.compile(r"[0-9a-z]+")

# The chunker prepends "[<opening words of the section> …]" to chunks after the
# first. That text is synthetic — it is not printed where the chunk is — so it
# must not take part in the match.
_LEAD_PREFIX_RE = re.compile(r"^\[.*?…\]\s*", re.S)

# How many tokens to anchor on. Long enough to be unique on a page of statute,
# short enough to survive a stray extraction artifact inside the window.
ANCHOR = 8
MIN_ANCHOR = 3


def _norm(token: str) -> str:
    """'(1)' -> '1', '213.' -> '213', '“shall”' -> 'shall'."""
    return "".join(_WORD_RE.findall(token.lower()))


def _tokens(text: str) -> list[str]:
    return [t for t in (_norm(w) for w in text.split()) if t]


def _find_all(
    hay: list[str], needle: list[str], from_end: bool = False, at_or_after: int = 0
) -> list[tuple[int, int]]:
    """All occurrences of `needle` in `hay`, backing off to a shorter anchor.

    Returns half-open spans `(start, end)` of the tokens that actually matched —
    not of the whole needle, which may be longer than what was found. Callers
    want the start of a head anchor and the end of a tail anchor, and both are
    only meaningful for the matched part.

    Shortening the probe from the outside in keeps it adjacent to the chunk
    boundary being pinned down: a head anchor loses its tail, a tail anchor
    loses its head. The first probe length that matches anywhere wins, so a
    long unambiguous anchor is never traded for a short ambiguous one.
    """
    n = len(needle)
    while n >= MIN_ANCHOR:
        probe = needle[-n:] if from_end else needle[:n]
        hits = [
            (i, i + n)
            for i in range(at_or_after, len(hay) - n + 1)
            if hay[i : i + n] == probe
        ]
        if hits:
            return hits
        n -= 1
    return []


def _find(
    hay: list[str], needle: list[str], from_end: bool = False, at_or_after: int = 0
) -> tuple[int, int] | None:
    """First occurrence of `needle`. See `_find_all`."""
    hits = _find_all(hay, needle, from_end=from_end, at_or_after=at_or_after)
    return hits[0] if hits else None


@dataclass
class PageWords:
    tokens: list[str]
    rects: list[pymupdf.Rect]
    lines: list[tuple[int, int]]  # (block, line) key per word, for merging


# Running headers were stripped before the text was ever chunked, so they are
# absent from the chunk but still printed on the page. A section that continues
# across a page break would otherwise have the header painted in the middle of
# its highlight. Only the top strip of the page is considered, matching the
# extractor, which strips furniture only from the top.
_HEADER_BAND = 0.10


def _page_words(page: pymupdf.Page, headers: set[str]) -> PageWords:
    from ..parse.extract import PAGE_NUM_RE

    height = page.rect.height or 1.0
    raw = page.get_text("words")

    # Group into printed lines so a header can be judged as a line, the way the
    # extractor judged it, rather than word by word.
    by_line: dict[tuple[int, int], list] = {}
    for w in raw:
        by_line.setdefault((w[5], w[6]), []).append(w)

    furniture: set[tuple[int, int]] = set()
    for key, ws in by_line.items():
        top = min(w[1] for w in ws) / height
        if top > _HEADER_BAND:
            continue
        text = " ".join(w[4] for w in ws).strip()
        if not text or PAGE_NUM_RE.match(text) or text in headers:
            furniture.add(key)

    tokens, rects, lines = [], [], []
    for x0, y0, x1, y1, word, block, line, _no in raw:
        if (block, line) in furniture:
            continue
        tok = _norm(word)
        if not tok:
            continue
        tokens.append(tok)
        rects.append(pymupdf.Rect(x0, y0, x1, y1))
        lines.append((block, line))
    return PageWords(tokens, rects, lines)


@lru_cache(maxsize=64)
def _doc_headers(path: str) -> frozenset[str]:
    """The running headers this document repeats, as the extractor sees them."""
    from ..parse.extract import _normalise, _running_header_lines

    doc = pymupdf.open(path)
    try:
        pages = [_normalise(p.get_text()) for p in doc]
    finally:
        doc.close()
    return frozenset(_running_header_lines(pages))


def _merge_lines(pw: PageWords, start: int, end: int) -> list[pymupdf.Rect]:
    """Union the word rectangles of each text line into one highlight bar."""
    out: list[pymupdf.Rect] = []
    cur_key = None
    cur: pymupdf.Rect | None = None
    for i in range(start, min(end, len(pw.rects))):
        if pw.lines[i] != cur_key:
            if cur is not None:
                out.append(cur)
            cur_key, cur = pw.lines[i], pymupdf.Rect(pw.rects[i])
        else:
            cur |= pw.rects[i]  # type: ignore[operator]
    if cur is not None:
        out.append(cur)
    return out


@dataclass
class Location:
    """Where a chunk sits in the PDF, and what to paint on each page."""

    act_no: str
    pdf_path: Path
    n_pages: int
    pages: list[int] = field(default_factory=list)  # 0-based PDF page indices
    boxes: dict[int, list[pymupdf.Rect]] = field(default_factory=dict)
    located: bool = False  # did the word-anchor match actually succeed?


class SourceIndex:
    """Chunk id -> its section, its Act, and its place in the source PDF."""

    def __init__(self) -> None:
        self.sections: dict[str, SectionUnit] = {
            u.unit_id: u for u in pipeline.load_sections()
        }
        self.chunks: dict[str, Chunk] = {
            c.chunk_id: c for c in pipeline.load_chunks()
        }
        self.acts: dict[str, ActRecord] = {
            r.act_no: r for r in catalogue.load(CATALOGUE_DIR / "corpus.jsonl")
        }

    def pdf_path(self, act_no: str) -> Path | None:
        rec = self.acts.get(act_no)
        if rec is None:
            return None
        from ..ingest.download import pdf_path

        p = pdf_path(rec, "en")
        return p if p.exists() else None

    @lru_cache(maxsize=512)  # noqa: B019 — one long-lived instance per process
    def locate(self, chunk_id: str) -> Location | None:
        chunk = self.chunks.get(chunk_id)
        if chunk is None:
            return None
        unit = self.sections.get(chunk.unit_id)
        path = self.pdf_path(chunk.act_no)
        if unit is None or path is None:
            return None

        doc = pymupdf.open(path)
        try:
            first = unit.page_start if unit.page_start is not None else 0
            last = unit.page_end if unit.page_end is not None else first
            first = max(0, min(first, doc.page_count - 1))
            last = max(first, min(last, doc.page_count - 1))

            loc = Location(
                act_no=chunk.act_no,
                pdf_path=path,
                n_pages=doc.page_count,
                pages=list(range(first, last + 1)),
            )

            target = _tokens(_LEAD_PREFIX_RE.sub("", chunk.text))
            if not target:
                return loc

            headers = set(_doc_headers(str(path)))
            words = {p: _page_words(doc[p], headers) for p in loc.pages}

            # Work in one flat token sequence over the section's pages, so a
            # provision that runs across a page break is matched as the single
            # continuous span it is printed as.
            flat: list[str] = []
            origin: list[tuple[int, int]] = []  # flat index -> (page, local index)
            for p in loc.pages:
                for i in range(len(words[p].tokens)):
                    origin.append((p, i))
                flat.extend(words[p].tokens)

            head = _find(flat, target[:ANCHOR])
            if head is None:
                return loc  # located=False; the UI shows the page unhighlighted
            start = head[0]

            # Statutory prose repeats itself: in the Penal Code the closing
            # words "shall also be liable to fine" end ss. 406, 407, 408 and
            # 409 alike. Taking the last match ran the highlight over three
            # following offences. Every candidate at or after the head is
            # considered and the one giving a span closest to the chunk's own
            # length wins, which is the only signal that distinguishes them.
            candidates = _find_all(
                flat, target[-ANCHOR:], from_end=True, at_or_after=start
            )
            end = min(
                (c[1] for c in candidates),
                key=lambda e: abs((e - start) - len(target)),
                default=start + len(target),
            )
            end = min(end, len(flat))

            hit: dict[int, list[int]] = {}
            for i in range(start, end):
                page, local = origin[i]
                hit.setdefault(page, []).append(local)
            for page, locals_ in hit.items():
                if boxes := _merge_lines(words[page], locals_[0], locals_[-1] + 1):
                    loc.boxes[page] = boxes

            loc.pages = sorted(loc.boxes) or loc.pages
            loc.located = bool(loc.boxes)
            return loc
        finally:
            doc.close()

    @lru_cache(maxsize=64)  # noqa: B019 — bounded; ~150 KB a page
    def render(self, chunk_id: str, page: int, zoom: float = 2.0) -> bytes | None:
        """PNG of one page with this chunk's words highlighted."""
        loc = self.locate(chunk_id)
        if loc is None:
            return None
        doc = pymupdf.open(loc.pdf_path)
        try:
            if not 0 <= page < doc.page_count:
                return None
            pg = doc[page]
            for rect in loc.boxes.get(page, []):
                # Drawn rather than annotated: a filled rect in multiply blend
                # reads like a marker pen over the glyphs, and needs no
                # appearance stream regenerated on a document we never save.
                shape = pg.new_shape()
                shape.draw_rect(rect + (-1, -1, 1, 1))
                shape.finish(fill=(1.0, 0.85, 0.25), fill_opacity=0.38, width=0)
                shape.commit()
            return pg.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom)).tobytes("png")
        finally:
            doc.close()
