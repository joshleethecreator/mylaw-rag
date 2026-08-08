"""Extract the cross-reference network from statutory text.

Malaysian drafting is unusually machine-readable here. Every reference to
another Act carries its Act number in square brackets, by convention:

    "has the meaning assigned to it in the Credit Reporting Agencies Act
     2010 [Act 710]"
    "subject to section 14 of the Revision of Laws Act 1968 [Act 1]"

That bracket removes the hardest part of legal citation resolution — mapping a
short title to a specific instrument — so edges can be built with high precision
instead of fuzzy title matching.

Reference direction matters and is typed, because the relations mean different
things for retrieval:

    subject_to  s.A is qualified by s.B   -> B is necessary to read A correctly
    defines     s.A takes its meaning from s.B
    cites       plain cross-reference
    repeals     s.A repeals another instrument (temporal signal)
"""

from __future__ import annotations

import re

from ..schema import Citation, SectionUnit

# "[Act 710]", "[Act A1234]" — the bracketed instrument identifier.
ACT_BRACKET_RE = re.compile(r"\[Act\s+(A?\d+)\]")

# "section 17", "sections 17, 18 and 19", "section 17A"
SECTION_REF_RE = re.compile(
    r"\b(?:section|sections)\s+((?:\d{1,4}[A-Z]{0,3})(?:\s*(?:,|and|to|or)\s*\d{1,4}[A-Z]{0,3})*)",
    re.I,
)
SUBSECTION_REF_RE = re.compile(
    r"\bsubsections?\s+\((\d{1,3}[A-Z]?)\)\s+of\s+section\s+(\d{1,4}[A-Z]{0,3})", re.I
)

# Qualifying language that makes the target section load-bearing.
SUBJECT_TO_RE = re.compile(
    r"\b(subject to|notwithstanding|save as (?:otherwise )?provided (?:in|under)|"
    r"without prejudice to|in accordance with|for the purposes of)\b",
    re.I,
)
DEFINES_RE = re.compile(
    r"\b(has the meaning assigned to it|as defined in|means, in relation to|"
    r"shall be construed in accordance with)\b",
    re.I,
)
REPEALS_RE = re.compile(r"\b(is|are|shall be) (hereby )?repealed\b", re.I)

# How far ahead of a section reference to look for "of the ... [Act N]".
_ACT_LOOKAHEAD = 120
_CONTEXT_BEHIND = 90


def _expand_section_list(raw: str) -> list[str]:
    """'17, 18 and 19' -> ['17','18','19']. Ranges are kept as endpoints only."""
    return re.findall(r"\d{1,4}[A-Z]{0,3}", raw)


def _relation(context: str) -> str:
    if DEFINES_RE.search(context):
        return "defines"
    if REPEALS_RE.search(context):
        return "repeals"
    if SUBJECT_TO_RE.search(context):
        return "subject_to"
    return "cites"


def extract_citations(unit: SectionUnit) -> list[Citation]:
    text = unit.text
    out: list[Citation] = []
    seen: set[tuple] = set()

    def add(dst_act: str | None, dst_sec: str | None, kind: str, surface: str) -> None:
        # Ignore self-references; a section citing itself adds no structure.
        if dst_act == unit.act_no and dst_sec == unit.section_no:
            return
        key = (dst_act, dst_sec, kind)
        if key in seen:
            return
        seen.add(key)
        out.append(
            Citation(
                src_unit_id=unit.unit_id,
                dst_act_no=dst_act,
                dst_section_no=dst_sec,
                kind=kind,  # type: ignore[arg-type]
                surface=surface[:120],
            )
        )

    # --- section references, resolved to an Act ---
    for m in SECTION_REF_RE.finditer(text):
        window = text[m.end() : m.end() + _ACT_LOOKAHEAD]
        context = text[max(0, m.start() - _CONTEXT_BEHIND) : m.end()]
        # "section 5 of the Companies Act 2016 [Act 777]" targets another Act;
        # a bare "section 5" targets this one.
        act_m = ACT_BRACKET_RE.search(window)
        target_act = act_m.group(1) if (act_m and " of " in window[: act_m.start()]) else unit.act_no
        kind = _relation(context)
        for sec in _expand_section_list(m.group(1)):
            add(target_act, sec, kind, m.group(0))

    for m in SUBSECTION_REF_RE.finditer(text):
        context = text[max(0, m.start() - _CONTEXT_BEHIND) : m.end()]
        add(unit.act_no, m.group(2), _relation(context), m.group(0))

    # --- bare Act references (no section named) ---
    for m in ACT_BRACKET_RE.finditer(text):
        context = text[max(0, m.start() - _CONTEXT_BEHIND) : m.end()]
        if m.group(1) != unit.act_no:
            add(m.group(1), None, _relation(context), context.strip()[-80:])

    return out


def extract_all(units: list[SectionUnit]) -> list[Citation]:
    out: list[Citation] = []
    for unit in units:
        out.extend(extract_citations(unit))
    return out
