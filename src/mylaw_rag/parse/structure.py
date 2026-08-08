"""Segment enacting text into sections — the citable atom of a statute.

Malaysian drafting convention, which this parser keys off:

    PART II                     <- structural divider
    CORPORATE LIABILITY
    Chapter 1                   <- optional sub-divider
    Duty of directors           <- marginal note (the heading), ABOVE the number
    213. (1) A director shall ...   <- section number, then subsections

The marginal note preceding the number is the single most useful retrieval
signal in a statute: it is a human-written summary of the provision. Most
generic PDF pipelines discard it because it sits on its own line and looks like
a stray fragment.
"""

from __future__ import annotations

import re

from ..schema import SectionUnit

# "213." / "17A." / "3B." at the start of a line, followed by text or a subsection.
#
# The letter suffix must be matched case-insensitively. Sections inserted by
# amendment are typeset in small capitals in the reprints, and small caps
# extract as *lowercase*: the Employment Act's s. 60A opens the line "60a.",
# and s. 60FA opens "60fa.". An uppercase-only pattern silently swallows every
# amendment-inserted provision — which is a large share of the provisions that
# matter most in current practice (MACC Act s. 17A corporate liability,
# Employment Act ss. 60A-60P on hours of work). Captured numbers are upper-cased
# so citations render conventionally.
SECTION_RE = re.compile(r"^\s*(\d{1,4}[A-Za-z]{0,3})\.\s+(?=\S)")
# Older reprints (Contracts Act 1950, Specific Relief Act 1950) set the section
# number on a line of its own, with the provision starting on the next line.
SECTION_ALONE_RE = re.compile(r"^\s*(\d{1,4}[A-Za-z]{0,3})\.\s*$")

# "1st.", "2nd.", "3rd.", "4th." are ordinals in prose, not section numbers.
_ORDINAL_SUFFIXES = {"ST", "ND", "RD", "TH"}


def _normalise_section_no(raw: str) -> str | None:
    """'60fa' -> '60FA'. Returns None for things that only look like sections."""
    num = raw.upper()
    suffix = num.lstrip("0123456789")
    if suffix in _ORDINAL_SUFFIXES:
        return None
    return num

# The letter suffix on a roman-numbered divider may be lower case: the Penal
# Code sets "Chapter Va" (chapter V-A, criminal conspiracy), not "Chapter VA".
# Requiring upper case left that line unrecognised as a divider, so "Chapter Va
# CRIMINAL CONSPIRACY" was absorbed into s. 120A's marginal note.
PART_RE = re.compile(r"^\s*(PART|Part)\s+([IVXLCDM]+[A-Za-z]?|\d+[A-Za-z]?)\s*$")
CHAPTER_RE = re.compile(r"^\s*(CHAPTER|Chapter)\s+([IVXLCDM]+[A-Za-z]?|\d+[A-Za-z]?)\s*$")
DIVISION_RE = re.compile(
    r"^\s*(DIVISION|Division|SUBDIVISION|Subdivision)\s+"
    r"([IVXLCDM]+[A-Za-z]?|\d+[A-Za-z]?)\s*$"
)
SCHEDULE_RE = re.compile(
    r"^\s*((FIRST|SECOND|THIRD|FOURTH|FIFTH|SIXTH|SEVENTH|EIGHTH|NINTH|TENTH|"
    r"ELEVENTH|TWELFTH|THIRTEENTH|FOURTEENTH|FIFTEENTH)\s+)?SCHEDULES?\s*$",
    re.I,
)

# Provisions that define terms. Worth flagging: a query about what a word means
# should land on the interpretation section, not on a section that merely uses it.
DEFINITION_HEADING_RE = re.compile(r"\b(interpretation|definitions?)\b", re.I)

STRUCTURAL_RES = (PART_RE, CHAPTER_RE, DIVISION_RE, SCHEDULE_RE)

# Marginal notes rarely exceed three printed lines.
MAX_HEADING_LINES = 3

_ENACTING_NOISE = re.compile(
    r"^\s*(ENACTED by|BE IT ENACTED|LAWS OF MALAYSIA|REPRINT|PUBLISHED BY"
    r"|An Act |Act\s+[A-Z]?\d+\s*$|\[.*\]\s*$)",
    re.I,
)


def _is_structural(line: str) -> bool:
    return any(r.match(line) for r in STRUCTURAL_RES)


def _plausible_heading(line: str) -> bool:
    """Is this line a marginal note rather than a fragment of statutory prose?

    Marginal notes are short, don't terminate like a sentence, and don't open
    with the connectives that continue a provision.
    """
    s = line.strip()
    if not (3 <= len(s) <= 160):
        return False
    if _is_structural(s) or _ENACTING_NOISE.match(s):
        return False
    if s.endswith((".", ";", ":", ",")) and not s.endswith(("etc.", "Bhd.")):
        return False
    if s.startswith(("(", "“", '"')):
        return False
    # A heading is title-ish text, not a numbered continuation.
    if re.match(r"^\s*\(?[a-z0-9]{1,4}\)", s):
        return False
    return True


def _join_heading(candidates: list[str]) -> str | None:
    """Assemble a marginal note from the candidate lines above a section number.

    Some group titles are centred above the marginal note with no divider line
    to announce them, and in extracted plain text they are indistinguishable
    from a note that has wrapped — the Penal Code prints "Theft" as a group
    title directly above s. 378, whose note is also "Theft". Where the group
    title and the note coincide, the repeat is dropped; where they differ
    ("Offences Affecting Life" above "Culpable homicide") both are kept, since
    telling them apart needs the font and position information that plain-text
    extraction has already thrown away.
    """
    lines = candidates[-MAX_HEADING_LINES:]
    out: list[str] = []
    for line in lines:
        if not any(line.casefold() == prior.casefold() for prior in out):
            out.append(line)
    return " ".join(out) or None


def parse_sections(
    body_pages: list[tuple[int, str]],
    act_no: str,
    act_title: str,
) -> list[SectionUnit]:
    """Walk the body line by line, emitting one SectionUnit per section."""
    part = part_title = chapter = None
    in_schedule = False

    units: list[SectionUnit] = []
    cur: dict | None = None
    buf: list[str] = []
    # Marginal notes wrap across lines ("Punishment of offences committed
    # beyond, but which by law / may be tried within Malaysia"), so candidate
    # heading lines accumulate and are cleared by any line that ends like
    # statutory prose.
    pending_heading: list[str] = []
    expect_title: str | None = None

    def flush(end_page: int) -> None:
        """Close the current section.

        Marginal notes sit *above* the section number, so by the time one is
        recognised it has already been appended to the previous section's body.
        Left there, every section ends with the next section's heading — s. 131
        of the Companies Act closes with "Distribution only if company is
        solvent", which belongs to s. 132. That text then rides into the
        embedding, the BM25 statistics and the extracts the model is shown.
        The lines held in `pending_heading` are exactly the ones to give back.
        """
        nonlocal cur, buf
        if cur is None:
            return
        lines = list(buf)
        for candidate in reversed(pending_heading):
            while lines and not lines[-1].strip():
                lines.pop()
            if lines and lines[-1].strip() == candidate:
                lines.pop()
            else:
                break
        text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
        if text:
            cur["text"] = text
            cur["page_end"] = end_page
            units.append(SectionUnit(**cur))
        cur, buf = None, []

    for page_no, page_text in body_pages:
        for raw_line in page_text.splitlines():
            line = raw_line.rstrip()
            stripped = line.strip()

            if not stripped:
                if cur is not None:
                    buf.append("")
                continue

            # --- structural dividers ---
            if m := PART_RE.match(stripped):
                flush(page_no)
                part = f"{m.group(1).upper()} {m.group(2)}"
                part_title, chapter = None, None
                expect_title = "part"
                pending_heading = []
                continue
            if m := CHAPTER_RE.match(stripped):
                flush(page_no)
                chapter = f"Chapter {m.group(2)}"
                expect_title = "chapter"
                pending_heading = []
                continue
            if m := DIVISION_RE.match(stripped):
                flush(page_no)
                chapter = f"{m.group(1).title()} {m.group(2)}"
                expect_title = "chapter"
                pending_heading = []
                continue
            if SCHEDULE_RE.match(stripped):
                flush(page_no)
                in_schedule = True
                part = stripped.upper()
                expect_title = "schedule"
                pending_heading = []
                continue

            # The line right after a divider is that divider's title
            # ("PART II" / "CORPORATE LIABILITY"). Consuming it keeps it from
            # being mistaken for the next section's marginal note.
            #
            # Sub-divider titles are set in title case, not capitals — the Penal
            # Code runs "Subdivision 6 / Dividends / Distribution out of profit"
            # and "Theft / Theft". Testing for upper case alone let those
            # through, and s. 378's marginal note came out as "Theft Theft".
            if expect_title:
                kind, expect_title = expect_title, None
                if len(stripped) < 120 and (
                    stripped.isupper() or _plausible_heading(stripped)
                ):
                    if kind == "part" and stripped.isupper():
                        part_title = stripped.title()
                    continue

            # --- section openings ---
            m = SECTION_RE.match(line) or SECTION_ALONE_RE.match(line)
            section_no = _normalise_section_no(m.group(1)) if m else None
            if section_no:
                flush(page_no)
                heading = _join_heading(pending_heading)
                # Schedule paragraphs are numbered from 1 and would otherwise
                # collide with the Act's own sections; give them their own
                # namespace so both survive.
                unit_id = (
                    f"Act {act_no}::{part or 'SCHEDULE'}::p.{section_no}"
                    if in_schedule
                    else f"Act {act_no}::s.{section_no}"
                )
                cur = {
                    "unit_id": unit_id,
                    "act_no": act_no,
                    "act_title": act_title,
                    "part": part,
                    "part_title": part_title,
                    "chapter": chapter,
                    "section_no": section_no,
                    "heading": heading,
                    "text": "",
                    "page_start": page_no,
                    "is_definition": bool(
                        heading and DEFINITION_HEADING_RE.search(heading)
                    ),
                    "is_schedule": in_schedule,
                }
                buf = [line.strip()]
                pending_heading = []
                continue

            # --- ordinary line ---
            if cur is not None:
                buf.append(stripped)
            # A short, title-like line is a candidate marginal note for the
            # section that may follow. Track it whether or not we're mid-section:
            # it also closes the previous one.
            if _plausible_heading(stripped):
                pending_heading.append(stripped)
            else:
                pending_heading = []

        if cur is not None:
            cur["page_end"] = page_no

    flush(body_pages[-1][0] if body_pages else 0)
    return _dedupe(units)


def _dedupe(units: list[SectionUnit]) -> list[SectionUnit]:
    """Keep the longest text per section number.

    Amending Acts and schedules can restate a section number; the substantive
    provision is essentially always the longer text.
    """
    best: dict[str, SectionUnit] = {}
    for u in units:
        prior = best.get(u.unit_id)
        if prior is None or len(u.text) > len(prior.text):
            best[u.unit_id] = u
    return sorted(
        best.values(),
        key=lambda u: (
            int(re.sub(r"\D", "", u.section_no or "0") or 0),
            u.section_no or "",
        ),
    )
