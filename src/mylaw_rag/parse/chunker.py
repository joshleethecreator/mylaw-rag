"""Split sections into embeddable chunks without severing them from their citation.

Ordinary RAG chunking slides a fixed window over the whole document. On statute
text that is actively harmful:

  * a window straddles the boundary between s. 216 and s. 217, so a retrieved
    passage cannot be attributed to either;
  * the marginal note — the best summary of the provision — lands in a
    different chunk from the operative words;
  * paragraph "(c) causes grievous hurt" is retrieved with no idea what "(c)"
    is a paragraph *of*.

Here the section is the unit. Most sections fit in one chunk and are never
split. Long ones (interpretation sections run to 18,000 characters) are split at
subsection boundaries, and every resulting chunk keeps the full structural path.
"""

from __future__ import annotations

import re

from langchain_text_splitters import RecursiveCharacterTextSplitter

from ..config import settings
from ..schema import Chunk, SectionUnit

# Separators in descending order of how safe they are to break on. Subsection
# and paragraph markers come before blank lines and sentences because they are
# the statute's own semantic joints.
STATUTORY_SEPARATORS = [
    "\n\n",
    "\n(1) ",
    "\n(2) ",
    "\n(3) ",
    r"\n(?=\(\d+[A-Z]?\)\s)",  # any "(n)" subsection at line start
    r"\n(?=\([a-z]{1,3}\)\s)",  # any "(a)" paragraph at line start
    ";\n",
    ".\n",
    "\n",
    ". ",
    " ",
]


def _splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.max_chunk_chars,
        chunk_overlap=settings.chunk_overlap_chars,
        separators=STATUTORY_SEPARATORS,
        is_separator_regex=True,
        keep_separator=True,
        length_function=len,
    )


def _lead_context(unit: SectionUnit) -> str:
    """Opening words of a section, repeated into its later chunks.

    Interpretation sections read 'In this Act, unless the context otherwise
    requires—' once, then list 200 definitions. A chunk containing definition
    #150 alone loses the fact that these are the Act's definitions at all.
    """
    head = unit.text[:180].strip()
    return re.sub(r"\s+", " ", head)


def chunk_section(unit: SectionUnit, status: str = "unknown", as_at: str | None = None) -> list[Chunk]:
    text = unit.text.strip()
    if len(text) < settings.min_chunk_chars:
        return []

    pieces = [text] if len(text) <= settings.max_chunk_chars else _splitter().split_text(text)
    pieces = [p.strip() for p in pieces if len(p.strip()) >= settings.min_chunk_chars]
    if not pieces:
        return []

    lead = _lead_context(unit) if len(pieces) > 1 else ""
    chunks: list[Chunk] = []
    for i, piece in enumerate(pieces):
        body = piece if i == 0 or not lead else f"[{lead} …]\n{piece}"
        chunks.append(
            Chunk(
                chunk_id=f"{unit.unit_id}#{i}",
                unit_id=unit.unit_id,
                act_no=unit.act_no,
                act_title=unit.act_title,
                status=status,  # type: ignore[arg-type]
                as_at=as_at,
                part=unit.part,
                section_no=unit.section_no,
                heading=unit.heading,
                text=body,
                seq=i,
                n_chunks_in_unit=len(pieces),
                is_definition=unit.is_definition,
                is_schedule=unit.is_schedule,
            )
        )
    return chunks


def chunk_sections(
    units: list[SectionUnit], status: str = "unknown", as_at: str | None = None
) -> list[Chunk]:
    out: list[Chunk] = []
    for unit in units:
        out.extend(chunk_section(unit, status, as_at))
    return out
