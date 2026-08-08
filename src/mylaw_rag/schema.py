"""Domain objects. These are deliberately legal-domain shaped, not generic 'Document'."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

ActStatus = Literal["updated", "revised", "repealed", "unknown"]


class ActRecord(BaseModel):
    """One Act as listed in the AGC catalogue."""

    act_no: str
    title: str
    status: ActStatus = "unknown"
    as_at: str | None = None  # 'in force as at' date, dd-mm-yyyy
    pdf_url_en: str | None = None
    pdf_url_bm: str | None = None
    detail_url: str | None = None

    @property
    def act_id(self) -> str:
        return f"Act {self.act_no}"

    @property
    def is_in_force(self) -> bool:
        return self.status != "repealed"


class SectionUnit(BaseModel):
    """A structural unit of a statute: the citable atom of Malaysian law.

    A citation like 'section 17(1)(a) of the Companies Act 2016' resolves to
    exactly one of these. Chunking below section level without carrying this
    anchor is the single biggest source of uncitable answers in legal RAG.
    """

    unit_id: str  # e.g. "Act 125::s.17"
    act_no: str
    act_title: str
    part: str | None = None  # "PART II"
    part_title: str | None = None
    chapter: str | None = None
    section_no: str | None = None  # "17", "17A", "3B"
    heading: str | None = None  # marginal note, e.g. "Duty of directors"
    text: str
    page_start: int | None = None
    page_end: int | None = None
    is_definition: bool = False  # interpretation/definition provisions
    is_schedule: bool = False


class Chunk(BaseModel):
    """An embeddable slice of a SectionUnit that never loses its citation."""

    chunk_id: str
    unit_id: str
    act_no: str
    act_title: str
    status: ActStatus = "unknown"
    as_at: str | None = None
    part: str | None = None
    section_no: str | None = None
    heading: str | None = None
    text: str
    seq: int = 0  # index within the parent section
    n_chunks_in_unit: int = 1
    is_definition: bool = False
    is_schedule: bool = False

    @property
    def citation(self) -> str:
        bits = [self.act_title.title()]
        if self.section_no:
            bits.insert(0, f"s. {self.section_no}")
        cite = ", ".join(bits) if len(bits) > 1 else bits[0]
        return f"{cite} [Act {self.act_no}]"

    def embed_text(self) -> str:
        """Context-enriched text for embedding.

        A bare chunk of statutory prose ("(2) He shall not be liable...") is
        nearly meaningless out of context. Prepending the structural path
        restores the signal the splitter would otherwise throw away.
        """
        header_bits = [f"{self.act_title} (Act {self.act_no})"]
        if self.part:
            header_bits.append(self.part)
        if self.section_no:
            header_bits.append(f"Section {self.section_no}")
        if self.heading:
            header_bits.append(self.heading)
        return " | ".join(header_bits) + "\n" + self.text


class Citation(BaseModel):
    """A directed cross-reference extracted from statutory text."""

    src_unit_id: str
    dst_act_no: str | None = None
    dst_section_no: str | None = None
    kind: Literal["cites", "defines", "amends", "repeals", "subject_to"] = "cites"
    surface: str = ""  # the literal text matched, for auditing


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float = 0.0
    dense_rank: int | None = None
    bm25_rank: int | None = None
    fused_score: float | None = None
    rerank_score: float | None = None
    authority: float = 0.0
    final_score: float = 0.0
    # Provenance: how did this candidate enter the result set?
    origin: list[str] = Field(default_factory=list)
