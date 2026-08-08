"""PDFs -> sections.jsonl + chunks.jsonl."""

from __future__ import annotations

import json
from pathlib import Path

from rich.console import Console
from rich.table import Table

from ..config import PROCESSED_DIR
from ..ingest.download import pdf_path
from ..schema import ActRecord, Chunk, SectionUnit
from .chunker import chunk_sections
from .extract import extract
from .structure import parse_sections

console = Console()

SECTIONS_PATH = PROCESSED_DIR / "sections.jsonl"
CHUNKS_PATH = PROCESSED_DIR / "chunks.jsonl"


def build(records: list[ActRecord], verbose: bool = True) -> tuple[list[SectionUnit], list[Chunk]]:
    all_units: list[SectionUnit] = []
    all_chunks: list[Chunk] = []
    rows: list[tuple[str, str, int, int, int]] = []

    for rec in records:
        path = pdf_path(rec, "en")
        if not path.exists():
            console.print(f"[yellow]missing PDF for {rec.act_id}, skipping[/yellow]")
            continue

        parsed = extract(path)
        units = parse_sections(parsed.body_pages, rec.act_no, rec.title)
        chunks = chunk_sections(units, status=rec.status, as_at=rec.as_at)

        all_units.extend(units)
        all_chunks.extend(chunks)
        rows.append((rec.act_id, rec.title, parsed.n_pages_raw, len(units), len(chunks)))

    if verbose:
        table = Table(title="Parsed corpus", show_lines=False)
        table.add_column("Act", style="cyan")
        table.add_column("Title", style="white", max_width=42)
        table.add_column("Pages", justify="right")
        table.add_column("Sections", justify="right", style="green")
        table.add_column("Chunks", justify="right", style="magenta")
        for act_id, title, pages, n_u, n_c in rows:
            table.add_row(act_id, title.title(), str(pages), str(n_u), str(n_c))
        console.print(table)
        console.print(
            f"[bold]Total:[/bold] {len(all_units)} sections, {len(all_chunks)} chunks "
            f"across {len(rows)} Acts"
        )

    return all_units, all_chunks


def save(units: list[SectionUnit], chunks: list[Chunk]) -> None:
    with SECTIONS_PATH.open("w", encoding="utf-8") as fh:
        for u in units:
            fh.write(json.dumps(u.model_dump(), ensure_ascii=False) + "\n")
    with CHUNKS_PATH.open("w", encoding="utf-8") as fh:
        for c in chunks:
            fh.write(json.dumps(c.model_dump(), ensure_ascii=False) + "\n")


def load_sections(path: Path | None = None) -> list[SectionUnit]:
    path = path or SECTIONS_PATH
    with path.open(encoding="utf-8") as fh:
        return [SectionUnit(**json.loads(l)) for l in fh if l.strip()]


def load_chunks(path: Path | None = None) -> list[Chunk]:
    path = path or CHUNKS_PATH
    if not path.exists():
        raise FileNotFoundError(f"No chunks at {path}. Run `mylaw parse` first.")
    with path.open(encoding="utf-8") as fh:
        return [Chunk(**json.loads(l)) for l in fh if l.strip()]
