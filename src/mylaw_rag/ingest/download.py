"""Fetch Act PDFs from the AGC portal, politely and idempotently."""

from __future__ import annotations

import time
from pathlib import Path

import requests
from rich.console import Console
from rich.progress import BarColumn, Progress, TextColumn, TimeRemainingColumn

from ..config import AGC_BASE, RAW_PDF_DIR, REQUEST_DELAY_S, USER_AGENT
from ..schema import ActRecord

console = Console()

MIN_PDF_BYTES = 2048


def pdf_path(rec: ActRecord, lang: str = "en") -> Path:
    return RAW_PDF_DIR / f"act_{rec.act_no}_{lang}.pdf"


def _download_one(sess: requests.Session, url: str, dest: Path) -> tuple[bool, str]:
    try:
        resp = sess.get(url, timeout=180, stream=True)
    except requests.RequestException as exc:
        return False, f"network error: {exc}"

    if resp.status_code != 200:
        return False, f"HTTP {resp.status_code}"

    tmp = dest.with_suffix(".part")
    size = 0
    with tmp.open("wb") as fh:
        for block in resp.iter_content(64 * 1024):
            fh.write(block)
            size += len(block)

    # The portal answers a missing file with an HTML error page and a 200, so
    # size and magic bytes both have to be checked before we trust the result.
    if size < MIN_PDF_BYTES:
        tmp.unlink(missing_ok=True)
        return False, f"suspiciously small ({size} bytes)"
    with tmp.open("rb") as fh:
        if fh.read(5) != b"%PDF-":
            tmp.unlink(missing_ok=True)
            return False, "not a PDF (portal returned an error page)"

    tmp.replace(dest)
    return True, f"{size / 1_048_576:.1f} MB"


def download_acts(
    records: list[ActRecord], lang: str = "en", force: bool = False
) -> dict[str, Path]:
    """Download one PDF per Act. Returns act_no -> local path for successes."""
    sess = requests.Session()
    sess.headers.update(
        {"User-Agent": USER_AGENT, "Referer": f"{AGC_BASE}/principal.php?type=updated"}
    )

    ok: dict[str, Path] = {}
    failures: list[tuple[str, str]] = []

    with Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeRemainingColumn(),
        console=console,
    ) as bar:
        task = bar.add_task("Downloading Acts", total=len(records))
        for rec in records:
            dest = pdf_path(rec, lang)
            url = rec.pdf_url_en if lang == "en" else rec.pdf_url_bm

            if dest.exists() and dest.stat().st_size > MIN_PDF_BYTES and not force:
                ok[rec.act_no] = dest
                bar.advance(task)
                continue
            if not url:
                failures.append((rec.act_id, f"no {lang.upper()} PDF listed"))
                bar.advance(task)
                continue

            bar.update(task, description=f"Act {rec.act_no}")
            success, detail = _download_one(sess, url, dest)
            if success:
                ok[rec.act_no] = dest
            else:
                failures.append((rec.act_id, detail))
            bar.advance(task)
            time.sleep(REQUEST_DELAY_S)

    console.print(f"[green]Downloaded/cached {len(ok)}/{len(records)} Acts[/green]")
    for act_id, why in failures:
        console.print(f"  [yellow]skip[/yellow] {act_id}: {why}")
    return ok
