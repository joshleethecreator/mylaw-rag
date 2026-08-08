"""Harvest the Laws of Malaysia catalogue from the AGC portal.

The portal (lom.agc.gov.my) renders its listings with a server-side DataTables
grid: the HTML ships an empty <table> and the rows arrive from a POST endpoint
(`json-updated-2024.php` and friends). Scraping the rendered page yields nothing,
which is why this module talks to that endpoint directly.

Response shape per record:
    lgt_act_no      "884"
    lgt_log_type    "UPDATED"
    title           '<a href="act-detail.php?act=884&...">TITLE</a> <i>As At </i><i>26-06-2026</i>'
    doc2download    '<a href="../../../ilims/upload/.../Act 884 - TITLE.pdf">...'
"""

from __future__ import annotations

import html
import json
import re
import time
from pathlib import Path
from urllib.parse import urljoin

import requests
from rich.console import Console

from ..config import AGC_BASE, AGC_ENDPOINTS, CATALOGUE_DIR, REQUEST_DELAY_S, USER_AGENT
from ..schema import ActRecord
from .titles import english_title

console = Console()

PAGE_SIZE = 200

_HREF_RE = re.compile(r'href="([^"]+)"', re.I)
_TAG_RE = re.compile(r"<[^>]+>")
_ASAT_RE = re.compile(r"As At\s*</i>\s*<i>\s*([\d\-/]+)", re.I)


def _session() -> requests.Session:
    s = requests.Session()
    s.headers.update(
        {
            "User-Agent": USER_AGENT,
            "X-Requested-With": "XMLHttpRequest",
            "Referer": f"{AGC_BASE}/principal.php?type=updated",
            "Accept": "application/json, text/javascript, */*; q=0.01",
        }
    )
    s.cookies.set("language", "BI", domain="lom.agc.gov.my")
    return s


def _strip(fragment: str) -> str:
    return html.unescape(_TAG_RE.sub("", fragment)).strip()


def _pdf_urls(doc_cell: str) -> tuple[str | None, str | None]:
    """Pull the English and Malay PDF URLs out of the download-cell markup.

    Language is signalled by the icon filename (pdf-en-*.png / pdf-ms-*.png)
    rather than by link order, so we key off the icon and fall back to the
    'Act ' vs 'Akta ' filename convention.
    """
    en = bm = None
    for anchor in re.findall(r"<a\b[^>]*>.*?</a>", doc_cell, re.S | re.I):
        m = _HREF_RE.search(anchor)
        if not m:
            continue
        url = urljoin(f"{AGC_BASE}/", html.unescape(m.group(1)).lstrip("./"))
        lower = anchor.lower()
        if "pdf-en" in lower or "/act " in url.lower():
            en = en or url
        elif "pdf-ms" in lower or "/akta " in url.lower():
            bm = bm or url
    return en, bm


def _parse_record(rec: dict, status: str) -> ActRecord | None:
    act_no = str(rec.get("lgt_act_no") or "").strip()
    title_cell = rec.get("title") or ""
    if not act_no or not title_cell:
        return None

    title = _strip(re.sub(r"<i>.*?</i>", "", title_cell, flags=re.S))
    as_at_m = _ASAT_RE.search(title_cell)
    detail_m = _HREF_RE.search(title_cell)
    en, bm = _pdf_urls(rec.get("doc2download") or "")

    return ActRecord(
        act_no=act_no,
        # Store the English title only. The raw field concatenates both
        # languages with no delimiter, which pollutes both embeddings and
        # citations downstream.
        title=english_title(title, en),
        status=status,  # type: ignore[arg-type]
        as_at=as_at_m.group(1) if as_at_m else None,
        pdf_url_en=en,
        pdf_url_bm=bm,
        detail_url=urljoin(f"{AGC_BASE}/", detail_m.group(1)) if detail_m else None,
    )


def fetch_listing(status: str, max_records: int | None = None) -> list[ActRecord]:
    """Page through one AGC listing (updated / revised / repealed)."""
    endpoint = AGC_ENDPOINTS[status]
    url = f"{AGC_BASE}/{endpoint}"
    sess = _session()
    out: list[ActRecord] = []
    start, total = 0, None

    while True:
        payload = {
            "draw": str(start // PAGE_SIZE + 1),
            "start": str(start),
            "length": str(PAGE_SIZE),
            "language": "BI",
            "searchValue": "",
            "order[0][column]": "0",
            "order[0][dir]": "desc",
            "columns[0][data]": "lgt_act_no",
            "columns[1][data]": "title",
            "columns[2][data]": "doc2download",
        }
        resp = sess.post(url, data=payload, timeout=90)
        resp.raise_for_status()
        body = resp.json()

        if total is None:
            total = int(body.get("recordsTotal", 0))
            console.log(f"[{status}] catalogue reports {total} acts")

        records = body.get("records") or []
        if not records:
            break

        for rec in records:
            parsed = _parse_record(rec, status)
            if parsed:
                out.append(parsed)

        start += PAGE_SIZE
        if start >= total or (max_records and len(out) >= max_records):
            break
        time.sleep(REQUEST_DELAY_S)

    return out[:max_records] if max_records else out


def harvest(statuses: list[str] | None = None) -> list[ActRecord]:
    statuses = statuses or ["updated"]
    seen: dict[str, ActRecord] = {}
    for status in statuses:
        for rec in fetch_listing(status):
            # 'updated' is the authoritative in-force text; don't let a later
            # listing clobber it with a stale revised/repealed variant.
            if rec.act_no not in seen:
                seen[rec.act_no] = rec
    return sorted(seen.values(), key=lambda r: int(re.sub(r"\D", "", r.act_no) or 0))


def save(records: list[ActRecord], path: Path | None = None) -> Path:
    path = path or CATALOGUE_DIR / "catalogue.jsonl"
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec.model_dump(), ensure_ascii=False) + "\n")
    return path


def load(path: Path | None = None) -> list[ActRecord]:
    path = path or CATALOGUE_DIR / "catalogue.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"No catalogue at {path}. Run `mylaw harvest` first."
        )
    with path.open(encoding="utf-8") as fh:
        return [ActRecord(**json.loads(line)) for line in fh if line.strip()]
