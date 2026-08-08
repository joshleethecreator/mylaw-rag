"""Split the AGC's bilingual title strings into English and Malay.

The portal concatenates both language titles into one field, in either order,
sometimes with leading asterisks marking recently-updated texts:

    "PENAL CODE KANUN KESEKSAAN"
    "*AKTA SYARIKAT 2016 *COMPANIES ACT 2016"
    "AKTA PERLINDUNGAN DATA PERIBADI 2010 PERSONAL DATA PROTECTION ACT 2010"

There is no delimiter, so the split is done on the language marker words that
open a Malaysian statute title: English titles start with the subject and end in
"ACT/CODE/ORDINANCE <year>", Malay titles open with "AKTA"/"KANUN"/"ORDINAN".
"""

from __future__ import annotations

import re

MALAY_OPENERS = ("AKTA", "KANUN", "ORDINAN", "PERINTAH", "ENAKMEN")
ENGLISH_TAIL = re.compile(r"\b(ACT|CODE|ORDINANCE|ENACTMENT)\b(\s+\d{4})?", re.I)


def _clean(s: str) -> str:
    s = s.replace("*", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s.strip(" -–—,")


def split_bilingual(raw: str) -> tuple[str, str | None]:
    """Return (english_title, malay_title). Falls back to the whole string."""
    text = _clean(raw)
    words = text.split()
    if not words:
        return text, None

    # Find where a Malay title starts. If it's at position 0 the Malay title
    # comes first and English follows; otherwise English comes first.
    malay_starts = [
        i for i, w in enumerate(words) if w.upper().strip(",.") in MALAY_OPENERS
    ]

    if not malay_starts:
        return text, None

    if malay_starts[0] == 0:
        # Malay first: English begins at the *next* boundary, which is the token
        # after the Malay title's trailing year.
        if len(malay_starts) > 1:
            cut = malay_starts[1]
            return _clean(" ".join(words[cut:])), _clean(" ".join(words[:cut]))
        year = [i for i, w in enumerate(words) if re.fullmatch(r"\d{4}", w)]
        if year:
            cut = year[0] + 1
            english = _clean(" ".join(words[cut:]))
            malay = _clean(" ".join(words[:cut]))
            return (english or malay), (malay if english else None)
        return text, None

    cut = malay_starts[0]
    english = _clean(" ".join(words[:cut]))
    malay = _clean(" ".join(words[cut:]))
    return (english or text), (malay or None)


_FILENAME_RE = re.compile(r"/(?:Act|Akta)\s*[\dA-Z]+\s*-\s*(.+?)\.pdf$", re.I)


# Filenames are frequently internal working names rather than titles:
# "Act 777- Final Draft (1.8.2022).pdf", "ACT 709-REPRINT 2023.pdf",
# "Act 593 - Muktamad as at 4.7.23 (1.12.23) (2).pdf". Only a filename that
# actually looks like a statute title is usable.
_WORKING_NAME = re.compile(
    r"\b(draft|reprint|final|muktamad|online|version|as\s+at|copy|semakan|pindaan)\b",
    re.I,
)


def title_from_pdf_url(url: str | None) -> str | None:
    """Recover the title from the PDF filename, when the filename is a title.

    Some files are named 'Act 593 - CRIMINAL PROCEDURE CODE.pdf', which is a
    clean, already language-split title. Many others carry editorial working
    names instead, so the candidate is validated before it is trusted.
    """
    if not url:
        return None
    from urllib.parse import unquote

    m = _FILENAME_RE.search(unquote(url))
    if not m:
        return None
    candidate = _clean(m.group(1))
    if len(candidate) < 8 or _WORKING_NAME.search(candidate):
        return None
    if not ENGLISH_TAIL.search(candidate):
        return None
    return candidate


# A few titles resist both strategies: the Malay title leads, carries no year
# to split on, and the PDF filename is an editorial working name. Rather than
# over-fit the heuristics to a handful of cases, they are pinned by hand.
TITLE_OVERRIDES: dict[str, str] = {
    "KANUN TATACARA JENAYAH CRIMINAL PROCEDURE CODE": "CRIMINAL PROCEDURE CODE",
    "KANUN KESEKSAAN PENAL CODE": "PENAL CODE",
    "KANUN TANAH NEGARA NATIONAL LAND CODE": "NATIONAL LAND CODE",
}


def english_title(raw: str, pdf_url_en: str | None = None) -> str:
    """Best-effort English title.

    Prefers the bilingual-field split, which is a real title field, and falls
    back to the filename only when that split leaves Malay text behind (the
    'KANUN TATACARA JENAYAH CRIMINAL PROCEDURE CODE' case, where the Malay
    title opens the string and carries no year to split on).
    """
    english, _malay = split_bilingual(raw)
    if override := TITLE_OVERRIDES.get(_clean(raw).upper()):
        return override
    from_file = title_from_pdf_url(pdf_url_en)

    if from_file and _looks_bilingual(english):
        return from_file
    return english


def _looks_bilingual(title: str) -> bool:
    """Heuristic: an English title should not still open with a Malay word."""
    first = title.split()[0].upper() if title.split() else ""
    return first in MALAY_OPENERS


def is_principal_form(title: str) -> bool:
    """True when the title carries no narrowing qualifier.

    'NATIONAL LAND CODE' is the principal Act; 'NATIONAL LAND CODE (PENANG AND
    MALACCA TITLES) ACT 1963' is a separate, narrower statute. Parenthetical
    qualifiers are the reliable tell.
    """
    return "(" not in title
