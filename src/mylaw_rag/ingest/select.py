"""Pick a working corpus out of the ~900-Act catalogue.

Act numbers are unreliable to hardcode: Acts get revised and renumbered (the
National Land Code moved from Act 56 to Act 828; the Trade Marks Act 1976 was
replaced by the Trademarks Act 2019, Act 815). So the seed list is expressed as
title keywords and resolved against the live catalogue instead.

The selection is deliberately clustered around a few legal domains rather than
spread evenly. A citation graph only becomes interesting when statutes actually
reference each other, and statutes cross-reference within their domain
(company law <-> securities <-> AML; employment <-> industrial relations <->
EPF/SOCSO). A random 40-Act sample produces a graph of disconnected islands.
"""

from __future__ import annotations

import re

from ..schema import ActRecord
from .titles import english_title, is_principal_form

# domain -> list of distinctive title fragments (lowercase, matched as substrings)
SEED_DOMAINS: dict[str, list[str]] = {
    "criminal": [
        "penal code",
        "criminal procedure code",
        "evidence act",
        "dangerous drugs act 1952",
        "sexual offences against children",
        "anti-trafficking in persons",
    ],
    "corporate_finance": [
        "companies act 2016",
        "capital markets and services",
        "financial services act 2013",
        "islamic financial services",
        "central bank of malaysia",
        "limited liability partnerships",
        "partnership act",
    ],
    "anti_corruption_aml": [
        "anti-money laundering",
        "malaysian anti-corruption commission",
        "whistleblower protection",
    ],
    "employment": [
        "employment act 1955",
        "industrial relations act",
        "trade unions act",
        "employees provident fund",
        "employees' social security",
        "occupational safety and health",
        "minimum retirement age",
    ],
    "contract_commercial": [
        "contracts act 1950",
        "sale of goods act",
        "consumer protection act",
        "competition act 2010",
        "hire-purchase act",
        "specific relief act",
    ],
    "digital_ip": [
        "personal data protection",
        "computer crimes act",
        "communications and multimedia act 1998",
        "digital signature act",
        "electronic commerce act",
        "copyright act 1987",
        "patents act 1983",
        "trademarks act 2019",
        "cyber security act",
    ],
    "land_environment": [
        "national land code",
        "strata management",
        "strata titles",
        "environmental quality act",
        "town and country planning",
        "street, drainage and building",
    ],
    "public_admin": [
        "interpretation acts 1948 and 1967",
        "courts of judicature",
        "subordinate courts act",
        "limitation act 1953",
        "government proceedings act",
        "prevention and control of infectious diseases",
        "road transport act 1987",
        "income tax act 1967",
        "legal profession act",
    ],
}


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def select_curated(
    catalogue: list[ActRecord],
    limit: int | None = 40,
    require_pdf: bool = True,
) -> list[ActRecord]:
    """Resolve the seed keywords against the catalogue.

    Returns at most `limit` Acts, round-robin across domains so no single domain
    crowds out the others when the seed list overshoots the limit.
    """
    pool = [r for r in catalogue if not require_pdf or r.pdf_url_en]
    by_domain: dict[str, list[ActRecord]] = {}
    claimed: set[str] = set()

    for domain, seeds in SEED_DOMAINS.items():
        hits: list[ActRecord] = []
        for seed in seeds:
            matches = [r for r in pool if seed in _norm(english_title(r.title, r.pdf_url_en))]
            # Rank candidates the way a lawyer would: in-force before repealed,
            # the unqualified principal Act before parenthetically narrowed
            # variants ("... (Penang and Malacca Titles)"), then shortest title.
            matches.sort(
                key=lambda r: (
                    r.status == "repealed",
                    not is_principal_form(english_title(r.title, r.pdf_url_en)),
                    len(english_title(r.title, r.pdf_url_en)),
                    int(re.sub(r"\D", "", r.act_no) or 10**6),
                )
            )
            for m in matches:
                if m.act_no not in claimed:
                    hits.append(m)
                    claimed.add(m.act_no)
                    break
        by_domain[domain] = hits

    ordered: list[ActRecord] = []
    depth = 0
    while any(len(v) > depth for v in by_domain.values()):
        for domain in SEED_DOMAINS:
            bucket = by_domain[domain]
            if len(bucket) > depth:
                ordered.append(bucket[depth])
        depth += 1

    return ordered[:limit] if limit else ordered


def report_misses(catalogue: list[ActRecord]) -> list[str]:
    """Seeds that match nothing in the catalogue — usually renamed statutes."""
    titles = [_norm(english_title(r.title, r.pdf_url_en)) for r in catalogue]
    return [
        seed
        for seeds in SEED_DOMAINS.values()
        for seed in seeds
        if not any(seed in t for t in titles)
    ]
