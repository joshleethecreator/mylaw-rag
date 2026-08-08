"""Retrieval metrics, scored at the level of sections rather than chunks.

Chunk-level scoring flatters the system: a long section split into five chunks
gives five chances to "hit" the same provision. What a user needs is the
provision, so results are collapsed to unique sections before scoring.
"""

from __future__ import annotations

import math

from ..schema import RetrievedChunk


def _ranked_units(results: list[RetrievedChunk]) -> list[str]:
    seen: list[str] = []
    for rc in results:
        if rc.chunk.unit_id not in seen:
            seen.append(rc.chunk.unit_id)
    return seen


def recall_at_k(results: list[RetrievedChunk], gold: list[str], k: int) -> float:
    if not gold:
        return float("nan")
    got = set(_ranked_units(results)[:k])
    return len(got & set(gold)) / len(gold)


def hit_at_k(results: list[RetrievedChunk], gold: list[str], k: int) -> float:
    if not gold:
        return float("nan")
    return 1.0 if set(_ranked_units(results)[:k]) & set(gold) else 0.0


def mrr(results: list[RetrievedChunk], gold: list[str]) -> float:
    """Reciprocal rank of the first correct section."""
    if not gold:
        return float("nan")
    for rank, unit in enumerate(_ranked_units(results), start=1):
        if unit in gold:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    results: list[RetrievedChunk], gold: list[str], supporting: list[str], k: int
) -> float:
    """Graded nDCG: a governing provision is worth more than a supporting one.

    Gain 3 for a gold section, 1 for a supporting one. The grading matters
    because graph expansion is designed to add supporting provisions, and a
    binary metric would score that as pure noise.
    """
    rel = {u: 3.0 for u in gold}
    rel.update({u: 1.0 for u in supporting if u not in rel})
    if not rel:
        return float("nan")

    units = _ranked_units(results)[:k]
    dcg = sum(rel.get(u, 0.0) / math.log2(i + 1) for i, u in enumerate(units, start=1))
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 1) for i, g in enumerate(ideal, start=1))
    return dcg / idcg if idcg else float("nan")


def supporting_recall(results: list[RetrievedChunk], supporting: list[str], k: int) -> float:
    """Share of qualifying/defining provisions surfaced.

    This is the metric graph expansion exists to move. Kept separate so its
    effect is legible instead of being averaged into a headline number.
    """
    if not supporting:
        return float("nan")
    got = set(_ranked_units(results)[:k])
    return len(got & set(supporting)) / len(supporting)
