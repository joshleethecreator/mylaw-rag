"""Reciprocal Rank Fusion of the dense and lexical result lists.

RRF combines rankings rather than scores:

    score(d) = sum over systems of  1 / (k + rank(d))

That matters here because the two systems produce incomparable numbers — FAISS
inner product on normalised vectors lives in [-1, 1], BM25 is unbounded and its
scale shifts with corpus statistics and query length. Normalising them onto a
shared scale requires per-query calibration that is fragile in practice; ranks
need none.

k (default 60) damps the top of each list: without it, the #1 hit of a single
system would beat anything the other system ranks 2nd or worse, and the fusion
would degenerate into whichever system is more confident.
"""

from __future__ import annotations

from ..config import settings
from ..schema import Chunk, RetrievedChunk


def reciprocal_rank_fusion(
    ranked_lists: dict[str, list[tuple[int, float]]],
    chunks: list[Chunk],
    k: int | None = None,
    top_n: int | None = None,
    max_per_unit: int = 2,
) -> list[RetrievedChunk]:
    k = k if k is not None else settings.rrf_k
    top_n = top_n or settings.fusion_k

    fused: dict[int, float] = {}
    origins: dict[int, list[str]] = {}
    ranks: dict[int, dict[str, int]] = {}

    for system, results in ranked_lists.items():
        for rank, (idx, _score) in enumerate(results, start=1):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank)
            origins.setdefault(idx, []).append(system)
            ranks.setdefault(idx, {})[system] = rank

    order = sorted(fused, key=lambda i: -fused[i])
    # Cap how many chunks of one section can occupy the candidate list. Long
    # sections split into many chunks that are all similar to the same query, so
    # without this a single interpretation section fills the entire slate and
    # crowds out every other provision — including the right one.
    per_unit: dict[str, int] = {}
    picked: list[int] = []
    for i in order:
        unit = chunks[i].unit_id
        if per_unit.get(unit, 0) >= max_per_unit:
            continue
        per_unit[unit] = per_unit.get(unit, 0) + 1
        picked.append(i)
        if len(picked) >= top_n:
            break

    return [
        RetrievedChunk(
            chunk=chunks[i],
            fused_score=fused[i],
            score=fused[i],
            dense_rank=ranks[i].get("dense"),
            bm25_rank=ranks[i].get("bm25"),
            origin=origins[i],
        )
        for i in picked
    ]


def collapse_by_unit(results: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """Keep the best-scoring chunk per section.

    Applied after reranking, so the final slate is a list of distinct
    provisions. Three chunks of s. 227 are one answer, not three.
    """
    best: dict[str, RetrievedChunk] = {}
    for rc in results:
        prior = best.get(rc.chunk.unit_id)
        if prior is None or rc.score > prior.score:
            best[rc.chunk.unit_id] = rc
    return sorted(best.values(), key=lambda rc: -rc.score)
