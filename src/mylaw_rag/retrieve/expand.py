"""Graph expansion: pull in provisions the hits depend on.

The failure this fixes is specific and common. A user asks about paying a
dividend. Similarity search finds, correctly:

    Companies Act 2016 [Act 777], s. 131 — "Subject to section 132, a company
    may only make a distribution to the shareholders out of profits of the
    company available if the company is solvent."

Answered from that alone, the rule arrives without the machinery that makes it
operable. Section 132 carries the board authorisation requirement and the
solvency test the directors must actually satisfy. Its text is about
authorisation and solvency, not dividends, so it is not similar to the query and
similarity search will not return it. The `subject_to` edge will.

The pattern generalises: a provision that opens "Subject to X" is not fully
stated by its own words, and X is frequently the semantic *opposite* of the
retrieved text (AMLA s. 11 "Prohibited disclosure" is subject to s. 12
"Permitted disclosure"). Opposites are exactly what embedding similarity is
worst at reaching.

So after reranking, the top hits are walked one hop along their outgoing
references and the targets are admitted as supporting context. They are marked
as graph-sourced and scored below the directly-retrieved hits — they are there
to complete the picture, not to answer the question.

Qualifying relations (`subject to`, `as defined in`) are followed first: those
are the edges that can change what the retrieved provision means.
"""

from __future__ import annotations

from ..config import settings
from ..graph.build import QUALIFYING_KINDS, Authority
from ..index.store import HybridIndex
from ..schema import RetrievedChunk


def _edge_priority(kinds: set[str]) -> int:
    return 0 if kinds & QUALIFYING_KINDS else 1


def expand(
    seeds: list[RetrievedChunk],
    graph,
    index: HybridIndex,
    authority: Authority,
    hops: int | None = None,
    per_node: int | None = None,
    seed_depth: int | None = None,
) -> list[RetrievedChunk]:
    """Add 1-hop neighbours of the retrieved hits as supporting context.

    `seed_depth` defaults to every hit, not a fixed top slice. An earlier
    version walked only the top 3, which made the stage's contribution hostage
    to a ranking it does not control: when reranking moved a provision out of
    the top 3, the qualifying section reachable from it was never fetched at
    all. Measured over the gold set, expanding from all 8 hits lifts Support@10
    from 0.571 to 0.607 and leaves Hit@1 unchanged — expansion only ever appends
    below the direct hits, so widening it cannot displace an answer. Raising
    `per_node` from 3 to 5 changed nothing, so the limit was the seeds.
    """
    hops = hops if hops is not None else settings.graph_expansion_hops
    per_node = per_node if per_node is not None else settings.graph_expansion_per_node
    seed_depth = seed_depth if seed_depth is not None else len(seeds)
    if hops <= 0 or graph is None or not seeds:
        return seeds

    present_units = {rc.chunk.unit_id for rc in seeds}
    additions: list[RetrievedChunk] = []

    frontier = [(rc, rc.chunk.unit_id) for rc in seeds[:seed_depth]]
    for _hop in range(hops):
        next_frontier = []
        for parent, unit_id in frontier:
            if unit_id not in graph:
                continue

            neighbours = []
            for _src, dst, data in graph.out_edges(unit_id, data=True):
                # Act-level nodes are references to whole instruments, often
                # outside the corpus; there is no text to retrieve for them.
                if graph.nodes.get(dst, {}).get("kind") != "section":
                    continue
                if dst in present_units:
                    continue
                neighbours.append(
                    (_edge_priority(data.get("kinds", set())), -data.get("weight", 1.0), dst, data)
                )
            neighbours.sort()

            for _p, _w, dst, data in neighbours[:per_node]:
                chunk_idxs = index.by_unit.get(dst)
                if not chunk_idxs:
                    continue
                # Take the first chunk of the target section: for a section
                # split across chunks, the opening carries the operative rule.
                chunk = index.chunks[chunk_idxs[0]]
                kinds = ",".join(sorted(data.get("kinds", {"cites"})))
                rc = RetrievedChunk(
                    chunk=chunk,
                    # Deliberately below any reranked hit: supporting context
                    # should never displace a direct answer.
                    score=(parent.score or 0.0) - 1.0,
                    rerank_score=None,
                    authority=authority.prior(dst),
                    origin=[f"graph:{kinds}<-{parent.chunk.unit_id}"],
                )
                additions.append(rc)
                present_units.add(dst)
                next_frontier.append((rc, dst))
        frontier = next_frontier

    return seeds + additions


def apply_authority_prior(
    results: list[RetrievedChunk], authority: Authority, weight: float | None = None
) -> list[RetrievedChunk]:
    """Blend the static graph prior into the query-time relevance score.

    Relevance scores are min-max normalised within the result set first, because
    cross-encoder logits are unbounded and would otherwise swamp — or be swamped
    by — the [0, 1] authority term depending on the query.
    """
    weight = weight if weight is not None else settings.authority_weight
    if not results:
        return results

    scores = [rc.score for rc in results]
    lo, hi = min(scores), max(scores)
    span = hi - lo

    for rc in results:
        rc.authority = authority.prior(rc.chunk.unit_id)
        norm = (rc.score - lo) / span if span > 1e-9 else 1.0
        rc.final_score = (1 - weight) * norm + weight * rc.authority

    return sorted(results, key=lambda rc: -rc.final_score)
