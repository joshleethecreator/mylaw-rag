"""The retrieval pipeline, with every stage individually switchable.

    query
      │
      ├─ dense (FAISS, multilingual bi-encoder)   ─┐
      ├─ BM25 (statutory identifiers, rare terms) ─┤
      │                                            ├─ RRF fusion
      │                                            │
      ├─ cross-encoder rerank (precision)  ────────┘
      ├─ graph expansion (referenced provisions)
      └─ authority prior blend  ──> final ranking

The switches exist so the eval harness can ablate stages. A RAG system that
cannot show what each stage contributes is a system whose complexity is
unjustified — and reranking and graph expansion are both expensive enough to
need justification.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from ..config import settings
from ..graph.build import Authority
from ..index.store import HybridIndex
from ..schema import RetrievedChunk
from .expand import apply_authority_prior, expand
from .fusion import collapse_by_unit, reciprocal_rank_fusion
from .rerank import rerank


@dataclass
class RetrievalConfig:
    use_dense: bool = True
    use_bm25: bool = True
    use_rerank: bool = True
    use_graph: bool = True
    use_authority: bool = True
    dense_k: int = settings.dense_k
    bm25_k: int = settings.bm25_k
    fusion_k: int = settings.fusion_k
    final_k: int = settings.final_k
    authority_weight: float = settings.authority_weight
    exclude_repealed: bool = True

    @property
    def label(self) -> str:
        bits = []
        if self.use_dense:
            bits.append("dense")
        if self.use_bm25:
            bits.append("bm25")
        if self.use_rerank:
            bits.append("rerank")
        if self.use_graph:
            bits.append("graph")
        if self.use_authority:
            bits.append("auth")
        return "+".join(bits) or "none"


@dataclass
class RetrievalResult:
    query: str
    results: list[RetrievedChunk]
    timings_ms: dict[str, float] = field(default_factory=dict)
    config: RetrievalConfig = field(default_factory=RetrievalConfig)

    @property
    def answerable(self) -> bool:
        return bool(self.results)


class Retriever:
    def __init__(self, index: HybridIndex, graph=None, authority: Authority | None = None):
        self.index = index
        self.graph = graph
        self.authority = authority or Authority({}, {})

    def search(
        self, query: str, config: RetrievalConfig | None = None
    ) -> RetrievalResult:
        cfg = config or RetrievalConfig()
        timings: dict[str, float] = {}

        # --- stage 1: candidate generation ---
        ranked: dict[str, list[tuple[int, float]]] = {}
        if cfg.use_dense:
            t = time.perf_counter()
            ranked["dense"] = self.index.dense_search(query, cfg.dense_k)
            timings["dense"] = (time.perf_counter() - t) * 1000
        if cfg.use_bm25:
            t = time.perf_counter()
            ranked["bm25"] = self.index.bm25_search(query, cfg.bm25_k)
            timings["bm25"] = (time.perf_counter() - t) * 1000

        if not ranked:
            raise ValueError("At least one of use_dense / use_bm25 must be enabled.")

        # --- stage 2: fusion ---
        t = time.perf_counter()
        candidates = reciprocal_rank_fusion(
            ranked, self.index.chunks, top_n=cfg.fusion_k
        )
        timings["fusion"] = (time.perf_counter() - t) * 1000

        if cfg.exclude_repealed:
            candidates = [c for c in candidates if c.chunk.status != "repealed"]

        # --- stage 3: rerank ---
        if cfg.use_rerank and candidates:
            t = time.perf_counter()
            candidates = rerank(query, candidates)
            timings["rerank"] = (time.perf_counter() - t) * 1000

        # One entry per section: several chunks of the same provision are one
        # answer, not several.
        top = collapse_by_unit(candidates)[: cfg.final_k]

        # --- stage 4: graph expansion ---
        if cfg.use_graph and self.graph is not None:
            t = time.perf_counter()
            top = expand(top, self.graph, self.index, self.authority)
            timings["graph"] = (time.perf_counter() - t) * 1000

        # --- stage 5: authority blend ---
        t = time.perf_counter()
        weight = cfg.authority_weight if cfg.use_authority else 0.0
        top = apply_authority_prior(top, self.authority, weight)
        timings["authority"] = (time.perf_counter() - t) * 1000

        timings["total"] = sum(timings.values())
        return RetrievalResult(query=query, results=top, timings_ms=timings, config=cfg)


def load_retriever() -> Retriever:
    """Load index + graph from disk, tolerating a missing graph."""
    from ..graph import build as gb

    index = HybridIndex.load()
    try:
        graph, authority = gb.load()
    except FileNotFoundError:
        graph, authority = None, Authority({}, {})
    return Retriever(index, graph, authority)
