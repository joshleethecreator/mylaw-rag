"""Cross-encoder reranking.

The bi-encoder that built the index embeds the query and the passage
independently, so it can only ever compare two summaries of meaning. It cannot
represent an interaction between them. That is what makes it fast enough to
index 9,000 chunks, and also what makes it blunt: it reliably confuses
provisions that share vocabulary but differ in operation — an offence and its
defence, a duty and its exemption, a power and the limit on that power. In
statute text those pairs are everywhere and are near-identical in embedding
space.

A cross-encoder reads query and passage together in one forward pass and scores
the pair. It is far more accurate and far too slow to run over the corpus, so it
runs over the ~40 candidates that fusion already narrowed to. This
retrieve-then-rerank split is why the earlier stages tune for recall and this
one for precision.
"""

from __future__ import annotations

from ..config import settings
from ..schema import RetrievedChunk

_model = None


def get_reranker():
    global _model
    if _model is None:
        from sentence_transformers import CrossEncoder

        _model = CrossEncoder(settings.reranker_model, device="cpu", max_length=512)
    return _model


def rerank(
    query: str, candidates: list[RetrievedChunk], top_n: int | None = None
) -> list[RetrievedChunk]:
    if not candidates:
        return []

    model = get_reranker()
    # Rerank the same enriched text that was embedded, so the cross-encoder sees
    # the Act title, Part and marginal note rather than a bare fragment.
    pairs = [(query, rc.chunk.embed_text()) for rc in candidates]
    scores = model.predict(
        pairs, batch_size=settings.reranker_batch_size, show_progress_bar=False
    )

    for rc, score in zip(candidates, scores):
        rc.rerank_score = float(score)
        rc.score = float(score)

    ranked = sorted(candidates, key=lambda rc: -(rc.rerank_score or 0.0))
    return ranked[: top_n or len(ranked)]
