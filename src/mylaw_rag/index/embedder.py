"""Sentence-transformer embeddings with asymmetric query/passage prefixes.

E5-family models are trained with "query: " / "passage: " prefixes and lose
several points of retrieval quality when they are omitted — a common and silent
mistake, because the pipeline still runs and still returns plausible results.
"""

from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

from ..config import settings

_model: SentenceTransformer | None = None


def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(settings.embedding_model, device="cpu")
    return _model


def _uses_e5_prefixes() -> bool:
    return "e5" in settings.embedding_model.lower()


def encode_passages(texts: list[str], show_progress: bool = True) -> np.ndarray:
    prefix = settings.embedding_passage_prefix if _uses_e5_prefixes() else ""
    return get_model().encode(
        [prefix + t for t in texts],
        batch_size=settings.embedding_batch_size,
        show_progress_bar=show_progress,
        normalize_embeddings=True,  # cosine similarity via inner product
        convert_to_numpy=True,
    ).astype("float32")


def encode_queries(texts: list[str]) -> np.ndarray:
    prefix = settings.embedding_query_prefix if _uses_e5_prefixes() else ""
    return get_model().encode(
        [prefix + t for t in texts],
        batch_size=settings.embedding_batch_size,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype("float32")


def dimension() -> int:
    return int(get_model().get_sentence_embedding_dimension())
