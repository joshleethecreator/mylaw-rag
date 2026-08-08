"""Hybrid index: FAISS dense vectors + BM25 lexical, over the same chunk list.

Both halves are needed, for reasons specific to legal text:

  * Dense retrieval handles the paraphrase gap. A user asks "can my boss fire me
    for being pregnant"; the statute says "termination of service of a female
    employee during maternity leave". No lexical overlap at all.

  * BM25 handles what dense retrieval is worst at: exact identifiers. "section
    17A", "Act 613", "P.U. (A) 261/1971" are rare tokens whose whole meaning is
    their exact form. An embedding of "17A" sits right next to "17B".

Legal queries routinely contain both kinds of signal in one sentence, which is
why the fusion happens per query rather than by routing.
"""

from __future__ import annotations

import json
import pickle
import re
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from ..config import INDEX_DIR
from ..schema import Chunk
from . import embedder

FAISS_PATH = INDEX_DIR / "dense.faiss"
BM25_PATH = INDEX_DIR / "bm25.pkl"
CHUNKS_PATH = INDEX_DIR / "chunks.jsonl"
META_PATH = INDEX_DIR / "meta.json"

# Keep statutory identifiers intact as single tokens: "17a", "p.u.(a)", "613".
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\([a-z0-9]+\))?", re.I)


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def bm25_text(chunk: Chunk) -> str:
    """Lexical view of a chunk, with its citation handles spelled out.

    The section number appears in the metadata but not necessarily in the chunk
    body, so a query for "section 17A Companies Act" would have nothing to match
    lexically. Injecting the identifiers makes them searchable.
    """
    ids = [f"section {chunk.section_no}" if chunk.section_no else "", f"act {chunk.act_no}"]
    return " ".join([chunk.act_title, chunk.heading or "", *ids, chunk.text])


class HybridIndex:
    def __init__(self, chunks: list[Chunk], faiss_index, bm25: BM25Okapi, model_name: str):
        self.chunks = chunks
        self.faiss = faiss_index
        self.bm25 = bm25
        self.model_name = model_name
        self.by_id = {c.chunk_id: i for i, c in enumerate(chunks)}
        self.by_unit: dict[str, list[int]] = {}
        for i, c in enumerate(chunks):
            self.by_unit.setdefault(c.unit_id, []).append(i)

    # --- search ---
    def dense_search(self, query: str, k: int) -> list[tuple[int, float]]:
        vec = embedder.encode_queries([query])
        scores, idx = self.faiss.search(vec, min(k, len(self.chunks)))
        return [(int(i), float(s)) for i, s in zip(idx[0], scores[0]) if i >= 0]

    def bm25_search(self, query: str, k: int) -> list[tuple[int, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        if not len(scores):
            return []
        top = np.argsort(scores)[::-1][:k]
        return [(int(i), float(scores[i])) for i in top if scores[i] > 0]

    # --- persistence ---
    def save(self) -> None:
        faiss.write_index(self.faiss, str(FAISS_PATH))
        with BM25_PATH.open("wb") as fh:
            pickle.dump(self.bm25, fh)
        with CHUNKS_PATH.open("w", encoding="utf-8") as fh:
            for c in self.chunks:
                fh.write(json.dumps(c.model_dump(), ensure_ascii=False) + "\n")
        META_PATH.write_text(
            json.dumps(
                {
                    "model": self.model_name,
                    "n_chunks": len(self.chunks),
                    "dim": self.faiss.d,
                },
                indent=2,
            )
        )

    @classmethod
    def load(cls, index_dir: Path = INDEX_DIR) -> "HybridIndex":
        if not FAISS_PATH.exists():
            raise FileNotFoundError(
                f"No index in {index_dir}. Run `mylaw index` first."
            )
        meta = json.loads(META_PATH.read_text())
        with CHUNKS_PATH.open(encoding="utf-8") as fh:
            chunks = [Chunk(**json.loads(l)) for l in fh if l.strip()]
        with BM25_PATH.open("rb") as fh:
            bm25 = pickle.load(fh)
        return cls(chunks, faiss.read_index(str(FAISS_PATH)), bm25, meta["model"])


def build(chunks: list[Chunk]) -> HybridIndex:
    from ..config import settings

    vectors = embedder.encode_passages([c.embed_text() for c in chunks])
    # Vectors are L2-normalised, so inner product == cosine similarity.
    # Flat is exact; at ~10k chunks there is no reason to trade recall for speed.
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    bm25 = BM25Okapi([tokenize(bm25_text(c)) for c in chunks])
    return HybridIndex(chunks, index, bm25, settings.embedding_model)
