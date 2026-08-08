"""Central configuration. Everything is overridable by environment variable."""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.getenv("MYLAW_DATA", ROOT / "data"))

CATALOGUE_DIR = DATA / "catalogue"
RAW_PDF_DIR = DATA / "raw"
PROCESSED_DIR = DATA / "processed"
INDEX_DIR = DATA / "indexes"

for _d in (CATALOGUE_DIR, RAW_PDF_DIR, PROCESSED_DIR, INDEX_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --- Source ------------------------------------------------------------------
AGC_BASE = "https://lom.agc.gov.my"
# DataTables server-side endpoints backing each listing page on the AGC portal.
AGC_ENDPOINTS = {
    "updated": "json-updated-2024.php",
    "revised": "json-revised-2024.php",
    "repealed": "json-repealed-2024.php",
}
USER_AGENT = (
    "mylaw-rag/0.1 (research prototype; contact: local user) "
    "python-requests"
)
REQUEST_DELAY_S = float(os.getenv("MYLAW_REQUEST_DELAY", "0.8"))


class Settings(BaseModel):
    # --- Models ---
    # Multilingual: Malaysian statutes ship in English (BI) and Malay (BM), and
    # even the English texts are full of Malay terms of art (e.g. "Yang di-Pertuan
    # Agong", "Ketua Pengarah"). A monolingual English encoder degrades on those.
    # e5-base over e5-small: measured on a held-out probe set, base lifted
    # hit@10 from 0.88 to 1.00 and pulled the worst-case probe (AMLA tipping-off)
    # from rank 76 to rank 7. It is ~3x slower to index, but query-time cost is a
    # single encode, so the penalty is one-time.
    embedding_model: str = os.getenv(
        "MYLAW_EMBED_MODEL", "intfloat/multilingual-e5-base"
    )
    embedding_query_prefix: str = "query: "
    embedding_passage_prefix: str = "passage: "
    embedding_batch_size: int = int(os.getenv("MYLAW_EMBED_BATCH", "32"))

    # Cross-encoder reranker. XLM-R based, so it also handles EN+BM.
    reranker_model: str = os.getenv("MYLAW_RERANK_MODEL", "BAAI/bge-reranker-base")
    reranker_batch_size: int = int(os.getenv("MYLAW_RERANK_BATCH", "16"))

    # --- Chunking ---
    # Sections are the atomic citable unit of a statute. We only sub-split a
    # section when it is genuinely too long for the encoder's context.
    max_chunk_chars: int = 1800
    chunk_overlap_chars: int = 200
    min_chunk_chars: int = 60

    # --- Retrieval ---
    dense_k: int = 40
    bm25_k: int = 40
    rrf_k: int = 60  # RRF damping constant
    fusion_k: int = 40  # candidates handed to the reranker
    graph_expansion_hops: int = 1
    graph_expansion_per_node: int = 3
    final_k: int = 8

    # Weight of the static graph-authority prior when blending with the
    # reranker's relevance score. 0 = pure relevance, 1 = pure authority.
    authority_weight: float = 0.15

    # --- Generation ---
    # DeepSeek is the default provider. Its API is OpenAI-compatible, so the
    # openai SDK is used against a different base URL rather than a second
    # client library.
    #
    # Resolution order for credentials:
    #   1. DEEPSEEK_API_KEY  -> api.deepseek.com  (the intended path)
    #   2. OPENAI_API_KEY (+ optional OPENAI_BASE_URL) -> anything else
    #      OpenAI-compatible: OpenAI itself, OpenRouter, Groq, a local Ollama.
    llm_model: str = os.getenv("MYLAW_LLM_MODEL", "deepseek-chat")
    llm_temperature: float = 0.0

    @property
    def llm_api_key(self) -> str | None:
        return os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")

    @property
    def llm_base_url(self) -> str | None:
        if os.getenv("DEEPSEEK_API_KEY"):
            return os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
        return os.getenv("OPENAI_BASE_URL")

    @property
    def llm_provider(self) -> str:
        return "deepseek" if os.getenv("DEEPSEEK_API_KEY") else "openai-compatible"


settings = Settings()
