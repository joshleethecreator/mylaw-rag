"""Local web UI for the Malaysian legislation RAG pipeline.

Models are loaded once at startup and held in memory: the cross-encoder alone
takes ~30s to load and ~8s per query, so per-request loading would make the UI
unusable.
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from pydantic import BaseModel

from ..config import settings

STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    from ..retrieve.pipeline import load_retriever
    from ..retrieve.rerank import get_reranker

    from .pdfview import SourceIndex

    print("loading index + citation graph …", flush=True)
    STATE["retriever"] = load_retriever()
    STATE["sources"] = SourceIndex()
    print("warming embedding + reranker models …", flush=True)
    get_reranker().predict([("warm up", "warm up")], show_progress_bar=False)
    STATE["retriever"].index.dense_search("warm up", 1)
    n = len(STATE["retriever"].index.chunks)
    g = STATE["retriever"].graph
    print(f"ready — {n} chunks, {g.number_of_edges()} citation edges", flush=True)
    yield
    STATE.clear()


app = FastAPI(title="mylaw-rag", lifespan=lifespan)


class Query(BaseModel):
    question: str
    k: int = 8
    use_graph: bool = True
    use_rerank: bool = True
    generate: bool = True


@app.get("/api/health")
def health() -> dict:
    r = STATE.get("retriever")
    return {
        "ready": r is not None,
        "chunks": len(r.index.chunks) if r else 0,
        "acts": len({c.act_no for c in r.index.chunks}) if r else 0,
        "edges": r.graph.number_of_edges() if r and r.graph else 0,
        "embedding_model": settings.embedding_model,
        "reranker_model": settings.reranker_model,
        "llm_model": settings.llm_model,
        "llm_configured": bool(settings.llm_api_key),
    }


@app.post("/api/ask")
def ask(q: Query) -> JSONResponse:
    from ..generate.answer import generate as gen_answer
    from ..retrieve.pipeline import RetrievalConfig

    retriever = STATE["retriever"]
    t0 = time.perf_counter()
    res = retriever.search(
        q.question,
        RetrievalConfig(final_k=q.k, use_graph=q.use_graph, use_rerank=q.use_rerank),
    )

    provisions = []
    for rc in res.results:
        c = rc.chunk
        via = [o for o in rc.origin if o.startswith("graph")]
        provisions.append(
            {
                "chunk_id": c.chunk_id,
                "unit_id": c.unit_id,
                "citation": c.citation,
                "act_no": c.act_no,
                "act_title": c.act_title.title(),
                "section_no": c.section_no,
                "heading": c.heading,
                "part": c.part,
                "text": c.text,
                "as_at": c.as_at,
                "score": round(rc.final_score, 3),
                "authority": round(rc.authority, 3),
                "via_graph": bool(via),
                "graph_reason": via[0] if via else None,
                "origin": rc.origin,
            }
        )

    payload = {
        "question": q.question,
        "provisions": provisions,
        "timings_ms": {k: round(v) for k, v in res.timings_ms.items()},
        "answer": None,
        "answer_error": None,
    }

    if q.generate:
        try:
            ans = gen_answer(q.question, res.results)
            payload["answer"] = ans.text
            payload["llm_model"] = ans.model
        except Exception as exc:  # surfaced in the UI rather than a 500
            payload["answer_error"] = str(exc)

    payload["total_ms"] = round((time.perf_counter() - t0) * 1000)
    return JSONResponse(payload)


@app.get("/api/source")
def source(chunk_id: str) -> JSONResponse:
    """Where this chunk came from: the section it belongs to, and its pages.

    The extract the model was shown is a slice of a section, so the panel shows
    both — the slice (highlighted in the PDF) and the whole provision around it,
    which is what a reader actually needs to judge whether the answer is fair.
    """
    src = STATE["sources"]
    loc = src.locate(chunk_id)
    chunk = src.chunks.get(chunk_id)
    if chunk is None:
        raise HTTPException(404, "unknown chunk")

    unit = src.sections.get(chunk.unit_id)
    rec = src.acts.get(chunk.act_no)
    return JSONResponse(
        {
            "chunk_id": chunk_id,
            "citation": chunk.citation,
            "act_no": chunk.act_no,
            "act_title": chunk.act_title.title(),
            "section_no": chunk.section_no,
            "heading": chunk.heading,
            "part": chunk.part,
            "as_at": chunk.as_at,
            "chunk_text": chunk.text,
            "seq": chunk.seq,
            "n_chunks_in_unit": chunk.n_chunks_in_unit,
            "section_text": unit.text if unit else chunk.text,
            "pages": loc.pages if loc else [],
            "n_pages": loc.n_pages if loc else 0,
            "located": bool(loc and loc.located),
            "agc_url": rec.pdf_url_en if rec else None,
        }
    )


@app.get("/api/page.png")
def page_png(chunk_id: str, page: int, zoom: float = 2.0) -> Response:
    """The printed page, with the retrieved words painted over."""
    png = STATE["sources"].render(chunk_id, page, zoom=min(max(zoom, 0.5), 4.0))
    if png is None:
        raise HTTPException(404, "page not available")
    return Response(
        png, media_type="image/png", headers={"Cache-Control": "max-age=3600"}
    )


@app.get("/api/pdf/{act_no}")
def pdf(act_no: str) -> FileResponse:
    """The original AGC PDF, so the citation can be checked outside this tool."""
    path = STATE["sources"].pdf_path(act_no)
    if path is None:
        raise HTTPException(404, "no local PDF for that Act")
    return FileResponse(path, media_type="application/pdf", filename=path.name)


@app.get("/api/importance")
def importance(act: str | None = None, n: int = 15) -> JSONResponse:
    from ..graph import build as gb

    retriever = STATE["retriever"]
    rows = gb.top_authorities(retriever.graph, retriever.authority, n=n, act_no=act)
    return JSONResponse(
        [
            {
                "score": round(s, 3),
                "in_degree": retriever.graph.in_degree(node),
                "act_no": retriever.graph.nodes[node].get("act_no"),
                "act_title": (retriever.graph.nodes[node].get("act_title") or "").title(),
                "section_no": retriever.graph.nodes[node].get("section_no"),
                "heading": retriever.graph.nodes[node].get("heading"),
            }
            for node, s, _label in rows
        ]
    )


@app.get("/api/acts")
def acts() -> JSONResponse:
    r = STATE["retriever"]
    seen: dict[str, str] = {}
    for c in r.index.chunks:
        seen.setdefault(c.act_no, c.act_title.title())
    return JSONResponse(
        sorted(
            ({"act_no": k, "title": v} for k, v in seen.items()),
            key=lambda a: int(a["act_no"]) if a["act_no"].isdigit() else 10**6,
        )
    )


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (Path(__file__).parent / "index.html").read_text(encoding="utf-8")
