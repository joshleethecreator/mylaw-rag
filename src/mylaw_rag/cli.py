"""mylaw — command line for the Malaysian legislation RAG pipeline."""

from __future__ import annotations

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

app = typer.Typer(
    add_completion=False,
    help="Graph-aware RAG over Malaysian federal legislation (Laws of Malaysia, AGC).",
)
console = Console()


@app.command()
def harvest(
    statuses: str = typer.Option("updated", help="Comma-separated: updated,revised,repealed"),
    limit: int = typer.Option(40, help="Acts to select for the working corpus (0 = all)."),
) -> None:
    """Fetch the AGC catalogue and choose a working corpus."""
    from .ingest import catalogue, select

    records = catalogue.harvest([s.strip() for s in statuses.split(",")])
    catalogue.save(records)
    console.print(f"[green]catalogue: {len(records)} Acts[/green]")

    corpus = select.select_curated(records, limit=limit or None)
    catalogue.save(corpus, catalogue.CATALOGUE_DIR / "corpus.jsonl")

    table = Table(title=f"Working corpus ({len(corpus)} Acts)")
    table.add_column("Act", style="cyan")
    table.add_column("Title")
    table.add_column("As at", style="dim")
    for r in corpus:
        table.add_row(r.act_id, r.title.title()[:60], r.as_at or "?")
    console.print(table)

    if missed := select.report_misses(records):
        console.print(f"[yellow]seeds with no match in catalogue: {missed}[/yellow]")


@app.command()
def download(force: bool = typer.Option(False, help="Re-download even if cached.")) -> None:
    """Download the English PDF for each Act in the working corpus."""
    from .ingest import catalogue
    from .ingest.download import download_acts

    corpus = catalogue.load(catalogue.CATALOGUE_DIR / "corpus.jsonl")
    download_acts(corpus, lang="en", force=force)


@app.command()
def parse() -> None:
    """Extract sections from the PDFs and split them into chunks."""
    from .ingest import catalogue
    from .parse import pipeline

    corpus = catalogue.load(catalogue.CATALOGUE_DIR / "corpus.jsonl")
    units, chunks = pipeline.build(corpus)
    pipeline.save(units, chunks)
    console.print(f"[green]wrote {pipeline.SECTIONS_PATH} and {pipeline.CHUNKS_PATH}[/green]")


@app.command()
def index() -> None:
    """Embed the chunks and build the FAISS + BM25 hybrid index."""
    from .index import store
    from .parse import pipeline

    chunks = pipeline.load_chunks()
    console.print(f"embedding {len(chunks)} chunks (CPU; this takes a while)…")
    ix = store.build(chunks)
    ix.save()
    console.print(f"[green]index built: {len(ix.chunks)} chunks, dim={ix.faiss.d}[/green]")


@app.command()
def graph() -> None:
    """Extract cross-references and build the citation graph."""
    from .graph import build as gb
    from .graph.citations import extract_all
    from .parse import pipeline

    units = pipeline.load_sections()
    citations = extract_all(units)
    g = gb.build_graph(units, citations)
    authority = gb.compute_authority(g)
    gb.save(g, authority)
    console.print(
        f"[green]graph: {g.number_of_nodes()} nodes, {g.number_of_edges()} edges "
        f"from {len(citations)} extracted references[/green]"
    )


@app.command()
def importance(
    act: str = typer.Option(None, "--act", help="Restrict to one Act number, e.g. 777."),
    n: int = typer.Option(15, help="How many provisions to show."),
) -> None:
    """Show the most load-bearing provisions, by citation-graph PageRank."""
    from .graph import build as gb

    g, authority = gb.load()
    rows = gb.top_authorities(g, authority, n=n, act_no=act)

    scope = f"Act {act}" if act else "corpus-wide"
    table = Table(title=f"Most load-bearing provisions ({scope})")
    table.add_column("Score", justify="right", style="bold green")
    table.add_column("In-refs", justify="right", style="dim")
    table.add_column("Provision")
    for node, score, label in rows:
        table.add_row(f"{score:.3f}", str(g.in_degree(node)), label)
    console.print(table)


@app.command()
def search(
    query: str = typer.Argument(..., help="Natural-language or citation-style query."),
    k: int = typer.Option(8, help="Provisions to return."),
    no_rerank: bool = typer.Option(False, help="Skip the cross-encoder."),
    no_graph: bool = typer.Option(False, help="Skip citation-graph expansion."),
    show_text: bool = typer.Option(False, help="Print the statutory text."),
) -> None:
    """Retrieve provisions. Runs fully locally — no LLM API needed."""
    from .retrieve.pipeline import RetrievalConfig, load_retriever

    retriever = load_retriever()
    cfg = RetrievalConfig(final_k=k, use_rerank=not no_rerank, use_graph=not no_graph)
    res = retriever.search(query, cfg)

    console.print(Panel(query, title="query", style="cyan"))
    for i, rc in enumerate(res.results, 1):
        c = rc.chunk
        via_graph = [o for o in rc.origin if o.startswith("graph")]
        tag = " [magenta](via citation graph)[/magenta]" if via_graph else ""
        console.print(
            f"[bold]{i}.[/bold] [green]{rc.final_score:.3f}[/green] "
            f"{c.citation}{tag}"
        )
        console.print(f"    [white]{c.heading or '(no marginal note)'}[/white]")
        console.print(
            f"    [dim]{c.part or ''} · as at {c.as_at or '?'} · "
            f"authority={rc.authority:.2f} · via={','.join(rc.origin)}[/dim]"
        )
        if show_text:
            console.print(f"    [dim]{c.text[:600]}…[/dim]")
    console.print(
        f"[dim]{ {k: round(v) for k, v in res.timings_ms.items() if v > 1} }[/dim]"
    )


@app.command()
def ask(
    question: str = typer.Argument(..., help="Question to answer from statute."),
    k: int = typer.Option(8, help="Provisions to put in context."),
) -> None:
    """Retrieve, then generate a cited answer. Requires an LLM API key."""
    from .generate.answer import generate
    from .retrieve.pipeline import RetrievalConfig, load_retriever

    retriever = load_retriever()
    res = retriever.search(question, RetrievalConfig(final_k=k))
    answer = generate(question, res.results)

    console.print(Panel(question, title="question", style="cyan"))
    console.print(Panel(answer.text, title=f"answer ({answer.model})"))
    console.print("[dim]Texts as at: " + ", ".join(
        f"{a}={d}" for a, d in sorted(answer.as_at_dates.items())
    ) + "[/dim]")
    console.print(
        "[yellow]Legal information from primary legislation only — no case law, "
        "no subsidiary legislation, not legal advice.[/yellow]"
    )


@app.command()
def evaluate(k: int = typer.Option(10, help="Cutoff for recall/nDCG.")) -> None:
    """Run the gold-set ablation showing each stage's contribution."""
    from .evaluate.goldset import validate_against_corpus
    from .evaluate.run import render, run_ablation, save
    from .retrieve.pipeline import load_retriever

    retriever = load_retriever()
    unit_ids = {c.unit_id for c in retriever.index.chunks}
    if problems := validate_against_corpus(unit_ids):
        console.print("[yellow]gold labels not present in the corpus:[/yellow]")
        for qid, msg in problems:
            console.print(f"  {qid}: {msg}")

    results = run_ablation(retriever, k=k)
    render(results, k=k)
    save(results)


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="Bind address."),
    port: int = typer.Option(8000, help="Port."),
) -> None:
    """Start the local web UI."""
    import uvicorn

    console.print(f"[bold green]http://{host}:{port}[/bold green]  (models load first — ~40s)")
    uvicorn.run("mylaw_rag.serve.app:app", host=host, port=port, log_level="warning")


@app.command()
def build_all(limit: int = typer.Option(40, help="Acts in the working corpus.")) -> None:
    """Run the whole pipeline: harvest -> download -> parse -> index -> graph."""
    harvest(statuses="updated", limit=limit)
    download(force=False)
    parse()
    index()
    graph()
    console.print("[bold green]pipeline complete — try `mylaw search \"...\"`[/bold green]")


if __name__ == "__main__":
    app()
