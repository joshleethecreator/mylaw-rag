"""Ablation harness: measure what each pipeline stage actually contributes."""

from __future__ import annotations

import json
import statistics
from dataclasses import asdict

from rich.console import Console
from rich.table import Table

from ..config import PROCESSED_DIR
from ..retrieve.pipeline import RetrievalConfig, Retriever
from .goldset import GOLD, GoldQuestion
from .metrics import hit_at_k, mrr, ndcg_at_k, recall_at_k, supporting_recall

console = Console()

RESULTS_PATH = PROCESSED_DIR / "eval_results.json"

# Each configuration adds one stage to the one above it, so the difference
# between adjacent rows is that stage's contribution.
ABLATIONS: dict[str, RetrievalConfig] = {
    "bm25 only": RetrievalConfig(
        use_dense=False, use_bm25=True, use_rerank=False, use_graph=False, use_authority=False
    ),
    "dense only": RetrievalConfig(
        use_dense=True, use_bm25=False, use_rerank=False, use_graph=False, use_authority=False
    ),
    "hybrid (RRF)": RetrievalConfig(
        use_dense=True, use_bm25=True, use_rerank=False, use_graph=False, use_authority=False
    ),
    "+ rerank": RetrievalConfig(
        use_dense=True, use_bm25=True, use_rerank=True, use_graph=False, use_authority=False
    ),
    "+ graph": RetrievalConfig(
        use_dense=True, use_bm25=True, use_rerank=True, use_graph=True, use_authority=False
    ),
    "+ authority (full)": RetrievalConfig(
        use_dense=True, use_bm25=True, use_rerank=True, use_graph=True, use_authority=True
    ),
}


def evaluate_config(
    retriever: Retriever,
    config: RetrievalConfig,
    questions: list[GoldQuestion] | None = None,
    k: int = 10,
) -> dict:
    questions = questions or GOLD
    rows = []
    for q in questions:
        res = retriever.search(q.question, config)
        rows.append(
            {
                "qid": q.qid,
                "lang": q.lang,
                "recall@k": recall_at_k(res.results, q.gold, k),
                "hit@1": hit_at_k(res.results, q.gold, 1),
                "hit@5": hit_at_k(res.results, q.gold, 5),
                "mrr": mrr(res.results, q.gold),
                "ndcg@k": ndcg_at_k(res.results, q.gold, q.supporting, k),
                "support@k": supporting_recall(res.results, q.supporting, k),
                "latency_ms": res.timings_ms.get("total", 0.0),
            }
        )

    def agg(field: str) -> float:
        vals = [r[field] for r in rows if r[field] == r[field]]  # drop NaN
        return statistics.mean(vals) if vals else float("nan")

    return {
        "config": config.label,
        "n": len(rows),
        "recall@k": agg("recall@k"),
        "hit@1": agg("hit@1"),
        "hit@5": agg("hit@5"),
        "mrr": agg("mrr"),
        "ndcg@k": agg("ndcg@k"),
        "support@k": agg("support@k"),
        "latency_ms": agg("latency_ms"),
        "per_question": rows,
    }


def run_ablation(retriever: Retriever, k: int = 10) -> list[dict]:
    out = []
    for name, cfg in ABLATIONS.items():
        console.log(f"evaluating [cyan]{name}[/cyan] …")
        result = evaluate_config(retriever, cfg, k=k)
        result["name"] = name
        out.append(result)
    return out


def render(results: list[dict], k: int = 10) -> None:
    table = Table(title=f"Retrieval ablation over {results[0]['n']} gold questions (k={k})")
    table.add_column("Pipeline", style="cyan")
    table.add_column("Hit@1", justify="right")
    table.add_column("Hit@5", justify="right")
    table.add_column("MRR", justify="right", style="bold green")
    table.add_column(f"Recall@{k}", justify="right")
    table.add_column(f"nDCG@{k}", justify="right")
    table.add_column(f"Support@{k}", justify="right", style="magenta")
    table.add_column("ms/query", justify="right", style="dim")

    for r in results:
        table.add_row(
            r["name"],
            f"{r['hit@1']:.2f}",
            f"{r['hit@5']:.2f}",
            f"{r['mrr']:.3f}",
            f"{r['recall@k']:.2f}",
            f"{r['ndcg@k']:.3f}",
            f"{r['support@k']:.2f}",
            f"{r['latency_ms']:.0f}",
        )
    console.print(table)
    console.print(
        "[dim]Support@k = share of qualifying/defining provisions surfaced; "
        "this is the column graph expansion is meant to move.[/dim]"
    )


def save(results: list[dict]) -> None:
    RESULTS_PATH.write_text(json.dumps(results, indent=2))
