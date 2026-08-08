"""The legal citation graph, and the authority prior derived from it.

Nodes are sections (plus a node per Act, so references to an Act as a whole
have somewhere to land). Edges are typed cross-references.

Two things come out of this that plain vector search cannot produce:

1. **Importance.** "What matters in this corpus?" is not answerable from
   embeddings — every chunk is equally a chunk. It *is* answerable from the
   citation structure: a provision that hundreds of other provisions defer to
   (the interpretation section, the general penalty, the section conferring
   jurisdiction) is load-bearing. PageRank over the reference graph recovers
   exactly that, and it is the same intuition that made PageRank work for the
   web — a citation is an endorsement of relevance.

   This is used as a weak prior, not a ranker. Authority is a statement about
   the corpus, not about the query: s. 2 of an Act is important in general and
   almost never the answer to a specific question. Weighted too heavily, it
   drags the same few hub sections into every result set. `authority_weight`
   defaults to 0.15 for that reason.

2. **Neighbourhood.** Statutes are written to be read non-linearly. A provision
   that begins "Subject to section 60" is not fully stated by its own text: the
   qualifying section can invert its meaning. Similarity search will not find
   that section unless it happens to be independently similar to the query.
   Following the edge is the only reliable way to get it.
"""

from __future__ import annotations

import json
import math
import pickle
from collections import Counter
from pathlib import Path

import networkx as nx

from ..config import INDEX_DIR
from ..schema import Citation, SectionUnit

GRAPH_PATH = INDEX_DIR / "citation_graph.pkl"
AUTHORITY_PATH = INDEX_DIR / "authority.json"

# Relations that make the target necessary for correctly reading the source.
# These are followed first during retrieval-time expansion.
QUALIFYING_KINDS = {"subject_to", "defines"}

EDGE_WEIGHTS = {
    "subject_to": 2.0,
    "defines": 1.8,
    "repeals": 1.5,
    "cites": 1.0,
}


def build_graph(units: list[SectionUnit], citations: list[Citation]) -> nx.DiGraph:
    g = nx.DiGraph()

    known: dict[str, SectionUnit] = {u.unit_id: u for u in units}
    # Index by (act_no, section_no) so a textual reference can be resolved to a
    # real parsed section rather than a dangling node.
    by_ref: dict[tuple[str, str], str] = {
        (u.act_no, u.section_no): u.unit_id
        for u in units
        if u.section_no and not u.is_schedule
    }

    for u in units:
        g.add_node(
            u.unit_id,
            kind="section",
            act_no=u.act_no,
            act_title=u.act_title,
            section_no=u.section_no,
            heading=u.heading,
            part=u.part,
            is_definition=u.is_definition,
            n_chars=len(u.text),
        )
    for act_no, act_title in {(u.act_no, u.act_title) for u in units}:
        g.add_node(f"Act {act_no}", kind="act", act_no=act_no, act_title=act_title)

    unresolved = Counter()
    for c in citations:
        if c.src_unit_id not in known:
            continue
        if c.dst_section_no and c.dst_act_no:
            dst = by_ref.get((c.dst_act_no, c.dst_section_no))
            if dst is None:
                # Reference into an Act outside the corpus, or to a section the
                # parser missed. Attach to the Act node so the signal survives.
                unresolved[c.dst_act_no] += 1
                dst = f"Act {c.dst_act_no}"
                if dst not in g:
                    g.add_node(dst, kind="act", act_no=c.dst_act_no, external=True)
        elif c.dst_act_no:
            dst = f"Act {c.dst_act_no}"
            if dst not in g:
                g.add_node(dst, kind="act", act_no=c.dst_act_no, external=True)
        else:
            continue

        w = EDGE_WEIGHTS.get(c.kind, 1.0)
        if g.has_edge(c.src_unit_id, dst):
            g[c.src_unit_id][dst]["weight"] += w
            g[c.src_unit_id][dst]["kinds"].add(c.kind)
        else:
            g.add_edge(c.src_unit_id, dst, weight=w, kinds={c.kind}, surface=c.surface)

    g.graph["unresolved_act_refs"] = dict(unresolved.most_common(30))
    return g


def _rescale(scores: dict[str, float]) -> dict[str, float]:
    """Log-scale then min-max to [0, 1].

    PageRank is heavy-tailed; without the log, one hub saturates the range and
    everything else rounds to zero.
    """
    if not scores:
        return {}
    logged = {k: math.log1p(v * 1e6) for k, v in scores.items()}
    lo, hi = min(logged.values()), max(logged.values())
    span = hi - lo
    return {k: ((v - lo) / span if span > 1e-9 else 0.0) for k, v in logged.items()}


class Authority:
    """Two views of the same PageRank, for two different questions.

    `local`  — importance *within its own Act*, used as the retrieval prior.
               Normalised per Act because raw PageRank tracks corpus size: the
               744-section Companies Act would otherwise dominate the
               12-section Computer Crimes Act at every rank, which says
               nothing about the provisions themselves.

    `global` — importance across the whole corpus, for the "what matters here?"
               view. Not used in ranking: it would systematically favour large
               statutes.
    """

    def __init__(self, local: dict[str, float], global_: dict[str, float]):
        self.local = local
        self.global_ = global_

    def prior(self, unit_id: str) -> float:
        return self.local.get(unit_id, 0.0)

    def to_json(self) -> dict:
        return {"local": self.local, "global": self.global_}

    @classmethod
    def from_json(cls, blob: dict) -> "Authority":
        return cls(blob["local"], blob["global"])


def compute_authority(g: nx.DiGraph) -> Authority:
    """PageRank over the citation graph as built.

    An edge A->B means "A refers to B", so B is the endorsed node — and PageRank
    already assigns importance by *incoming* links. The graph is therefore used
    as-is. Reversing it computes the opposite quantity: how many provisions a
    section cites, which rewards long interpretation sections that reference
    everything and are themselves referenced by nothing.
    """
    if g.number_of_edges() == 0:
        return Authority({}, {})

    pr = nx.pagerank(g, alpha=0.85, weight="weight")
    sections = {
        n: pr.get(n, 0.0)
        for n, d in g.nodes(data=True)
        if d.get("kind") == "section"
    }

    by_act: dict[str, dict[str, float]] = {}
    for node, score in sections.items():
        by_act.setdefault(g.nodes[node].get("act_no", "?"), {})[node] = score

    local: dict[str, float] = {}
    for act_scores in by_act.values():
        local.update(_rescale(act_scores))

    return Authority(local, _rescale(sections))


def save(g: nx.DiGraph, authority: Authority) -> None:
    with GRAPH_PATH.open("wb") as fh:
        pickle.dump(g, fh)
    AUTHORITY_PATH.write_text(json.dumps(authority.to_json()))


def load(index_dir: Path = INDEX_DIR) -> tuple[nx.DiGraph, Authority]:
    if not GRAPH_PATH.exists():
        raise FileNotFoundError(f"No citation graph in {index_dir}. Run `mylaw graph` first.")
    with GRAPH_PATH.open("rb") as fh:
        g = pickle.load(fh)
    return g, Authority.from_json(json.loads(AUTHORITY_PATH.read_text()))


def top_authorities(
    g: nx.DiGraph, authority: Authority, n: int = 20, act_no: str | None = None
) -> list[tuple[str, float, str]]:
    """Most load-bearing sections. Scoped to one Act, or corpus-wide."""
    scores = authority.local if act_no else authority.global_
    rows = []
    for node, score in scores.items():
        data = g.nodes[node]
        if act_no and data.get("act_no") != act_no:
            continue
        label = (
            f"{data.get('act_title', '?')[:32]} s.{data.get('section_no')}"
            f" — {(data.get('heading') or '(no marginal note)')[:44]}"
        )
        rows.append((node, score, label))
    rows.sort(key=lambda r: -r[1])
    return rows[:n]
