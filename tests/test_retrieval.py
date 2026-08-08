"""Tests for fusion, citation extraction and the authority prior."""

from __future__ import annotations

import networkx as nx
import pytest

from mylaw_rag.graph.build import build_graph, compute_authority
from mylaw_rag.graph.citations import extract_citations
from mylaw_rag.retrieve.fusion import collapse_by_unit, reciprocal_rank_fusion
from mylaw_rag.schema import Chunk, SectionUnit


def make_chunk(i: int, unit: str = None, text: str = "text") -> Chunk:
    unit = unit or f"Act 1::s.{i}"
    return Chunk(
        chunk_id=f"{unit}#{i}",
        unit_id=unit,
        act_no="1",
        act_title="TEST ACT",
        section_no=str(i),
        text=text,
    )


def make_unit(sec: str, text: str, act_no: str = "777") -> SectionUnit:
    return SectionUnit(
        unit_id=f"Act {act_no}::s.{sec}",
        act_no=act_no,
        act_title="TEST ACT",
        section_no=sec,
        text=text,
    )


class TestFusion:
    def test_document_in_both_lists_outranks_one_ranked_first_in_only_one(self):
        """The core reason to fuse: agreement across systems beats one strong vote."""
        chunks = [make_chunk(i) for i in range(5)]
        ranked = {
            "dense": [(0, 0.9), (1, 0.8), (2, 0.7)],
            "bm25": [(2, 10.0), (1, 8.0), (3, 5.0)],
        }
        out = reciprocal_rank_fusion(ranked, chunks, top_n=5)
        units = [rc.chunk.unit_id for rc in out]
        # 1 and 2 appear in both lists; 0 and 3 are ranked first/last in only
        # one. Agreement across systems must beat a single strong vote.
        assert set(units[:2]) == {"Act 1::s.1", "Act 1::s.2"}
        assert units.index("Act 1::s.0") > 1

    def test_ranks_from_each_system_are_recorded(self):
        chunks = [make_chunk(i) for i in range(3)]
        out = reciprocal_rank_fusion(
            {"dense": [(0, 0.9)], "bm25": [(0, 5.0), (1, 2.0)]}, chunks, top_n=3
        )
        first = next(rc for rc in out if rc.chunk.unit_id == "Act 1::s.0")
        assert first.dense_rank == 1 and first.bm25_rank == 1
        assert set(first.origin) == {"dense", "bm25"}

    def test_one_section_cannot_monopolise_the_candidate_list(self):
        """A long section splits into many similar chunks; cap its share."""
        chunks = [make_chunk(i, unit="Act 1::s.2") for i in range(6)]
        chunks += [make_chunk(10, unit="Act 1::s.9")]
        ranked = {"dense": [(i, 1.0) for i in range(7)]}
        out = reciprocal_rank_fusion(ranked, chunks, top_n=7, max_per_unit=2)
        units = [rc.chunk.unit_id for rc in out]
        assert units.count("Act 1::s.2") == 2
        assert "Act 1::s.9" in units

    def test_collapse_keeps_best_chunk_per_section(self):
        chunks = [make_chunk(i, unit="Act 1::s.5") for i in range(3)]
        results = reciprocal_rank_fusion({"dense": [(0, 1.0), (1, 0.9), (2, 0.8)]}, chunks, top_n=3, max_per_unit=3)
        for rc, score in zip(results, [0.1, 0.5, 0.3]):
            rc.score = score
        collapsed = collapse_by_unit(results)
        assert len(collapsed) == 1
        assert collapsed[0].score == 0.5


class TestCitations:
    def test_bracketed_act_reference_is_cross_act(self):
        u = make_unit(
            "4",
            'In this Act, "credit reporting agency" has the meaning assigned to it in '
            "the Credit Reporting Agencies Act 2010 [Act 710];",
            act_no="709",
        )
        cits = extract_citations(u)
        assert any(c.dst_act_no == "710" for c in cits)

    def test_defines_relation_is_typed(self):
        u = make_unit("4", 'has the meaning assigned to it in the Other Act 2010 [Act 710];', act_no="709")
        assert {c.kind for c in extract_citations(u)} == {"defines"}

    def test_subject_to_is_typed_and_intra_act(self):
        u = make_unit("11", "Subject to section 12, no person shall disclose any report.", act_no="613")
        cits = extract_citations(u)
        assert len(cits) == 1
        assert cits[0].kind == "subject_to"
        assert cits[0].dst_act_no == "613"
        assert cits[0].dst_section_no == "12"

    def test_bare_section_reference_stays_within_the_same_act(self):
        u = make_unit("227", "A payment referred to in section 7 shall be lawful.", act_no="777")
        cits = extract_citations(u)
        assert cits[0].dst_act_no == "777"

    def test_section_of_named_act_targets_that_act(self):
        u = make_unit(
            "5", "subject to section 14 of the Revision of Laws Act 1968 [Act 1]", act_no="709"
        )
        cits = extract_citations(u)
        assert any(c.dst_act_no == "1" and c.dst_section_no == "14" for c in cits)

    def test_section_list_expands(self):
        u = make_unit("24", "Penalty for offences under sections 16, 17 and 18.", act_no="694")
        got = {c.dst_section_no for c in extract_citations(u)}
        assert got == {"16", "17", "18"}

    def test_self_reference_is_ignored(self):
        u = make_unit("5", "Nothing in section 5 shall apply.", act_no="777")
        assert extract_citations(u) == []


class TestAuthority:
    def test_authority_flows_to_the_cited_section_not_the_citing_one(self):
        """Guards a bug that reversed the graph and scored the opposite quantity."""
        units = [
            make_unit("1", "Subject to section 3, a person may apply."),
            make_unit("2", "Subject to section 3, another person may apply."),
            make_unit("3", "The Minister may prescribe conditions."),
        ]
        cits = [c for u in units for c in extract_citations(u)]
        g = build_graph(units, cits)
        auth = compute_authority(g)

        cited = "Act 777::s.3"
        assert g.in_degree(cited) == 2
        assert auth.local[cited] > auth.local["Act 777::s.1"]
        assert auth.local[cited] == pytest.approx(1.0)

    def test_authority_is_normalised_per_act(self):
        """Otherwise a large statute outranks a small one at every position."""
        big = [make_unit(str(i), "Subject to section 1, x.", act_no="777") for i in range(2, 12)]
        big.append(make_unit("1", "Definitions.", act_no="777"))
        small = [
            make_unit("2", "Subject to section 1, y.", act_no="563"),
            make_unit("1", "Definitions.", act_no="563"),
        ]
        units = big + small
        cits = [c for u in units for c in extract_citations(u)]
        auth = compute_authority(build_graph(units, cits))
        # Top provision of each Act reaches 1.0 on the local scale.
        assert auth.local["Act 777::s.1"] == pytest.approx(1.0)
        assert auth.local["Act 563::s.1"] == pytest.approx(1.0)

    def test_empty_graph_is_handled(self):
        auth = compute_authority(nx.DiGraph())
        assert auth.local == {} and auth.prior("anything") == 0.0
