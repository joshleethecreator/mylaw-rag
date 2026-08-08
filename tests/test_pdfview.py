"""Tests for anchoring a retrieved chunk back onto its printed page.

The match runs on word tokens rather than characters because the text the
retriever holds has been cleaned in ways that destroy character offsets. These
cases are the specific distortions that cleaning introduces.
"""

from __future__ import annotations

from mylaw_rag.serve.pdfview import _LEAD_PREFIX_RE, _find, _find_all, _norm, _tokens


class TestTokenising:
    def test_statutory_numbering_normalises_to_its_digits(self):
        assert _norm("(1)") == "1"
        assert _norm("131.") == "131"
        assert _norm("(a)") == "a"

    def test_typographic_quotes_are_stripped(self):
        assert _norm("“shall”") == "shall"

    def test_punctuation_only_tokens_vanish(self):
        assert _tokens("— ; ,") == []

    def test_collapsed_whitespace_does_not_change_the_sequence(self):
        assert _tokens("subject  to\nsection 132,") == ["subject", "to", "section", "132"]


class TestAnchoring:
    PAGE = _tokens(
        "Distribution out of profit 131. (1) Subject to section 132, a company "
        "may only make a distribution to the shareholders out of profits."
    )

    def test_finds_the_opening_of_a_chunk(self):
        needle = _tokens("131. (1) Subject to section 132, a company")
        start, _end = _find(self.PAGE, needle)
        assert self.PAGE[start] == "131"

    def test_backs_off_to_a_shorter_anchor_when_the_full_one_is_corrupted(self):
        """A stray extraction artifact inside the anchor window must not be fatal."""
        needle = _tokens("131. (1) Subject to sectionn 132, a company")
        start, _end = _find(self.PAGE, needle)
        assert self.PAGE[start] == "131"

    def test_tail_anchor_reports_the_end_of_what_matched(self):
        """Only part of the tail anchor is on the page; the span covers that part.

        Returning a span for the whole needle would run off the end of the page
        and highlight nothing, or everything.
        """
        needle = _tokens("XXX YYY ZZZ out of profits")
        start, end = _find(self.PAGE, needle, from_end=True)
        assert self.PAGE[start:end] == ["out", "of", "profits"]
        assert end == len(self.PAGE)

    def test_no_match_is_reported_rather_than_guessed(self):
        assert _find(self.PAGE, _tokens("wholly unrelated statutory language here")) is None

    def test_anchor_shorter_than_the_minimum_is_not_matched(self):
        """Two tokens are not distinctive on a page of statute."""
        assert _find(self.PAGE, _tokens("of profit")) is None


class TestRepeatedStatutoryEndings:
    """Statute repeats its own closing formulae, so a tail anchor is ambiguous.

    Penal Code ss. 406–409 all end "...and shall also be liable to fine". Taking
    the last match on the page ran the highlight for s. 406 over three following
    offences; the span whose length matches the chunk's is the right one.
    """

    PAGE = _tokens(
        "406. Whoever commits criminal breach of trust shall be punished and "
        "shall also be liable to fine. "
        "407. Whoever being entrusted with property as a carrier and "
        "shall also be liable to fine."
    )

    def test_every_occurrence_is_offered_not_just_one(self):
        hits = _find_all(self.PAGE, _tokens("and shall also be liable to fine"))
        assert len(hits) == 2

    def test_occurrences_before_the_head_are_excluded(self):
        head, _ = _find(self.PAGE, _tokens("407. Whoever being entrusted"))
        hits = _find_all(
            self.PAGE, _tokens("and shall also be liable to fine"), at_or_after=head
        )
        assert len(hits) == 1

    def test_the_nearer_ending_is_the_one_that_matches_a_short_chunk(self):
        target = _tokens(
            "406. Whoever commits criminal breach of trust shall be punished and "
            "shall also be liable to fine."
        )
        start, _ = _find(self.PAGE, target[:8])
        ends = [e for _s, e in _find_all(self.PAGE, target[-8:], at_or_after=start)]
        best = min(ends, key=lambda e: abs((e - start) - len(target)))
        assert best == min(ends)  # the first ending, not the last
        assert self.PAGE[start:best] == target


class TestLeadContext:
    def test_synthetic_lead_prefix_is_removed_before_matching(self):
        """Chunks after the first carry text that is printed nowhere near them."""
        chunk = "[In this Act, unless the context otherwise requires …]\n“share” means."
        assert _LEAD_PREFIX_RE.sub("", chunk) == "“share” means."

    def test_a_chunk_without_a_prefix_is_untouched(self):
        chunk = "131. (1) Subject to section 132, a company may only make a distribution."
        assert _LEAD_PREFIX_RE.sub("", chunk) == chunk
