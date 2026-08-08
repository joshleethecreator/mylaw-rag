"""Parser tests, written around the failure modes that actually bit.

Every case here is a real typesetting convention from the AGC reprints, not a
synthetic example.
"""

from __future__ import annotations

import pytest

from mylaw_rag.parse.extract import _normalise, find_body_start
from mylaw_rag.parse.structure import _normalise_section_no, parse_sections


def sections(text: str, act_no: str = "999", title: str = "TEST ACT 2020"):
    return parse_sections([(1, text)], act_no, title)


class TestSectionNumbering:
    def test_plain_section(self):
        out = sections("Short title\n1. This Act may be cited as the Test Act 2020.")
        assert [s.section_no for s in out] == ["1"]
        assert out[0].heading == "Short title"

    def test_lettered_section_in_small_caps_extracts_lowercase(self):
        """Reprints set amendment-inserted sections in small caps.

        PyMuPDF renders those as lowercase, so 's. 60A' arrives as '60a.'. An
        uppercase-only pattern drops the provision entirely.
        """
        out = sections("Hours of work\n60a. (1) An employee shall not work more than eight hours.")
        assert [s.section_no for s in out] == ["60A"]

    def test_multi_letter_suffix(self):
        out = sections("Paternity leave\n60fa. (1) A married male employee shall be entitled.")
        assert out[0].section_no == "60FA"

    def test_number_alone_on_line(self):
        """Contracts Act 1950 style: the number sits on its own line."""
        out = sections("Interpretation\n2.\nIn this Act the following words are used.")
        assert [s.section_no for s in out] == ["2"]
        assert out[0].heading == "Interpretation"

    @pytest.mark.parametrize("ordinal", ["1st", "2nd", "3rd", "4th"])
    def test_ordinals_are_not_sections(self, ordinal):
        assert _normalise_section_no(ordinal) is None

    def test_section_number_normalisation(self):
        assert _normalise_section_no("60a") == "60A"
        assert _normalise_section_no("17") == "17"


class TestHeadings:
    def test_marginal_note_wrapping_across_lines_is_joined(self):
        text = (
            "2. Every person shall be liable to punishment within Malaysia.\n"
            "Punishment of offences committed beyond, but which by law\n"
            "may be tried within Malaysia\n"
            "3. Any person liable by law to be tried for an offence."
        )
        out = sections(text)
        s3 = next(s for s in out if s.section_no == "3")
        assert s3.heading == (
            "Punishment of offences committed beyond, but which by law "
            "may be tried within Malaysia"
        )

    def test_prose_ending_in_full_stop_does_not_become_a_heading(self):
        text = "1. This Act may be cited as the Test Act.\n2. This Act applies to Malaysia."
        out = sections(text)
        assert next(s for s in out if s.section_no == "2").heading is None

    def test_divider_title_is_not_taken_as_marginal_note(self):
        text = "PART II\nCORPORATE LIABILITY\nDuty of directors\n213. A director shall act in good faith."
        out = sections(text)
        assert out[0].heading == "Duty of directors"
        assert out[0].part == "PART II"
        assert out[0].part_title == "Corporate Liability"

    def test_next_sections_heading_does_not_leak_into_the_previous_section(self):
        """Marginal notes print *above* their section number.

        So a heading is buffered into the preceding section's body before
        anything reveals it is a heading at all. Left there, Companies Act
        s. 131 ends with "Distribution only if company is solvent" — which is
        s. 132's marginal note — and that text rides into the embedding, the
        BM25 statistics and the extract shown to the model.
        """
        text = (
            "Distribution out of profit\n"
            "131. (1) Subject to section 132, a company may only make a distribution.\n"
            "\n"
            "Distribution only if company is solvent\n"
            "132. (1) Before a distribution is made, it shall be authorized.\n"
        )
        out = sections(text)
        s131 = next(s for s in out if s.section_no == "131")
        s132 = next(s for s in out if s.section_no == "132")
        assert "solvent" not in s131.text
        assert s131.text.endswith("a company may only make a distribution.")
        assert s132.heading == "Distribution only if company is solvent"

    def test_wrapped_heading_is_removed_from_the_previous_section_entirely(self):
        text = (
            "2. Every person shall be liable to punishment within Malaysia.\n"
            "Punishment of offences committed beyond, but which by law\n"
            "may be tried within Malaysia\n"
            "3. Any person liable by law to be tried for an offence."
        )
        s2 = next(s for s in sections(text) if s.section_no == "2")
        assert s2.text == "2. Every person shall be liable to punishment within Malaysia."

    def test_title_case_subdivider_title_is_not_taken_as_marginal_note(self):
        """Sub-divider titles are set in title case, not capitals.

        Testing only for upper case let them through, and the Penal Code's
        s. 378 came out with the marginal note "Theft Theft".
        """
        text = "Subdivision 6\nDividends\nDistribution out of profit\n131. (1) Subject to section 132."
        out = sections(text)
        assert out[0].heading == "Distribution out of profit"

    def test_roman_divider_with_a_lower_case_letter_suffix(self):
        """The Penal Code sets chapter V-A as 'Chapter Va', not 'Chapter VA'."""
        text = "Chapter Va\nCRIMINAL CONSPIRACY\nDefinition of criminal conspiracy\n120a. When two or more persons agree."
        out = sections(text)
        assert out[0].section_no == "120A"
        assert out[0].heading == "Definition of criminal conspiracy"

    def test_interpretation_sections_are_flagged(self):
        out = sections("Interpretation\n2. In this Act, unless the context otherwise requires—")
        assert out[0].is_definition


class TestStructure:
    def test_schedule_paragraphs_do_not_collide_with_sections(self):
        """Schedules restart numbering at 1 and would otherwise overwrite s. 1."""
        text = (
            "Short title\n1. This Act may be cited as the Test Act 2020.\n"
            "FIRST SCHEDULE\n"
            "1. The matters specified in this Schedule are prescribed for the purposes."
        )
        out = sections(text)
        ids = {s.unit_id for s in out}
        assert "Act 999::s.1" in ids
        assert any("SCHEDULE" in i for i in ids)
        assert len([s for s in out if not s.is_schedule]) == 1

    def test_part_and_chapter_are_tracked(self):
        text = "PART III\nOFFENCES\nChapter 2\nTheft\n378. Whoever dishonestly takes property."
        out = sections(text)
        assert out[0].part == "PART III"
        assert out[0].chapter == "Chapter 2"


class TestExtract:
    def test_body_start_found_at_long_title(self):
        pages = [
            "LAWS OF MALAYSIA\nAct 999\nTEST ACT 2020",
            "ARRANGEMENT OF SECTIONS\n1. Short title\n2. Interpretation",
            "An Act to test the parser.\nPART I\nPRELIMINARY",
        ]
        assert find_body_start(pages) == 2

    def test_body_start_falls_back_past_arrangement_table(self):
        pages = ["cover", "ARRANGEMENT OF SECTIONS\n1. Short title", "1. This Act may be cited."]
        assert find_body_start(pages) == 2

    def test_printer_imposition_marks_are_stripped(self):
        raw = "Work on rest day\nWJW23/0686 Act 265.indd 50 04/10/2023 5:25 PM\n60. No employee shall."
        assert ".indd" not in _normalise(raw)
        assert "Work on rest day" in _normalise(raw)


class TestArrangementTableTrap:
    def test_arrangement_entries_would_parse_as_sections(self):
        """Documents why front matter must be cut before parsing, not filtered after.

        A table-of-contents line is lexically indistinguishable from a real
        section opening, so no downstream heuristic can recover from including it.
        """
        toc = "169. Public servant unlawfully buying property\n170. Personating a public servant"
        out = sections(toc)
        assert [s.section_no for s in out] == ["169", "170"]
