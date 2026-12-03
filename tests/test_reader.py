"""reader.py on synthetic policies numbered like the three sample wordings (tests/policy_factory.py)."""
import re

import pytest

import reader
from policy_factory import (abhi_style, bajaj_style, digit_style, elevate_style, hdfc_style, icici_style, manipal_style,
                            numbered_policy, sbi_style, star_style, tata_style, turned_heading_table, uiic_style)


def by_ref(doc):
    out = {}
    for p in doc.passages:
        out.setdefault(p.ref, []).append(p)
    return out


def refs(doc):
    seen = []
    for p in doc.passages:
        if p.ref and (not seen or seen[-1] != p.ref):
            seen.append(p.ref)
    return seen


@pytest.fixture(scope="module")
def digit(tmp_path_factory):
    return reader.read(digit_style(str(tmp_path_factory.mktemp("d") / "digit.pdf")), "D1")


@pytest.fixture(scope="module")
def uiic(tmp_path_factory):
    return reader.read(uiic_style(str(tmp_path_factory.mktemp("u") / "uiic.pdf")), "D2")


@pytest.fixture(scope="module")
def icici(tmp_path_factory):
    return reader.read(icici_style(str(tmp_path_factory.mktemp("i") / "icici.pdf")), "D3")


# ---------------- Go Digit: letters (capitals) > Roman (capitals) > numbers

def test_digit_references(digit):
    assert refs(digit) == ["A", "B.I.1", "B.I.2", "B.II.3", "C.I.1", "C.I.1.1", "C.I.2", "C.I.3",
                           "D.I.1", "D.I.2", "D.I.3", "D.II.4", "E.I.1"]


def test_digit_lists_are_not_clauses(digit):
    d = by_ref(digit)
    text = "\n".join(p.text for p in d["D.I.2"])
    assert "1. Benign ENT disorders" in text and "4. Mastoidectomy" in text and "2. Age-related Osteoarthritis" in text
    assert "D. Oral chemotherapy" in "\n".join(p.text for p in d["C.I.3"])     # not section D
    assert "1. Expenses of Hospitalization" in "\n".join(p.text for p in d["C.I.1.1"])


def test_digit_paths_and_labels(digit):
    p = by_ref(digit)["C.I.2"][0]
    assert p.path == ["C. BENEFITS COVERED UNDER THE POLICY", "I. COVERAGE", "2. Cataract Treatment"]
    assert p.label == "Clause C.I.2 · Cataract Treatment · p. 1"
    assert by_ref(digit)["B.I.2"][0].title == "Co-payment"                    # a definition: up to "means"


def test_digit_running_footer_removed_and_section_and_continued_table(digit):
    assert all("Page" not in p.text and "SYNHLIP" not in p.text for p in digit.passages)
    tables = [p for p in digit.passages if p.kind == "table"]
    assert len(tables) == 1                                                    # page 4 continues page 3
    assert not [p for p in digit.passages if p.path == ["TABLE OF BENEFITS"] and p.kind != "table"]
    t = tables[0]
    assert (t.page, t.last_page, t.path) == (3, 4, ["TABLE OF BENEFITS"])
    assert t.text.splitlines() == ["The benefits below apply on Individual and Floater basis.", "Benefit | Limit", "Room rent | 2% of SI, max Rs. 5,000 per day",
                                   "Cataract | 25% of SI or Rs. 40,000 per eye", "Co Pay | 5% co pay on all claims",
                                   "Cumulative bonus | 5% per claim free year", "Pre-existing Disease | after 36 months"]
    assert t.label == "TABLE OF BENEFITS · table · pp. 3-4"


# ---------------- United India: Roman (capitals) > letters > numbers, plans

def test_uiic_references(uiic):
    assert refs(uiic) == ["I.A", "II.A.1", "II.A.2", "II.B.1", "III.A.1", "III.A.1.1", "III.A.1.2",
                          "III.A.2", "IV.A.1", "IV.A.2", "IV.B.3", "IV.C.1", "V.A.1"]


def test_uiic_plans(uiic):
    d = by_ref(uiic)
    assert d["III.A.1.2"][0].plans == ["Gold", "Senior Citizen"]              # stated on the line under the heading
    assert d["III.A.2"][0].plans == []
    assert d["IV.A.1"][0].plans == ["Gold", "Senior Citizen"]                 # inherited from IV.A
    assert d["IV.B.3"][0].plans == ["ALL"] and d["IV.C.1"][0].plans == ["ALL"]


def test_uiic_template_page(uiic):
    assert uiic.template_pages == [3]
    t = [p for p in uiic.passages if p.page == 3]
    assert t and all(p.kind == "template" and p.ref == "" for p in t)
    assert "not your policy" in t[0].label
    assert any("blank form or an example" in w for w in uiic.warnings)
    assert by_ref(uiic)["V.A.1"][0].page == 4                                  # the outline goes on after it


# ---------------- ICICI: numbers (capitals) > dotted, irregular

def test_icici_references_as_printed(icici):
    assert refs(icici) == ["1", "3.1", "3.2", "4.1", "4.1.1", "4.2", "6.1", "7.1", "1.1", "9.1", "9.2",
                           "10.1", "11"]


def test_icici_irregular_numbering(icici):
    d = by_ref(icici)
    assert d["1.1"][0].path == ["8. CLAIM PROCEDURE", "1.1. Procedure for Cashless claims:"]
    assert d["9.1"][0].path[0] == "8. CLAIM PROCEDURE"                         # no "9." heading in the document
    assert "12. Insured may also approach" in d["11"][-1].text                 # not a section heading
    assert "I. Any type of contraception" in d["7.1"][0].text                  # Roman inside a clause: text
    assert "A. Uterine Artery Embolization" in d["4.2"][0].text


def test_icici_clause_reads_across_the_page_break(icici):
    p = by_ref(icici)["6.1"]
    assert len(p) == 1 and (p[0].page, p[0].last_page) == (1, 2)
    assert "excluded until the expiry of\n36 months of continuous coverage" in p[0].text
    assert "UIN" not in p[0].text and "Mumbai" not in p[0].text


def test_bare_headings_make_no_passage(icici):
    assert not any(p.text.strip() in ("8. CLAIM PROCEDURE", "7. EXCLUSIONS") for p in icici.passages)


# ---------------- general

def test_ids_are_unique_and_have_no_decimal_point(digit, uiic, icici):
    for doc in (digit, uiic, icici):
        ids = [p.id for p in doc.passages]
        assert len(ids) == len(set(ids))
        assert all(re.fullmatch(r"D\d+-p\d+-\d+", i) for i in ids)


def test_uin_and_long_clauses_split(tmp_path, monkeypatch):
    path = numbered_policy(str(tmp_path / "n.pdf"))
    monkeypatch.setattr(reader, "MAX_CHARS", 60)
    doc = reader.read(path, "D9")
    assert doc.uin == "SYNHLIP26001V012627"
    assert doc.pages_without_text == [4] and any("OCR" in w for w in doc.warnings)
    parts = [p for p in doc.passages if p.ref == "4.1"]
    assert len(parts) >= 2 and all(len(p.text) <= 60 + 100 for p in parts)


@pytest.mark.parametrize("text, plans", [
    ("A. Waiting Periods (Only Applicable for Gold & Senior Citizen Plans)", ["Gold", "Senior Citizen"]),
    ("(Applicable only for Gold and Senior Citizen plans)", ["Gold", "Senior Citizen"]),
    ("B. Standard Permanent Exclusions (Applicable for ALL Plans)", ["ALL"]),
    ("(applicable for Platinum plan)", ["Platinum"]),
    ("Note: The maximum limit will not be applicable for Platinum Plan.", []),
    ("4.2 Co-payment (10%)", []),
])
def test_plans_in(text, plans):
    assert reader.plans_in(text) == plans


def test_roman_values():
    assert [reader.roman_value(x) for x in ("I", "IV", "IX", "XIV", "IIII", "ABC")] == [1, 4, 9, 14, 4, None]


@pytest.mark.parametrize("line, goes_on", [
    ("premium for the unexpired Policy Period as per the rates detailed below:", True),
    ("v. Time Limit for submission of documents", False), ("a) Duly completed claim form", False),
    ("Table A. 24 Months' waiting period", False), ("(Applicable only for Gold plans)", False),
])
def test_a_line_that_continues_a_sentence_is_no_caption(line, goes_on):
    assert bool(reader._GOES_ON.match(line)) is goes_on


def test_numbered_items_in_an_annexure_are_text_and_the_next_section_ends_it(tmp_path):
    from policy_factory import _policy
    path = _policy(str(tmp_path / "s.pdf"), [
        ["A. PREAMBLE", "This Policy is a contract of insurance.", "B. EXCLUSIONS", "I. STANDARD EXCLUSIONS",
         "1. War and war like occurrence.", "2. Nuclear risks.",
         "List I - Optional Items", "1. BABY FOOD (Not Payable)", "2. BUDS (Not Payable)", "3. BELTS (Not Payable)",
         "C. GENERAL TERMS", "I. STANDARD TERMS", "1. Disclosure of Information", "The Policy shall be void."]])
    doc = reader.read(path, "D1")
    assert refs(doc) == ["A", "B.I.1", "B.I.2", "C.I.1"]
    annex = [p for p in doc.passages if p.path == ["List I - Optional Items"]]
    assert len(annex) == 1 and annex[0].ref == ""
    assert annex[0].text.splitlines()[1:] == ["1. BABY FOOD (Not Payable)", "2. BUDS (Not Payable)", "3. BELTS (Not Payable)"]
    assert by_ref(doc)["C.I.1"][0].path == ["C. GENERAL TERMS", "I. STANDARD TERMS", "1. Disclosure of Information"]


def test_glued_means_is_split_and_long_titles_are_cut():
    assert reader._GLUED_MEANS.sub(r"\1 means", "29. Migrationmeans a facility") == "29. Migration means a facility"
    assert reader._GLUED_MEANS.sub(r"\1 means", "3. Day care means a stay") == "3. Day care means a stay"
    p = reader.Passage(id="D1-p1-1", doc="D1", page=1, last_page=1, kind="clause", clause="3", ref="3",
                       path=["3. Specified Disease/Procedure waiting period/Specific Waiting Period (Code- Excl02)"],
                       plans=[], text="")
    assert p.label == "Clause 3 · Specified Disease/Procedure waiting period/Specific Waiting… · p. 1"


# ---------------- page layout: two columns, frames, form fields (2026-11-27)

def test_two_columns_are_read_one_after_the_other(tmp_path):
    from policy_factory import two_column_policy
    import pymupdf
    path = two_column_policy(str(tmp_path / "two.pdf"))
    rows, _tables = reader._page_items(pymupdf.open(path)[0])
    texts = [r.text for r in rows]
    assert texts[0].startswith("SYNTHETIC HEALTH INSURANCE")              # across the page: first
    i_left = texts.index(next(t for t in texts if t.startswith("2.1 Room Rent")))
    i_right = texts.index(next(t for t in texts if t.startswith("2.2 Co-payment")))
    assert i_right == i_left + 30                                         # all 30 left lines first
    assert not any("2.1" in t and "2.2" in t for t in texts)              # no line mixes the columns
    assert texts[-1].startswith("Synthetic Health Policy | UIN")          # the footer last
    from policy_factory import _column_lines                              # each line whole: no "are" or "and"
    assert texts[i_left:i_left + 30] == _column_lines("2.1 Room Rent means the amount charged by a Hospital for the room", 30)
    assert texts[i_right:i_right + 30] == _column_lines("2.2 Co-payment means a cost sharing requirement under which the insured", 30)
    doc = reader.read(path)
    assert list(dict.fromkeys(p.ref for p in doc.passages if p.ref)) == ["2.1", "2.2"]   # long: 2 passages each


def test_labels_and_values_are_not_two_columns(tmp_path):
    from policy_factory import label_value_page
    import pymupdf
    page = pymupdf.open(label_value_page(str(tmp_path / "lv.pdf")))[0]
    assert reader._gutter(page.get_text("words"), page.rect.width, page.rect.height) is None
    rows, _t = reader._page_items(page)
    assert rows[0].text == "Item 1 of the schedule Rs. 1000 per policy year for each insured person"


def test_a_frame_around_the_page_is_not_a_table(tmp_path):
    from policy_factory import framed_policy
    doc = reader.read(framed_policy(str(tmp_path / "framed.pdf")))
    assert doc.pages_without_text == []
    assert all(p.kind != "table" for p in doc.passages)
    assert [p.ref for p in doc.passages if p.ref] == ["2.1.20", "2.1.21"]
    assert "In-patient Care means" in " ".join(p.text for p in doc.passages)


def test_empty_form_fields_and_lead_in_sentences():
    assert reader._is_field("Policy No. :") and reader._is_field("Name of Insured :")
    assert reader._is_field("Sum Insured: Rs.")
    assert not reader._is_field("hospital provided that:")
    assert not reader._is_field("The following are excluded:")
    assert not reader._is_field("Pre-hospitalization Medical Expenses: Pre-")
    lead_ins = ["which:", "that:", "injury or disease:", "Explanation: the", "provided that:"] + ["text"] * 20
    assert not reader._is_template(lead_ins)
    form = ["Policy No. :", "Name of Insured :", "Date of Birth :", "Sum Insured :", "Address of the insured"]
    assert reader._is_template(form)


def test_a_heading_whose_word_space_falls_on_the_gutter_runs_across():
    # (x0, y0, x1, y1, word): "LIMITED | POLICY" with a 3-point space at x = 297
    heading = [(200, 40, 295.5, 50, "LIMITED"), (298.5, 40, 340, 50, "POLICY")]
    columns = [(50, 90, 284, 100, "running"), (303, 90, 545, 100, "text")]       # a 19-point gutter
    assert reader._across(heading, 297) and not reader._across(columns, 297)
    assert reader._across([(250, 40, 320, 50, "CROSSES")], 297)


# ---------------- heading styles of the next wordings (2026-11-27)

def test_tata_aig_sections_parts_and_benefit_codes(tmp_path):
    doc = reader.read(tata_style(str(tmp_path / "tata.pdf")))
    assert refs(doc) == ["1.i.1", "1.i.2", "1.ii.1", "B1", "B2",
                         "3.i.1.i", "3.i.1.ii", "3.i.2.i", "3.i.2.ii"]
    b1 = by_ref(doc)["B1"][0]
    assert b1.path == ["Section 2 - Benefits", "B1. In-Patient Treatment"]
    assert "1. Room rent" in b1.text and "2. Nursing expenses" in b1.text     # a list inside B1
    assert "Excl02" in by_ref(doc)["3.i.1.ii"][0].text


def test_star_sections_letters_past_h_and_codes_without_brackets(tmp_path):
    doc = reader.read(star_style(str(tmp_path / "star.pdf")))
    assert refs(doc) == ["1", "2.A", "2.B", "2.C", "2.D", "2.E", "2.F", "2.G", "2.H", "2.I", "2.J",
                         "3.A.1", "3.A.2", "3.A.3"]       # the lead-in "A." heads the first exclusion
    assert "1. first item of a list inside B" in by_ref(doc)["2.B"][0].text
    assert reader._ROMAN_H.match("III - EXCLUSIONS").group(1) == "III"            # Star Comprehensive
    assert reader._CODE.search("Pre-Existing Diseases – Code Excl 01")


def test_sbi_letters_definitions_without_dots_and_parts(tmp_path):
    doc = reader.read(sbi_style(str(tmp_path / "sbi.pdf")))
    assert refs(doc) == ["A.1", "A.2", "B", "C.1", "D.1", "E.1", "F.I", "F.II",
                         "G.A.I", "G.A.II", "G.A.III", "G.B.I", "G.B.II", "H.A.I"]
    assert by_ref(doc)["D.1"][0].path[0] == "D .Renewal Benefit"
    assert "Excl 11" in by_ref(doc)["G.A.III"][0].text


def test_hdfc_ergo_section_letters_definitions_and_lettered_exclusions(tmp_path):
    doc = reader.read(hdfc_style(str(tmp_path / "hdfc.pdf")))
    assert refs(doc) == ["A.1.1", "Def. 1", "Def. 2", "A.1.2", "Def. 3", "B.1.1", "B.1.2",
                         "C.1.a", "C.1.b", "C.1.c"]
    assert "1. first item of a list" in by_ref(doc)["Def. 2"][0].text
    assert "Section B-2.9" in by_ref(doc)["C.1.c"][-1].text       # a wrapped list of references


def test_aditya_birla_parts_and_lettered_clause_numbers(tmp_path):
    doc = reader.read(abhi_style(str(tmp_path / "abhi.pdf")))
    assert refs(doc) == ["A", "B.1.1", "B.1.2", "B.2.1", "C.1", "C.1.1"]
    assert "C.1 of the Insured Person" in by_ref(doc)["C.1.1"][0].text


def test_bajaj_repeated_section_and_numbers_under_roman_headings(tmp_path):
    doc = reader.read(bajaj_style(str(tmp_path / "bajaj.pdf")))
    assert refs(doc) == ["A", "B.1", "B.2", "B.Specific.1", "C.1",
                         "D.I.1", "D.I.2", "D.II.1", "D.II.2", "D.II.3", "D.II.4", "D.III.5"]
    assert "3. Body Mass Index" in by_ref(doc)["D.II.2"][0].text          # a list inside clause 2
    assert by_ref(doc)["D.II.4"][0].text.startswith("4.Breach of law")


def test_icici_elevate_small_letter_sections_parts_and_a_heading_in_a_table(tmp_path):
    doc = reader.read(elevate_style(str(tmp_path / "elevate.pdf")))
    assert refs(doc) == ["a", "b", "c.i.1", "c.i.2", "c.ii.1", "c.ii.2", "d", "d.1", "d.2"]
    assert "d. Fallopian Tube Cancer" in by_ref(doc)["c.i.1"][0].text        # a list, not section d
    assert "Annexure II will become payable" in by_ref(doc)["c.ii.1"][0].text
    assert by_ref(doc)["d.1"][0].kind == "table" and "Excl01" in by_ref(doc)["d.1"][0].text


def test_manipalcigna_letter_roman_numbers_and_margin_text(tmp_path):
    doc = reader.read(manipal_style(str(tmp_path / "manipal.pdf")))
    assert refs(doc) == ["D.I.1", "D.I.2", "D.III.1.i", "E.I.1", "E.I.10", "E.I.12", "E.II.3"]   # "D Benefits" has no dot
    assert all("June 2025" not in p.text for p in doc.passages)              # the margin text is dropped


def test_a_numbered_line_in_lower_case_is_a_list_item():
    # Star Red Carpet's definition of a chronic condition: "1. It needs ..." is the first item of a list, not
    # a clause (until 2026-11-30 it was clause "1.1", and so were all the definitions after it)
    o = reader._Outline()
    assert o.offer("1. Definitions") and not o.offer("1. It needs ongoing or long-term monitoring")
    assert not o.offer("2. it needs ongoing or long-term control or relief of symptoms")
    assert o.ref() == ("1", "1")
    assert o.offer("2. COVERAGE") and o.offer("3. EXCLUSIONS")
    assert o.offer("1. Pre-Existing Diseases - Code Excl 01") and o.ref() == ("1", "3.1")


def test_a_heading_in_spaced_capitals_opens_a_section():
    # Star Red Carpet and Star Comprehensive: the list of ombudsman offices was clause 4.31 "Professional
    # Conduct" (2026-11-30)
    o = reader._Outline()
    assert o.offer("1. Definitions") and o.offer("2. CONDITIONS")
    assert o.offer("L I S T O F I N S U R A N C E O M B U D S M A N") and o.ref() == ("", "")
    assert o.path() == ["List of Insurance Ombudsman"]
    assert not o.offer("S T A N D A R D D E F I N I T I O N S")      # a part's spaced title is not one


def test_sbi_second_definitions_major_illness_and_a_line_of_references(tmp_path):
    from policy_factory import sbi_definitions_style
    doc = reader.read(sbi_definitions_style(str(tmp_path / "sbi3.pdf")))
    assert refs(doc) == ["A", "A.1", "A.2", "A.II.1", "A.II.2", "B", "C.1", "D.1"], refs(doc)
    major = [p for p in doc.passages if p.path and p.path[-1] == "MAJOR ILLNESS DEFINITION"]
    assert len(major) == 1 and "Cancer of specified severity" in major[0].text and not major[0].ref
    assert "medically necessary" in by_ref(doc)["C.1"][-1].text       # the Roman list in C.1 stays text
    assert "A Deductible does not reduce" in by_ref(doc)["D.1"][-1].text    # "C.3 ..., C.4 ..." is text


def test_a_table_heading_turned_on_its_side_is_read(tmp_path):
    # Star's tables of modern treatments (2026-11-27): the treatments' names stood sideways in the heading
    # row and were dropped with the margin's sideways text, leaving amounts under no names
    doc = reader.read(turned_heading_table(str(tmp_path / "turned.pdf")))
    [table] = [p for p in doc.passages if p.kind == "table"]
    assert "Sum Insured (Rs.) | Balloon Sinuplasty | Deep Brain Stimulation" in table.text, table.text
    assert "1,00,000/- | 60,000/- | 75,000/-" in table.text
    assert not any("Side Label" in p.text for p in doc.passages)          # the margin's line is still dropped


def test_sbi_specific_conditions_and_renewal_after_a_missing_letter(tmp_path):
    from policy_factory import sbi_conditions_style
    doc = reader.read(sbi_conditions_style(str(tmp_path / "sbi2.pdf")))
    assert refs(doc)[-7:] == ["H.A.I", "H.A.II.1", "H.B.I", "H.B.II", "H.B.III", "H.D.1", "H.D.2"]
    assert "read together as one document" in by_ref(doc)["H.B.I"][0].text     # the stray "I." is text
    # the complaints procedure is not part of the migration clause
    assert all("Stage 1" not in p.text for p in by_ref(doc)["H.D.2"])
    assert any("Stage 1" in p.text and p.path[-1] == "GRIEVANCE REDRESSAL PROCEDURE" for p in doc.passages)


def test_a_headings_letter_in_the_gap_goes_with_its_column():
    # SBI General, page 18 (2026-11-27): "B." of "B. SPECIFIC CONDITIONS" is set in the gap at x = 319, the
    # right column starts at 336, and "be" ends the left column's line; PyMuPDF's (block, line) numbers
    line = [(240, 72, 291, 81, "shall be", 10, 0, 5), (319, 73, 329, 82, "B.", 25, 0, 0),
            (336, 73, 370, 82, "SPECIFIC", 25, 1, 0), (374, 73, 420, 82, "CONDITIONS", 25, 1, 1)]
    assert reader._label_of_right(line, 336) == [line[1]]
    assert not reader._across(line, 336)
    other = [(240, 72, 291, 81, "shall be", 10, 0, 5), (319, 73, 329, 82, "B.", 10, 0, 6),
             (336, 73, 370, 82, "SPECIFIC", 25, 1, 0)]
    assert reader._label_of_right(other, 336) == []          # in the left column's block: stays there
    far = [(250, 73, 280, 82, "B.", 25, 0, 0), (336, 73, 370, 82, "SPECIFIC", 25, 1, 0)]
    assert reader._label_of_right(far, 336) == []            # not by the gap
    assert reader._label_of_right([w[:5] for w in line], 336) == []    # no block numbers: none


def test_a_reference_at_the_start_of_a_line_is_not_a_heading(tmp_path):
    from policy_factory import nivabupa_style, manipal_references
    doc = reader.read(nivabupa_style(str(tmp_path / "niva.pdf")))
    refs = by_ref(doc)
    # "... or Section" | "4.5 (Modern Treatments)." is part of 4.6; it had been read as the heading of 4.5
    assert any("b. The expenses are for the same condition." in p.text for p in refs["4.6"])
    assert all("same condition" not in p.text for p in refs["4.5"])
    # "6.3. 30-day waiting period" is a clause of its own; it had been read as part of 6.2
    assert any("Any illness within 30 days" in p.text for p in refs["6.3"])
    assert all("30 days" not in p.text for p in refs["6.2"])
    doc = reader.read(manipal_references(str(tmp_path / "manipal.pdf")))
    refs = by_ref(doc)
    assert [p.page for p in refs["D.I.13"]] == [1] and "daily cash amount" in refs["D.I.13"][0].text
    assert any("does not alter Our right" in p.text for p in refs["D.II.4"])
    assert any("reset each year" in p.text for p in refs["D.II.5"])
    assert "D.III.1.i" not in refs


def test_a_late_second_part_opens_under_a_section_numbered_without_one():
    # HDFC ERGO Medisure: exclusions 1 to 18 right under "SECTION D.", then "II. Specific Exclusions" with
    # its own 1 to 26; all 26 had been part of 18. Maternity (2026-12-01)
    o = reader._Outline()
    assert o.offer("SECTION A. PREAMBLE")
    assert o.offer("SECTION B. DEFINITIONS") and o.offer("I. Standard Definitions")
    assert o.offer("Def 1 Accident means a sudden, unforeseen and involuntary event")
    assert o.offer("SECTION C. BENEFITS COVERED") and o.offer("1. In-patient Hospitalization Expenses")
    assert o.offer("SECTION D. WAITING PERIOD & EXCLUSIONS")
    assert o.offer("1. Pre-existing Diseases: Code – Excl01:") and o.ref()[1] == "D.1"
    assert o.offer("2. Specified Disease/Procedure waiting period: Code – Excl02:") and o.ref()[1] == "D.2"
    assert o.offer("II. Specific Exclusions") and o.ref()[1] == "D.II"
    assert o.offer("1. Domiciliary hospitalization expenses") and o.ref()[1] == "D.II.1"
    assert o.offer("2. Co-payment: All person(s) named in the Schedule") and o.ref()[1] == "D.II.2"
    assert o.offer("SECTION E. GENERAL TERMS AND CLAUSES") and o.offer("I. Standard Terms & Clauses")
    assert o.ref()[1] == "E.I"


def test_merged_column_titles_stay_over_their_columns():
    # Star Red Carpet 2.J, floater limits (page 10, PyMuPDF's grid): "Cataract", the cancer group and "All
    # other major surgeries" each span a limit per person and a limit per policy period; with the merged
    # places dropped, "All other major surgeries" stood over the cancer limits 3,50,000 (2026-12-01)
    t = {(45, 115): "Sum Insured (Rs.)", (122, 115): "Cataract", (260, 115): "Cancer and others",
         (403, 115): "All other major surgeries"}
    sub = ["Limit per person (Rs.)", "Limit per policy period (Rs.)"] * 3
    xs = [45, 122, 192, 260, 327, 403, 481, 552]
    grid = [[(45, 115, 122, 266), (122, 115, 260, 224), None, (260, 115, 403, 224), None, (403, 115, 552, 224), None],
            [None] + [(xs[j], 224, xs[j + 1], 266) for j in range(1, 7)],
            [(xs[j], 266, xs[j + 1], 291) for j in range(7)],
            [(45, 291, 552, 316)] + [None] * 6]                                   # a note across the table
    values = ["10,00,000/-", "25,000/-", "45,000/-", "3,50,000/-", "6,00,000/-", "2,75,000/-", "4,50,000/-"]
    text = {**{c: s for c, s in zip(grid[1][1:], sub)}, **{c: v for c, v in zip(grid[2], values)},
            grid[3][0]: "Note: The limits are applicable for treatment of each disease / condition"}
    rows = reader._grid_rows(grid, lambda c: t.get(c[:2], text.get(c, "")))
    assert rows[0] == ["Sum Insured (Rs.)", "Cataract", "Cataract", "Cancer and others", "Cancer and others",
                       "All other major surgeries", "All other major surgeries"]
    assert rows[1] == [" "] + sub
    assert rows[2] == values and rows[2][5] == "2,75,000/-" and rows[0][5] == "All other major surgeries"
    assert len(rows[3]) == 1


def test_slivers_between_drawn_lines_add_no_cells():
    # United India's list of non-payable items: a grid of 5 columns, two of them slivers; the rows stay as
    # they were read before 2026-12-01
    grid = [[(57, 0, 62, 10), (62, 0, 555, 10), None, None, (555, 0, 561, 10)],
            [(57, 10, 83, 20), None, (83, 10, 237, 20), (237, 10, 561, 20), None],
            [(57, 20, 83, 30), None, (83, 20, 237, 30), (237, 20, 561, 30), None]]
    text = {grid[0][1]: "List 1", grid[1][0]: "1", grid[1][2]: "Baby Food", grid[1][3]: "Not Payable",
            grid[2][0]: "2", grid[2][2]: "Buds", grid[2][3]: "Not Payable"}
    assert reader._grid_rows(grid, lambda c: text.get(c, "")) == [["List 1"], ["1", "Baby Food", "Not Payable"],
                                                                 ["2", "Buds", "Not Payable"]]


def test_national_insurance_sections_and_appendices():
    # National Insurance's National Mediclaim Policy (2026-12-02): "1 RECITAL CLAUSE" ... "9 TABLE OF BENEFITS", no
    # dot and no "3" heading; before, everything from 8 on (grievances, the table of benefits, the appendices)
    # was part of definition 7.52, and "2. Any other medical treatment" (a list in 3.1.5) held 3.1.6 to 3.3.1
    o = reader._Outline()
    assert o.offer("1 RECITAL CLAUSE") and o.ref()[1] == "1"
    assert o.offer("2 OPERATIVE CLAUSE") and o.ref()[1] == "2"
    assert o.offer("3.1.5 Organ Donor’s Medical Expenses") and o.ref()[1] == "3.1.5"
    assert not o.offer("1. Cost of the organ to be transplanted.")
    assert not o.offer("2. Any other medical treatment or complication in respect of the organ donor")
    assert o.offer("3.1.6Ambulance Charges") and o.ref()[1] == "3.1.6"          # no space after the number
    assert o.offer("4 WAITING PERIOD - EXCLUSIONS") and o.ref()[1] == "4"         # 3 has no heading
    for n, title in ((5, "PERMANENT EXCLUSIONS"), (6, "CONDITIONS"), (7, "DEFINITION")):
        assert o.offer(f"{n} {title}") and o.ref()[1] == str(n)
    assert o.offer("7.52 Waiting Period means a period from the inception of this Policy") and o.ref()[1] == "7.52"
    assert o.offer("8 REDRESSAL OF GRIEVANCE") and o.ref()[1] == "8"
    assert o.offer("Appendix I") and o.path() == ["Appendix I"]
    assert not o.offer("Appendix-II) levied by the hospital.")
    # a list in capitals later in a wording is no section: "10 LEGGINGS" (New India), "1 AHMEDABAD" (Digit)
    o = reader._Outline()
    assert o.offer("1. PREAMBLE")
    assert not o.offer("10 LEGGINGS") and not o.offer("1 AHMEDABAD")


def _words(line, y):
    """Words (x0, y0, x1, y1, text) of a line given as [(x, text), ...]."""
    return [(x, y, x + 6 * len(t), y + 9, t) for x, t in line]


def test_a_list_in_two_columns_is_read_column_by_column():
    # National's 4.2: "a. Hypertension ... g. Fissure/Fistula in anus" side by side; the right column goes on
    # from the left one (iii. Two years: a. to f., then g. to t.)
    lines = [_words([(36, "f)"), (60, "List")], 100),
             _words([(36, "a."), (50, "Hypertension"), (320, "g."), (334, "Fissure")], 112),
             _words([(36, "b."), (50, "Diabetes"), (320, "h."), (334, "Piles")], 124),
             _words([(36, "c."), (50, "Cardiac"), (320, "i."), (334, "Sinusitis")], 136),
             _words([(36, "d."), (50, "Hernia"), (320, "malignancy")], 148),
             _words([(36, "Above"), (80, "diseases"), (300, "under"), (340, "4.2.f")], 160)]
    out = reader._list_columns(lines)
    text = [" ".join(w[4] for w in ln) for _b, _c, ln in out]
    assert text == ["f) List", "a. Hypertension", "b. Diabetes", "c. Cardiac", "d. Hernia", "g. Fissure",
                    "h. Piles", "i. Sinusitis", "malignancy", "Above diseases under 4.2.f"]
    # two labels on two lines are no columns
    assert [ln for _b, _c, ln in reader._list_columns(lines[:3])] == lines[:3]


def _outline_in(lines):
    o = reader._Outline()
    for ln in lines:
        assert o.offer(ln), ln
    return o


def test_national_2025_sections_with_a_full_stop():
    # National's 2025 wording (UIN NICHLIP25036V082425, 2026-12-02): "1 PREAMBLE", "2 DEFINITION", then
    # "3. BENEFITS COVERED UNDER THE POLICY", "4. WAITING PERIOD - EXCLUSIONS", "5 EXCLUSIONS"; before, 3 was
    # no section and its table went under definition 2.56, and "6. GENERAL TERMS AND CLAUSES" was part of 5.35
    o = _outline_in(["1 PREAMBLE", "2 DEFINITION", "2.56 Waiting Period means a period from the inception"])
    assert o.offer("3. BENEFITS COVERED UNDER THE POLICY") and o.ref()[1] == "3"
    assert o.offer("3.9.1 Day Care Procedure") and o.ref()[1] == "3.9.1"
    assert o.offer("4. WAITING PERIOD - EXCLUSIONS") and o.ref()[1] == "4"
    assert o.offer("5 EXCLUSIONS") and o.ref()[1] == "5"
    assert o.offer("5.35. Treatment taken outside the geographical limits of India") and o.ref()[1] == "5.35"
    assert o.offer("6. GENERAL TERMS AND CLAUSES") and o.ref()[1] == "6"
    # the style opens only at "1 ..." with no full stop: a wording that starts "1. PREAMBLE" is as before
    o = reader._Outline()
    assert o.offer("1. PREAMBLE") and not o.levels["W"].established


def _parts(cells, o):
    snap = lambda kind="table": {"kind": kind, "ref": o.ref()[1]}        # noqa: E731
    return [(m and m["ref"], rows) for rows, m in reader._table_headings(cells, o, snap)]


def test_clause_numbers_alone_in_the_first_cell_of_a_narrow_table():
    # National's sub-limits: rows "3.1 | Room Charges ... | Maximum ...", 3.1 to 3.8, each its own clause
    o = _outline_in(["1 PREAMBLE", "2 DEFINITION", "3. BENEFITS COVERED UNDER THE POLICY"])
    cells = ["Sub Limits applicable to broad heads as mentioned below.",
             "3.1 | Room Charges Room Rent ... up to 1% of Sum Insured | Maximum ... 25% of Sum Insured",
             "3.2 | Medical Practitioner’s Fees Fees for ... | Maximum ... 25% of Sum Insured"]
    parts = _parts(cells, o)
    assert [(ref, rows[0][:3]) for ref, rows in parts] == [("3", "Sub"), ("3.1", "3.1"), ("3.2", "3.2")]
    # a wider table stays whole: its values need the column titles above them (New India's 3.17.1 ... by band)
    o = _outline_in(["3.17 COVERAGE FOR MODERN TREATMENTS"])
    wide = ["S. NO. | TREATMENT | Up to 15L | 25L, 50L | 2CR, 3CR", "3.17.1 | Uterine Artery | 20% | 3 Lakhs | 5 Lakhs",
            "3.17.2 | Balloon Sinuplasty | 20% | 3 Lakhs | 5 Lakhs"]
    assert _parts(wide, o) == []
    # so does a table in an annexure, numbered on its own (HDFC ERGO's plan chart, "1.1 | Hospitalization")
    o = _outline_in(["Annexure C - Plan Chart"])
    assert _parts(["1.1 | Hospitalization | Covered", "1.2 | Home Health Care | Covered"], o) == []


def test_two_running_lines_on_one_row_are_running():
    # National's 2025 footer: "Page 9 of 19" a row of its own on pages 9 to 19, inside the address row on 1 to 8
    pages = [["National Insurance Co. Ltd.", f"Regd. & Head Office: Plot no. Page {i} of 19 UIN: NICHLIP25036V082425",
              "body " + "abcdefghijklmnopqrs"[i - 1]] for i in range(1, 9)]
    pages += [["National Insurance Co. Ltd.", "Regd. & Head Office: Plot no. UIN: NICHLIP25036V082425",
               f"Page {i} of 19", "body " + "abcdefghijklmnopqrs"[i - 1]] for i in range(9, 20)]
    running = reader.running_shapes(pages, 19)
    assert reader.shape("Regd. & Head Office: Plot no. Page 5 of 19 UIN: NICHLIP25036V082425") in running
    assert reader.shape("body e") not in running


def test_lists_under_their_own_titles_in_one_two_column_run():
    # National's 2025 4.2 (2026-12-02): "ii. One year Waiting Period" a. to c. left, d. e. right; then "iii. Two
    # years Waiting Period" a. to l. left, m. to t. right. Read as one run, the one-year list's d. and e. had
    # come after the two-year list's l.
    lines = [_words([(36, "ii."), (50, "One"), (70, "year"), (95, "Waiting"), (130, "Period")], 100),
             _words([(36, "a."), (50, "Benign"), (320, "d."), (334, "Mastoidectomy")], 112),
             _words([(36, "b."), (50, "Tonsillectomy"), (320, "e."), (334, "Tympanoplasty")], 124),
             _words([(36, "c."), (50, "Adenoidectomy")], 136),
             _words([(36, "iii."), (52, "Two"), (72, "years"), (100, "Waiting"), (135, "Period")], 148),
             _words([(36, "a."), (50, "Cataract"), (320, "m."), (334, "Gout")], 160),
             _words([(36, "b."), (50, "Refractive"), (320, "n."), (334, "Calculus")], 172),
             _words([(36, "e."), (50, "Hernia"), (320, "o."), (334, "Surgery")], 184)]
    text = [" ".join(w[4] for w in ln) for _b, _c, ln in reader._list_columns(lines)]
    assert text == ["ii. One year Waiting Period", "a. Benign", "b. Tonsillectomy", "c. Adenoidectomy",
                    "d. Mastoidectomy", "e. Tympanoplasty", "iii. Two years Waiting Period", "a. Cataract",
                    "b. Refractive", "e. Hernia", "m. Gout", "n. Calculus", "o. Surgery"]


def test_a_list_title_goes_with_its_items_when_a_clause_is_split():
    rows = [(8, "x" * 700), (8, "y" * 500), (8, "iii. Two years Waiting Period"), (8, "a. Cataract"),
            (8, "b. " + "z" * 300)]
    chunks = reader._chunks(rows)
    assert [c[0][1][:4] for c in chunks] == ["x" * 4, "iii."]
    # an item "ii. Medicines and drugs" in a list is no title: the split is where it was
    rows = [(8, "x" * 700), (8, "y" * 500), (8, "ii. Medicines and drugs"), (8, "iii. Diagnostic procedures"),
            (8, "z" * 300)]
    assert [len(c) for c in reader._chunks(rows)] == [4, 1]


def test_a_label_merged_down_the_first_column_is_given_on_each_row():
    # National's 2025 table of benefits (2026-12-03, on the Space): "In Built Features" beside six rows; the
    # five under the first read as labels with no value ("Organ Donor's hospitalisation expenses only")
    grid = [[(0, 0, 1, 1), (1, 0, 2, 1)], [(0, 1, 1, 4), (1, 1, 2, 2)], [None, (1, 2, 2, 3)], [None, (1, 3, 2, 4)],
            [(0, 4, 2, 5), None], [(0, 5, 1, 6), (1, 5, 2, 6)]]
    text = {grid[0][0]: "System of Medicine", grid[0][1]: "Allopathy and AYUSH",
            grid[1][0]: "In Built Features", grid[1][1]: "Pre hospitalisation - 45 days",
            grid[2][1]: "Organ Donor's hospitalisation expenses only", grid[3][1]: "Ambulance Charges - 1% of SI",
            grid[4][0]: "Others", grid[5][0]: "Pre Existing Disease", grid[5][1]: "after 3 years Waiting Period"}
    assert reader._grid_rows(grid, lambda c: text.get(c, "")) == [
        ["System of Medicine", "Allopathy and AYUSH"], ["In Built Features", "Pre hospitalisation - 45 days"],
        ["In Built Features", "Organ Donor's hospitalisation expenses only"],
        ["In Built Features", "Ambulance Charges - 1% of SI"], ["Others"],
        ["Pre Existing Disease", "after 3 years Waiting Period"]]
    # not a number over several rows of a wider table (SBI's day care procedures: "4 | 18 | Alzheimer's Disease")
    wide = [[(0, 0, 1, 2), (1, 0, 2, 1), (2, 0, 3, 1)], [None, (1, 1, 2, 2), (2, 1, 3, 2)]]
    text = {wide[0][0]: "4", wide[0][1]: "17", wide[0][2]: "Parkinson's Disease", wide[1][1]: "18",
            wide[1][2]: "Alzheimer's Disease"}
    assert reader._grid_rows(wide, lambda c: text.get(c, ""))[1] == ["18", "Alzheimer's Disease"]
