"""ocr.py, and reader.read(..., ocr=True) on synthetic scans (tests/policy_factory.py). The tests that run
the OCR itself need Tesseract's language file (python fetch_ocr_data.py) and are skipped without it."""
import re

import numpy as np
import pytest
from PIL import Image, ImageDraw

import ocr
import reader
from policy_factory import digit_style, numbered_policy, scanned

needs_ocr = pytest.mark.skipif(not ocr.available(), reason="no OCR language file: python fetch_ocr_data.py")


def word(text, line_start=True):
    return (10.0, 10.0, 20.0, 20.0, text, 0, 0, 0 if line_start else 1)


def test_misread_bullets_rules_and_roman_numbers_are_fixed():
    fixed = [w[4] for w in ocr.fix_words([word("|."), word("Il."), word("ll)"), word("l."), word("|"),
                                          word("|The"), word("|nrespect"), word("Exc115"), word("5.|", False),
                                          word("Il.", False), word("_", False),
                                          (31.0, 50.0, 1099.0, 62.0, "N4", 0, 0, 3),
                                          word("Def8"), word("Defii"), word("Defi2."), word("Definition"),
                                          word("Defii", False), word("meansthe", False), word("meansa", False),
                                          word("meanspirited", False), word("_—", False), word("—", False),
                                          word("§AYUSH", False), word("§", False), word(".", False),
                                          word(":", False), word("‘", False), word("5.", False)])]
    assert fixed == ["I.", "II.", "II)", "l.", "The", "Inrespect", "Exc115", "5.", "Il.",
                     "Def 8", "Def 11", "Def 12.", "Definition", "Defii", "means the", "means a", "meanspirited",
                     "—", "AYUSH", "5."]


def test_a_number_with_a_comma_before_a_title_is_a_heading_number():
    line = [(10.0, 10.0, 20.0, 20.0, "14,", 0, 0, 0), (22.0, 10.0, 60.0, 20.0, "Withdrawal", 0, 9, 0),
            (10.0, 30.0, 20.0, 40.0, "5,", 0, 1, 0), (22.0, 30.0, 40.0, 40.0, "10", 0, 1, 1)]
    assert [w[4] for w in ocr.fix_words(line)] == ["14.", "Withdrawal", "5,", "10"]


def test_the_words_of_one_ocr_line_get_its_height():
    words = [(45.6, 730.8, 49.9, 744.3, "5", 17, 3, 0), (59.5, 737.8, 88.5, 750.3, "AYUSH", 17, 3, 1),
             (92.4, 737.8, 107.9, 750.3, "Day", 17, 3, 2), (60.0, 747.6, 86.7, 761.3, "Health", 17, 5, 0)]
    assert ocr.fix_words(words) == [(45.6, 737.8, 49.9, 750.3, "5"), (59.5, 737.8, 88.5, 750.3, "AYUSH"),
                                    (92.4, 737.8, 107.9, 750.3, "Day"), (60.0, 747.6, 86.7, 761.3, "Health")]


def test_a_one_in_capitals_before_two_in_roman_is_roman_one():
    rows = ["C. BENEFITS COVERED UNDER THE POLICY", "1. COVERAGE", "1. Hospitalization", "text",
            "II. CUMULATIVE BONUS (CB)", "1. DEFINITIONS", "2. EXCLUSIONS", "II. Specific",
            "1. WAITING PERIODS", "D. EXCLUSIONS", "II. OTHERS"]
    assert ocr.first_roman(rows) == [1]


def test_ruled_lines_are_found_and_letters_are_not():
    img = np.full((800, 1000), 255, np.uint8)
    img[100:102, 50:700] = 0               # a rule across: 650 pixels
    img[100:500, 50:52] = 0                # a rule down: 400 pixels
    img[300:340, 400:404] = 0              # a letter's stroke: 40 pixels high
    img[600:604, 100:250] = 0              # an underline 150 pixels long: shorter than 0.6 inch at 300 dpi
    ink = img < 128
    across = ocr._segments(ocr._runs(ink, 180), 6)
    down = ocr._segments(ocr._runs(ink.T, 180), 6)
    assert [(round(y), a, b) for y, a, b, _r0, _r1 in across] == [(100, 50, 699)]
    assert [(round(x), a, b) for x, a, b, _c0, _c1 in down] == [(50, 100, 499)]


def lines_of_text(angle):
    img = Image.new("L", (1800, 2400), 255)
    d = ImageDraw.Draw(img)
    for k in range(30):
        y = 200 + 60 * k
        d.rectangle([150, y, 1650 - 200 * (k % 3), y + 25], fill=0)
    return np.asarray(img.rotate(angle, fillcolor=255, resample=Image.BICUBIC))


def test_the_angle_of_a_tilted_page_is_found():
    assert abs(ocr.skew(lines_of_text(1.0)) + 1.0) <= 0.1      # turned back by -1 degree
    assert abs(ocr.skew(lines_of_text(-2.3)) - 2.3) <= 0.1
    assert abs(ocr.skew(lines_of_text(0.0))) < 0.1             # a straight page is left alone


def test_ocr_is_off_unless_asked(tmp_path):
    path = scanned(digit_style(str(tmp_path / "d.pdf")), str(tmp_path / "scan.pdf"), pages=[0])
    doc = reader.read(path, "D1")
    assert doc.pages_without_text == [1] and doc.ocr_pages == [] and doc.passages == []


def test_without_the_language_file_pages_are_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(ocr, "available", lambda language="eng": False)
    doc = reader.read(numbered_policy(str(tmp_path / "n.pdf")), "D1", ocr=True)
    assert doc.pages_without_text == [4] and doc.ocr_pages == []
    assert any("fetch_ocr_data.py" in w for w in doc.warnings)


def refs(doc, last_page=None):
    seen = []
    for p in doc.passages:
        if p.ref and (last_page is None or p.page <= last_page) and (not seen or seen[-1] != p.ref):
            seen.append(p.ref)
    return seen


@pytest.fixture(scope="module")
def digit_pair(tmp_path_factory):
    folder = tmp_path_factory.mktemp("scan")
    text = digit_style(str(folder / "digit.pdf"))
    scan = scanned(text, str(folder / "digit-scan.pdf"), pages=[0, 1, 2], tilt=1.0)
    calls = []
    doc = reader.read(scan, "D1", ocr=True, progress=lambda done, total: calls.append((done, total)))
    return reader.read(text, "D1"), doc, calls


@needs_ocr
def test_a_tilted_scan_is_read_into_the_same_clauses(digit_pair):
    text, scan, calls = digit_pair
    assert scan.ocr_pages == [1, 2, 3] and scan.pages_without_text == []
    assert calls == [(0, 3), (1, 3), (2, 3), (3, 3)]
    assert refs(scan) == refs(text, last_page=3)
    assert any("read by OCR" in w for w in scan.warnings)
    assert all(p.ocr for p in scan.passages) and not any(p.ocr for p in text.passages)
    first = [p for p in scan.passages if p.ref == "C.I.2"][0]
    assert first.label == "Clause C.I.2 · Cataract Treatment · p. 1 · read by OCR: check against the page"


@needs_ocr
def test_amounts_and_the_ruled_table_survive_the_scan(digit_pair):
    text, scan, _calls = digit_pair
    by = {}
    for p in scan.passages:
        by.setdefault(p.ref or p.kind, []).append(p)
    assert "Rs.5000/-" in by["C.I.1"][0].text and "Rs.40,000/-" in by["C.I.2"][0].text
    tables = [[p.text for p in d.passages if p.kind == "table" and p.page == 3] for d in (text, scan)]
    lines = tables[1][0].splitlines()          # the text's table goes on over page 4, not in the scan
    assert lines == tables[0][0].splitlines()[:len(lines)]
    assert lines[1:] == ["Benefit | Limit", "Room rent | 2% of SI, max Rs. 5,000 per day",
                         "Cataract | 25% of SI or Rs. 40,000 per eye"]


@needs_ocr
def test_only_pages_without_text_are_read_by_ocr(tmp_path):
    import pymupdf
    text = digit_style(str(tmp_path / "d.pdf"))
    scan = scanned(text, str(tmp_path / "s.pdf"), pages=[1])
    mixed = pymupdf.open(text)
    mixed.delete_pages(list(range(1, mixed.page_count)))
    mixed.insert_pdf(pymupdf.open(scan))
    mixed.save(str(tmp_path / "mixed.pdf"))
    doc = reader.read(str(tmp_path / "mixed.pdf"), "D1", ocr=True, ocr_limit=5)
    assert doc.ocr_pages == [2]
    assert {p.page for p in doc.passages if p.ocr} == {2} and any(not p.ocr for p in doc.passages)
    assert any(re.match(r"D\.I\.1$", p.ref) for p in doc.passages)


@needs_ocr
def test_a_scan_in_two_columns_keeps_the_last_word_of_each_line(tmp_path):
    import pymupdf
    from policy_factory import two_column_policy
    text = two_column_policy(str(tmp_path / "two.pdf"))
    scan = scanned(text, str(tmp_path / "two-scan.pdf"))
    want = [r.text for r in sorted(reader._page_items(pymupdf.open(text)[0])[0], key=lambda r: r.key)]
    one = ocr.read_page(pymupdf.open(scan)[0])
    got = [r.text for r in sorted(reader._page_items(one[0], ocr=True)[0], key=lambda r: r.key)]
    one.close()
    assert want[0] == "SYNTHETIC HEALTH INSURANCE COMPANY LIMITED | POLICY WORDINGS"
    assert got[0] == "SYNTHETIC HEALTH INSURANCE COMPANY LIMITED POLICY WORDINGS"     # a "|" is dropped
    squeeze = lambda rows: [r.replace(" ", "") for r in rows]        # OCR read "means a" as "meansa"
    assert squeeze(got[1:-1]) == squeeze(want[1:-1])                 # each line whole, in its column


def test_light_print_on_a_dark_box_is_made_dark_on_white():
    img = Image.new("L", (1200, 600), 255)
    d = ImageDraw.Draw(img)
    d.rectangle([200, 100, 900, 220], fill=0)                    # a heading box, 700 x 120 pixels
    d.rectangle([300, 140, 330, 180], fill=255)                  # a light letter in it
    for k in range(8):                                           # bold words: dense strokes, small areas
        d.rectangle([100 + 120 * k, 400, 130 + 120 * k, 440], fill=0)
    gray = np.asarray(img)
    assert ocr.dark_boxes(gray) == [(200, 104, 904, 224)]              # to the 8-pixel grid's cells
    out = ocr.light_on_dark(gray)
    assert out[160, 315] == 0 and out[200, 600] == 255           # the letter dark, the box white
    assert (out[400:440, 100:130] == 0).all()                     # the bold words untouched


@needs_ocr
def test_a_heading_in_white_on_a_dark_box_is_read(tmp_path):
    import pymupdf
    path = str(tmp_path / "boxed.pdf")
    doc = pymupdf.open()
    p = doc.new_page(width=595, height=842)
    p.draw_rect(pymupdf.Rect(60, 80, 300, 115), color=(0.1, 0.2, 0.5), fill=(0.1, 0.2, 0.5))
    p.insert_text((80, 104), "2. COVERAGE", fontsize=16, color=(1, 1, 1))
    p.insert_text((60, 150), "The Company will pay the expenses listed below.", fontsize=10)
    doc.save(path)
    one = ocr.read_page(pymupdf.open(scanned(path, str(tmp_path / "boxed-scan.pdf")))[0])
    rows = [r.text for r in reader._page_items(one[0], ocr=True)[0]]
    one.close()
    assert rows[:2] == ["2. COVERAGE", "The Company will pay the expenses listed below."]


def outline(scan, lines):
    o = reader._Outline()
    o.scan = scan
    return [o.offer(t) for t in lines], o


def test_on_a_scan_one_misread_heading_number_does_not_stop_the_count():
    lines = ["1. Room Rent means the charges for a room", "3. Co-payment means a share of the claim",
             "4. Day Care means treatment in a day"]
    assert outline(False, lines)[0] == [True, False, False]
    assert outline(True, lines)[0] == [True, True, True]
    defs = ["Def 1 Accident means a sudden event", "Def 3 AYUSH Hospital means a hospital",
            "Def 4 Cashless facility means payment"]
    assert outline(False, defs)[0] == [True, False, False]
    assert outline(True, defs)[0] == [True, True, True]
    fresh = ["A. GENERAL TERMS", "I. Standard Terms"] + [f"{n}. Term {n}" for n in range(1, 5)] + [
        "II. Specific Terms & clauses", "2. Reasonable Care", "3. Notice of Charge"]      # its "1." was lost
    assert outline(False, fresh)[0][-3:] == [True, False, False]
    assert outline(True, fresh)[0][-3:] == [True, True, True]


def test_misread_heading_numbers_on_a_scan_are_put_right():
    _done, o = outline(True, ["B. DEFINITIONS"])
    assert reader._scan_heading(o, "l. Standard Definitions") == "I. Standard Definitions"
    o.levels["a"].last = 11
    assert reader._scan_heading(o, "l. the letter after k") == "l. the letter after k"
    _done, o = outline(True, ["3. EXCLUSIONS"] + [f"{n}. Exclusion number {n}" for n in range(1, 11)])
    assert reader._scan_heading(o, "II. Excluded Providers") == "11. Excluded Providers"
    _done, o = outline(True, ["A. GENERAL TERMS", "I. Standard Terms"] + [f"{n}. Term {n}" for n in range(1, 11)])
    assert ("R", "I") in [e[:2] for e in o.stack]
    assert reader._scan_heading(o, "II. Specific Terms") == "II. Specific Terms"


def test_two_columns_are_found_in_a_page_image_and_short_lines_are_not():
    two = Image.new("L", (2480, 3508), 255)
    one = Image.new("L", (2480, 3508), 255)
    for k in range(40):
        y = 300 + 70 * k
        ImageDraw.Draw(two).rectangle([150, y, 1150, y + 30], fill=0)          # left column
        ImageDraw.Draw(two).rectangle([1300, y, 2300, y + 30], fill=0)         # right column
        ImageDraw.Draw(one).rectangle([150, y, 1100 - 10 * (k % 5), y + 30], fill=0)
    ImageDraw.Draw(two).rectangle([150, 200, 2300, 240], fill=0)               # a heading across the page
    x0, x1, cross = ocr.column_gap(np.asarray(two))
    assert 1150 < x0 < x1 <= 1300 and cross[220] and not cross[310]
    assert ocr.column_gap(np.asarray(one)) is None
