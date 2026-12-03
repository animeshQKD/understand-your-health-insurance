"""fetch_documents.py and inspect_documents.py, offline: a fake download and synthetic PDFs."""
import json
import os
from pathlib import Path

import pytest

import fetch_documents as fd
import inspect_documents as ins
from policy_factory import numbered_policy, quirky_policy, roman_policy


# ---------------- the list

FIRST = ["icici-arogya-sanjeevani", "digit-arogya-sanjeevani", "uiic-individual-health"]


CHECKED_LATER = {"tataaig-medicare-premier", "star-red-carpet", "sbi-arogya-supreme", "hdfcergo-optima-secure",
                 "bajaj-health-guard",
                 # read and checked on 2026-11-30, 5 questions each on 2026-12-01 (reading_questions.json)
                 "newindia-mediclaim", "hdfcergo-medisure-super-top-up"}
# their reading changed on 2026-12-01 (Medisure's "II. Specific Exclusions", tables with a two-row heading),
# and the passages it changed were checked against the PDFs that day
READ_AGAIN = {"star-red-carpet", "tataaig-medicare-premier", "hdfcergo-medisure-super-top-up"}
# added on 2026-12-02: National Insurance's 2025 wording, read and checked that day (5 questions in
# reading_questions.json)
ADDED = {"nic-national-mediclaim"}


def test_the_shipped_list_is_valid():
    items = fd.load_list()
    keys = [d["key"] for d in items]
    assert keys[:3] == FIRST and len(keys) == 17
    assert [d.get("download", "script") for d in items[:3]] == ["by hand", "script", "by hand"]
    assert [d["uin"] for d in items[:3]] == ["ICIHLIP25041V022425", "GODHLIP24179V022324", "UIIHLIP24089V052324"]
    for d in items:
        # what the app's list (catalogue.py) needs of each wording
        assert d["insurer"] and d["product"] and d["short"] and d["type"] and d["why"] and len(d["short"]) <= 40
        assert fd.UIN.fullmatch(d["uin"]), d["key"]
        # a wording is offered only once its reading was checked: the first three on 2026-11-23, five of the
        # held-out ones on 2026-11-30 (after 30 questions each on 2026-11-27) and two more; not yet the other six
        assert d.get("checked") == ("2026-11-23" if d["key"] in FIRST else "2026-12-01" if d["key"] in READ_AGAIN
                                    else "2026-12-02" if d["key"] in ADDED
                                    else "2026-11-30" if d["key"] in CHECKED_LATER else None), d["key"]
    assert len({d["insurer"] for d in items}) == 14
    assert all(d["uin"] for d in items)                        # every UIN was read in its PDF


def test_new_wordings_are_not_offered_yet(tmp_path):
    import catalogue
    folder = tmp_path / "documents"
    folder.mkdir()
    for key in ("star-comprehensive", "digit-arogya-sanjeevani"):
        numbered_policy(str(folder / f"{key}.pdf"))
    # star-comprehensive has no "checked" date; digit's file here is not the checked file (its SHA-256)
    assert catalogue.entries(folder=str(folder)) == []
    items = json.loads(Path("documents.json").read_text(encoding="utf-8"))
    for d in items:
        if d["key"] == "digit-arogya-sanjeevani":
            d["sha256"] = catalogue._sha256(str(folder / "digit-arogya-sanjeevani.pdf"))
    (tmp_path / "list.json").write_text(json.dumps(items), encoding="utf-8")
    assert [e["key"] for e in catalogue.entries(str(tmp_path / "list.json"), str(folder))] == ["digit-arogya-sanjeevani"]


def test_every_listed_wording_records_the_checked_file():
    # 2026-12-01: the Space gets the files from a private dataset and must know the checked file
    items = json.loads(Path("documents.json").read_text(encoding="utf-8"))
    for d in items:
        assert bool(d.get("checked")) == bool(d.get("sha256")), d["key"]
        assert not d.get("sha256") or len(d["sha256"]) == 64, d["key"]


def test_a_file_that_is_not_the_checked_one_is_reported(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "documents").mkdir()
    numbered_policy(str(tmp_path / "documents" / "a.pdf"))
    (tmp_path / "documents.json").write_text(json.dumps(
        [{"key": "a", "url": "https://x/a", "download": "by hand", "uin": "SYNHLIP26001V012627", "sha256": "0" * 64}]))
    assert fd.main(["--check"]) == 1 and "NOT THE CHECKED FILE" in capsys.readouterr().out
    assert fd.main([]) == 1 and "NOT THE CHECKED FILE" in capsys.readouterr().out


def test_the_uin_in_the_file_against_the_list(tmp_path):
    path = numbered_policy(str(tmp_path / "n.pdf"))
    assert fd.uins_in(path) == ["SYNHLIP26001V012627"]
    assert fd.uins_in(str(tmp_path / "none.pdf")) == []
    assert fd.uin_note("SYNHLIP26001V012627", ["SYNHLIP26001V012627"]) == "UIN as listed"
    assert fd.uin_note("A", ["A", "B"]) == "UIN as listed (the file also shows B)"
    assert fd.uin_note("A", ["B"]) == "UIN DIFFERS: the file shows B, the list says A"
    assert fd.uin_note("", ["B", "C"]) == "no UIN in the list; the file shows B, C"
    assert fd.uin_note("A", []) == "no UIN found in the file"
    folder = str(tmp_path / "documents")
    body = Path(path).read_bytes()
    items = [{"key": "same", "url": "https://x/1.pdf", "uin": "SYNHLIP26001V012627"},
             {"key": "other", "url": "https://x/2.pdf", "uin": "SYNHLIP26099V012627"},
             {"key": "todo", "url": "https://x/3.pdf", "uin": ""}]
    manifest, lines = fd.fetch_all(items, lambda u: _Resp(200, body), folder=folder)
    assert lines[0].endswith("; UIN as listed")
    assert lines[1].endswith("; UIN DIFFERS: the file shows SYNHLIP26001V012627, the list says SYNHLIP26099V012627")
    assert lines[2].endswith("; no UIN in the list; the file shows SYNHLIP26001V012627")
    assert manifest["todo"]["uin_in_file"] == ["SYNHLIP26001V012627"]


def test_main_returns_1_when_a_uin_differs(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "documents").mkdir()
    numbered_policy(str(tmp_path / "documents" / "a.pdf"))
    (tmp_path / "documents.json").write_text(json.dumps(
        [{"key": "a", "url": "https://x/a", "download": "by hand", "uin": "SYNHLIP26099V012627"}]))
    assert fd.main([]) == 1 and "UIN DIFFERS" in capsys.readouterr().out


def test_list_errors(tmp_path):
    p = tmp_path / "l.json"
    p.write_text(json.dumps([{"key": "a", "url": "https://x/a.pdf"}, {"key": "a", "url": "https://x/b.pdf"}]))
    with pytest.raises(ValueError, match="different"):
        fd.load_list(str(p))
    p.write_text(json.dumps([{"key": "a", "url": "http://x/a.pdf"}]))
    with pytest.raises(ValueError, match="https"):
        fd.load_list(str(p))
    p.write_text(json.dumps([{"key": "a", "url": "https://x/a.pdf", "download": "browser"}]))
    with pytest.raises(ValueError, match="by hand"):
        fd.load_list(str(p))


# ---------------- downloading

class _Resp:
    def __init__(self, status, content):
        self.status_code, self.content = status, content


def test_fetch_keeps_only_pdfs_and_writes_a_manifest(tmp_path):
    pdf = numbered_policy(str(tmp_path / "src.pdf"))
    body = Path(pdf).read_bytes()
    answers = {"https://x/good.pdf": _Resp(200, body), "https://x/page.pdf": _Resp(200, b"<html>login</html>"),
               "https://x/gone.pdf": _Resp(404, b"")}
    items = [{"key": "good", "url": "https://x/good.pdf", "uin": "U1"},
             {"key": "page", "url": "https://x/page.pdf"}, {"key": "gone", "url": "https://x/gone.pdf"}]
    folder = str(tmp_path / "documents")
    manifest, lines = fd.fetch_all(items, lambda u: answers[u], folder=folder)
    assert lines[0].startswith("good: ok (downloaded), 4 pages")
    assert "not a PDF" in lines[1] and "HTTP 404" in lines[2]
    assert not os.path.exists(os.path.join(folder, "page.pdf"))
    m = json.loads(Path(folder, "manifest.json").read_text(encoding="utf-8"))
    assert m["good"]["pages"] == 4 and len(m["good"]["sha256"]) == 64 and m["good"]["uin"] == "U1"
    # the same file again: no warning; a different file: CHANGED
    _, lines = fd.fetch_all(items[:1], lambda u: answers[u], folder=folder)
    assert "CHANGED" not in lines[0]
    other = roman_policy(str(tmp_path / "other.pdf"))
    _, lines = fd.fetch_all(items[:1], lambda u: _Resp(200, Path(other).read_bytes()), folder=folder)
    assert "CHANGED since it was last recorded" in lines[0]
    _, lines = fd.fetch_all(items, None, folder=folder, check_only=True)
    assert lines == ["good: here, 3 pages", "page: missing", "gone: missing"]


def test_too_large_is_refused(monkeypatch):
    monkeypatch.setattr(fd, "MAX_MB", 0)
    with pytest.raises(RuntimeError, match="larger than"):
        fd.download(lambda u: _Resp(200, b"%PDF-1.7 x"), "https://x")


# ---------------- inspecting

def test_inspect_a_numbered_policy(tmp_path):
    path = numbered_policy(str(tmp_path / "numbered.pdf"))
    report = ins.inspect(path, str(tmp_path / "numbered.txt"))
    assert "(4 pages" in report
    assert "pages with almost no text (OCR needed?): [4]" in report
    assert "on 3 pages: Synthetic Health Policy | UIN: SYNHLIP26001V012627 | Page 1 of 4" in report   # the footer
    assert "clause headings, numbered (4.1): 3; first: 4.1, 4.2, 6.3" in report
    assert "tables found by PyMuPDF: 1 (on pages [3])" in report
    assert "4 x 2, first row: ['Benefit', 'Limit']" in report
    text = (tmp_path / "numbered.txt").read_text(encoding="utf-8")
    assert "===== page 2" in text and "twenty four (24) months" in text


def test_inspect_letter_and_roman_numbering(tmp_path):
    report = ins.inspect(roman_policy(str(tmp_path / "roman.pdf")))
    assert "letter + Roman (C.I.1): 4; first: C.I.1, C.I.3, D.I.1, D.I.3" in report
    assert "Roman + letter (III.A.1.2): 1; first: III.A.1.2" in report
    assert "exclusion codes: Excl01, Excl02" in report
    assert "numbered (4.1)" not in report


def test_inspect_spaceless_tables_and_misprinted_codes(tmp_path):
    import pymupdf
    path = quirky_policy(str(tmp_path / "quirky.pdf"))
    page = pymupdf.open(path)[0]
    table = page.find_tables().tables[0]
    # PyMuPDF's own cell text: up to 2.1 it dropped the spaces; 2.2 keeps them (found 2026-12-03, before the
    # tests ran on GitHub, which installs the newest). The report rebuilds the cells from the words either way
    assert table.extract()[0] in (["SlNo", "TypeofClaim"], ["Sl No", "Type of Claim"])
    report = ins.inspect(path)
    assert "first row: ['Sl No', 'Type of Claim']" in report               # rebuilt from the words
    assert "exclusion codes: Excl01, Excl16, Excl17" in report
    assert "misprinted in the document: Exc116, Excl0l" in report
    assert ins.excl_code("0l") == "01" and ins.excl_code("I6") == "16"


def test_running_lines_need_three_pages():
    assert ins.running_lines([["a"], ["a"]]) == []
    assert ins.running_lines([["UIN 1", "x"], ["UIN 2", "y"], ["UIN 3", "z"]]) == [("UIN 1", 3)]


def test_page_numbers_of_one_and_two_digits_are_one_running_line():
    pages = [[f"Policy Wording (UIN ABC123) Page {n} of 25", "y" * n] for n in range(1, 26)]
    assert ins.running_lines(pages) == [("Policy Wording (UIN ABC123) Page 1 of 25", 25)]
    pages = [[str(n), "x" * n] for n in range(1, 43)]            # a bare page number, 1 to 42
    assert ins.running_lines(pages) == [("1", 42)]


def test_main_without_documents(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert ins.main([]) == 1 and "fetch_documents.py" in capsys.readouterr().out


def test_documents_saved_by_hand(tmp_path):
    folder = str(tmp_path / "documents")
    os.makedirs(folder)
    items = [{"key": "hand", "url": "https://x/page", "download": "by hand", "uin": "U2"},
             {"key": "blocked", "url": "https://x/blocked.pdf"}]
    never = lambda u: pytest.fail("a document saved by hand must not be downloaded")   # noqa: E731
    _, lines = fd.fetch_all(items[:1], never, folder=folder)
    assert lines == [f"hand: MISSING - open https://x/page in your browser and save the PDF as {os.path.join(folder, 'hand.pdf')}"]
    Path(folder, "hand.pdf").write_text("<html>a web page</html>")
    _, lines = fd.fetch_all(items[:1], never, folder=folder)
    assert "is not a PDF" in lines[0]
    numbered_policy(os.path.join(folder, "hand.pdf"))
    roman_policy(os.path.join(folder, "blocked.pdf"))
    manifest, lines = fd.fetch_all(items, lambda u: _Resp(403, b""), folder=folder)
    assert lines[0].startswith("hand: ok (saved by hand), 4 pages")
    assert lines[1].startswith("blocked: ok (download failed (RuntimeError: HTTP 403); using the copy saved by hand), 3 pages")
    assert manifest["hand"]["source"] == "saved by hand" and manifest["hand"]["uin"] == "U2"


def test_main_returns_1_when_something_is_missing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "documents.json").write_text(json.dumps([{"key": "a", "url": "https://x/a", "download": "by hand"}]))
    assert fd.main([]) == 1
