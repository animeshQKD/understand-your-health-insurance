"""
inspect_documents.py - how PyMuPDF sees each policy wording, before the reader of project 2 is adapted.

    python inspect_documents.py                      every PDF in documents/
    python inspect_documents.py path\\to\\file.pdf     one file

For each document it reports:
  * pages, and pages with (almost) no text: those would need OCR;
  * running lines (headers and footers repeated on most pages, e.g. the UIN line), which the reader
    must drop so they do not end up inside passages;
  * clause headings, by numbering style: "4.1", "C.I.1" (letter + Roman), "III.A.1.2" (Roman +
    letter), and exclusion codes "Excl01": the reader must recognise every style to give each passage
    its clause;
  * tables PyMuPDF finds (rows x columns and the first row), since sub-limits and the Table of Benefits
    must keep their rows and columns. A cell's text is rebuilt from the words inside the cell: PyMuPDF's
    own table text loses the spaces between words in some PDFs ("TypeofClaim"; seen in the Go Digit and
    ICICI wordings, 2026-11-23);
  * exclusion codes, also when the document misprints them: the ICICI wording has "Excl0l" (a letter l)
    and "Exc116" (a digit 1) for Excl01 and Excl16. They are reported as printed.

It writes documents/report.txt (send it back: these are public documents) and documents/<name>.txt,
the plain text of each document in reading order, for reference. Nothing is sent anywhere.
"""
import argparse
import glob
import os
import re
import sys
from collections import Counter

FILES_VERSION = "2026-11-23a"

FOLDER = "documents"
MIN_CHARS = 50                         # fewer characters of text on a page: probably a scan

STYLES = {
    "numbered (4.1)": re.compile(r"^\s*(\d{1,2}(?:\.\d{1,2}){1,3})\.?\s+(?=[A-Z(\"'‘])"),
    "letter + Roman (C.I.1)": re.compile(r"^\s*([A-H]\.(?:[IVX]{1,4})(?:\.\d{1,2}){0,3})\.?\s+(?=[A-Z(])"),
    "Roman + letter (III.A.1.2)": re.compile(r"^\s*((?:[IVX]{1,4})\.[A-H](?:\.\d{1,2}){0,3})\.?\s+(?=[A-Z(])"),
}
# "Excl01", "Excl 01", and the misprints "Excl0l", "Exc116", "ExcIl2" (l, 1 and I confused)
EXCL_CODE = re.compile(r"\bExc[l1I]\s?-?\s?([0-9lI]{2})\b")


def excl_code(printed_digits: str) -> str:
    """'0l' -> '01', 'I6' -> '16'."""
    return printed_digits.replace("l", "1").replace("I", "1")


def page_lines(page) -> list[str]:
    return [ln.strip() for ln in page.get_text("text", sort=True).splitlines() if ln.strip()]


def shape(line: str) -> str:
    """A line with every run of digits replaced by one '#' and spaces collapsed, so that "Page 9 of 25"
    and "Page 10 of 25" are the same running line. (Replacing each digit separately split them, measured
    on the Go Digit, ICICI and United India wordings on 2026-11-23.)"""
    return re.sub(r"\s+", " ", re.sub(r"\d+", "#", line)).strip()


def running_lines(pages: list[list[str]], share: float = 0.5) -> list[tuple[str, int]]:
    """[(the line as first printed, number of pages)] for lines whose shape appears on at least `share`
    of the pages."""
    if len(pages) < 3:
        return []
    count, first = Counter(), {}
    for lines in pages:
        for sh in {shape(ln) for ln in lines}:
            count[sh] += 1
        for ln in lines:
            first.setdefault(shape(ln), ln)
    need = max(2, int(share * len(pages) + 0.999))
    return sorted(((first[sh], n) for sh, n in count.items() if n >= need), key=lambda x: -x[1])


def clause_headings(pages: list[list[str]], skip: set) -> dict:
    """{style: [(page number, id, the heading line)]}; running lines are skipped."""
    found = {s: [] for s in STYLES}
    for pno, lines in enumerate(pages, 1):
        for ln in lines:
            if shape(ln) in skip:
                continue
            for style, rx in STYLES.items():
                m = rx.match(ln)
                if m:
                    found[style].append((pno, m.group(1), ln[:80]))
                    break
    return found


def cell_text(page, bbox) -> str:
    """The words inside a table cell, joined with spaces ('' for a merged cell)."""
    if not bbox:
        return ""
    import pymupdf
    return " ".join(w[4] for w in page.get_text("words", clip=pymupdf.Rect(bbox), sort=True))


def tables_of(doc, limit: int = 200) -> list[dict]:
    out = []
    for pno, page in enumerate(doc, 1):
        try:
            tabs = page.find_tables().tables
        except Exception as e:  # noqa: BLE001 - report it, go on
            out.append({"page": pno, "error": f"{type(e).__name__}: {str(e)[:80]}"})
            continue
        for t in tabs:
            first = [cell_text(page, c)[:30] for c in (t.rows[0].cells if t.rows else [])]
            out.append({"page": pno, "rows": t.row_count, "cols": t.col_count, "first_row": first})
            if len(out) >= limit:
                return out
    return out


def inspect(path: str, text_out: str | None = None) -> str:
    import pymupdf
    name = os.path.splitext(os.path.basename(path))[0]
    with pymupdf.open(path) as doc:
        pages = [page_lines(p) for p in doc]
        chars = [sum(len(ln) for ln in lines) for lines in pages]
        tables = tables_of(doc)
        if text_out:
            with open(text_out, "w", encoding="utf-8") as f:
                for pno, lines in enumerate(pages, 1):
                    f.write(f"\n===== page {pno}\n" + "\n".join(lines) + "\n")
    run = running_lines(pages)
    heads = clause_headings(pages, {shape(ln) for ln, _ in run})
    printed = [m.group(0) for lines in pages for ln in lines for m in EXCL_CODE.finditer(ln)]
    codes = sorted({excl_code(EXCL_CODE.match(x).group(1)) for x in printed})
    misprints = sorted({x for x in printed if not re.fullmatch(r"Excl\s?-?\s?\d{2}", x)})
    empty = [i for i, c in enumerate(chars, 1) if c < MIN_CHARS]
    out = [f"=== {name}  ({len(pages)} pages, {sum(chars):,} characters of text)"]
    out.append(f"pages with almost no text (OCR needed?): {empty if empty else 'none'}")
    out.append(f"running lines ({len(run)}):")
    out += [f"   on {n} pages: {ln[:100]}" for ln, n in run[:8]]
    for style, items in heads.items():
        if items:
            ids = [i for _p, i, _l in items]
            out.append(f"clause headings, {style}: {len(items)}; first: {', '.join(ids[:12])}"
                       + (f"; last: {', '.join(ids[-4:])}" if len(ids) > 12 else ""))
            out += [f"   p{p}: {line}" for p, _i, line in items[:4]]
    if not any(heads.values()):
        out.append("clause headings: none recognised")
    out.append(f"exclusion codes: {', '.join('Excl' + c for c in codes) if codes else 'none'}")
    missing = [f"Excl{i:02d}" for i in range(1, 19) if f"{i:02d}" not in codes] if codes else []
    if missing:
        out.append(f"   not found of the standard Excl01-Excl18: {', '.join(missing)}")
    if misprints:
        out.append(f"   misprinted in the document: {', '.join(misprints)}")
    good = [t for t in tables if "rows" in t]
    out.append(f"tables found by PyMuPDF: {len(good)}" +
               (f" (on pages {sorted({t['page'] for t in good})})" if good else ""))
    out += [f"   p{t['page']}: {t['rows']} x {t['cols']}, first row: {t['first_row']}" for t in good[:10]]
    out += [f"   p{t['page']}: table search failed: {t['error']}" for t in tables if "error" in t][:3]
    return "\n".join(out)


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", help="PDF files (default: every PDF in documents/)")
    a = ap.parse_args(argv)
    paths = a.paths or sorted(glob.glob(os.path.join(FOLDER, "*.pdf")))
    if not paths:
        print("No PDF found: run  python fetch_documents.py  first.")
        return 1
    parts = []
    for p in paths:
        try:
            parts.append(inspect(p, os.path.splitext(p)[0] + ".txt"))
        except Exception as e:  # noqa: BLE001
            parts.append(f"=== {p}: could not be read ({type(e).__name__}: {e})")
    report = "\n\n".join(parts)
    print(report)
    os.makedirs(FOLDER, exist_ok=True)
    with open(os.path.join(FOLDER, "report.txt"), "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(f"\nSaved {os.path.join(FOLDER, 'report.txt')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
