"""
eval_ocr.py - how well a scanned wording is read: make scans of listed wordings, read them by OCR, and
compare with reading the PDF's own text.

    python eval_ocr.py                                   the four wordings the OCR was tuned on
    python eval_ocr.py --held-out                        four others, not looked at while tuning
    python eval_ocr.py digit-arogya-sanjeevani --kind clean
    python eval_ocr.py --kind both

A scan is made from the wording in documents/ (python fetch_documents.py): each page is turned into a
grey picture at 200 dots per inch, saved as JPEG, and put into a PDF with no text, as a scanner does.
"clean" scans are straight; "tilted" ones are each turned by up to 1.2 degrees (the same angles on every
run), as from a copier or a scanning app. The scans go to results/ocr/ (not committed).

For each wording it reports: the clause numbers found in both readings, in the text only and in the scan
only; how alike the text of each shared clause is (the share of words in the same order, 1.000 = the
same); and how many of the numbers in each clause of the text are also in the same clause of the scan.
OCR takes 4 to 9 seconds a page (2026-11-28: more on pages in two columns, which are read one column at
a time), so the four default wordings (119 pages) took 13 minutes, the held-out ones (171 pages) 16.

The OCR was tuned on the four default wordings: their failures were looked at and fixed, so their counts
show what was fixed, not how well a new scan is read. The four held-out wordings (two printed in two
columns, two in one) were measured before the tuning and after it, and not looked at in between.
"""
import argparse
import difflib
import io
import os
import random
import re
import sys
import time

import reader

DEFAULT = ["digit-arogya-sanjeevani", "star-red-carpet", "sbi-arogya-supreme", "hdfcergo-medisure-super-top-up"]
HELD_OUT = ["manipalcigna-prohealth-prime", "star-comprehensive", "bajaj-health-guard", "uiic-individual-health"]
FOLDER = os.path.join("results", "ocr")
SCAN_DPI = 200
TILT = 1.2
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def make_scan(src: str, dst: str, kind: str) -> str:
    """An image-only copy of src (see the module text)."""
    import pymupdf
    from PIL import Image
    rnd = random.Random(1)
    out = pymupdf.open()
    with pymupdf.open(src) as pdf:
        for p in pdf:
            pix = p.get_pixmap(dpi=SCAN_DPI, colorspace=pymupdf.csGRAY, alpha=False)
            img = Image.frombytes("L", (pix.width, pix.height), pix.samples)
            if kind == "tilted":
                img = img.rotate(rnd.uniform(-TILT, TILT), fillcolor=255, resample=Image.BICUBIC)
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=75 if kind == "tilted" else 85)
            page = out.new_page(width=p.rect.width, height=p.rect.height)
            page.insert_image(page.rect, stream=buf.getvalue())
    out.save(dst)
    out.close()
    return dst


def by_ref(doc) -> dict:
    out = {}
    for p in doc.passages:
        if p.ref and p.kind != "template":
            out.setdefault(p.ref, []).append(p.text)
    return {k: " ".join(v) for k, v in out.items()}


def compare(text_doc, scan_doc) -> dict:
    a, b = by_ref(text_doc), by_ref(scan_doc)
    both = [r for r in a if r in b]
    alike, found, numbers = [], 0, 0
    for r in both:
        alike.append(difflib.SequenceMatcher(None, a[r].split(), b[r].split(), autojunk=False).ratio())
        left = _NUMBER.findall(b[r])
        for n in _NUMBER.findall(a[r]):
            numbers += 1
            if n in left:
                found += 1
                left.remove(n)
    alike.sort()
    return {"text": len(a), "scan": len(b), "both": len(both), "only_text": sorted(set(a) - set(b)),
            "only_scan": sorted(set(b) - set(a)), "alike": alike, "found": found, "numbers": numbers}


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Compare reading scans by OCR with reading the PDFs' text.")
    ap.add_argument("keys", nargs="*", help=f"wordings in documents/ (default: {', '.join(DEFAULT)})")
    ap.add_argument("--kind", choices=["clean", "tilted", "both"], default="tilted")
    ap.add_argument("--held-out", action="store_true", help=f"the held-out wordings: {', '.join(HELD_OUT)}")
    a = ap.parse_args(argv)
    import ocr
    if not ocr.available():
        print("OCR is not set up: run  python fetch_ocr_data.py  first.")
        return 1
    os.makedirs(FOLDER, exist_ok=True)
    kinds = ["clean", "tilted"] if a.kind == "both" else [a.kind]
    total = {"both": 0, "text": 0, "found": 0, "numbers": 0, "pages": 0, "seconds": 0.0}
    for key in a.keys or (HELD_OUT if a.held_out else DEFAULT):
        src = os.path.join("documents", f"{key}.pdf")
        if not os.path.isfile(src):
            print(f"{key}: not in documents/ (python fetch_documents.py)")
            continue
        text_doc = reader.read(src, doc_id="D1")
        for kind in kinds:
            dst = os.path.join(FOLDER, f"{key}-{kind}.pdf")
            if not os.path.isfile(dst):
                make_scan(src, dst, kind)
            t0 = time.perf_counter()
            scan_doc = reader.read(dst, doc_id="D1", ocr=True)
            seconds = time.perf_counter() - t0
            c = compare(text_doc, scan_doc)
            alike = c["alike"] or [0.0]
            print(f"{key} ({kind} scan, {scan_doc.pages} pages, {seconds:.0f} s, "
                  f"{seconds / scan_doc.pages:.1f} s a page; pages still without text: {scan_doc.pages_without_text})")
            print(f"  clause numbers: {c['both']} of the text's {c['text']} found in the scan; "
                  f"{len(c['only_text'])} only in the text, {len(c['only_scan'])} only in the scan")
            print(f"  words of shared clauses alike: median {alike[len(alike) // 2]:.3f}, lowest "
                  f"{', '.join(f'{x:.2f}' for x in alike[:3])}")
            print(f"  numbers of the text found in the same clause of the scan: {c['found']} of {c['numbers']}")
            for side in ("text", "scan"):
                refs = c[f"only_{side}"]
                if refs:
                    print(f"  only in the {side}: {', '.join(refs[:12])}{' ...' if len(refs) > 12 else ''}")
            for k in ("both", "text", "found", "numbers"):
                total[k] += c[k]
            total["pages"] += scan_doc.pages
            total["seconds"] += seconds
    if total["pages"]:
        print(f"all: clause numbers {total['both']} of {total['text']}; numbers {total['found']} of "
              f"{total['numbers']}; {total['pages']} pages in {total['seconds'] / 60:.1f} minutes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
