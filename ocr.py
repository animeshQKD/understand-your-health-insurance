"""
ocr.py - read a scanned page (a picture of the page, with no text in the PDF) by OCR.

    if ocr.available():
        one = ocr.read_page(page)        # a one-page PDF of the same size: OCR words and ruled lines
        rows, tables = reader._page_items(one[0], ocr=True)

The OCR is Tesseract, which PyMuPDF has built in: it needs only Tesseract's language file for English,
eng.traineddata (python fetch_ocr_data.py puts it in tessdata/), not the Tesseract program. The file is
looked for in $TESSDATA_PREFIX, then in tessdata/ next to this file, then in a Tesseract installed on the
computer.

What the trials on scans of the Go Digit, Star Red Carpet, SBI Arogya Supreme and HDFC ERGO Medisure
wordings showed (2026-11-27 and 28; python eval_ocr.py), and what is done about it:

  * Headings printed in orange or yellow turn very light in a grey scan, and Tesseract dropped them
    ("A. PREAMBLE", the running header and footer). Each pixel is given its darkest colour channel
    (coloured ink on white turns dark) and light grey is darkened (value**3).
  * Ruled tables are only pixels in a scan: PyMuPDF finds no table, and Tesseract reads the rules as
    "|", "[" and "_" ("| 5. |BUDS(NotPayable)"). Straight lines at least 0.6 inch long and at most
    1 mm thick are found in the image (at 0.5 mm, Star's bold rules between the rows of a table were
    missed, and its table of modern treatments was not found), erased before the OCR, and drawn on the
    OCR page as lines, so that the reader finds the table as in a PDF with text (Go Digit's Annexure I:
    the same 48 rows of 2 cells).
  * A page scanned a little askew (1 degree) broke every line into pieces, because the reader groups
    words into lines by their height on the page. The angle that makes the lines of text level is
    found on a small copy of the page (to about 0.05 degree) and the page is turned back first.
  * Star prints its section headings in white on dark boxes ("2. COVERAGE"), which Tesseract did not
    read; without them every clause after section 1 had the wrong number. Dark boxes are found and
    inverted first (dark_boxes, light_on_dark).
  * On a page in two columns with a narrow gap, Tesseract read lines of both columns as one ("C. If the
    Insured Person is continuously" came out as "a. Fie Ae . y"). The gap is found in the picture
    (column_gap), and the two columns are read as two pictures (the lines across the gap, such as a
    heading, with the left one), laid on one page. Star's and SBI's pages took 6.3 and 9.3 seconds on
    average (2026-11-28), Go Digit's and HDFC ERGO's, in one column, 6.0 and 5.2.
  * 300 dots per inch: at 200 the OCR took 3.9 s a page instead of 4.9 s but misread more. Tesseract's
    more accurate English model (tessdata_best) took three times as long on SBI's first page and read
    the same "Breakinpolicymeansthe" and "44. DreaDone Exenses" as the fast one: not used.
  * Words that Tesseract misreads in policy wordings are corrected in fix_words below; a number as read
    is never changed (Go Digit itself prints "Code- Exc115": its text says so too). Tesseract's block
    and line numbers are dropped: they are not the PDF's, and the reader's rules for two columns took
    them for the PDF's.
  * One misread heading number stopped the reader's count ("5 AYUSH Day Care Centre" read without its 5:
    definitions 6 to 64 of SBI's scan were then not headings): on a page read by OCR the reader accepts a
    heading one number further on, a "2" as the first under a heading, and "Def 3" after "Def 1"; it
    reads "l." as Roman "I." and "II." right after clause 10 as "11." (reader._Outline.scan,
    reader._scan_heading).
  * Some text of a PDF is not printed: SBI's heading "F. WAITING PERIOD" is white on a white page. No scan
    can show it, and eval_ocr.py counts its clauses as lost.
"""
import os
import re

DPI = 300
LANGUAGE = "eng"
HERE = os.path.dirname(os.path.abspath(__file__))
_FOUND = {}


def tessdata(language: str = LANGUAGE) -> str:
    """The folder that holds <language>.traineddata, or '' if there is none."""
    if language in _FOUND:
        return _FOUND[language]
    places = [os.getenv("TESSDATA_PREFIX", ""), os.path.join(HERE, "tessdata")]
    found = next((p for p in places if p and os.path.isfile(os.path.join(p, f"{language}.traineddata"))), "")
    if not found:
        try:
            import pymupdf
            p = pymupdf.get_tessdata()       # a Tesseract installed on the computer (runs it once)
            if p and os.path.isfile(os.path.join(p, f"{language}.traineddata")):
                found = p
        except Exception:  # noqa: BLE001 - no Tesseract: no OCR
            found = ""
    _FOUND[language] = found
    return found


def available(language: str = LANGUAGE) -> bool:
    return bool(tessdata(language))


# ---------------------------------------------------------------- the image

def _runs(mask, length: int):
    """The pixels of mask (2-D, bool) that lie in a horizontal run of at least `length` True pixels."""
    import numpy as np
    h, w = mask.shape
    if w < length:
        return np.zeros_like(mask)
    c = np.zeros((h, w + 1), np.int32)
    np.cumsum(mask, axis=1, out=c[:, 1:])
    full = (c[:, length:] - c[:, :-length]) == length        # a full run starts at x
    p = np.zeros((h, full.shape[1] + 1), np.int32)
    np.cumsum(full, axis=1, out=p[:, 1:])
    x = np.arange(w)
    return (p[:, np.minimum(x, w - length) + 1] - p[:, np.maximum(0, x - length + 1)]) > 0


def _segments(cover, thick_max: int) -> list:
    """Horizontal lines in a run mask: (y, x0, x1, row0, row1) in pixels. Adjacent rows are one line
    (its thickness); a band thicker than thick_max is not a line (a filled box)."""
    import numpy as np
    rows = np.flatnonzero(cover.any(axis=1))
    out, i = [], 0
    while i < len(rows):
        j = i
        while j + 1 < len(rows) and rows[j + 1] == rows[j] + 1:
            j += 1
        if rows[j] - rows[i] + 1 <= thick_max:
            xs = np.flatnonzero(cover[rows[i]:rows[j] + 1].any(axis=0))
            gaps = np.flatnonzero(np.diff(xs) > 3)
            for a, b in zip(np.concatenate([[xs[0]], xs[gaps + 1]]), np.concatenate([xs[gaps], [xs[-1]]])):
                out.append(((rows[i] + rows[j]) / 2, int(a), int(b), int(rows[i]), int(rows[j])))
        i = j + 1
    return out


def skew(gray) -> float:
    """The angle in degrees (counter-clockwise) that makes the lines of text level: the one at which the
    rows of ink are most uneven (lines of text and the gaps between them). Searched on a copy at a
    quarter of the size, in steps of 0.5 degree from -5 to 5, then of 0.05 degree. Bilinear turning:
    with the nearest pixel, the score of a straight page was the same from -0.15 to 0.15 degree."""
    import numpy as np
    from PIL import Image
    small = Image.fromarray(gray).reduce(4)
    ink = Image.fromarray(((np.asarray(small) < 128) * 255).astype(np.uint8))

    def score(a):
        r = np.asarray(ink.rotate(a, resample=Image.BILINEAR, fillcolor=0)).sum(axis=1, dtype=np.float64)
        return float(np.var(r))

    def best(angles):                       # of equal scores, the angle nearest to 0
        return max(sorted(angles, key=abs), key=score)
    coarse = best(np.arange(-5, 5.01, 0.5))
    return round(float(best(np.arange(coarse - 0.5, coarse + 0.51, 0.05))), 2)


DENSE = 0.6         # a cell this full of ink may be inside a dark box
CELL = 8            # pixels: the grid on which dark boxes are found
BOX_INK = 0.7       # a dark box is at least this share ink, at least BOX_W wide and BOX_H high (inches)
BOX_W, BOX_H = 0.5, 0.16


def dark_boxes(gray, dpi: int = DPI) -> list:
    """Rectangles (x0, y0, x1, y1, in pixels) of the page's dark boxes: cells CELL pixels wide that are at
    least DENSE ink, joined to their neighbours, whose rectangle is at least BOX_W by BOX_H inches and
    BOX_INK ink. Star prints its section headings in white on a dark box ("2. COVERAGE", 624 by 104
    pixels at 300 dpi, 0.92 ink), which Tesseract read as "He Palle" (2026-11-27). Cells in the strokes of
    bold words are dense too, but their areas were at most 224 by 40 pixels, and none wider than 32
    pixels was 0.7 ink (scans of Go Digit, Star, SBI and HDFC ERGO wordings)."""
    import numpy as np
    h, w = gray.shape
    gh, gw = h // CELL, w // CELL
    ink = (gray[:gh * CELL, :gw * CELL] < 128).reshape(gh, CELL, gw, CELL).mean(axis=(1, 3))
    dense = ink >= DENSE
    seen = np.zeros_like(dense)
    out = []
    for y, x in zip(*np.nonzero(dense)):
        if seen[y, x]:
            continue
        stack, ys, xs = [(y, x)], [], []
        seen[y, x] = True
        while stack:
            cy, cx = stack.pop()
            ys.append(cy)
            xs.append(cx)
            for ny, nx in ((cy + 1, cx), (cy - 1, cx), (cy, cx + 1), (cy, cx - 1)):
                if 0 <= ny < gh and 0 <= nx < gw and dense[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        y0, y1, x0, x1 = min(ys), max(ys) + 1, min(xs), max(xs) + 1
        if ((x1 - x0) * CELL >= BOX_W * dpi and (y1 - y0) * CELL >= BOX_H * dpi
                and ink[y0:y1, x0:x1].mean() >= BOX_INK):
            out.append((int(x0 * CELL), int(y0 * CELL), int(x1 * CELL), int(y1 * CELL)))
    return out


def light_on_dark(gray, dpi: int = DPI):
    """The page with each dark box (dark_boxes) inverted: its light letters dark on white. A strip one
    cell wide inside the box's edge is made white, so that the box's edge is not read as a ruled line."""
    out = gray.copy()
    for x0, y0, x1, y1 in dark_boxes(gray, dpi):
        out[y0:y1, x0:x1] = 255 - gray[y0:y1, x0:x1]
        out[y0:y0 + CELL, x0:x1] = 255
        out[y1 - CELL:y1, x0:x1] = 255
        out[y0:y1, x0:x0 + CELL] = 255
        out[y0:y1, x1 - CELL:x1] = 255
    return out


def page_image(page, dpi: int = DPI):
    """The page as a grey image (numpy, uint8) ready for OCR: darkest channel, light grey darkened,
    turned level, light print on dark boxes made dark on white."""
    import numpy as np
    import pymupdf
    from PIL import Image
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
    rgb = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)
    gray = (255 * (rgb.min(axis=2) / 255.0) ** 3).astype(np.uint8)
    angle = skew(gray)
    if abs(angle) >= 0.1:
        gray = np.asarray(Image.fromarray(gray).rotate(angle, resample=Image.BICUBIC, fillcolor=255))
    return light_on_dark(gray, dpi)


RULE_LONG, RULE_THICK = 0.6, 1 / 25     # inches: a ruled line is at least this long, at most this thick
RULE_INK = 128                          # a pixel darker than this can be part of a ruled line
GAP_WIDE, GAP_INK = 0.08, 0.03           # a column gap: a strip this wide (inches), ink in this share of rows
GAP_SIDES = 0.1                          # and ink on each side of it in this share of the other rows
BLANK = 0.0002      # a page with less ink than this share of its area (a word or two) is blank: no OCR


def column_gap(gray, dpi: int = DPI):
    """(x0, x1, crossing) of the gap between two columns of a page image, or None: the widest vertical
    strip, at least GAP_WIDE inch wide, in the middle 40% of the page, with ink in fewer than GAP_INK of
    the rows between the first and the last line, and ink on each side in at least GAP_SIDES of the rows
    that do not cross it (a page in one column whose lines end short of the middle had none on the right:
    0.00, against 0.21 to 0.68 on pages in two columns); crossing marks the rows with ink in the strip (lines
    across the page, such as a heading), out to the nearest rows blank in the right column: widened by a
    fixed 0.05 inch, they cut lines of the right column in two, each half read as nonsense; widened to rows
    blank across the whole page, which are rare where the lines of the two columns do not line up, they
    took in many lines of both columns, which Tesseract read across the gap again (SBI, 2026-11-28)."""
    import numpy as np
    ink = gray < 128
    h, w = ink.shape
    rows = np.flatnonzero(ink.any(axis=1))
    if not len(rows):
        return None
    share = ink[rows[0]:rows[-1] + 1].mean(axis=0)
    lo, hi, need = int(w * 0.3), int(w * 0.7), int(dpi * GAP_WIDE)
    clear = share[lo:hi] < GAP_INK
    best, x = None, 0
    while x < len(clear):
        if clear[x]:
            y = x
            while y < len(clear) and clear[y]:
                y += 1
            if y - x >= need and (best is None or y - x > best[1] - best[0]):
                best = (x, y)
            x = y
        else:
            x += 1
    if best is None:
        return None
    x0, x1 = lo + best[0], lo + best[1]
    cross = ink[:, x0:x1].any(axis=1)
    body = np.zeros(h, bool)
    body[rows[0]:rows[-1] + 1] = True
    body &= ~cross
    if min(ink[body, :x0].any(axis=1).mean(), ink[body, x1:].any(axis=1).mean()) < GAP_SIDES:
        return None                         # lines ending short of the middle, not two columns
    blank = ~ink[:, x1:].any(axis=1)        # blank in the right column (the left one is read whole)
    out = np.zeros(h, bool)
    for y in np.flatnonzero(cross):         # out to the nearest rows blank on the right: no line is cut
        if out[y]:
            continue
        a, b = y, y
        while a > 0 and not blank[a - 1]:
            a -= 1
        while b < h - 1 and not blank[b + 1]:
            b += 1
        out[a:b + 1] = True
    return x0, x1, out


def _ocr_image(gray, dpi: int, language: str):
    import numpy as np
    import pymupdf
    h, w = gray.shape
    pix = pymupdf.Pixmap(pymupdf.csRGB, w, h, np.repeat(gray[:, :, None], 3, axis=2).tobytes(), 0)
    pix.set_dpi(dpi, dpi)
    return pymupdf.open("pdf", pix.pdfocr_tobytes(language=language, tessdata=tessdata(language)))


def read_page(page, dpi: int = DPI, language: str = LANGUAGE):
    """A one-page PDF (pymupdf.Document; close it after use) of the page's size, with the OCR text of the
    page (invisible, as in a searchable scan) and the page's ruled lines drawn as lines; None for a blank
    page."""
    import numpy as np
    import pymupdf
    gray = page_image(page, dpi)
    if (gray < 128).mean() < BLANK:
        return None
    ink = gray < RULE_INK
    length, thick = int(dpi * RULE_LONG), max(2, int(dpi * RULE_THICK))
    across = _segments(_runs(ink, length), thick)
    down = _segments(_runs(ink.T, length), thick)            # vertical lines, found on the turned image
    gray = gray.copy()
    for _y, a, b, r0, r1 in across:
        gray[max(0, r0 - 1):r1 + 2, a:b + 1] = 255
    for _x, a, b, c0, c1 in down:
        gray[a:b + 1, max(0, c0 - 1):c1 + 2] = 255
    gap = column_gap(gray, dpi)
    if gap is None:
        one = _ocr_image(gray, dpi, language)
    else:                       # two columns: each read by itself, then laid on one page
        x0, x1, cross = gap
        left, right = gray.copy(), gray.copy()
        left[~cross, x1:] = 255             # the left column, and the lines across the page
        right[:, :x0] = 255                 # the right column alone
        right[cross, :] = 255
        one = _ocr_image(left, dpi, language)
        other = _ocr_image(right, dpi, language)
        one[0].show_pdf_page(one[0].rect, other, 0)
        other.close()
    k = 72 / dpi
    out = one[0]
    for y, a, b, _r0, _r1 in across:
        out.draw_line((a * k, y * k), (b * k, y * k), width=0.5)
    for x, a, b, _c0, _c1 in down:
        out.draw_line((x * k, a * k), (x * k, b * k), width=0.5)
    return one


# ---------------------------------------------------------------- the words

_ROMAN = re.compile(r"^[|Il]{1,4}[.)]$")
_DEF = re.compile(r"^Def\.?([0-9iIl|]{1,3})(\.?)$")
_NOISE = re.compile(r"\||[.,:;'‘’\"“”]+|[\W_]*[_§¦~^`][\W_]*")   # marks never alone in a wording
_COMMA_NUMBER = re.compile(r"^(\d{1,2}),$")
_MEANS = re.compile(r"means(?=(?:the|a|an|any|all|that|this|those|such|each|every|one|for|to|in|of|and)$)")


def _next_word(words: list, w) -> str:
    """The text of the next word to the right of w on the same printed line, or ''. Not by Tesseract's
    line: it put HDFC ERGO's "14," on a line of its own, apart from "Withdrawal of Policy"."""
    mid, half = (w[1] + w[3]) / 2, (w[3] - w[1]) / 2
    later = [x for x in words if x[0] > w[2] and abs((x[1] + x[3]) / 2 - mid) < half and x[0] - w[2] < 40]
    return min(later, key=lambda x: x[0])[4] if later else ""


def fix_words(words: list) -> list:
    """Tesseract's usual misreadings in policy wordings, in PyMuPDF's word tuples (x0, y0, x1, y1, text,
    block, line, word). A "word" whose box is more than three times its height wide for each of its
    letters is noise (Tesseract gave a scan of Star Red Carpet "N4", 1,068 points wide, which crossed the
    gap between the columns and hid them). A bullet or what is left of a rule is read as "|" (dropped;
    "|The" is "The", "|n" is "In"); Roman "I." and "II." at the start of a line as "|." and "Il." or
    "ll." ("l." alone stays: it may be the letter l of a list). The rest of a "|" is "I". A number as
    read is never changed; only HDFC ERGO's definition labels "Def 11" read as "Defii" or "Defi2"
    (Tesseract reads 1 as i), where nothing but digits can follow "Def", become "Def 11" and "Def 12"
    ("Def8" becomes "Def 8").
    "|" alone, stops, commas, colons and quote marks alone ("R. . ."), or a token of marks alone with one
    of "_", "§", "¦", "~", "^", "`", is noise ("Def 1 _— Accident"),
    and such a mark before a word goes ("§AYUSH"); "14," at the start of a line before a capital is "14."
    (HDFC ERGO's "14. Withdrawal of Policy"). Lost spaces after "means" are put back where a short common word follows ("meansthe", "meansa":
    SBI's undotted definitions are found by the word "means").
    The words come back as (x0, y0, x1, y1, text), each with the middle height of the words of its
    Tesseract line: Tesseract gave the "5" of SBI's "5 AYUSH Day Care Centre" a box 7 points above the
    rest of its line, and the reader, which groups words into lines by height, put it on a line of its
    own. Tesseract's block and line numbers are then dropped: they are not the PDF's (it put the lines of
    both columns of a page in one line, and every word in block 0), so the reader judges these words by
    their spacing alone, as it does words without block numbers."""
    out = []
    lines = {}
    for w in words:
        lines.setdefault(tuple(w[5:7]), []).append(w)
    middle = {k: (sorted(x[1] for x in ws)[len(ws) // 2], sorted(x[3] for x in ws)[len(ws) // 2])
              for k, ws in lines.items()}
    for w in words:
        t, first = w[4], w[7] == 0
        y0, y1 = middle[tuple(w[5:7])]
        if _NOISE.fullmatch(t) or w[2] - w[0] > 3 * (w[3] - w[1]) * max(1, len(t)):
            continue
        t = t.lstrip("§¦~^`")
        if not t:
            continue
        if first and _ROMAN.match(t) and t not in ("l.", "l)"):
            t = re.sub(r"[|l]", "I", t)
        elif first and _DEF.match(t):
            m = _DEF.match(t)
            t = "Def " + re.sub(r"[iIl|]", "1", m.group(1)) + m.group(2)
        elif first and _COMMA_NUMBER.match(t) and _next_word(words, w)[:1].isupper():
            t = t[:-1] + "."
        elif t.startswith("|") and len(t) > 1:
            t = "I" + t[1:] if t[1].islower() else t[1:]
        t = _MEANS.sub("means ", t.rstrip("|").replace("|", "I"))
        if t:
            out.append((w[0], y0, w[2], y1, t))
    return out


_ONE = re.compile(r"^1\.\s+[A-Z][A-Z0-9 ,&/()'’:-]*[A-Z):]$")
_TWO = re.compile(r"^2\.\s+[A-Z][A-Z0-9 ,&/()'’:-]*[A-Z):]$")
_TWO_ROMAN = re.compile(r"^II[.)]\s+\S")
_SECTION = re.compile(r"^[A-H][.)]\s+[A-Z]{3}")


def first_roman(rows: list) -> list:
    """Indexes of rows (texts in reading order) whose "1." is a Roman "I.": a line "1. COVERAGE" in
    capitals that is followed by "II. ..." before any "2. ..." in capitals or the next lettered section.
    In a scan a little askew, Tesseract read Go Digit's "I. COVERAGE" as "1. COVERAGE" but its
    "II. CUMULATIVE BONUS (CB)" right, which put clauses C.I.1 to C.I.7 under a clause "C.1"."""
    out = []
    for i, t in enumerate(rows):
        if not _ONE.match(t):
            continue
        for later in rows[i + 1:]:
            if _TWO.match(later) or _SECTION.match(later):
                break
            if _TWO_ROMAN.match(later):
                out.append(i)
                break
    return out
