"""
reader.py - read a policy PDF into passages that each know their clause.

    doc = read("documents/icici-arogya-sanjeevani.pdf", doc_id="D1")
    for p in doc.passages: p.id, p.ref, p.label, p.plans, p.text

What the three sample wordings showed (2026-11-23), and what the reader does about it:

  * Clause numbers are built from nested headings, in an order that differs by insurer:
        Go Digit       C. BENEFITS ...  > I. COVERAGE  > 1. Hospitalization      -> C.I.1
        United India   III. BENEFITS... > A. Base Cover > 1. In-patient > 1.2 ... -> III.A.1.2
        ICICI          4. COVERAGE      > 4.1. Hospitalization > 4.1.1. Other ... -> 4.1.1
    A heading is a line that starts "A.", "I.", "1." or "4.1". Each style keeps its own count, and a
    line is a heading only when its number is the next one at its level (or the first after a new
    parent). Numbering may restart at a new parent or continue across it (Go Digit and United India
    number exclusions 1-18, then 19-23 under the next part).
  * Not every numbered line is a clause: "1. Benign ENT disorders ... 19. Varicose Veins" restarts
    at 1 inside a clause, and is a list. A restart at 1 that is not the first after a new parent opens
    a list; while a list runs, its own next number wins over the clause's ("4. Mastoidectomy").
  * When a list's next number is also the clause's next number, the list wins unless the line looks
    like a clause heading: in capitals, or with an exclusion code "(Code- Excl04)".
  * A style first seen in capitals ("C. BENEFITS ...") stays a heading only in capitals: Go Digit's
    list "D. Oral chemotherapy" inside clause C.I.6 is not section D. Letter and Roman headings can
    only start above the numbered level: ICICI's "I. Any type of contraception" inside 7.14 is text.
  * ICICI's numbering is irregular (no section 5; "1.1." and "1.2." under "8. CLAIM PROCEDURE";
    "9.1." without a "9."). A number is kept as printed and never corrected; a numbered heading in
    capitals may skip numbers. A dotted number that does not continue its parent ("1.1" under 8) is
    its own reference ("1.1"); the path still shows "8. CLAIM PROCEDURE".
  * Headers and footers repeated on most pages (the UIN line, address blocks, "Page 9 of 25") are
    removed, so a clause cut by a page break reads on.
  * Tables are read cell by cell from the words inside each cell (PyMuPDF's own cell text loses the
    spaces in these PDFs), kept as rows "cell | cell", and a table continued at the top of the next
    page is joined to the one before it.
  * "Applicable only for Gold and Senior Citizen plans" in a heading or the first lines of a clause
    is recorded as the passage's plans, inherited by the clauses under it.
  * A page with a form to fill in ("DD/MM/YYYY", "{Address}", "Name of Policyholder") is a template,
    such as United India's specimen schedule; its passages are marked kind="template" so that they are
    never taken as the reader's own policy.
  * A page with almost no text is a picture of the page (a scan). With read(..., ocr=True) it is read
    by OCR (ocr.py) into the same words and ruled lines as a page with text, and read on like one; its
    number is in Document.ocr_pages. Without OCR, or when OCR is not set up, it is reported in
    Document.pages_without_text. Text in table cells counts as text.

What the next wordings showed (2026-11-27), and what the reader does about it:

  * Star Health, SBI General and ManipalCigna print most pages in two columns. Reading each line
    across the page mixed the columns ("(PED) means any condition, ailment, injury person who holds a
    valid registration from"). A page is read as two columns when a narrow vertical gap runs down it
    that (almost) no word crosses and the lines on both sides are running text; the left column is read
    first, then the right one, between lines or tables that run across the page.
  * Care Supreme draws a frame of lines around every page and a box around its running header;
    PyMuPDF finds them as tables, which hid the text of 28 pages. A "table" covering most of the page
    with five rows or fewer, or one row with one cell of text, is not a table.
  * Two-column definitions have many lines that end in a colon ("provided that:"); they are not the
    empty fields of a form. A field's label ends in a capitalised word ("Policy No. :"), and a page
    needs four fields making up a tenth of its lines to be a form.
  * Tata AIG: "Section 2 – Benefits" is the outermost level (numbered 1, 2, 3 in order); "i. Standard
    Definitions" and "ii. Specific Definitions" are parts each numbered from 1 (refs 1.i.5, 1.ii.3);
    benefits are codes "B1." "B2." (ref B7, as the wording cites "section B7"); exclusions are
    "i. 30 Days Waiting Period (Code-Excl03)" under "1. Exclusions with waiting periods" (ref 3.i.1.i).
  * Star Health: sections "II - COVERAGE" (Roman with a dash) or "2. COVERAGE"; coverage lettered A to R,
    so a letter past H is a letter when it is the next one ("I. Preventive Health Check-up" after "H.");
    exclusion codes without brackets ("– Code Excl 01"). A letter that opens a paragraph ("A. The
    Company shall not be liable ... in respect of;") holds a numbered list, unless the first number
    looks like a clause (capitals or an exclusion code).
  * SBI General: top-level letters A to H ("A. DEFINITIONS"), definitions numbered without a dot
    ("29 Intensive Care Unit means ..."), one letter set as "D .Renewal Benefit", waiting periods
    "I) ...", Roman items with no space ("VIII.Excluded Providers"), and parts lettered again under a
    letter ("G. GENERAL EXCLUSIONS" > "A. STANDARD EXCLUSIONS" > "I. Investigation ...": ref G.A.I).
    Its right column is indented, so the gap between columns is placed where many lines start.
    Numbered conditions under a Roman heading ("H. CONDITIONS" > "A." > "II." > "1. Cancellation:") get
    a level of their own (see Bajaj).
  * HDFC ERGO: "SECTION B. BENEFITS" (a top-level letter) with dotted clauses under it ("1.1. ..." is
    B.1.1, as the wording cites "Section B-1.1"); definitions "Def. 1. Accident means" or "Def 1
    Accident" (ref "Def. 1"); exclusions lettered "b. ...: Code – Excl02" under "1. Waiting Periods"
    (ref C.1.b), the letters after a coded one going on without a code. A line "2.8 (E-Opinion ...),
    Section B-2.9 ..." is a wrapped list of references, not clause 2.8.
  * Bajaj: "SECTION B) DEFINITIONS- STANDARD DEFINITIONS" and then "SECTION B) ... SPECIFIC
    DEFINITIONS", each numbered from 1 (refs B.12 and B.Specific.3). Its exclusions are numbered under
    Roman headings ("D) EXCLUSIONS" > "I. Waiting Period" > "1. ... (Excl01):", ref D.I.1), although its
    definitions put the numbers right under the section letters. Each numbering style keeps one rank
    in the whole wording, set by its first use, so numbers under a Roman heading ranked below them get
    a level of their own ("M"): opened by a "1." that looks like a heading (an exclusion code, capitals,
    or a short title ending in a colon), going on 2, 3 ..., across the next Roman heading when the
    wording numbers on ("III. ..." > "14. Maternity (Excl18)"); a "1." inside such a clause starts a
    list, and a tie goes to the list unless the line carries an exclusion code. Not under a letter:
    Star's "A. The Company shall not be liable ..." keeps its exclusions as III.1, III.2 ...
  * ICICI Lombard Elevate: sections in lower-case letters ("a. PREAMBLE:", "c. Benefits", "e. GENERAL
    Terms and CONDITIONS:"), taken as sections only when the wording opens with "a." and the title
    names a section (definitions, benefits, exclusions, terms, conditions ...): "d. Fallopian Tube
    Cancer" in a list is text. Parts "i. Basic Cover:" / "ii. Optional Covers:" each numbered from 1
    (refs c.i.14, c.ii.34.1). Its exclusions section starts inside a table cell ("d. EXCLUSIONS: ..."):
    a table row that starts with a section, a lettered clause number, or a number with an exclusion
    code or a short title ending in a colon is a heading, and the table is cut there. Not yet right:
    most of Elevate's exclusions sit in a table whose cells repeat each other's text, so only d.1 and
    d.2 are found. A sentence "Annexure II will become payable ..." is not the Annexure.
  * ManipalCigna: clause numbers with letters and Roman numerals ("D.I.1 In-patient Hospitalization",
    "D.III.1.i Maternity ...", "E.I.10 Breach of law: Code- Excl 10"). The product name printed up the
    margin of each page is dropped: words of a vertical line would join the lines beside them.
  * A numbered line whose title starts in lower case ("2. it needs ongoing or long-term control") is a
    list item, unless it carries an exclusion code (Star Red Carpet's definition of a chronic condition).
  * Bajaj repeats a section a third time ("SECTION E) ... -OTHER TERMS AND CLAUSES": refs E.Other.34).
  * Aditya Birla's table cells hold a whole clause ("D.1.1 Pre-Existing Diseases (Code- Excl01) a)
    Expenses ..."): the heading offered is the clause number and title up to the exclusion code, a
    lettered item "a)" or a full stop.
  * A label that starts with a list marker ("a. PREAMBLE:", "i. Basic Cover:") is a heading, not an
    empty form field (Bajaj's page of discounts was wrongly marked a form).
  * Aditya Birla: "Section C. Benefits ..." with clause numbers that carry their letter ("C.10.8
    Personal Accident Cover", "C.9.1.a ..."), and parts "B.1 – Standard Definitions" numbered from 1
    (ref B.1.12). Not yet right: its exclusions and some conditions are set inside tables (the clause
    on the left, a "Simpler version" on the right), whose clause numbers are not read as headings.

Found on 2026-11-30, when checking the reading of five more wordings before listing them:
  * SBI Arogya Supreme prints "I" and "STANDARD DEFINITION" on two lines, so its definitions are A.1 to
    A.55; "II. SPECIFIC DEFINITION" then opens the Roman level at II (refs A.II.1 to A.II.21), for that
    part only: the next section letter closes it again, since "I. The Hospitalization is medically
    necessary ... ii. ..." in C.1 is a list. "• MAJOR ILLNESS DEFINITION" (a bullet, capitals, a section
    word) is an unnumbered section with its own lists. A line "C.3 HIV/AIDS Cover, C.4 Genetic Disorder,
    ..." lists references and is not clause C.3. Until then all of pages 4 to 8 had been definition 55.
  * Star Red Carpet's first numbered line "1. It needs ongoing or long-term monitoring" (a sentence, in the
    definition of a chronic condition) starts a list, not the number level: the definitions after it had
    been clause "1.1". Its list of ombudsman offices, under "L I S T O F I N S U R A N C E O M B U D S
    M A N", is a section (it had been clause 4.31, and Star Comprehensive's IV.29).
  * SBI Arogya Supreme's "GRIEVANCE REDRESSAL PROCEDURE", unnumbered, on a coloured band (read as a table
    cell), is a section: the complaints procedure and the ombudsman offices had been clause H.D.3
    Portability (found in an answer in the app).

Passage ids are "D1-p7-2" (document, page, n-th passage starting on that page): no decimal point,
since traceground reads "4.2" in a citation as a number. The clause number is in .clause/.ref/.label.
"""
import json
import os
import re
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field

FILES_VERSION = "2026-11-23a"

MAX_CHARS = 1500        # a longer clause is split into several passages, each with the clause
CAPTION_CHARS = 80      # a short line just above a table, not starting in lower case, is read as its caption
MIN_PAGE_CHARS = 50
SPANNED = " "           # the place of a table cell covered by a merged cell (_grid_rows)
SPAN_REPEAT = 40        # a merged cell's text up to this long is given again under each column it spans
_UIN = re.compile(r"\b[A-Z]{6,8}\d{5}V\d{6}\b")

_ROMAN = {"I": 1, "V": 5, "X": 10}


def roman_value(s: str):
    s = s.upper()
    if not s or any(c not in _ROMAN for c in s):
        return None
    total, prev = 0, 0
    for c in reversed(s):
        v = _ROMAN[c]
        total = total - v if v < prev else total + v
        prev = max(prev, v)
    return total if 0 < total < 40 else None


# heading patterns on a row of text
_LETTER = re.compile(r"^([A-Z])\.\s+(\S.*)$")    # past H only as the next letter (Star's coverage runs A to R)
_ROMAN_H = re.compile(r"^([IVX]{1,5})(?:\.\s+|\.(?=[A-Z][a-z])|\)\s+|\s+[-–]\s+)(\S.*)$")   # "II. COVERAGE", Star's "II - COVERAGE", SBI's "I) First ..."
_SECTION_TITLE = re.compile(r"^(\d{1,2})\.\s+((?:Definitions|Coverage|Benefits|Exclusions|Conditions))\s*$", re.I)
_SECTION_LETTER = re.compile(r"^(?:SECTION|Section)\s+([A-H])[.)]\s+([A-Z].*)$")    # HDFC ERGO "SECTION B. BENEFITS"
_LETTER_DOTTED = re.compile(r"^([A-H](?:\.(?:\d{1,2}|[IVX]{1,4})){1,4}(?:\.(?:[a-z]|[ivx]{1,4}))?)\s?\.?\s+"
                            r"([A-Z0-9(](?:[^.]|\.(?=\s*\d)){0,90})$")   # Aditya Birla "C.10.8 Personal Accident Cover"; ManipalCigna "E.I.1 Pre-existing Disease - Code- Excl. 01", "E.I.12 . Treatment"
_PART_DOT = re.compile(r"^([A-H])\.(\d{1,2})\s*[–-]\s*([A-Z].{0,80})$")              # Aditya Birla "B.1 – Standard Definitions"
_SECTION_SMALL = re.compile(r"^([a-h])\.\s+([A-Z][A-Za-z &]{2,40}?):?$")           # ICICI Elevate "c. Benefits", "e. GENERAL Terms and CONDITIONS:"
_SECTION_WORDS = re.compile(r"\b(?:preamble|definitions?|benefits?|covers?|exclusions?|terms|conditions|claims?)\b", re.I)
_PART_SMALL = re.compile(r"^([ivx]{1,4})\.\s+([A-Z][A-Za-z &]{2,40}?):?$")          # ICICI Elevate "i. Basic Cover:", "ii. Optional Covers:"
# National Insurance's National Mediclaim Policy (2026-12-02): "1 RECITAL CLAUSE", "2 OPERATIVE CLAUSE", "4 WAITING
# PERIOD - EXCLUSIONS" ... "9 TABLE OF BENEFITS": a number with no dot and a title in capitals; there is no "3"
# heading (its clauses begin at 3.1). Unread, everything from 8 on (grievances, the table of benefits, the
# appendices) had been part of definition 7.52
_SECTION_CAPS = re.compile(r"^(\d{1,2})(\.?)\s+([A-Z][A-Z ,&/()'-]{3,60})$")   # National: "1 PREAMBLE", later "3. BENEFITS ..."
_SECTION_WORD = re.compile(r"^Section\s+(\d{1,2})\s*[-–:]\s*([A-Z].*)$", re.I)    # Tata AIG "Section 2 – Benefits"
_PART = re.compile(r"^([ivx]{1,4})\.\s+((?:Standard|Specific|General)\s+(?:General\s+)?(?:Definitions|Exclusions|Conditions|Terms)\b.{0,80})$")
_PART_CAPS = re.compile(r"^([A-Z])\.\s+((?:STANDARD|SPECIFIC|GENERAL)\s+(?:EXCLUSIONS|CONDITIONS|DEFINITIONS?)\b.*)$")
_SPACED_LETTER = re.compile(r"^([A-Z])\s\.\s*([A-Z].{0,40})$")          # SBI's "D .Renewal Benefit"
_SMALL_LETTER = re.compile(r"^([a-z])\.\s+(\S.*)$")
# SBI Arogya Supreme: "II. SPECIFIC DEFINITION" after definitions 1 to 55, whose "I" and "STANDARD DEFINITION"
# are printed on two lines without a full stop, so no "I." heading was ever offered (2026-11-30)
_ROMAN_PART_II = re.compile(r"^(II)\.\s+((?:STANDARD|SPECIFIC|GENERAL)\s+(?:DEFINITIONS?|EXCLUSIONS|CONDITIONS))\s*$")
# HDFC ERGO Medisure: "II. Specific Exclusions" after exclusions 1 to 18 numbered right under "SECTION D.", with
# no "I." in that section; its exclusions had all been read as part of 18. Maternity (2026-12-01)
_ROMAN_PART_LATE = re.compile(r"^(II)\.\s+((?i:standard|specific|general)\s+(?i:definitions?|exclusions|conditions))\s*$")
# SBI Arogya Supreme: "• MAJOR ILLNESS DEFINITION", an unnumbered part with its own "I." and "1." lists
_BULLET_SECTION = re.compile(r"^[•●▪·]\s*([A-Z][A-Z &/-]{2,50}\s(?:DEFINITIONS?|EXCLUSIONS|BENEFITS|CONDITIONS))\s*$")
# Star Red Carpet: "L I S T O F I N S U R A N C E O M B U D S M A N", a heading in spaced capitals
# SBI Arogya Supreme: "GRIEVANCE REDRESSAL PROCEDURE", set on a coloured band after H.D.3 Portability, with
# no number: the complaints procedure and the ombudsman offices had been clause H.D.3 (2026-11-30)
_GRIEVANCE = re.compile(r"^grievance\s+redressal(?:\s+(?:procedure|mechanism))?\s*:?$", re.I)
_SPACED_CAPS = re.compile(r"^(?:[A-Z&()\-] ){5,}[A-Z&()\-](?: .*)?$")
_SPACED_SECTIONS = {"LISTOFINSURANCEOMBUDSMAN": "List of Insurance Ombudsman",
                    "NON-MEDICALITEMS": "Non-medical items"}
# a first "1." that is a sentence, not a heading: Star's "1. It needs ongoing or long-term monitoring", inside
# the definition of a chronic condition, had made all the definitions after it clause "1.1" (2026-11-30)
_SENTENCE_START = re.compile(r"^(?:It|This|These|They|There)\s+[a-z]")
_DEF = re.compile(r"^Def\.?\s*(\d{1,3})\.?\s+([A-Z].*)$")             # "Def. 1. Accident", "Def 1 Accident"
_SMALL_ROMAN_CODE = re.compile(r"^([ivx]{1,4})\.\s+(.*\(\s*code\s*[-–:]?\s*excl\s*\d\d.*)$", re.I)
_RUNS_ON = re.compile(r":\s+\S+\s+\S+|[.;,]\s*$")     # a title that goes on as text, or ends a sentence ("Optional Cover:" does not)
_CODE_H = re.compile(r"^([A-Z])(\d{1,2})\.\s+([A-Z(].*)$")                   # Tata AIG "B4. Day Care Procedures"
_NUMBER = re.compile(r"^(\d{1,2})(?:\.\s+|\.(?=[A-Z][a-z]))(\S.*)$")       # Bajaj: "10.Dietary supplements"
_NUMBER_MEANS = re.compile(r"^(\d{1,2})\s+([A-Z][\w/&'()\- ]{1,60}?\s(?:means|refers to|shall mean|is an?)\b.*)$")   # SBI: "29 Intensive Care Unit means"
# the title starts with a capital, a bracket or a quote, or is a period: "6.3. 30-day waiting period (Code-
# Excl03):" (Niva Bupa ReAssure 3.0, 2026-11-30: it had been read as part of 6.2)
_DOTTED = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){1,3})\.?\s+([A-Z(\"'‘“].*|\d{1,3}[- ](?i:days?|months?|years?)\b.*)$")
_DOTTED_GLUED = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){2,3})([A-Z][a-z]+ [A-Z][a-z].{0,60})$")   # National's "3.1.6Ambulance Charges"
# a line of references that goes on from the line before: ManipalCigna ProHealth Prime (2026-11-30) has
# "... D.I.10 Air Ambulance Cover, D.I.12 Outpatient Expenses," | "D.I.13 Daily Cash for Shared Accommodation",
# "... under Section" | "D.III.1.i Maternity & New Born Hospitalization" and "... Expenses and" | "D.IV.3
# Infertility Treatment shall be applied ...": each had been taken as the heading of the clause it names
_JOINING = re.compile(r"\b(?:and|or|under|Section|Clause)$")
_LETTER_REF = re.compile(r"\b[A-H]\.(?:\d{1,2}|[IVX]{1,4})\.")
_DOTTED_REF = re.compile(r"\b\d{1,2}\.\d{1,2}\b")


def _continues_references(prev: str, text: str) -> bool:
    prev = (prev or "").rstrip()
    if not prev:
        return False
    letter, dotted = _LETTER_DOTTED.match(text), _DOTTED.match(text)
    if not (letter or dotted):
        return False
    if _JOINING.search(prev):
        return True
    return prev.endswith(",") and bool((_LETTER_REF if letter else _DOTTED_REF).search(prev))


# a reference that a line break left at the start of a line: a number, a title in brackets, then a comma, a
# full stop or a small word: "2.8 (E-Opinion ...), Section B-2.9"; "...or Section" | "4.5 (Modern Treatments)."
# and "4.11 (Home Care Treatment) arising in that Policy Year" (Niva Bupa, 2026-11-30: conditions of 4.6, 4.7
# and 4.13 had been labelled 4.5 and 4.11)
_REFERENCE_LINE = re.compile(r"^[\d.]+\s*\([^)]*\)\s*(?:[,.;]|[a-z])")
# "29. Migrationmeans a facility ..." (Go Digit, as PyMuPDF reads it: the PDF has no space there)
_GLUED_MEANS = re.compile(r"^(\d{1,2}(?:\.\d{1,2})*\.?\s+[A-Z][\w\-/' ()]{0,60}?[a-z])means\b")
_GOES_ON = re.compile(r"(?![ivx]+[.)]\s|[a-z][.)]\s)[a-z]")    # lower case, but not "v. " or "a) "
_CODE = re.compile(r"\(\s*code\s*[-–:]?\s*exc|\bcode\s*[-–:]?\s*excl\s*\d", re.I)   # Star: "– Code Excl 01"
_SECTION = re.compile(r"^(table of benefits|annexure(?:\s*(?:[ivx]+|[a-h]|\d{1,2}))?\s*(?:$|[-–:(].*)"
                      r"|appendix\s+(?:[ivx]+|[a-h]|\d{1,2})\s*(?:$|[-–:].*)"   # National's "Appendix I", not "Appendix-II) levied"
                      r"|schedule of benefits|list\s+[ivx]+\b.*)$", re.I)   # not "Annexure II will become payable ..."
_PLANS = re.compile(r"\((?=[^)]*applicable)[^)]*?\bfor\s+(all|[A-Za-z][\w ]*?(?:\s*(?:&|and|,)\s*[A-Za-z][\w ]*?)*)"
                    r"\s+plans?\s*\)", re.I)
_TEMPLATE = [re.compile(p, re.I) for p in (r"\{[A-Za-z][A-Za-z /]*\}", r"DD\s*/\s*MM\s*/\s*YYYY", r"DD MMM YYYY",
                                           r"\bMr\.?\s+X\b", r"name of policyholder", r"policy no\.?\s*:\s*$")]


def is_caps(title: str) -> bool:
    letters = [c for c in title if c.isalpha()]
    return len(letters) >= 3 and sum(c.isupper() for c in letters) >= 0.8 * len(letters)


def shape(line: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\d+", "#", line)).strip()


@dataclass
class Passage:
    id: str
    doc: str
    page: int
    last_page: int
    kind: str                         # "clause" | "table" | "template"
    clause: str                       # the innermost number as printed ("1.2", "28", "C"); "" if none
    ref: str                          # the full reference ("III.A.1.2", "C.I.1", "4.1.1"); "" if none
    path: list = field(default_factory=list)      # the headings from the top down
    plans: list = field(default_factory=list)     # [] = not stated; ["ALL"]; ["Gold", "Senior Citizen"]
    text: str = ""
    ocr: bool = False                 # on a page read by OCR (a scan): its words may be misread

    @property
    def title(self) -> str:
        if not self.path:
            return ""
        head = self.path[-1]
        m = re.match(r"^(?:[A-H]|[IVX]{1,5}|\d{1,2}(?:\.\d{1,2}){0,3})\.?\s+(.*)$", head)
        title = (m.group(1) if m else head).strip()
        title = re.split(r"\s+(?:means|refers to|is defined as)\s+", title, maxsplit=1)[0]   # definitions
        return title.rstrip(":").strip()

    @property
    def label(self) -> str:
        bits = []
        if self.ref:
            bits.append(f"Clause {self.ref}")
        if self.title:
            t = self.title
            bits.append(t if len(t) <= 60 else t[:59].rstrip() + "…")
        if self.kind == "table":
            bits.append("table")
        if self.kind == "template":
            bits.append("blank form / example, not your policy")
        pages = f"p. {self.page}" if self.last_page == self.page else f"pp. {self.page}-{self.last_page}"
        bits.append(pages)
        if self.ocr:
            bits.append("read by OCR: check against the page")
        return " · ".join(bits)


@dataclass
class Document:
    doc_id: str
    name: str
    pages: int
    uin: str
    passages: list
    running_lines: list
    template_pages: list
    pages_without_text: list
    warnings: list
    ocr_pages: list = field(default_factory=list)     # pages read by OCR (ocr.py)


# ---------------------------------------------------------------- page layout

@dataclass
class _Row:
    y0: float
    y1: float
    text: str
    key: tuple = ()      # reading order on the page: (band, column, y); () means (0, 0, y0)


@dataclass
class _Table:
    y0: float
    y1: float
    rows: list           # list of lists of cell text
    cols: int
    page_height: float
    key: tuple = ()


def _cell_text(words, bbox, turned=()) -> str:
    """The words of the page (page.get_text("words", sort=True)) whose centre is in the cell. Reading
    the page's words once, not once per cell, saved about a quarter of the reading time (2026-11-23).
    `turned`: the page's lines set at a right angle, (bbox, text, upward); those in the cell follow its
    words, line by line as they are read: left to right for text that runs up the page, right to left
    for text that runs down it. Star's tables of modern treatments name each treatment in a column
    heading turned on its side (2026-11-27: pages 10 and 11 of Red Carpet had amounts under no names)."""
    if not bbox:
        return ""
    x0, y0, x1, y1 = bbox
    inside = lambda b: x0 <= (b[0] + b[2]) / 2 <= x1 and y0 <= (b[1] + b[3]) / 2 <= y1
    text = [w[4] for w in words if inside(w)]
    lines = [t for t in turned if inside(t[0])]
    for b, t, up in sorted(lines, key=lambda t: t[0][0] if t[2] else -t[0][2]):
        text.append(t.strip())
    return " ".join(x for x in text if x)


def _find_tables(page):
    """Ruled tables from the drawn lines. PyMuPDF 2.1 also runs a layout model first by default
    (use_layout=True); on the sample wordings that took 3 to 5 times as long and found the same tables,
    or worse ones (measured 2026-11-23). Older PyMuPDF has no such argument."""
    try:
        return page.find_tables(use_layout=False).tables
    except TypeError:
        return page.find_tables().tables


def _grid_rows(grid: list, text_of) -> list:
    """The rows of a table as lists of cell texts. PyMuPDF gives each row one place per column of the grid,
    None where a merged cell covers it, and the places are dropped. Under a two-row heading that shifted
    Star Red Carpet's titles over the wrong columns: "Cataract" and "All other major surgeries" each span a
    limit per person and a limit per policy period (the row below), and "All other major surgeries" stood
    over the cancer limits (2026-12-01). So for a heading row (the first or second row) with merged cells
    over a row of sub-titles,
    when every row below has a cell in every column (an exact grid, as Red Carpet's limits tables are), a
    merged title is given again under each column it spans if it is short (SPAN_REPEAT characters), else
    " " (SPANNED), and a place of the sub-title row covered from above ("Sum Insured" over both rows) is
    " ". Every other place is dropped as before: in most tables the drawn lines make slivers of columns
    that hold nothing, and keeping their places would only add empty cells (tried on the 16 wordings)."""
    n = max((len(r) for r in grid), default=0)
    grid = [list(r) + [None] * (n - len(r)) for r in grid]
    texts = [[None if c is None else text_of(c) for c in r] for r in grid]
    vals = [{j: texts[i][j] for j in range(n) if grid[i][j] is not None} for i in range(len(grid))]
    for i in range(min(2, len(grid) - 2)):          # a heading is at the top of its table (or under its title)
        head, sub, rest = grid[i], grid[i + 1], grid[i + 2:]
        rest = [r for r in rest if sum(c is not None for c in r) > 1]       # not a note across the table
        if not rest or not all(c is not None for r in rest for c in r):
            continue
        if sum(c is not None for c in head) < 2 or sum(c is not None for c in sub) <= sum(c is not None for c in head):
            continue                              # a title, or no row of sub-titles under it
        owner = {}
        for j in range(n):
            if head[j] is None:
                k = next((k for k in range(j - 1, -1, -1) if head[k] is not None), None)
                if k is None:
                    break
                owner[j] = k
        else:
            from_above = [j for j in range(n) if sub[j] is None]
            if owner and all(sub[j] is not None for j in owner) and all(head[j] is not None for j in from_above) \
                    and from_above == list(range(len(from_above))):
                for j, k in owner.items():
                    vals[i][j] = texts[i][k] if len(texts[i][k]) <= SPAN_REPEAT else SPANNED
                for j in from_above:
                    vals[i + 1][j] = SPANNED
                break
    # a label in the first column over several rows (merged down): National's 2025 table of benefits has "In
    # Built Features" beside six rows, and the five rows under the first lost their label and read as
    # "Organ Donor's hospitalisation expenses only" in the Name column (2026-12-03, on the Space). Given
    # again on each row (SPANNED if long), in a table of two columns (a label and its value) whose first
    # column is a real one (text in half its rows or more), when the label is words, not a number: in wider
    # tables (SBI's lists of day care procedures by group, "4 | 18 | Alzheimer's Disease") it was wrong
    labelled = sum(1 for r in texts if r and r[0] and r[0].strip())
    if n == 2 and labelled * 2 >= len(grid):
        for i in range(1, len(grid)):
            if grid[i][0] is not None or not any(t and t.strip() for t in texts[i][1:]):
                continue
            k = next((k for k in range(i - 1, -1, -1) if grid[k][0] is not None), None)
            if k is None or not re.search(r"[A-Za-z]{3}", texts[k][0] or "") \
                    or not any(t and t.strip() for t in texts[k][1:]):
                continue                          # nothing above, a number, or a title across the table
            vals[i][0] = texts[k][0] if len(texts[k][0]) <= SPAN_REPEAT else SPANNED
    out = []
    for v in vals:
        row = [v[j] for j in sorted(v) if v[j]]
        while len(row) > 1 and row[-1] == SPANNED:
            row.pop()
        if any(c.strip() for c in row):
            out.append(row)
    return out


def _is_frame(box, rows, page) -> bool:
    """Lines drawn around the page or around one line of text, which PyMuPDF finds as a table: Care
    Supreme draws a frame on every page (a "table" of 2 or 3 rows covering 95-100% of the page) and a
    box around its running header (one row, one cell with text). A frame covers most of the page with
    a few rows; a box holds one cell of text. A one-row table with two cells or more is kept: Go Digit
    ends a page with the header row "SI No. | Item" of a list that goes on over the page."""
    if len(rows) == 1 and sum(1 for c in rows[0] if c.strip()) <= 1:
        return True
    area = box.width * box.height / (page.rect.width * page.rect.height)
    return area >= 0.8 and len(rows) <= 5


def _gutter(words, width: float, height: float = 842.0):
    """The x of the white gap between two columns of text, or None. Two columns: no word crosses the
    gap except a few (a heading or a footer across the page), each side holds at least a fifth of the
    words, the gap is narrow (a list of labels and values leaves a wide one), most lines fill their
    column, and each column runs down at least 15% of the page. Star Health, SBI General and
    ManipalCigna print most pages in two columns."""
    if len(words) < 40:
        return None
    lo, hi = int(0.3 * width), int(0.7 * width)
    allowed = max(2, 0.03 * len(words))
    crossing = [0] * (hi - lo + 1)
    for w in words:
        for x in range(max(lo, int(w[0]) + 1), min(hi, int(w[2] + 0.999) - 1) + 1):
            crossing[x - lo] += 1
    # the widest run of x where (almost) no word crosses
    best, start = (0, None, None), None
    for i, c in enumerate(crossing + [allowed + 1]):
        if c <= allowed and start is None:
            start = i
        elif c > allowed and start is not None:
            if i - start > best[0]:
                best = (i - start, lo + start, lo + i - 1)
            start = None
    size, gap_l, gap_r = best
    if size < 6:
        return None
    # the right column starts where its first word starts: SBI's indented right column leaves a wide
    # run, whose middle would cut its first words ("e. Possibility of Revision")
    starts = sorted(w[0] for w in words if gap_l <= w[0] <= gap_r)
    first = starts[0] if starts else None
    if first is not None and first - gap_l >= 6:
        x = (gap_l + first) / 2
    else:
        # otherwise, inside that run, the middle of the stretch where the fewest words cross
        least = min(crossing[gap_l - lo:gap_r - lo + 1])
        xs = [i for i in range(gap_l, gap_r + 1) if crossing[i - lo] == least]
        stretches, cur = [], [xs[0]]
        for i in xs[1:]:
            if i == cur[-1] + 1:
                cur.append(i)
            else:
                stretches.append(cur)
                cur = [i]
        stretches.append(cur)
        stretch = max(stretches, key=len)
        x = (stretch[0] + stretch[-1]) / 2
    # the columns are the lines that do not cross the gap
    apart = [ln for ln in _lines(words) if not _across(ln, x)]
    left = [w for ln in apart for w in ln if w[2] <= x]
    right = [w for ln in apart for w in ln if w[0] >= x]
    if not left or not right:
        return None
    # a gutter between columns of text is narrow; labels and their values leave a wide gap
    gap_l, gap_r = max(w[2] for w in left), min(w[0] for w in right)
    if gap_r - gap_l > 0.08 * width:
        return None
    if len(left) < 0.2 * len(words) or len(right) < 0.2 * len(words):
        return None
    lines_l = _lines(left)
    lines_r = _lines(right)
    if len(lines_l) < 5 or len(lines_r) < 5:
        return None
    # columns of the body run down much of the page; an address block in two columns at the foot
    # of a page (ICICI Lombard) does not
    for part in (left, right):
        if max(w[3] for w in part) - min(w[1] for w in part) < 0.15 * height:
            return None
    # most lines fill their column, as running text does (short lines of an address do not)
    for lines in (lines_l, lines_r):
        x0 = min(w[0] for ln in lines for w in ln)
        x1 = max(w[2] for ln in lines for w in ln)
        full = sum(1 for ln in lines if ln[-1][2] >= x1 - 0.15 * (x1 - x0))   # justified: reaches the right
        if full < 0.5 * len(lines):                                          # edge, indented or not
            return None
    return x


def _across(line, x: float) -> bool:
    """A line that runs across the gap at x: a word crosses it, or the words on both sides belong to
    one line of the PDF (a heading "COMPANY LIMITED | POLICY WORDINGS" whose word space falls on the
    gap). Words without the PDF's block and line numbers: both sides only a word space apart (under
    5 points); the lines of two columns are farther apart."""
    if any(w[0] < x < w[2] for w in line):
        return True
    left = [w for w in line if w[2] <= x]
    right = [w for w in line if w[0] >= x]
    if not (left and right):
        return False
    if all(len(w) >= 7 for w in line):
        return bool({(w[5], w[6]) for w in left} & {(w[5], w[6]) for w in right})
    return min(w[0] for w in right) - max(w[2] for w in left) < 5


def _titled(title: str) -> bool:
    """A short title, not a sentence: "Conditions applicable during the contract"."""
    t = title.strip()
    return 0 < len(t) <= 60 and t[:1].isupper() and not t.endswith((".", ",", ";")) and len(t.split()) <= 8


_LABEL = re.compile(r"^(?:[A-Z]|[IVX]{1,5}|\d{1,2})[.)]$")


def _label_of_right(line, x: float) -> list:
    """The words left of the gap at x that start a line of the right column: SBI Arogya Supreme sets the
    letter of "B. SPECIFIC CONDITIONS" and "D. STANDARD CONDITIONS FOR RENEWAL ..." in the gap, left of where
    the column's text starts (2026-11-27: the letters went to the left column, the headings were not seen,
    and clause H.A.II.4 ran over five pages). Such a word is in the PDF's block of the words right of the
    gap, close to the gap, and a label ("B.", "III.", "10."): when PyMuPDF put both columns' lines in one
    block, any short word did ("are", "and": a synthetic two-column page, 2026-11-27). Without block numbers,
    none: so none on a page read by OCR (ocr.fix_words), where Tesseract had put every word in block 0 and
    the last word of each left-column line near the gap went right ("Unani, Siddha" without its "and",
    a scan of Star Red Carpet)."""
    if not all(len(w) >= 7 for w in line):
        return []
    right = {w[5] for w in line if w[0] >= x}
    return [w for w in line if w[2] <= x + 2 and w[0] >= x - 40 and w[5] in right and _LABEL.match(w[4])]


def _lines(words) -> list:
    """Words grouped into lines by their vertical centre, top to bottom, each line left to right."""
    words = sorted(words, key=lambda w: ((w[1] + w[3]) / 2, w[0]))
    rows, cur, cy, ch = [], [], None, 0.0
    for w in words:
        yc, h = (w[1] + w[3]) / 2, w[3] - w[1]
        if cur and abs(yc - cy) <= max(2.0, 0.45 * max(h, ch)):
            cur.append(w)
            continue
        if cur:
            rows.append(cur)
        cur, cy, ch = [w], yc, h
    if cur:
        rows.append(cur)
    for r in rows:
        r.sort(key=lambda w: w[0])
    return rows


_LIST_LABEL = re.compile(r"^(?:[a-z]|[ivx]{1,4}|\d{1,3})[.)]$")
_SUBLIST_TITLE = re.compile(r"^(?:ii|iii|iv|vi|vii|viii)\.\s+[A-Z][^.;:]{3,50}$")   # "iii. Two years Waiting Period"
LIST_GAP = 15                 # points of white space before the label of a list's right column


def _list_columns(lines: list) -> list:
    """[(band, column, words of a line)] in reading order. A list set in two columns inside a page of one
    column (National Insurance's specified diseases in 4.2 "a. Hypertension ... h. Piles", its day care
    procedures "13. Reconstruction of the middle ear ... 75. Suture ...", 2026-12-02) was read across, one
    line of each column at a time. A run of at least three lines whose right part starts at the same x with
    a label ("g.", "75."), after a gap, and in which no line crosses that x, is read as two columns: the left
    one first. Other lines are as they were (band 0 above, then a band for each run)."""
    xs = []
    for i, ln in enumerate(lines):
        for a, b in zip(ln, ln[1:]):
            if b[0] - a[2] >= LIST_GAP and _LIST_LABEL.match(b[4]):
                xs.append((i, b[0]))
    runs = []
    for i, x in xs:
        if any(r[0] <= i <= r[1] for r in runs):
            continue
        fits = lambda ln: not any(w[0] < x - 3 and w[2] > x + 1 for w in ln)        # noqa: E731
        lo, hi = i, i
        while lo > 0 and fits(lines[lo - 1]) and any(w[0] >= x - 3 for w in lines[lo - 1]):
            lo -= 1                                    # lines above that also reach the right column
        while hi + 1 < len(lines) and fits(lines[hi + 1]):
            hi += 1
        labelled = sum(1 for j, x2 in xs if lo <= j <= hi and abs(x2 - x) <= 6)
        if labelled >= 3:
            while hi > i and not any(w[0] >= x - 3 for w in lines[hi]):
                hi -= 1                                # lines below with nothing right of x stay after the run
            runs.append((lo, hi, x))
    if not runs:
        return [(0, 0, ln) for ln in lines]
    out, band, k = [], 0, 0
    right = lambda ln, x: any(w[0] >= x - 3 for w in ln)        # noqa: E731
    for lo, hi, x in sorted(runs):
        out += [(band, 0, ln) for ln in lines[k:lo]]
        band += 1
        # a run may hold several lists, each under a title in the left column only: National's 2025 wording
        # has "ii. One year Waiting Period" with "a. ... c." left and "d. e." right, then "iii. Two years
        # Waiting Period" (2026-12-02). Such a title, on a line of its own after which the right column starts
        # again, begins a list of its own, so no list's right column is read after the next list's left one
        cuts = [j for j in range(lo + 1, hi) if not right(lines[j], x) and right(lines[j + 1], x)
                and _SUBLIST_TITLE.match(" ".join(w[4] for w in lines[j]))]
        for a, b in zip([lo] + cuts, cuts + [hi + 1]):
            for col, keep in ((0, lambda w: w[0] < x - 3), (1, lambda w: w[0] >= x - 3)):
                for ln in lines[a:b]:
                    part = [w for w in ln if keep(w)]
                    if part:
                        out.append((band, col, part))
            band += 1
        k = hi + 1
    out += [(band, 0, ln) for ln in lines[k:]]
    return out


def _row(words, key=()) -> _Row:
    return _Row(min(w[1] for w in words), max(w[3] for w in words), " ".join(w[4] for w in words), key)


def _page_items(page, ocr: bool = False):
    """(rows, tables) of a page; the words inside tables are not in the rows. On a page in two columns
    the left column is read before the right one, between lines that cross the gap (a heading across
    the page): each row and table carries its reading order in .key. ocr: the page is ocr.read_page's
    copy of a scan, whose words get ocr.fix_words."""
    import pymupdf
    tables = []
    found = []
    if len(page.get_drawings()) >= 4:     # ruled tables need drawn lines; this halves the reading time
        try:
            found = _find_tables(page)
        except Exception:  # noqa: BLE001 - no tables then
            found = []
    rects = []
    # words set vertically in the margin (ManipalCigna prints "ProHealth Prime | ... | June 2025" up the
    # side of every page) would join the lines they sit beside
    turned = [(line["bbox"], "".join(sp["text"] for sp in line["spans"]), line["dir"][1] < 0)
              for b in page.get_text("dict")["blocks"] for line in b.get("lines", []) if abs(line["dir"][0]) < 0.5]
    vertical = [t[0] for t in turned]
    words = page.get_text("words", sort=True)
    if ocr:
        from ocr import fix_words
        words = fix_words(words)
    words = [w for w in words
             if not any(v[0] <= (w[0] + w[2]) / 2 <= v[2] and v[1] <= (w[1] + w[3]) / 2 <= v[3] for v in vertical)]
    for t in found:
        rows = _grid_rows([r.cells for r in t.rows], lambda c: re.sub(r"\s+", " ", _cell_text(words, c, turned)).strip())
        if not rows:
            continue
        box = pymupdf.Rect(t.bbox)
        if _is_frame(box, rows, page):
            continue
        rects.append(box)
        tables.append(_Table(box.y0, box.y1, rows, t.col_count, page.rect.height, (box.x0, box.x1)))
    words = [w for w in words if not any(pymupdf.Rect(w[:4]).intersects(r) and
                                         r.contains(pymupdf.Point((w[0] + w[2]) / 2, (w[1] + w[3]) / 2))
                                         for r in rects)]
    gx = _gutter(words, page.rect.width, page.rect.height)
    if gx is None:
        out = []
        for band, col, ln in _list_columns(_lines(words)):
            out.append(_row(ln, (band, col, min(w[1] for w in ln))))
        bands = sorted({(r.key[0], r.y0) for r in out})
        for t in tables:          # a table goes in the band of the line above it
            t.key = (max((b for b, y in bands if y <= t.y0), default=0), 0, t.y0)
        return out, tables
    # bands: a line with a word across the gap, or a table across the page, ends the band of columns
    # above it; inside a band the left column is read first
    events = [("line", min(w[1] for w in ln), ln) for ln in _lines(words)]
    events += [("table", t.y0, t) for t in tables]
    events.sort(key=lambda e: e[1])
    out, band, cols = [], 0, ([], [])
    def close():
        nonlocal band
        if any(cols):
            for c, part in enumerate(cols):
                for ln in _lines(part):
                    out.append(_row(ln, (band, c, min(w[1] for w in ln))))
                part.clear()
            band += 1
    for kind, y, item in events:
        if kind == "table":
            x0, x1 = item.key
            if x0 < gx - 2 and x1 > gx + 2:          # across the page
                close()
                item.key = (band, 0, y)
                band += 1
            else:                                    # inside one column
                item.key = (band, 0 if x1 <= gx + 2 else 1, y)
            continue
        if _across(item, gx):
            close()
            out.append(_row(item, (band, 0, y)))
            band += 1
            continue
        label = _label_of_right(item, gx)
        cols[0].extend(w for w in item if w[2] <= gx and w not in label)
        cols[1].extend(w for w in item if w[0] >= gx or w in label)
    close()
    return out, tables


_FORM_FIELD = re.compile(r"^[A-Za-z][\w /().&'-]{2,40}\s*:\s*(?:\S{0,12})$")


def _is_field(part: str) -> bool:
    """An empty field of a form, "Policy No. :" or "Name of Insured :": a label whose last word starts
    with a capital (or is an abbreviation), then a colon and at most a short value. A sentence that
    leads into a list ("provided that:", "The following are excluded:") ends in a small word and is not
    a field; neither is a value cut at a hyphen ("Pre-hospitalization Medical Expenses: Pre-")."""
    m = _FORM_FIELD.match(part)
    if not m:
        return False
    label, _colon, value = part.partition(":")
    if re.match(r"^\(?[a-zA-Z0-9]{1,4}[.)]\s", label):
        return False                   # "a. PREAMBLE:", "i. Basic Cover:" are headings of a list, not fields
    words = label.split()
    if not words or value.strip().endswith("-"):
        return False
    last = words[-1]
    return last[:1].isupper() or last.endswith(".")


def _is_template(texts: list) -> bool:
    """A blank form or a filled-in example: placeholders ("DD/MM/YYYY", "{Address}", "Mr. X") or at
    least four empty fields ("Policy No. :") making up a tenth of the lines or more. A page of
    definitions in two narrow columns has many lines ending in a colon; they are not fields."""
    joined = "\n".join(texts)
    if sum(1 for rx in _TEMPLATE if rx.search(joined)) >= 2:
        return True
    fields = sum(1 for t in texts for part in re.split(r"\s{2,}|\s\|\s", t) if _is_field(part.strip()))
    return fields >= 4 and fields >= 0.1 * len(texts)


# ---------------------------------------------------------------- headings

class _Level:
    def __init__(self):
        self.established = False
        self.caps = False
        self.last = 0
        self.list_last = None
        self.fresh = True          # no heading at this level since its parent changed
        self.frozen = False        # another style opened under the parent: only a clause-like 1 opens this one
        self.small = False         # sections in lower-case letters (ICICI Elevate)


class _Outline:
    """The heading stack and the counters of each numbering style."""

    def __init__(self):
        self.levels = {"W": _Level(), "L": _Level(), "R": _Level(), "P": _Level(), "N": _Level(), "r": _Level(),
                       "a": _Level(), "M": _Level()}
        self.codes = {}                # "B" -> the last number of the codes B1, B2, ...
        self.runs_on = False           # the innermost heading is a letter that opens a paragraph
        self.rank = []                 # styles in the order they were established (outermost first)
        self.stack = []                # [(style, printed, heading line)]
        self.plans = {}                # index in stack -> plans
        self.scan = False              # the lines offered now are from a page read by OCR
        self.prev = ""                 # the line before the one offered, in the same passage
        self.implied_roman = False     # the Roman level was opened at "II." (_ROMAN_PART_II), for that part only

    def _deeper(self, style):
        if style == "D":
            return []
        i = self.rank.index(style)
        return self.rank[i + 1:]

    def _push(self, style, printed, line):
        self.runs_on = False
        order = self.rank + ["D"]
        r = order.index(style)
        outermost = not self.rank or style == self.rank[0]
        # an unnumbered section ("TABLE OF BENEFITS") holds the deeper levels that follow it, and ends at
        # the next heading of the outermost style ("D. EXCLUSIONS")
        keep = [e for e in self.stack if (e[0] == "S" and not outermost) or (e[0] != "S" and order.index(e[0]) < r)]
        self.stack = keep + [(style, printed, line)]
        # a style ranked between this heading and its parent did not open here, so it cannot open
        # among these headings: Star's coverage "A. ... G. Post-Hospitalization" holds a list "1. 2."
        parent = max((order.index(e[0]) for e in keep if e[0] != "S"), default=-1)
        for between in order[parent + 1:r]:
            lv = self.levels.get(between)
            if lv is not None and lv.fresh:
                lv.fresh, lv.frozen = False, True
        self.plans = {i: p for i, p in self.plans.items() if i < len(keep)}
        scope = plans_in(line)
        if scope:
            self.plans[len(self.stack) - 1] = scope

    def section(self, line):
        """An unnumbered section such as TABLE OF BENEFITS or ANNEXURE A."""
        self.stack = [("S", "", line)]
        self.plans = {}
        for lv in self.levels.values():
            lv.fresh = True
            lv.frozen = False
            lv.list_last = None

    def offer(self, text: str) -> bool:
        """Is this row a heading? If so, update the outline and return True."""
        return self._offer(text)

    def _offer(self, text: str) -> bool:
        if _continues_references(self.prev, text):
            return False
        if (_SECTION.match(text) or _GRIEVANCE.match(text)) and len(text) <= 80:
            self.section(text)
            return True
        m = _BULLET_SECTION.match(text)
        if m and self.rank:
            self.section(m.group(1))
            return True
        if _SPACED_CAPS.match(text):
            joined = re.sub(r"\s+", "", text)
            title = next((t for k, t in _SPACED_SECTIONS.items() if joined.startswith(k)), None)
            if title:
                self.section(title)
                return True
        m = _ROMAN_PART_II.match(text)
        lv = self.levels["R"]
        if m and self.rank[:1] == ["L"] and self.stack[:1] and self.stack[0][0] == "L" and not lv.established \
                and any(e[0] == "N" for e in self.stack):
            lv.established, self.implied_roman = True, True   # the Roman level opens at II, its I having
            self.rank.append("R")              # been the numbers above (A.1 ... A.55, then A.II.1); below the
            self._accepted("R", 2)             # numbers, as SBI's later Roman headings are, so the numbers
            self.stack = [e for e in self.stack if e[0] == "L"]     # under it get a level of their own
            self._push("R", m.group(1), text)
            return True
        m = _ROMAN_PART_LATE.match(text)
        if m and lv.established and lv.frozen and "N" in self.rank and self.rank.index("R") < self.rank.index("N") \
                and any(e[0] == "N" for e in self.stack) and not any(e[0] == "R" for e in self.stack):
            # the Roman level is in use elsewhere in the wording but did not open in this section, whose
            # numbers came first: the part opens at "II." and the numbers after it are its own
            self._accepted("R", 2)
            self._push("R", m.group(1), text)
            return True
        m = _DOTTED.match(text) or _DOTTED_GLUED.match(text)
        if m and not _REFERENCE_LINE.match(text):
            self._push("D", m.group(1), text)
            return True
        m = _SECTION_WORD.match(text) or _SECTION_TITLE.match(text)
        if m and len(text) <= 80 and self._accept_section(int(m.group(1))):
            self._push("W", m.group(1), text)
            return True
        m = _SECTION_CAPS.match(text)
        if m and len(text) <= 80 and self._accept_caps_section(int(m.group(1)), bool(m.group(2))):
            self._push("W", m.group(1), text)
            return True
        m = _SECTION_SMALL.match(text)
        if m and self._small_sections(ord(m.group(1)) - 96, m.group(2)):
            self._push("W", m.group(1), text)
            return True
        m = _PART_SMALL.match(text)
        if m and self.stack and self.stack[0][0] == "W" and self.levels["W"].small:
            v = roman_value(m.group(1).upper())
            lv = self.levels["P"]
            directly = all(e[0] in ("W", "P") for e in self.stack)        # "i. Basic Cover:" right under
            sibling = any(e[0] == "P" for e in self.stack) and v == lv.last + 1 \
                and m.group(2).split()[-1].lower().rstrip(":") in ("cover", "covers", "benefits", "definitions")
            if v and (directly or sibling) and (v == lv.last + 1 or (v == 1 and lv.fresh)):
                if not lv.established:
                    lv.established = True
                    self.rank.insert(self.rank.index("W") + 1, "P")
                self._accepted("P", v)
                self._push("P", m.group(1), text)
                return True
        m = _SECTION_LETTER.match(text)
        if m and len(text) <= 80:
            v = ord(m.group(1)) - 64
            w = self.levels["W"]
            part = re.search(r"\b(SPECIFIC|OTHER)\b", m.group(2).upper())
            if w.established and v == w.last and part \
                    and any(e[0] == "W" and e[1] == m.group(1) for e in self.stack):
                # Bajaj: "SECTION B) DEFINITIONS- SPECIFIC DEFINITIONS" after "... STANDARD DEFINITIONS":
                # the same section again, numbered from 1 again (refs B.Specific.3)
                self._accepted("W", v)
                self._push("W", m.group(1), text)
                lv = self.levels["P"]
                if not lv.established:
                    lv.established = True
                    self.rank.insert(self.rank.index("W") + 1, "P")
                self._accepted("P", 1 if part.group(1) == "SPECIFIC" else 2)
                self._push("P", part.group(1).title(), text)      # B.Specific.3, E.Other.31
                return True
            if self._accept_section(v):
                self._push("W", m.group(1), text)
                return True
        m = _PART_DOT.match(text)
        if m and self.stack and self.stack[0][0] == "W" and self.stack[0][1] == m.group(1):
            v = int(m.group(2))
            lv = self.levels["P"]
            if v == lv.last + 1 or (v == 1 and lv.fresh):
                if not lv.established:
                    lv.established = True
                    self.rank.insert(1, "P")
                self._accepted("P", v)
                self._push("P", m.group(2), text)
                return True
        m = _LETTER_DOTTED.match(text)
        if m and not _PART_DOT.match(text) and len(text) <= 100 \
                and not re.search(r",\s*[A-H]\.\s?\d", text):        # SBI: "C.3 HIV/AIDS Cover, C.4 Genetic
            self._push("D", m.group(1), text)                          # Disorder, ..." lists references
            return True
        m = _PART.match(text)
        if m and self.rank:
            # Tata AIG's "i. Standard Definitions" / "ii. Specific Definitions" under "Section 1": a part
            # whose definitions are numbered from 1 again
            v = roman_value(m.group(1).upper())
            lv = self.levels["P"]
            if v and (v == lv.last + 1 or (v == 1 and lv.fresh)):
                if not lv.established:
                    lv.established = True
                    self.rank.insert(1 if self.rank[0] in ("W", "R", "L") else 0, "P")
                self._accepted("P", v)
                self._push("P", m.group(1), text)
                return True
        m = _SMALL_LETTER.match(text)
        if m and "N" in self.rank and any(e[0] == "N" for e in self.stack):
            # HDFC ERGO: "b. Specified Disease/Procedure waiting period: Code – Excl02" under
            # "1. Waiting Periods"; the next letters go on without a code ("d. Investigation & ...")
            v = ord(m.group(1)) - 96
            lv = self.levels["a"]
            top = self.stack[-1][0]
            coded = bool(_CODE.search(m.group(2)))
            if (coded and (v == 1 and lv.fresh or top == "a" and v == lv.last + 1)) \
                    or (top == "a" and v == lv.last + 1 and m.group(2)[:1].isupper()
                        and (m.group(1) not in "ivx" or lv.last == v - 1)):
                if not lv.established:
                    lv.established = True
                    self.rank.insert(self.rank.index("N") + 1, "a")
                self._accepted("a", v)
                self._push("a", m.group(1), text)
                return True
        m = _DEF.match(text)
        if m and len(text) > 12:
            # HDFC ERGO: "Def. 1. Accident means ...": definitions numbered across the whole wording
            v = int(m.group(1))
            last = self.codes.get("Def", 0)
            if v == last + 1 or self.scan and v == last + 2:      # on a scan, one may be misread
                self.codes["Def"] = v
                self._push("D", "Def. " + m.group(1), text)
                n = self.levels["N"]               # numbered lines inside a definition are a list
                n.fresh, n.frozen = False, True
                return True
        m = _SMALL_ROMAN_CODE.match(text) or (self.stack and self.stack[-1][0] == "r"
                                              and re.match(r"^([ivx]{1,4})\.\s+([A-Z].*)$", text))
        if m and "N" in self.rank and any(e[0] == "N" for e in self.stack):
            # "i. 30 Days Waiting Period (Code-Excl03):" under "1. Exclusions with waiting periods"
            v = roman_value(m.group(1).upper())
            lv = self.levels["r"]
            if v and (v == lv.last + 1 or (v == 1 and lv.fresh)):
                if not lv.established:
                    lv.established = True
                    self.rank.insert(self.rank.index("N") + 1, "r")
                self._accepted("r", v)
                self._push("r", m.group(1), text)
                return True
        m = _CODE_H.match(text)
        if m and len(text) <= 120:
            letter, v = m.group(1), int(m.group(2))
            if v == self.codes.get(letter, 0) + 1:
                self.codes[letter] = v
                self._push("D", letter + m.group(2), text)
                n = self.levels["N"]               # numbered lines inside B4 are a list, not clauses
                n.fresh, n.frozen = False, True
                return True
        if self._styles(text):
            return True
        m = _PART_CAPS.match(text)
        if m and self.rank and self.rank[0] == "L" and any(e[0] == "L" for e in self.stack):
            # SBI: "A. STANDARD EXCLUSIONS" under "G. GENERAL EXCLUSIONS": a part, lettered from A again
            v = ord(m.group(1)) - 64
            lv = self.levels["P"]
            # SBI prints no "C." between "B. SPECIFIC CONDITIONS" and "D. STANDARD CONDITIONS FOR RENEWAL OF
            # THE CONTRACT" (2026-11-27): one letter may be missing when the title goes on from the last part's
            last = next((e[2] for e in reversed(self.stack) if e[0] == "P"), "")
            skipped = v == lv.last + 2 and bool(set(re.findall(r"[A-Z]{5,}", m.group(2))) &
                                                set(re.findall(r"[A-Z]{5,}", last.upper())))
            if v == lv.last + 1 or (v == 1 and lv.fresh) or skipped:
                if not lv.established:
                    lv.established = True
                    self.rank.insert(1, "P")
                self._accepted("P", v)
                self._push("P", m.group(1), text)
                return True
        m = _SPACED_LETTER.match(text)
        if m and self.rank and self.rank[0] == "L":
            lv = self.levels["L"]
            if ord(m.group(1)) - 64 == lv.last + 1:     # the next top-level letter, set with a stray space
                self._accepted("L", lv.last + 1)
                self._push("L", m.group(1), text)
                return True
        return False

    def _styles(self, text: str) -> bool:
        in_section = bool(self.stack) and self.stack[0][0] == "S"
        for style, rx in (("L", _LETTER), ("R", _ROMAN_H), ("N", _NUMBER), ("N", _NUMBER_MEANS)):
            m = rx.match(text)
            if not m:
                continue
            raw, title = m.group(1), m.group(2)
            v = ord(raw) - 64 if style == "L" else roman_value(raw) if style == "R" else int(raw)
            if not v:
                continue
            if style == "L" and v > 8 and not (self.levels["L"].established and v == self.levels["L"].last + 1
                                               and (is_caps(title) or not self.levels["L"].caps)):
                continue           # "I." after "H." is a letter (Star); otherwise I, V, X are Roman numerals
                                   # (SBI: "H. CONDITIONS" ... "I. Condition Precedent to the contract")
            if style == "N" and not in_section and self._nested_number(v, raw, title, text):
                return True
            if in_section:      # an annexure's numbered items are text; only the policy's next top-level
                lv = self.levels[style]                     # heading ("F. ...") ends the section
                if not (self.rank and style == self.rank[0] and v == lv.last + 1
                        and (is_caps(title) or not lv.caps)):
                    return False
                self._accepted(style, v)
                self._push(style, raw, text)
                return True
            if self._accept(style, v, title):
                self._push(style, raw, text)
                self.runs_on = style == "L" and bool(_RUNS_ON.search(title))
                if self.runs_on:
                    # "B. ICU charges as per the table given below;" or "A. Room: ... text": the letter
                    # opens a paragraph, so numbers under it are a list unless the first looks like a clause
                    for deeper in self._deeper("L"):
                        lv = self.levels[deeper]
                        lv.fresh, lv.frozen = False, True
                return True
            return False
        return False

    def _nested_number(self, v, raw, title, text) -> bool:
        """Numbers under a heading of a style ranked below the numbers: Bajaj's "D) EXCLUSIONS" >
        "I. Waiting Period" > "1. Pre-existing Diseases waiting period (Excl01):", SBI's "II. Conditions
        applicable during the contract" > "1. Cancellation:". Each numbering style otherwise keeps one
        rank in the whole wording, set by its first use (Bajaj's definitions are numbered under the
        section letters), so these numbers get a level of their own ("M") under the Roman heading."""
        if not self.stack or "N" not in self.rank:
            return False
        top = [e for e in self.stack if e[0] != "S"]
        if not top or top[-1][0] not in ("R", "P", "M"):        # not under a letter (Star: "A. The Company ...")
            return False
        lv = self.levels["M"]
        coded = bool(_CODE.search(title)) or bool(re.search(r"\(\s*excl\s*\d\d\s*\)", title, re.I))
        if top[-1][0] == "M":
            if lv.list_last is not None and v == lv.list_last + 1 and not (v == lv.last + 1 and coded):
                lv.list_last = v           # a list inside the clause ("1. Surgery ... 4. Body Mass Index")
                return False
            if v == lv.last + 1:
                self._accepted("M", v)
                self._push("M", raw, text)
                return True
            if v == 1:
                lv.list_last = 1
            return False
        if self.rank.index(top[-1][0]) < self.rank.index("N"):
            return False                   # the numbers already nest under it in the usual way
        heading_like = coded or is_caps(title) or (len(title) <= 60 and title.rstrip().endswith(":")) \
            or bool(re.match(r"^[A-Z][^.;:]{0,60}?\smeans\b", title))      # a definition: "Age or Aged means"
        if heading_like and lv.established and v == lv.last + 1 and v > 1 and coded:
            self._accepted("M", v)         # Bajaj numbers its exclusions on across "III. ..." (14. Maternity)
            self._push("M", raw, text)
            return True
        if v == 1 and heading_like:
            if not lv.established:
                lv.established = True
                self.rank.append("M")
            elif self.rank[-1] != "M":
                self.rank.remove("M")
                self.rank.append("M")
            self._accepted("M", 1)
            self._push("M", raw, text)
            return True
        return False

    def _accept(self, style, v, title) -> bool:
        lv = self.levels[style]
        if not lv.established:
            if style in ("L", "R") and any(e[0] in ("N", "D") for e in self.stack):
                return False           # a letter or Roman level cannot start inside a numbered clause
            if style == "N" and any(e[0] == "D" and e[1][:1].isdigit() for e in self.stack):
                return False           # nor a number level inside a dotted clause: National's "1. Cost of the
                                       # organ ... 2. Any other medical treatment" in 3.1.5 (2026-12-02)
            if (self.runs_on or lv.frozen) and not (is_caps(title) or _CODE.search(title)):
                return False           # nor can a list under a letter that opens a paragraph, or in a
                                       # definition ("Def. 2. ... :" then "1. ...")
            if v != 1:
                return False
            if style == "N" and _SENTENCE_START.match(title):
                lv.established = True          # the numbers are a level, but this one starts a list
                self.rank.append(style)
                lv.list_last = 1
                return False
            lv.established, lv.caps = True, is_caps(title)
            self.rank.append(style)
            self._accepted(style, v)
            return True
        if lv.caps and not is_caps(title):
            return False
        ok = False
        clause_like = is_caps(title) or bool(_CODE.search(title))
        if title[:1].islower() and not clause_like:
            return False               # "2. it needs ongoing or long-term control" is a list item
        if lv.frozen:                  # Star: "A. The Company shall not be liable ..." then
            if v == 1 and clause_like:     # "1. Pre-Existing Diseases – Code Excl 01" opens the numbers
                lv.frozen = False
                self._accepted(style, v)
                return True
            return False
        if lv.fresh and (v == 1 or v == lv.last + 1 or self.scan and v == 2):
            ok = True                  # on a scan the 1 may be misread: HDFC ERGO's "II. Specific Terms &
                                       # clauses" lost its "1. Change ..." and then all of 2 to 11
        elif lv.list_last is not None and v == lv.list_last + 1 and not (v == lv.last + 1 and (
                clause_like or style == "R" and _titled(title))):
            lv.list_last = v           # the list goes on (a tie with the clause count goes to the list,
            return False               # unless the line looks like a clause: "(Code- Excl04)", capitals;
                                       # or a Roman heading with a title: SBI's "II. Conditions applicable
                                       # during the contract" after a stray "I. Terms and conditions of the
                                       # Policy" inside "I. Condition Precedent ...", 2026-11-27)
        elif v == lv.last + 1:
            ok = True
        elif self.scan and v == lv.last + 2:
            ok = True                  # on a scan one heading may be misread: SBI's "5 AYUSH Day Care Centre"
                                       # lost its 5, and definitions 6 to 64 were then not headings
        elif style == "N" and is_caps(title) and v > lv.last:
            ok = True                  # ICICI skips 5 and 9 in its section headings
        elif v == 1:
            lv.list_last = 1
            return False
        if ok:
            self._accepted(style, v)
        return ok

    def _small_sections(self, v, title) -> bool:
        """ICICI Elevate's top level: "a. PREAMBLE:", "b. DEFINITIONS:", "c. Benefits", ... in lower-case
        letters. They are taken as sections only when the wording opens with "a." before any other
        heading, and then only as the next letter; inside a clause "d. Costs directly ..." is text."""
        lv = self.levels["W"]
        if not lv.established:
            if v != 1 or self.rank or not is_caps(title):
                return False
            lv.established, lv.small = True, True
            self.rank.insert(0, "W")
            self._accepted("W", 1)
            return True
        if not lv.small or v not in (lv.last + 1, lv.last + 2) or not _SECTION_WORDS.search(title):
            return False               # "d. Fallopian Tube Cancer" in a list is text; a section is named
        if v == lv.last + 2 and not is_caps(title.split()[0]):   # one letter may be missing (set in a
            return False                                        # table cell the reader did not offer)
        self._accepted("W", v)
        return True

    def _accept_section(self, v) -> bool:
        """"Section 1 – General Definitions": the outermost level, numbered 1, 2, 3 ... in order."""
        lv = self.levels["W"]
        if not lv.established:
            if v != 1 or self.rank:
                return False
            lv.established = True
            self.rank.insert(0, "W")
        elif v != lv.last + 1:
            return False
        self._accepted("W", v)
        return True

    def _accept_caps_section(self, v, dot=False) -> bool:
        """"1 RECITAL CLAUSE": the outermost level, only if the wording's first heading is "1 ..." in this form
        (so a list "10 LEGGINGS" or "1 AHMEDABAD" later in a wording is never one), then in order, one number
        may be missing (National's has no "3" heading). Once open, a later heading may have a full stop after
        its number: National's 2025 wording has "1 PREAMBLE", "2 DEFINITION", then "3. BENEFITS COVERED
        UNDER THE POLICY" and "5 EXCLUSIONS" (2026-12-02)."""
        lv = self.levels["W"]
        if not lv.established:
            if v != 1 or self.rank or dot:
                return False
            lv.established, self.caps_sections = True, True
            self.rank.insert(0, "W")
        elif not getattr(self, "caps_sections", False) or not lv.last < v <= lv.last + 2:
            return False
        self._accepted("W", v)
        return True

    def _accepted(self, style, v):
        if self.implied_roman and self.rank and style == self.rank[0]:
            # the next section ("B. SCOPE OF COVER") closes the Roman level opened at "II.": SBI's "I. The
            # Hospitalization is medically necessary ... ii. ... iii." in C.1 is a list, as before
            self.implied_roman = False
            r = self.levels["R"]
            r.established, r.last, r.fresh, r.frozen, r.list_last = False, 0, True, False, None
            self.rank.remove("R")
            self.stack = [e for e in self.stack if e[0] != "R"]
        lv = self.levels[style]
        lv.last, lv.list_last, lv.fresh = v, None, False
        for deeper in self._deeper(style):
            self.levels[deeper].fresh = True
            self.levels[deeper].frozen = False
            self.levels[deeper].list_last = None
        for name, other in self.levels.items():       # a level not yet in use starts afresh too
            if not other.established and name != style:
                other.frozen = False

    # -- what a passage needs to know
    def ref(self) -> tuple:
        """(the innermost number as printed, the full reference). A dotted number that continues its
        parent replaces it (4 + 4.1.1 -> 4.1.1; III.A.1 + 1.2 -> III.A.1.2); one that does not
        (ICICI's 1.1 under 8) is its own reference, as printed."""
        parts, printed = [], ""
        for style, num, _line in self.stack:
            if style == "S":
                continue
            printed = num
            if style == "D":
                if parts and num.startswith(parts[-1] + "."):
                    parts[-1] = num
                elif all(e[0] in ("W", "S") for e in self.stack[:self.stack.index((style, num, _line))]) \
                        and parts and not num[0].isalpha() and not parts[-1].isdigit():
                    parts.append(num)          # "1.1. Standard Definitions" under "SECTION A.": A.1.1, but
                                               # National's "3.1.5" under "2 OPERATIVE CLAUSE" is 3.1.5
                else:
                    return printed, num
            else:
                parts.append(num)
        return printed, ".".join(parts)

    def path(self) -> list:
        return [line for _s, _n, line in self.stack]

    def current_plans(self) -> list:
        for i in range(len(self.stack) - 1, -1, -1):
            if i in self.plans:
                return self.plans[i]
        return []


def plans_in(text: str) -> list:
    m = _PLANS.search(text)
    if not m:
        return []
    names = [n.strip() for n in re.split(r"\s*(?:&|,|\band\b)\s*", m.group(1)) if n.strip()]
    if any(n.lower() == "all" for n in names):
        return ["ALL"]
    return [n[:1].upper() + n[1:] for n in names]


# ---------------------------------------------------------------- reading

def _join_rows(rows: list) -> str:
    out = ""
    for r in rows:
        if not out:
            out = r
        elif out.endswith("-") and r[:1].islower():
            out += r
        else:
            out += "\n" + r
    return out


_NUMBER_CELL = re.compile(r"^\d{1,2}(?:\.\d{1,2}){1,3}$")
_TABLE_HEAD = (_SECTION_SMALL, _LETTER_DOTTED, _PART_DOT, _SECTION_LETTER, _SECTION_WORD, _GRIEVANCE)


def _table_headings(cells: list, outline, snapshot) -> list:
    """Clause headings set inside a table: ICICI Elevate's "d. EXCLUSIONS: Any expenses ..." and Aditya
    Birla's "D.1.1 – Pre-Existing Diseases (Code- Excl01) | Simpler version ...". A row whose first cell
    starts with a section or a lettered clause number is offered to the outline as a heading; the rows
    from it on are a passage of their own, under that clause. Only strongly marked styles: a plain "1."
    in a table is usually a numbered list (the non-payable items), so a number is offered only with an
    exclusion code ("1. Pre-Existing Diseases: Code Excl01") or as a short title ending in a colon. Returns [] when no row
    is a heading, else [(rows before the first heading, None), (rows, meta), ...]."""
    parts, cur, meta, found = [], [], snapshot("table"), False
    # a clause number alone in a row's first cell is offered only in a table of at most three columns (number,
    # item, limit), where each row reads on its own: a wider table's values need the column titles above them
    # (New India's modern treatments, 3.17.1 ... 3.17.12, by sum insured band), so it stays whole; and not in
    # an annexure, whose rows are numbered on their own (HDFC ERGO's plan chart, "1.1 | Hospitalization")
    narrow = max((len(c.split(" | ")) for c in cells), default=0) <= 3 \
        and not (outline.stack and outline.stack[0][0] == "S")
    for c in cells:
        first = next((x for x in c.split(" | ") if x.strip()), "")      # not a merged cell's place
        m = re.match(r"^(.{3,90}?:)\s", first)
        cand = m.group(1) if m else (first if len(first) <= 100 else first[:100])
        if _LETTER_DOTTED.match(first[:12] + " X"):
            # Aditya Birla: "D.1.1 Pre-Existing Diseases (Code- Excl01) a) Expenses related to ..." - the
            # heading ends at its exclusion code, at a lettered item "a)", or at a full stop
            m = re.match(r"^([A-H][\d.IVXivx]*\s+.{3,100}?(?:\(\s*code[^)]*\)|(?=\s+[a-z]\)\s)|(?=\.\s)))", first, re.I)
            cand = m.group(1) if m else first
            if len(cand) > 80:
                cand = cand[:60].rsplit(" ", 1)[0]
            cand = cand.rstrip(" .")
        numbered = bool(_NUMBER.match(cand)) and (bool(_CODE.search(first)) or (cand.endswith(":") and len(cand) <= 60))
        rest = [x for x in c.split(" | ") if x.strip()][1:]
        if narrow and _NUMBER_CELL.match(first) and rest and rest[0][:1].isupper():
            # National's sub-limits table: "3.1 | Room Charges Room Rent, ..." - a clause number alone in
            # its cell, its title and text in the next
            cand = (first + " " + rest[0])[:80].rsplit(" ", 1)[0]
            numbered = True
        if (numbered or any(rx.match(cand) for rx in _TABLE_HEAD)) and outline.offer(cand):
            parts.append((cur, meta))
            cur, meta, found = [c], snapshot("table"), True
            continue
        cur.append(c)
    parts.append((cur, meta))
    return parts if found else []


def _chunks(rows: list, limit: int = 0) -> list:
    """Split [(page, text)] into chunks of at most `limit` (default MAX_CHARS) characters, at row boundaries."""
    limit = limit or MAX_CHARS
    out, cur, size = [], [], 0
    for page, text in rows:
        if cur and size + len(text) > limit:
            # a list's title near the end of the chunk goes to the next one, with its items: National's
            # "iii. Two years Waiting Period" would end one chunk and its "b. ... t." begin the next
            at = next((i for i in range(len(cur) - 1, 0, -1) if _SUBLIST_TITLE.match(cur[i][1])
                       and re.match(r"^(?:a[.)]|1[.)])\s", (cur[i + 1][1] if i + 1 < len(cur) else text))), None)
            if at is not None and sum(len(t) + 1 for _p, t in cur[:at]) >= limit // 2:
                out.append(cur[:at])
                cur = cur[at:]
                size = sum(len(t) + 1 for _p, t in cur)
                if size + len(text) <= limit:
                    cur.append((page, text))
                    size += len(text) + 1
                    continue
            out.append(cur)
            cur, size = [], 0
        cur.append((page, text))
        size += len(text) + 1
    if cur:
        out.append(cur)
    return out


def _scan_heading(outline, text: str) -> str:
    """A line of a page read by OCR, with two misread heading numbers put right, given the outline so far:
    "l." is Roman "I." unless a lettered list has reached "k." (HDFC ERGO's "I. Standard Definitions"
    read as "l."); "II." right after clause 10 is "11." unless a Roman heading is above it, whose next
    part it may be (Star's "11. Excluded Providers" read as "II.")."""
    if text.startswith("l. ") and outline.levels["a"].last != 11:
        return "I." + text[2:]
    if (re.match(r"^II\.\s", text) and ("N", "10") in [e[:2] for e in outline.stack]
            and not any(e[0] == "R" for e in outline.stack)):
        return "11." + text[3:]
    return text


def _chars(items) -> int:
    rows, tables = items
    return sum(len(r.text) for r in rows) + sum(len(c) for t in tables for row in t.rows for c in row)


def _read_scans(pdf, pages: list, limit, progress) -> tuple:
    """OCR the pages with almost no text, at most `limit` of them (None: all), in place in `pages`.
    Returns (the pages read, a warning or '')."""
    import ocr
    scans = [i for i, items in enumerate(pages) if _chars(items) < MIN_PAGE_CHARS]
    if not scans:
        return [], ""
    if not ocr.available():
        return [], ("OCR is not set up on this computer (no Tesseract language file: run "
                    "python fetch_ocr_data.py), so pages with no text were not read")
    todo = scans if limit is None else scans[:limit]
    done = []
    for n, i in enumerate(todo):
        progress(n, len(todo))
        one = ocr.read_page(pdf[i])
        if one is None:                     # a blank page
            continue
        try:
            items = _page_items(one[0], ocr=True)
        finally:
            one.close()
        if _chars(items) >= MIN_PAGE_CHARS:
            pages[i] = items
            done.append(i + 1)
    progress(len(todo), len(todo))
    # "I. COVERAGE" read as "1. COVERAGE": the rows of all pages in reading order
    order = [(i, r) for i, (rows, _t) in enumerate(pages) for r in sorted(rows, key=lambda r: r.key or (0, 0, r.y0))]
    for k in ocr.first_roman([r.text for _i, r in order]):
        i, r = order[k]
        if i + 1 in done:
            r.text = "I." + r.text[2:]
    left = len(scans) - len(todo)
    return done, (f"only the first {limit} pages with no text were read by OCR; {left} more were not"
                  if left else "")


def running_shapes(texts: list, n_pages: int) -> set:
    """Shapes of the running lines (headers, footers): the same shape on at least half of the pages (3 pages
    or more). texts: each page's row texts."""
    if n_pages < 3:
        return set()
    count = Counter()
    for tx in texts:
        count.update({shape(t) for t in tx})
    need = max(2, int(0.5 * n_pages + 0.999))
    running = {s for s, n in count.items() if n >= need}
    # two running lines read as one row: National's 2025 footer is "Regd. & Head Office: ... Plot no. UIN:
    # ..." with "Page 9 of 19" on a row of its own on pages 9 to 19, but set inside it on pages 1 to 8
    # (2026-12-02), so the joined row is on fewer than half of the pages
    parts = [r for r in running if len(r) >= 8]
    joined = {s for s in count if s not in running
              and any(r in s and re.sub(r"\s+", " ", s.replace(r, " ", 1)).strip() in running for r in parts)}
    return running | joined


def read(path: str, doc_id: str = "D1", name: str = "", ocr: bool = False, ocr_limit=None,
         progress=None) -> Document:
    """The Document of a policy PDF. ocr: read the pages that have no text (scans) by OCR, at most
    ocr_limit of them; progress(done, total) is called before each such page."""
    import pymupdf
    name = name or os.path.splitext(os.path.basename(path))[0]
    ocr_pages, ocr_note = [], ""
    with pymupdf.open(path) as pdf:
        pages = [_page_items(p) for p in pdf]
        n_pages = pdf.page_count
        if ocr:
            ocr_pages, ocr_note = _read_scans(pdf, pages, ocr_limit, progress or (lambda done, total: None))
    texts = [[r.text for r in rows] for rows, _t in pages]
    chars = [_chars(items) for items in pages]              # a page that is all table has text
    no_text = [i + 1 for i, c in enumerate(chars) if c < MIN_PAGE_CHARS]
    running = running_shapes(texts, n_pages)
    first_seen = {}
    for tx in texts:
        for t in tx:
            first_seen.setdefault(shape(t), t)
    uin = next((m.group(0) for tx in texts for t in tx for m in [_UIN.search(t)] if m), "")
    template_pages = [i + 1 for i, (rows, tables) in enumerate(pages)
                      if _is_template([r.text for r in rows] + [" | ".join(row) for t in tables for row in t.rows])]

    outline = _Outline()
    first_meta = None                   # the outline before a table's own headings were read
    passages, per_page = [], Counter()
    buf, buf_meta = [], None            # rows [(page, text)] of the current clause, and its outline snapshot
    last_table = None

    def snapshot(kind="clause"):
        printed, ref = outline.ref()
        return {"kind": kind, "clause": printed, "ref": ref, "path": outline.path(), "plans": outline.current_plans()}

    def emit(rows, meta):
        nonlocal last_table
        if not rows:
            return
        plans = meta["plans"]
        for chunk in _chunks(rows):
            page = chunk[0][0]
            per_page[page] += 1
            passages.append(Passage(id=f"{doc_id}-p{page}-{per_page[page]}", doc=doc_id, page=page,
                                    last_page=chunk[-1][0], kind=meta["kind"], clause=meta["clause"],
                                    ref=meta["ref"], path=list(meta["path"]), plans=list(plans),
                                    text=_join_rows([t for _p, t in chunk])))
        last_table = None

    def flush(child_follows=False):
        nonlocal buf, buf_meta
        bare = len(buf) == 1 and buf_meta and buf_meta.get("heading") and (
            child_follows or (not buf_meta.get("ref") and len(buf[0][1].split()) <= 3))
        if buf and not bare:     # a bare parent heading ("8. CLAIM PROCEDURE") stays in its children's path;
            emit(buf, buf_meta or snapshot())   # so does a bare short section heading ("Annexure A")
        buf, buf_meta = [], None

    for pno, (rows, tables) in enumerate(pages, 1):
        outline.scan = pno in ocr_pages
        template = pno in template_pages
        if template:
            flush()
        items = [("row", r.key or (0, 0, r.y0), r) for r in rows if shape(r.text) not in running]
        items += [("table", t.key or (0, 0, t.y0), t) for t in tables]
        items.sort(key=lambda x: x[1])
        tbuf = []
        for i, (kind, _y, item) in enumerate(items):
            if kind == "table":
                cells = [" | ".join(c for c in row if c) for row in item.rows]
                cells = [c for c in cells if c]
                if not template:
                    later = _table_headings(cells, outline, snapshot)
                    if later:                       # clause headings inside the table: the rows before
                        cells = later[0][0]         # the first stay here, each later part is its own passage
                        first_meta = later[0][1]
                        pending_parts = later[1:]
                    else:
                        pending_parts = []
                else:
                    pending_parts = []
                continued = (last_table is not None and i == 0 and item.cols == last_table["cols"]
                             and item.y0 < 0.2 * item.page_height)
                if template:
                    tbuf += [(pno, c) for c in cells]
                    continue
                if continued:
                    p = passages[last_table["index"]]
                    rows_text = [(pno, c) for c in cells]
                    if rows_text and len(p.text) + sum(len(c) for _p, c in rows_text) <= MAX_CHARS:
                        p.text += "\n" + "\n".join(c for _p, c in rows_text)
                        p.last_page = pno
                        last_table["end"] = item.y1
                    elif rows_text:
                        flush()
                        emit(rows_text, {**passages[last_table["index"]].__dict__, "kind": "table",
                                         "path": passages[last_table["index"]].path})
                    for part_cells, meta in pending_parts:
                        flush()
                        emit([(pno, c) for c in part_cells], meta)
                    first_meta = None
                    last_table = {"index": len(passages) - 1, "cols": item.cols, "end": item.y1}
                    continue
                caption = []        # a short line just above the table ("Table B. 48 Months' waiting period")
                if (buf and i > 0 and items[i - 1][0] == "row" and len(buf[-1][1]) <= CAPTION_CHARS
                        and not _GOES_ON.match(buf[-1][1])):    # "premium for the … below:" ends a sentence
                    caption = [buf.pop()]
                    if not buf:
                        buf_meta = None
                flush(child_follows=True)   # a heading left alone above its table goes in the table's path
                if cells or caption:
                    emit(caption + [(pno, c) for c in cells], first_meta or snapshot("table"))
                for part_cells, meta in pending_parts:
                    emit([(pno, c) for c in part_cells], meta)
                first_meta = None
                last_table = {"index": len(passages) - 1, "cols": item.cols, "end": item.y1}
                continue
            text = _GLUED_MEANS.sub(r"\1 means", item.text.strip())
            if outline.scan:
                text = _scan_heading(outline, text)
            if template:
                tbuf.append((pno, text))
                continue
            old_path = outline.path()
            outline.prev = buf[-1][1] if buf else ""
            if outline.offer(text):
                new_path = outline.path()
                flush(child_follows=len(new_path) > len(old_path) and new_path[:len(old_path)] == old_path)
                buf, buf_meta = [(pno, text)], {**snapshot(), "heading": True}
                continue
            if not buf:
                buf_meta = snapshot()
            buf.append((pno, text))
            if buf_meta.get("heading") and len(buf) <= 3 and not buf_meta["plans"]:
                scope = plans_in(text)          # "(Applicable only for Gold and Senior Citizen plans)"
                if scope:
                    outline.plans[len(outline.stack) - 1] = scope
                    buf_meta["plans"] = scope
            last_table = None
        if template:
            emit(tbuf, {"kind": "template", "clause": "", "ref": "", "path": [], "plans": []})
    flush()
    for p in passages:
        p.ocr = any(n in ocr_pages for n in range(p.page, p.last_page + 1))
    warnings = []
    if ocr_pages:
        warnings.append(f"pages {ocr_pages} are scans, read by OCR: words, numbers and clause numbers on them "
                        "may be misread")
    if ocr_note:
        warnings.append(ocr_note)
    if no_text:
        warnings.append(f"pages {no_text} have almost no text" + ("" if ocr else ": they need OCR (read(..., ocr=True))"))
    if template_pages:
        warnings.append(f"pages {template_pages} are a blank form or an example (e.g. a specimen schedule): "
                        f"their passages are marked as templates")
    return Document(doc_id, name, n_pages, uin, passages, sorted(first_seen[s] for s in running),
                    template_pages, no_text, warnings, ocr_pages)


# ---------------------------------------------------------------- report

KEYWORDS = ("co-pay", "cataract", "room rent", "waiting period", "excl02")


def report(doc: Document, samples: int = 2) -> str:
    kinds = Counter(p.kind for p in doc.passages)
    refs = []
    for p in doc.passages:
        if p.ref and (not refs or refs[-1] != p.ref):
            refs.append(p.ref)
    out = [f"=== {doc.name}  ({doc.pages} pages, UIN {doc.uin or 'not found'})",
           f"passages: {len(doc.passages)} ({', '.join(f'{n} {k}' for k, n in sorted(kinds.items()))}); "
           f"longest {max((len(p.text) for p in doc.passages), default=0)} characters",
           f"clause references in reading order ({len(refs)}): {', '.join(refs[:40])}"
           + (f" ... {', '.join(refs[-8:])}" if len(refs) > 40 else "")]
    scoped = [(p.ref or p.id, p.plans) for p in doc.passages if p.plans]
    if scoped:
        seen = []
        for r, pl in scoped:
            if (r, pl) not in seen:
                seen.append((r, pl))
        out.append(f"plans stated ({len(seen)}): " + "; ".join(f"{r}: {', '.join(pl)}" for r, pl in seen[:12]))
    out += [f"warning: {w}" for w in doc.warnings]
    out.append(f"running lines removed: {len(doc.running_lines)}")
    no_ref = [p.id for p in doc.passages if not p.ref and p.kind == "clause"]
    out.append(f"passages without a clause number: {len(no_ref)}" + (f" (first: {', '.join(no_ref[:6])})" if no_ref else ""))
    for kw in KEYWORDS:
        hits = [p for p in doc.passages if kw in p.text.lower()][:samples]
        for p in hits:
            snippet = re.sub(r"\s+", " ", p.text)[:260]
            out.append(f"--- '{kw}' -> [{p.id}] {p.label}" + (f" · plans: {', '.join(p.plans)}" if p.plans else ""))
            out.append(f"    {snippet}")
    return "\n".join(out)


def main(argv=None) -> int:
    import glob
    import argparse
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Read policy PDFs into passages and report how they were read.")
    ap.add_argument("paths", nargs="*", help="PDF files or folders (default: the documents folder)")
    ap.add_argument("--ocr", action="store_true", help="read pages that have no text (scans) by OCR")
    a = ap.parse_args(argv)
    paths = []
    for p in a.paths or ["documents"]:
        paths += sorted(glob.glob(os.path.join(p, "*.pdf"))) if os.path.isdir(p) else [p]
    if not paths:
        print("No PDF found: run  python fetch_documents.py  first.")
        return 1
    parts = []
    for i, p in enumerate(paths, 1):
        t0 = time.perf_counter()
        doc = read(p, doc_id=f"D{i}", ocr=a.ocr)
        parts.append(report(doc) + f"\nread in {time.perf_counter() - t0:.1f} s")
        with open(os.path.splitext(p)[0] + ".passages.jsonl", "w", encoding="utf-8") as f:
            for q in doc.passages:
                f.write(json.dumps({**asdict(q), "label": q.label}, ensure_ascii=False) + "\n")
    text = "\n\n".join(parts)
    print(text)
    os.makedirs("documents", exist_ok=True)
    with open(os.path.join("documents", "reader_report.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print("\nSaved documents/reader_report.txt (and a .passages.jsonl next to each PDF)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
