"""
policy_factory.py - SYNTHETIC policy PDFs for the tests (no insurer's document is stored in the
repository). Generated at test time with PyMuPDF; the wording is invented for these tests.

  numbered_policy(): 4 pages, clauses numbered 4.1, 4.2, 6.3; a running UIN footer on every page;
      a ruled two-column table of benefits; page 4 has no text (as a scan would).
  roman_policy(): 3 pages, clauses numbered C.I.1, D.I.3 and III.A.1.2, exclusion codes Excl01/Excl02.
  digit_style(), uiic_style(), icici_style(): small policies numbered the way the three sample wordings
      are (see reader.py), for the reader's tests.
  scanned(): an image-only copy of a synthetic policy, as a scanner makes it (for the OCR tests).
  quirky_policy(): 1 page with what the real wordings showed on 2026-11-23: a table whose words are
      placed one by one with no space characters (PyMuPDF's table text then reads "TypeofClaim"), and
      the misprinted exclusion codes "Excl0l" and "Exc116".
"""
import pymupdf

W, H = 595, 842


def _footer(page, n, total):
    page.insert_text((60, 815), f"Synthetic Health Policy | UIN: SYNHLIP26001V012627 | Page {n} of {total}", fontsize=8)


def _text(page, y, lines, size=10):
    page.insert_text((60, y), lines, fontsize=size, lineheight=1.4)
    return y + 14 * len(lines)


def _table(page, x, y, rows, widths, row_h=20):
    for r, row in enumerate(rows):
        cx = x
        for c, cell in enumerate(row):
            page.draw_rect(pymupdf.Rect(cx, y + r * row_h, cx + widths[c], y + (r + 1) * row_h), width=0.8)
            page.insert_text((cx + 4, y + r * row_h + 14), cell, fontsize=9)
            cx += widths[c]
    return y + len(rows) * row_h


def numbered_policy(path: str) -> str:
    doc = pymupdf.open()
    p = doc.new_page(width=W, height=H)
    y = _text(p, 80, ["SYNTHETIC HEALTH POLICY - POLICY WORDING"], 14)
    y = _text(p, y + 20, ["4. COVERAGE",
                          "4.1 Room Rent: room, boarding and nursing expenses up to 2% of the Sum Insured,",
                          "subject to a maximum of Rs. 5,000 per day.",
                          "4.2 Co-payment: each claim is subject to a co-payment of 5% of the admissible amount."])
    _footer(p, 1, 4)
    p = doc.new_page(width=W, height=H)
    y = _text(p, 80, ["6. WAITING PERIODS",
                      "6.3 Specified diseases: expenses for cataract are not covered during the first",
                      "twenty four (24) months of continuous coverage."])
    _footer(p, 2, 4)
    p = doc.new_page(width=W, height=H)
    y = _text(p, 80, ["TABLE OF BENEFITS"])
    _table(p, 60, y + 10, [["Benefit", "Limit"], ["Room rent", "2% of SI, max Rs. 5,000 per day"],
                           ["Cataract", "25% of SI or Rs. 40,000 per eye"], ["Co-payment", "5% of every claim"]],
           [160, 260])
    _footer(p, 3, 4)
    p = doc.new_page(width=W, height=H)                   # no text at all: as a scanned page
    p.draw_rect(pymupdf.Rect(60, 60, 535, 780), color=(0.6, 0.6, 0.6), fill=(0.9, 0.9, 0.9))
    doc.save(path)
    return path


def roman_policy(path: str) -> str:
    doc = pymupdf.open()
    for n, lines in enumerate([
        ["C. COVERAGE", "C.I.1 Room rent is payable up to 2% of the Sum Insured per day.",
         "C.I.3 Cataract treatment is limited to 25% of the Sum Insured per eye."],
        ["D. EXCLUSIONS", "D.I.1 Pre-existing Diseases (Code - Excl01): excluded until 36 months of coverage.",
         "D.I.3 Specified disease waiting period (Excl02): 24 months for the listed conditions."],
        ["III. BENEFITS (Gold and Senior Citizen plans only)",
         "III.A.1.2 Sub-limits apply to the Gold and Senior Citizen plans only."],
    ], 1):
        p = doc.new_page(width=W, height=H)
        _text(p, 80, lines)
        _footer(p, n, 3)
    doc.save(path)
    return path


def quirky_policy(path: str) -> str:
    doc = pymupdf.open()
    p = doc.new_page(width=W, height=H)
    y = 100
    rows = [["Sl No", "Type of Claim"], ["1", "Reimbursement of hospitalisation"], ["2", "Cashless claims in network"]]
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            cx = 60 + c * 200
            p.draw_rect(pymupdf.Rect(cx, y + r * 20, cx + 200, y + (r + 1) * 20), width=0.8)
            wx = cx + 4
            for word in cell.split():                 # one word at a time: no space characters
                p.insert_text((wx, y + r * 20 + 14), word, fontsize=9)
                wx += pymupdf.get_text_length(word, fontsize=9) + 3
    _text(p, 200, ["6.1. Pre-Existing Diseases (Code- Excl0l)", "7.13. Unproven Treatments:(Code- Exc116)",
                   "7.14. Sterility and Infertility: (Code- Excl17)"])
    doc.save(path)
    return path


def _policy(path, pages, footer="Synthetic Policy Wording (SYNHLIP26001V012627)", tables=None):
    """pages: lists of lines; tables: {page index: (y, rows, widths)}. A footer with the page number goes
    on every page (a running line the reader must remove)."""
    doc = pymupdf.open()
    n = len(pages)
    for i, lines in enumerate(pages):
        p = doc.new_page(width=W, height=H)
        y = 70
        for line in lines:
            p.insert_text((60, y), line, fontsize=9.5)
            y += 14
        if tables and i in tables:
            ty, rows, widths = tables[i]
            _table(p, 60, ty, rows, widths)
        if footer:
            p.insert_text((60, 815), f"{footer}    Page {i + 1} of {n}", fontsize=8)
    doc.save(path)
    return path


def digit_style(path):
    return _policy(path, [
        ["A. PREAMBLE", "This Policy is a contract of insurance.",
         "B. DEFINITIONS", "I. STANDARD DEFINITIONS:", "1. Accident means a sudden and unforeseen event.",
         "2. Co-payment means a cost sharing requirement.", "II. SPECIFIC DEFINITIONS:",
         "3. Age means age on the last birthday.",
         "C. BENEFITS COVERED UNDER THE POLICY", "I. COVERAGE", "1. Hospitalization",
         "i. Room Rent up to 2% of the sum insured subject to maximum of Rs.5000/- per day.",
         "1.1 Other expenses", "Note:", "1. Expenses of Hospitalization for 24 consecutive hours only.",
         "2. Proportionate deductions apply.", "2. Cataract Treatment",
         "Limited to 25% of Sum Insured or Rs.40,000/-, whichever is lower, per eye.",
         "3. The following procedures are covered up to 50% of Sum Insured:",
         "A. Uterine Artery Embolization", "B. Balloon Sinuplasty", "C. Deep Brain stimulation",
         "D. Oral chemotherapy", "E. Robotic surgeries"],
        ["D. EXCLUSIONS", "I. STANDARD EXCLUSIONS", "1. Pre-Existing Diseases (Code- Excl01)",
         "Excluded until the expiry of 36 months of continuous coverage.",
         "2. Specific Waiting Period: (Code- Excl02)", "i. 24 Months waiting period",
         "1. Benign ENT disorders", "2. Tonsillectomy", "3. Adenoidectomy", "4. Mastoidectomy",
         "5. Cataract and age-related eye ailments", "ii. 36 Months waiting period",
         "1. Treatment for joint replacement", "2. Age-related Osteoarthritis",
         "3. Investigation & Evaluation (Code- Excl04)", "Expenses for admission primarily for diagnostics.",
         "II. SPECIFIC EXCLUSIONS", "4. War and war like occurrence.",
         "E. GENERAL TERMS & CLAUSES", "I. STANDARD GENERAL TERMS AND CLAUSES", "1. Disclosure of Information",
         "The Policy shall be void in the event of misrepresentation."],
        ["TABLE OF BENEFITS", "The benefits below apply on Individual and Floater basis."],
        [""],
    ], tables={2: (110, [["Benefit", "Limit"], ["Room rent", "2% of SI, max Rs. 5,000 per day"],
                         ["Cataract", "25% of SI or Rs. 40,000 per eye"]], [160, 260]),
               3: (40, [["Co Pay", "5% co pay on all claims"], ["Cumulative bonus", "5% per claim free year"],
                        ["Pre-existing Disease", "after 36 months"]], [160, 260])})


def uiic_style(path):
    return _policy(path, [
        ["I. PREAMBLE", "A. Operative Clause", "This Policy is a contract of insurance.",
         "II. DEFINITIONS", "A. Standard Definitions", "1. Accident", "means a sudden event.",
         "2. Room Rent", "means the amount charged towards room and boarding.",
         "B. Specific Definitions", "1. Age", "means completed years on the last birthday.",
         "III. BENEFITS COVERED", "A. Base Cover", "1. In-patient Hospitalisation Expenses Cover",
         "We will pay the Reasonable and Customary Charges.", "1.1 Note", "i. PROPORTIONATE PAYMENT CLAUSE applies.",
         "1.2 Sub-limit:", "(Applicable only for Gold and Senior Citizen plans)",
         "Cataract up to 25% of Sum Insured or Rs. 40,000 per eye.", "2. Road Ambulance Cover",
         "Up to Rs. 2500 per person per policy period."],
        ["IV. EXCLUSIONS", "A. Waiting Periods (Only Applicable for Gold & Senior Citizen Plans)",
         "1. Pre-Existing Diseases (Code - Excl01):", "Excluded until 36 months of continuous coverage.",
         "2. 30-Day Waiting Period (Code - Excl03):", "Illness within 30 days is excluded.",
         "B. Standard Permanent Exclusions (Applicable for ALL Plans)", "3. Investigation & Evaluation (Code - Excl04)",
         "Admission primarily for diagnostics is excluded.", "C. Specific Permanent Exclusions (Applicable for ALL Plans)",
         "1. All expenses arising from war."],
        ["POLICY SCHEDULE", "Dear Mr/Ms./Mrs. Name of Policyholder", "Policyholder Name :", "Policy No. :",
         "Period of Insurance : From DD/MM/YYYY To DD/MM/YYYY", "Address : {Address}", "Mobile :",
         "Name of Insured Person: Mr. X  Plan: Platinum  Sum Insured: 3,00,000"],
        ["V. GENERAL TERMS AND CLAUSES", "A. Standard Terms and Clauses", "1. Cancellation",
         "You may cancel this policy by giving 7 days notice."],
    ], footer="UIN: SYNHLIP26002V012627")


def icici_style(path):
    return _policy(path, [
        ["Synthetic Arogya Policy", "Policy Wordings", "1. PREAMBLE", "This Policy is a contract of insurance.",
         "3. DEFINITIONS", "3.1. Accident means a sudden, unforeseen and involuntary event.",
         "3.2. Co-payment means a cost sharing requirement.", "4. COVERAGE", "4.1. Hospitalization",
         "i. Room Rent up to 2% of the sum insured subject to maximum of Rs.5000/- per day.",
         "4.1.1. Other expenses", "i. Expenses incurred on treatment of cataract subject to the sub limits",
         "4.2. The following procedures will be covered up to 50% of Sum Insured:",
         "A. Uterine Artery Embolization", "B. Balloon Sinuplasty",
         "6. WAITING PERIOD", "6.1. Pre-Existing Diseases (Code- Excl0l)",
         "a) Expenses related to the treatment of a pre-existing Disease shall be excluded until the expiry of"],
        ["36 months of continuous coverage after the date of inception of the first policy with us.",
         "7. EXCLUSIONS", "7.1. Sterility and Infertility: (Code- Excl17)", "I. Any type of contraception, sterilization",
         "II. Assisted Reproduction services", "8. CLAIM PROCEDURE", "1.1. Procedure for Cashless claims:",
         "Cashless treatment is only available at a Network Provider.", "9.1. Documents to be submitted:",
         "a) Duly completed Claim form", "9.2. Co-payment",
         "Each and every claim under the Policy shall be subject to a Copayment of 5%.",
         "10. GENERAL TERMS &CONDITIONS", "10.1. Disclosure of Information", "The Policy shall be void."],
        ["11. REDRESSAL OF GRIEVANCE", "Contact the Company through its website.",
         "12. Insured may also approach the Insurance Ombudsman."],
    ], footer="ICICI-like General Insurance | UIN: SYNHLIP26003V012627 | Mumbai 400 064")


_FILLER = ("expenses incurred on the advice of a medical practitioner for treatment taken in a hospital "
           "during the policy period are payable up to the sum insured stated in the schedule and subject "
           "to the terms conditions and exclusions of this policy").split()


def _column_lines(first: str, n: int, width: float = 240) -> list:
    """n lines of running text nearly `width` points wide at 9 pt, starting with `first`, as a
    justified column has."""
    words, lines, cur, i = first.split(), [], "", 0
    while len(lines) < n:
        w = words.pop(0) if words else _FILLER[i % len(_FILLER)]
        if not words:
            i += 1
        if cur and pymupdf.get_text_length(f"{cur} {w}", fontsize=9) > width:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    return lines


def two_column_policy(path: str) -> str:
    """1 page: a heading across the page, then two columns of running text (as Star Health, SBI
    General and ManipalCigna print), then a footer across the page."""
    doc = pymupdf.open()
    p = doc.new_page(width=W, height=H)
    p.insert_text((60, 60), "SYNTHETIC HEALTH INSURANCE COMPANY LIMITED | POLICY WORDINGS", fontsize=11)
    left = _column_lines("2.1 Room Rent means the amount charged by a Hospital for the room", 30)
    right = _column_lines("2.2 Co-payment means a cost sharing requirement under which the insured", 30)
    for i, (a, b) in enumerate(zip(left, right)):
        y = 100 + 18 * i
        p.insert_text((50, y), a, fontsize=9)
        p.insert_text((305, y), b, fontsize=9)
    p.insert_text((60, 815), "Synthetic Health Policy | UIN: SYNHLIP26004V012627 | Page 1 of 1", fontsize=8)
    doc.save(path)
    return path


def label_value_page(path: str) -> str:
    """1 page of labels on the left and values on the right (a schedule): not two columns of text."""
    doc = pymupdf.open()
    p = doc.new_page(width=W, height=H)
    for i in range(30):
        y = 80 + 20 * i
        p.insert_text((60, y), f"Item {i + 1} of the schedule", fontsize=10)
        p.insert_text((330, y), f"Rs. {(i + 1) * 1000} per policy year for each insured person", fontsize=10)
    doc.save(path)
    return path


def framed_policy(path: str) -> str:
    """1 page drawn inside a frame of lines (as Care Supreme prints every page), with a box around the
    running header: neither is a table."""
    doc = pymupdf.open()
    p = doc.new_page(width=W, height=H)
    for r in (pymupdf.Rect(20, 20, 575, 822), pymupdf.Rect(20, 20, 575, 60), pymupdf.Rect(20, 60, 575, 822),
              pymupdf.Rect(20, 20, 60, 822)):
        p.draw_rect(r, width=0.8)
    p.draw_rect(pymupdf.Rect(70, 26, 400, 52), width=0.5)         # the box around the header
    p.insert_text((80, 44), "Synthetic Supreme - SYNHLIP26005V012627", fontsize=10)
    _text(p, 100, ["2.1.20. Injury means accidental physical bodily harm excluding illness or disease",
                   "solely and directly caused by external, violent and visible means.",
                   "2.1.21. In-patient Care means treatment for which the Insured Person has to stay in",
                   "a Hospital for more than 24 hours for a covered event."])
    doc.save(path)
    return path


def tata_style(path):
    """Numbered the way Tata AIG MediCare Premier is (2026-11-27): "Section 2 - Benefits", parts
    "i. Standard Definitions" / "ii. Specific Definitions" each numbered from 1, benefits "B1." "B2.",
    exclusions "i. ... (Code-Excl03)" under "1. Exclusions with waiting periods"."""
    return _policy(path, [
        ["Section 1 - General Definitions", "i. Standard Definitions", "1. Accident",
         "Accident means a sudden and unforeseen event.", "2. Any one illness",
         "Any one illness means a continuous period of illness.",
         "ii. Specific Definitions (Definitions other than as mentioned under Section 1 (i) above)",
         "1. Age", "Age means the completed age on the last birthday.",
         "Section 2 - Benefits", "B1. In-Patient Treatment", "We will cover the medical expenses for:",
         "1. Room rent up to the single private room.", "2. Nursing expenses.",
         "B2. Pre-Hospitalization expenses", "Covered up to 60 days before admission."],
        ["Section 3 - Exclusions", "i. Standard Exclusions", "1. Exclusions with waiting periods",
         "i. 30 Days Waiting Period (Code-Excl03):", "Expenses in the first 30 days are excluded.",
         "ii. Specified Disease/Procedure Waiting Period (Code-Excl02):",
         "Listed conditions are excluded for 24 months.", "2. Medical Exclusions",
         "i. Investigation and evaluation (Code-Excl04):", "Admission for diagnostics only.",
         "ii. Rest cure, rehabilitation and respite care", "Enforced bed rest is excluded."],
    ])


def star_style(path):
    """Numbered the way Star Health's Senior Citizens Red Carpet is (2026-11-27): sections "2. COVERAGE",
    coverage lettered A to J and on past H (a numbered list inside B), exclusions "1. ... - Code Excl 01"
    after a lettered lead-in."""
    letters = [f"{chr(65 + i)}. Benefit {chr(65 + i)}: covered up to the Sum Insured." for i in range(10)]
    return _policy(path, [
        ["1. Definitions", "Accident: Accident means a sudden and unforeseen event.",
         "2. COVERAGE", letters[0], letters[1], "1. first item of a list inside B", "2. second item",
         *letters[2:10]],
        ["3. EXCLUSIONS", "A. The Company shall not be liable to make any payment in respect of:",
         "1. Pre-Existing Diseases - Code Excl 01", "Excluded for 36 months.",
         "2. Specified disease/procedure waiting period - Code Excl 02", "Excluded for 24 months.",
         "3. Rest Cure, rehabilitation and respite care", "Enforced bed rest."],
    ])


def sbi_style(path):
    """Numbered the way SBI General's Arogya Supreme is (2026-11-27): top-level letters "A. DEFINITIONS",
    definitions "29 Intensive Care Unit means ..." with no dot, a letter set as "D .Renewal Benefit",
    waiting periods "I) ...", and parts "A. STANDARD EXCLUSIONS" under "G. GENERAL EXCLUSIONS" with
    Roman items, one printed "III.Excluded Providers" with no space."""
    return _policy(path, [
        ["A. DEFINITIONS", "1 Accident means a sudden, unforeseen and involuntary event.",
         "2 Any one Illness means a continuous period of illness.", "B. SCOPE OF COVER",
         "The covers below apply.", "C. HOSPITALIZATION COVERS", "1. In-patient Treatment",
         "We will pay the medical expenses.", "D .Renewal Benefit", "1. Preventive Health Check-Up",
         "Once in a policy year.", "E. OPTIONAL COVERS:", "1. Hospital Cash Benefit", "Per day."],
        ["F. WAITING PERIOD", "I) First Thirty Days Waiting Period (Code-Excl 03):", "30 days.",
         "II) Specified diseases and Procedures Waiting Period (Code-Excl 02):", "24 months.",
         "G. GENERAL EXCLUSIONS", "A. STANDARD EXCLUSIONS",
         "I. Investigation and Evaluation (Code-Excl 04):", "Admission for diagnostics.",
         "II. Rest Cure (Code- Excl 05)", "Bed rest.", "III.Excluded Providers (Code-Excl 11)", "Listed.",
         "B. SPECIFIC EXCLUSIONS", "I. War (whether declared or not).", "II. Treatment taken outside India.",
         "H. CONDITIONS", "A. STANDARD CONDITIONS", "I. Condition Precedent to the contract",
         "The terms are conditions precedent."],
    ])


def sbi_definitions_style(path):
    """SBI General's definitions (2026-11-30): "I" and "STANDARD DEFINITION" on two lines, definitions 1, 2
    ... with no dot, then "II. SPECIFIC DEFINITION" numbered from 1 again, then "• MAJOR ILLNESS DEFINITION"
    with its own "I." and "1.", a Roman list in C.1 whose first item is printed "I.", and a line of
    references at the top of a column inside D.1."""
    return _policy(path, [
        ["A. DEFINITIONS", "I", "STANDARD DEFINITION", "1 Accident means a sudden, unforeseen event.",
         "2 Any one Illness means a continuous period of illness.", "II. SPECIFIC DEFINITION",
         "1. Age or Aged means completed years at the commencement date.",
         "2. Room Rent means the amount charged by a Hospital for the room.", "• MAJOR ILLNESS DEFINITION",
         "I. STANDARD DEFINITION", "1. Cancer of specified severity", "A malignant tumour.",
         "B. SCOPE OF COVER", "The covers below apply."],
        ["C. HOSPITALIZATION COVERS", "1. In-patient Treatment", "We pay the medical expenses.", "Conditions",
         "I. The Hospitalization is medically necessary.", "ii. ICU charges are paid in proportion.",
         "D. OPTIONAL COVERS", "1. Deductible", "You bear the deductible.",
         "C.3 HIV/AIDS Cover, C.4 Genetic Disorder, C.5 Internal Congenital Anomaly",
         "iv. A Deductible does not reduce the Sum Insured."],
    ])


def sbi_conditions_style(path):
    """SBI General's conditions (2026-11-27): "B. SPECIFIC CONDITIONS" with its Roman parts numbered from I
    again, a stray "I. Terms and conditions of the Policy" inside part I, then "II. ...", and no "C." before
    "D. STANDARD CONDITIONS FOR RENEWAL OF THE CONTRACT"; and "GRIEVANCE REDRESSAL PROCEDURE", with no
    number, after the last renewal condition (2026-11-30)."""
    return _policy(path, [
        ["A. DEFINITIONS", "Words have the meanings below.", "B. SCOPE OF COVER", "The covers below apply.",
         "C. HOSPITALIZATION COVERS", "We pay hospital bills.", "D. RENEWAL BENEFITS", "A health check-up.",
         "E. OPTIONAL COVERS", "Hospital cash.", "F. WAITING PERIOD", "Thirty days.", "G. GENERAL EXCLUSIONS",
         "A. STANDARD EXCLUSIONS", "I. Investigation and Evaluation (Code-Excl 04):", "Admission for tests."],
        ["H. CONDITIONS", "A. STANDARD CONDITIONS", "I. Condition Precedent to the contract",
         "The terms are conditions precedent.", "II. Conditions applicable during the contract",
         "1. Cancellation:", "You may cancel the policy.", "B. SPECIFIC CONDITIONS",
         "I. Condition Precedent to the contract", "a. Age Limit", "The insured must be 18 years old.",
         "I. Terms and conditions of the Policy", "They are read together as one document.",
         "II. Conditions applicable during the contract", "a. Alterations in the Policy", "Only in writing.",
         "III. Conditions when a claim arises", "Tell the company at once.",
         "D. STANDARD CONDITIONS FOR RENEWAL OF THE CONTRACT", "1. Renewal Conditions:",
         "The policy is ordinarily renewable.", "2. Migration", "The insured may migrate.",
         "GRIEVANCE REDRESSAL PROCEDURE", "Stage 1:", "Write to us at the address below."],
    ])



def hdfc_style(path):
    """Numbered the way HDFC ERGO's my:Optima Secure is (2026-11-27): "SECTION B. BENEFITS" with dotted
    clauses under it ("1.1. Hospitalization Expenses" is B.1.1), definitions "Def. 1. Accident means",
    exclusions "b. Specified Disease/Procedure waiting period: Code – Excl02" under "1. Waiting Periods"."""
    return _policy(path, [
        ["SECTION A. DEFINITIONS", "1.1. Standard Definitions", "The terms below have these meanings.",
         "Def. 1. Accident means a sudden, unforeseen and involuntary event.",
         "Def. 2. Any one illness means a continuous period of illness:", "1. first item of a list",
         "2. second item", "1.2. Specific Definitions", "Def. 3. Age means the completed age.",
         "SECTION B. BENEFITS", "1. Base Coverage", "1.1. Hospitalization Expenses", "We will pay.",
         "1.2. Home Health Care", "Treatment at home."],
        ["SECTION C. WAITING PERIOD AND EXCLUSIONS", "1. Waiting Periods",
         "a. Pre-Existing Diseases: Code - Excl01", "Excluded for 36 months.",
         "b. Specified Disease/Procedure waiting period: Code - Excl02", "Excluded for 24 months.",
         "c. 30-day waiting period: Code - Excl03", "First 30 days.",
         "2.8 (E-Opinion for Critical Illness), Section B-2.9 Global Health Cover are not affected."],
    ])


def abhi_style(path):
    """Numbered the way Aditya Birla's Activ One is (2026-11-27): "Section B. Definitions", parts
    "B.1 – Standard Definitions" numbered from 1, benefits "C.10.8 Personal Accident Cover"."""
    return _policy(path, [
        ["Section A. Preamble", "This Policy is a contract.", "Section B. Definitions",
         "B.1 - Standard Definitions", "1. Accident: a sudden event.", "2. AYUSH Hospital: a facility.",
         "B.2 - Specific Definitions", "1. Age: completed years.", "Section C. Benefits Covered Under the Policy",
         "C.1 Hospitalization Treatment", "We will pay.", "C.1.1 In-Patient Treatment", "Room and nursing.",
         "C.1 of the Insured Person arising out of Hospitalization is a reference, not a heading."],
    ])


def bajaj_style(path):
    """Numbered the way Bajaj's Health Guard is (2026-11-27): "SECTION B) DEFINITIONS- STANDARD
    DEFINITIONS" then the same section again for the specific definitions, each numbered from 1;
    exclusions numbered under Roman headings ("I. Waiting Period" > "1. ... (Excl01):"), a list inside
    one of them, a number with no space ("4.Breach of law"), and the numbers going on under "III."."""
    return _policy(path, [
        ["SECTION A) PREAMBLE", "This Policy is a contract.", "SECTION B) DEFINITIONS- STANDARD DEFINITIONS",
         "1. Accident, Accidental:", "A sudden event.", "2. Any one Illness:", "A continuous period.",
         "SECTION B) DEFINITIONS- SPECIFIC DEFINITIONS", "1. Act of Terrorism:", "An act of force.",
         "SECTION C) COVERAGE", "1. In-patient Hospitalization Treatment:", "Room and nursing."],
        ["SECTION D) EXCLUSIONS UNDER THE POLICY-STANDARD EXCLUSIONS",
         "I. Waiting Period (Applicable for Silver, Gold and Platinum Plan):",
         "1. Pre-existing Diseases waiting period (Excl01):", "36 months.",
         "2. Specified disease/procedure waiting period (Excl02):", "24 months.",
         "II. General Exclusions (Applicable for Silver, Gold and Platinum Plan):",
         "1. Investigation & Evaluation (Excl04):", "Diagnostics only.",
         "2. Obesity/Weight Control (Excl06):", "Covered only if:", "1. Surgery is advised by the Doctor.",
         "2. The member is 18 or older; and", "3. Body Mass Index (BMI);", "3. Change-of-gender treatments (Excl07):",
         "Excluded.", "4.Breach of law (Excl10):", "Excluded.",
         "III. General Exclusions (Applicable for Silver Plan):", "5. Maternity (Excl18):", "Excluded."],
    ])


def elevate_style(path):
    """Numbered the way ICICI Lombard's Elevate is (2026-11-27): sections in lower-case letters
    ("a. PREAMBLE:", "c. Benefits"), parts "i. Basic Cover:" / "ii. Optional Covers:" each numbered
    from 1, a lettered list inside a cover, a sentence beginning "Annexure II will become payable", and
    the exclusions section set in a table cell ("d. EXCLUSIONS: ...", then "1. ... Code- Excl01")."""
    return _policy(path, [
        ["a. PREAMBLE:", "This Policy is a contract.", "b. DEFINITIONS:", "Accident means a sudden event.",
         "c. Benefits", "i. Basic Cover:", "1. In-patient Treatment", "We will cover:",
         "a. Breast Cancer", "b. Cervical Cancer", "c. Ovarian Cancer", "d. Fallopian Tube Cancer",
         "2. Day Care Treatment", "Covered.", "ii. Optional Covers:", "1. Worldwide Cover", "Covered abroad.",
         "Annexure II will become payable under this cover, subject to the following:",
         "2. Claim Protector", "Non-medical items are paid."],
        ["Exclusions are set out below."],
    ], tables={1: (120, [["d. EXCLUSIONS: Any expenses incurred are excluded", ""],
                         ["1. Pre-Existing Diseases - Code- Excl01", "36 months"],
                         ["2. 30-day Waiting Period - Code- Excl03", "30 days"]], [300, 160])})


def manipal_style(path):
    """Numbered the way ManipalCigna's ProHealth Prime is (2026-11-27): clause numbers with letters and
    Roman numerals ("D.I.1 In-patient Hospitalization", "D.III.1.i Maternity ...", "E.I.10 Breach of law:
    Code- Excl 10"), and the product name printed up the margin of the page."""
    doc = pymupdf.open()
    p = doc.new_page(width=W, height=H)
    lines = ["D Benefits covered under the policy", "D.I.1 In-patient Hospitalization", "We will pay.",
             "D.I.2 Pre-hospitalization", "Thirty days before.", "D.III.1.i Maternity and New Born Hospitalization",
             "Delivery expenses.", "E.I.1 Pre-existing Disease - Code- Excl. 01", "36 months.",
             "E.I.10 Breach of law: Code- Excl 10", "Expenses arising from crime.",
             "E.I.12 . Treatment for Alcoholism, drug or substance abuse", "Excluded.",
             "E.II.3 90 day waiting period for named illnesses", "Ninety days."]
    y = 80
    for line in lines:
        p.insert_text((70, y), line, fontsize=10)
        y += 16
    p.insert_text((40, 300), "ProHealth Prime | Terms and Conditions | June 2025", fontsize=8, rotate=90)
    doc.save(path)
    return path


def turned_heading_table(path):
    """A ruled table whose column headings are turned on their side, as in Star Health's tables of modern
    treatments (2026-11-27), and a line up the page's margin outside it, as ManipalCigna prints one."""
    doc = pymupdf.open()
    p = doc.new_page(width=595, height=842)
    p.insert_text((60, 70), "K. Coverage for Modern Treatments: the expenses are limited as in the table below.", fontsize=10)
    x0, y0, head_h, row_h, w = 60, 90, 110, 20, 120
    heads = ["Sum Insured (Rs.)", "Balloon Sinuplasty", "Deep Brain Stimulation"]
    body = [["1,00,000/-", "60,000/-", "75,000/-"], ["2,00,000/-", "1,20,000/-", "1,50,000/-"]]
    for c, h in enumerate(heads):
        cx = x0 + c * w
        p.draw_rect(pymupdf.Rect(cx, y0, cx + w, y0 + head_h), width=0.8)
        p.insert_text((cx + w / 2 + 4, y0 + head_h - 6), h, fontsize=9, rotate=90)       # runs up the page
        for r, row in enumerate(body):
            top = y0 + head_h + r * row_h
            p.draw_rect(pymupdf.Rect(cx, top, cx + w, top + row_h), width=0.8)
            p.insert_text((cx + 4, top + 14), row[c], fontsize=9)
    p.insert_text((30, 700), "Synthetic Side Label | Version 1", fontsize=8, rotate=90)          # the margin
    p.insert_text((60, 815), "Synthetic Health Policy | UIN: SYNHLIP26006V012627 | Page 1 of 1", fontsize=8)
    doc.save(path)
    return path


def scanned(src: str, dst: str, pages=None, tilt: float = 0.0, dpi: int = 200) -> str:
    """An image-only copy of src: each page (pages: 0-based indexes, default all) a grey picture at dpi,
    turned by tilt degrees, saved as JPEG; no text in the PDF."""
    import io
    from PIL import Image
    out = pymupdf.open()
    with pymupdf.open(src) as pdf:
        for i in pages if pages is not None else range(pdf.page_count):
            p = pdf[i]
            pix = p.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY, alpha=False)
            img = Image.frombytes("L", (pix.width, pix.height), pix.samples)
            if tilt:
                img = img.rotate(tilt, fillcolor=255, resample=Image.BICUBIC)
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=80)
            page = out.new_page(width=p.rect.width, height=p.rect.height)
            page.insert_image(page.rect, stream=buf.getvalue())
    out.save(dst)
    return dst


def nivabupa_style(path):
    """Numbered the way Niva Bupa's ReAssure 3.0 is (2026-11-30): "4.6. Pre-hospitalization Medical Expenses",
    with conditions whose references to other sections break over the line ("... or Section" | "4.5 (Modern
    Treatments)."), and "6.3. 30-day waiting period (Code- Excl03):", a title that starts with a number."""
    return _policy(path, [
        ["4. Benefits", "4.5. Modern Treatments", "Modern treatments are covered.",
         "4.6. Pre-hospitalization Medical Expenses", "What is covered:", "We will pay these expenses if:",
         "a. We have accepted a claim under Section 4.1 (Inpatient Care) or Section",
         "4.5 (Modern Treatments).", "b. The expenses are for the same condition.",
         "4.7. Post-hospitalization Medical Expenses", "We will pay these expenses too."],
        ["6. Exclusions", "6.2. Specified disease/procedure waiting period (Code-Excl02)",
         "a. Listed conditions are excluded for 24 months.",
         "6.3. 30-day waiting period (Code- Excl03):", "a. Any illness within 30 days is excluded.",
         "6.4. Investigation & Evaluation (Code-Excl04)", "a. Admission for diagnostics only is excluded."]])


def manipal_references(path):
    """ManipalCigna ProHealth Prime (2026-11-30): lines of references that go on from the line before."""
    return _policy(path, [
        ["D Benefits covered under the policy", "D.I.12 Outpatient Expenses", "We will pay outpatient costs.",
         "D.I.13 Daily Cash for Shared Accommodation", "We will pay a daily cash amount.",
         "D.II.4 Renewal Benefit", "This applies to D.I.10 Air Ambulance Cover, D.I.12 Outpatient Expenses,",
         "D.I.13 Daily Cash for Shared Accommodation", "and D.IV.3 Infertility Treatment.",
         "i) This clause does not alter Our right to decline a Renewal.",
         "D.II.5 Switch Off Benefit", "You can switch off the policy while abroad.",
         "Sum Insured here is in addition to the Maternity Sum Insured under Section",
         "D.III.1.i Maternity & New Born Hospitalization Expenses", "and is reset each year."]])
