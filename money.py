"""
money.py - amounts of money, compared by their value: "₹5 lakh", "Rs. 5,00,000", "₹5,000 per day",
"INR 2.5 crore", "₹5 लाख".

Why: traceground 0.2.0 compares the digits of a number at the precision the answer wrote it with, and a
scale word does not stop that, so "₹6 lakh" passes when the passage has a clause number "6.2", and
"₹2 crore" passes on "2.1 Sum Insured" (measured 2026-11-22). Policies are full of clause numbers. Here
an amount is turned into rupees (6 lakh = 6,00,000) and must equal an amount of the evidence, at the
precision written: "₹5.2 lakh" is supported by 5,18,000 (5.2 lakh to the nearest 0.1 lakh), "₹5 lakh"
is not.

An amount must be exact unless the answer hedges it ("about ₹5 lakh"): "₹6 lakh" is not supported by
5,50,000, though it rounds to it, because a sum insured or a limit stated a little wrong is still wrong.

Which numbers of the answer are amounts: those written with ₹, Rs. or INR, or with a scale word (lakh,
crore, thousand). In the evidence every number counts, with its scale word if it has one.
"""
import re
from dataclasses import dataclass
from decimal import Decimal

FILES_VERSION = "2026-11-23a"

_SCALES = {"thousand": 1_000, "k": 1_000, "lakh": 100_000, "lakhs": 100_000, "lac": 100_000, "lacs": 100_000,
           "lakh.": 100_000, "crore": 10_000_000, "crores": 10_000_000, "cr": 10_000_000, "cr.": 10_000_000,
           "लाख": 100_000, "करोड़": 10_000_000, "करोड": 10_000_000, "হাজার": 1_000, "লাখ": 100_000,
           "লক্ষ": 100_000, "কোটি": 10_000_000, "हज़ार": 1_000, "हजार": 1_000}
# "Rs." glued to the word before it ("orRs.40,000/-" in one wording, as PyMuPDF reads it) still counts;
# "Hrs." and "Mrs." do not, since that R must be a capital and followed by a dot.
_CUR = r"(?P<cur>₹|(?<![A-Za-z])(?:Rs\.?|INR)|(?<=[a-z])(?-i:Rs)\.|रु\.?|रुपये)"
_NUM = r"(?P<num>\d{1,3}(?:,\d{2,3})+|\d+)(?:\.(?P<frac>\d+))?"
_SCALE = r"(?:\s*(?P<scale>thousand|lakhs?\b|lacs?\b|crores?|cr\b\.?|k\b|लाख|करोड़|करोड|हज़ार|हजार|হাজার|লাখ|লক্ষ|কোটি))?"
_AMOUNT = re.compile(rf"(?:{_CUR}\s*|(?<![\w.,#])){_NUM}{_SCALE}", re.I)
_HEDGE = re.compile(r"(?:about|approximately|approx\.|around|nearly|roughly|almost|some|लगभग|करीब|প্রায়)\s*$", re.I)


@dataclass
class Amount:
    start: int
    end: int
    text: str
    rupees: Decimal         # the value
    step: Decimal           # the precision it was written with, in rupees (5.2 lakh: 10,000)
    marked: bool            # written with a currency sign or a scale word
    hedged: bool            # "about", "approximately", "लगभग" ... right before it


# "Rs. 2 or 3 Crore", "₹2-3 lakh": the scale word after the second number is the first's too, when the first
# has a currency sign (2026-11-27, held-out run, n24t: "Rs. 2 or 3 Crore" was read as Rs. 2). A bare number
# ("for 50 and 75 Lakhs") stays as it was: a table's "Sum Insured (in Lacs)" column has no scale word to match.
_SHARED_SCALE = re.compile(r"\s*(?:or|to|and|-|–)\s*$", re.I)


def find_amounts(text: str) -> list:
    out = []
    matches = list(_AMOUNT.finditer(text))
    for i, m in enumerate(matches):
        whole = m.group("num").replace(",", "")
        frac = m.group("frac") or ""
        scale_word = (m.group("scale") or "").lower()
        nxt = matches[i + 1] if i + 1 < len(matches) else None
        if m.group("cur") and not scale_word and "," not in m.group("num") and nxt is not None and nxt.group("scale") and \
                not nxt.group("cur") and _SHARED_SCALE.fullmatch(text[m.end():nxt.start()]):
            scale_word = nxt.group("scale").lower()
        scale = Decimal(_SCALES.get(scale_word, 1))
        value = Decimal(whole + ("." + frac if frac else "")) * scale
        step = Decimal(1).scaleb(-len(frac)) * scale
        start = m.start("cur") if m.group("cur") else m.start("num")
        out.append(Amount(start, m.end(), text[start:m.end()].strip(), value, step,
                          bool(m.group("cur") or scale_word), bool(_HEDGE.search(text[max(0, start - 16):start]))))
    return out


def supports(answer_amount: Amount, evidence_amount: Amount) -> bool:
    """The same amount; for a hedged one ("about ₹5.2 lakh"), the same at the precision written."""
    tol = answer_amount.step / 2 if answer_amount.hedged else 0
    return abs(evidence_amount.rupees - answer_amount.rupees) <= tol


def rupees_text(a: Amount) -> str:
    from calculator import format_indian
    return "₹" + format_indian(a.rupees)
