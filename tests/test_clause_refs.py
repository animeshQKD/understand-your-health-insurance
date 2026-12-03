"""Clause references in all three numbering styles, end to end: reader.py reads a synthetic policy
(tests/policy_factory.py), checks.py checks answers that cite its passages."""
import pytest

import reader
from checks import check
from policy_factory import digit_style, icici_style, uiic_style


def _passages(doc):
    return {p.id: {"text": p.text, "clause": p.clause, "ref": p.ref} for p in doc.passages}


@pytest.fixture(scope="module")
def docs(tmp_path_factory):
    d = tmp_path_factory.mktemp("refs")
    return {name: reader.read(make(str(d / f"{name}.pdf")), "D1")
            for name, make in (("digit", digit_style), ("uiic", uiic_style), ("icici", icici_style))}


def pid(doc, ref):
    return next(p.id for p in doc.passages if p.ref == ref)


def problems(answer, doc, question=""):
    r = check(answer, _passages(doc), question)
    return [f for f in r.findings if f.severity == "high"]


@pytest.mark.parametrize("name, ref, answer", [
    ("digit", "C.I.2", "Under clause C.I.2, cataract is limited to 25% of the sum insured or ₹40,000 per eye [{}]."),
    ("digit", "C.I.2", "Section C limits cataract to 25% of the sum insured [{}]."),         # a heading above it
    ("digit", "C.I.2", "Clause 2 limits cataract to 25% of the sum insured [{}]."),          # as printed
    ("uiic", "II.A.2", "Clause II.A.2 defines room rent as the amount charged towards room and boarding [{}]."),
    ("uiic", "III.A.1.2", "Clause III.A.1.2 limits cataract to 25% of the sum insured [{}]."),
    ("icici", "4.1.1", "Clause 4.1.1 covers the treatment of cataract subject to the sub limits [{}]."),
    ("icici", "1.1", "Clause 1.1 says cashless treatment is only available at a Network Provider [{}]."),
])
def test_right_references_pass(docs, name, ref, answer):
    doc = docs[name]
    assert problems(answer.format(pid(doc, ref)), doc) == []


@pytest.mark.parametrize("name, ref, answer, wrong, message", [
    ("digit", "C.I.2", "Under clause C.I.3, cataract is limited to 25% of the sum insured [{}].", "C.I.3",
     "the cited passage is clause C.I.2"),
    ("digit", "C.I.2", "Section D limits cataract to 25% of the sum insured [{}].", "D", "clause C.I.2"),
    ("uiic", "II.A.2", "Clause II.B.2 defines room rent [{}].", "II.B.2", "the cited passage is clause II.A.2"),
    ("uiic", "III.A.1.2", "Clause III.A.2 limits cataract to 25% of the sum insured [{}].", "III.A.2",
     "clause III.A.1.2"),
    ("icici", "4.1.1", "Clause 4.1.2 covers the treatment of cataract [{}].", "4.1.2", "clause 4.1.1"),
])
def test_wrong_references_are_caught(docs, name, ref, answer, wrong, message):
    doc = docs[name]
    found = problems(answer.format(pid(doc, ref)), doc)
    assert [(f.check, f.text) for f in found] == [("clause", wrong)]
    assert message in found[0].message


def test_reference_from_the_question_or_the_text_passes(docs):
    doc = docs["uiic"]
    p = pid(doc, "II.A.2")
    assert problems(f"Clause IV.C.1 is not about room rent; room rent is defined here [{p}].", doc,
                    question="What does clause IV.C.1 say about room rent?") == []


@pytest.mark.parametrize("sentence", [
    "The clause I cited defines room rent [{}].",          # a pronoun, not clause I
    "This clause applies to all insured persons [{}].",
])
def test_no_reference_no_check(docs, sentence):
    doc = docs["uiic"]
    r = check(sentence.format(pid(doc, "II.A.2")), _passages(doc))
    assert r.stats["clauses_checked"] == 0
