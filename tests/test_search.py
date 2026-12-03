"""search.py on synthetic policies (tests/policy_factory.py). HashEmbeddings stand in for the model: they
know no meaning, so these tests check the mechanics (fusion, filters, lookups), not the quality; that is
measured on the real wordings by eval_search.py."""
import pytest

import reader
import search
from eval_search import first_rank, matches
from policy_factory import digit_style, icici_style, uiic_style


@pytest.fixture(scope="module")
def docs(tmp_path_factory):
    d = tmp_path_factory.mktemp("search")
    return [reader.read(make(str(d / f"{n}.pdf")), f"D{i}", n)
            for i, (n, make) in enumerate((("digit", digit_style), ("uiic", uiic_style), ("icici", icici_style)), 1)]


@pytest.fixture()
def idx(docs):
    index = search.Index(embeddings=search.HashEmbeddings())
    for d in docs:
        index.add(d)
    return index


def refs(hits):
    return [h.passage.ref for h in hits]


@pytest.mark.parametrize("text, tokens", [
    ("Co-payment", ["copay"]), ("co pay", ["copay"]), ("copayments", ["copay"]),
    ("Pre-Existing Diseases", ["preexist", "disease"]), ("pre existing disease", ["preexist", "disease"]),
    ("Hospitalization", ["hospitalis"]), ("hospitalised", ["hospitalis"]),
    ("(Code- Excl0l)", ["code", "excl01"]), ("Exc116", ["excl16"]), ("Excl 02", ["excl02"]),
    ("is cataract covered?", ["cataract", "cover"]), ("not covered after 30 days", ["not", "cover", "after", "30", "day"]),
])
def test_tokenize(text, tokens):
    assert search.tokenize(text) == tokens


def test_abbreviations_are_expanded_in_the_question():
    assert "preexisting disease" in search.expand_question("When is my PED covered?")
    assert "cumulative bonus" in search.expand_question("Do I get a no claim bonus?")
    assert search.expand_question("Is cataract covered?") == "Is cataract covered?"


def test_bm25_finds_the_clause_with_the_words(idx, docs):
    hits = idx.search("cataract treatment limit per eye", docs=["D1"], mode="bm25")
    assert hits[0].passage.ref == "C.I.2"
    assert all(h.passage.doc == "D1" for h in hits)


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_modes(idx, mode):
    hits = idx.search("Is cataract covered?", docs=["D3"], mode=mode)
    assert hits and all(h.passage.doc == "D3" for h in hits)
    assert (hits[0].bm25_rank is not None) == (mode != "dense")
    assert (hits[0].dense_rank is not None) == (mode != "bm25")


def test_unknown_mode(idx):
    with pytest.raises(ValueError):
        idx.search("x", mode="fuzzy")


def test_without_embeddings_hybrid_is_bm25(docs):
    index = search.Index()
    index.add(docs[0])
    assert refs(index.search("cataract", mode="hybrid")) == refs(index.search("cataract", mode="bm25"))
    assert index.search_dense("cataract") == []


@pytest.mark.parametrize("question, doc, ref", [
    ("What does clause C.I.2 say?", "D1", "C.I.2"),
    ("Explain clause III.A.1.2 to me", "D2", "III.A.1.2"),
    ("what is in section 4.1.1", "D3", "4.1.1"),
    ("What is Excl02?", "D1", "D.I.2"),
    ("What does Code-Excl04 exclude?", "D2", "IV.B.3"),
])
def test_a_clause_the_question_names_comes_first(idx, question, doc, ref):
    hits = idx.search(question, docs=[doc])
    assert hits[0].passage.ref == ref and hits[0].why == "clause named"


def test_a_clause_named_in_another_style_is_not_invented(idx):
    assert idx.named("What does clause Z.9 say?") == []


def test_templates_are_never_searched(idx, docs):
    assert any(p.kind == "template" for p in docs[1].passages)
    assert all(p.kind != "template" for p in idx.passages)
    hits = idx.search("Name of Insured Person Plan Platinum Sum Insured 3,00,000 Policy No.", k=20)
    assert all(h.passage.kind != "template" for h in hits)


def test_limits_only_returns_exclusions_waiting_periods_and_sublimits(idx):
    hits = idx.limits("cataract", docs=["D2"])
    assert hits and all(search.is_limit(h.passage) for h in hits)
    assert "III.A.1.2" in refs(hits)                                  # the cataract sub-limit
    assert all(h.why == "limit" for h in hits)
    first = hits[0].id
    assert first not in [h.id for h in idx.limits("cataract", docs=["D2"], exclude=[first])]


def test_is_limit(idx):
    by_ref = {p.ref: p for p in idx.passages if p.doc == "D1"}
    assert search.is_limit(by_ref["D.I.1"]) and search.is_limit(by_ref["D.II.4"])       # under EXCLUSIONS
    assert not search.is_limit(by_ref["C.I.1.1"]) and not search.is_limit(by_ref["E.I.1"])


@pytest.mark.parametrize("question, doc, ref", [
    ("What does co-payment mean?", "D1", "B.I.2"),
    ("what is room rent", "D2", "II.A.2"),
    ("How is my age counted?", "D2", "II.B.1"),
])
def test_definitions(idx, question, doc, ref):
    found = idx.definitions(question, docs=[doc])
    assert found and found[0].passage.ref == ref and found[0].why == "definition"


def test_no_definition_for_a_word_the_question_does_not_use(idx):
    assert idx.definitions("Is cataract covered?", docs=["D1"]) == []


def test_remove_a_document(idx):
    before = len(idx.passages)
    n1 = sum(p.doc == "D1" for p in idx.passages)
    idx.remove("D1")
    assert len(idx.passages) == before - n1 and all(p.doc != "D1" for p in idx.passages)
    assert idx._vectors.shape[0] == len(idx.passages)
    assert idx.search("cataract", docs=["D1"]) == []
    assert idx.search("cataract")


def test_adding_twice_adds_nothing(idx, docs):
    assert idx.add(docs[0]) == 0


def test_rrf():
    fused = search.rrf([["a", "b", "c"], ["b", "c", "a"]])
    assert [x for x, _ in fused] == ["b", "a", "c"]


def test_search_text_has_the_headings(idx):
    p = next(p for p in idx.passages if p.ref == "D.I.1")
    assert search.search_text(p).startswith("D. EXCLUSIONS I. STANDARD EXCLUSIONS 1. Pre-Existing")


def test_eval_matching(idx):
    hits = idx.search("cataract room rent benefit", docs=["D1"], k=6)
    table = next(h for h in hits if h.passage.kind == "table")
    assert matches(table.passage, "table:" + table.passage.path[0][:5])
    assert first_rank(hits, [hits[1].passage.ref]) in (1, 2)
    assert first_rank(hits, ["nothing"]) == 0


def test_vectors_computed_before_are_used_not_computed_again(docs):
    import numpy as np
    emb = search.HashEmbeddings()
    plain = search.Index(embeddings=emb)
    plain.add(docs[0])
    searchable = [p for p in docs[0].passages if p.kind != "template"]
    vectors = np.asarray(emb.embed_documents([search.search_text(p) for p in searchable]), dtype=np.float32)

    class NoEmbedding(search.HashEmbeddings):
        def embed_documents(self, texts):
            raise AssertionError("embedded again")
    reused = search.Index(embeddings=NoEmbedding())
    assert reused.add(docs[0], vectors=vectors) == len(searchable)
    assert np.allclose(reused._vectors, plain._vectors)
    q = "Is cataract covered?"
    assert reused.search_dense(q) == plain.search_dense(q)
