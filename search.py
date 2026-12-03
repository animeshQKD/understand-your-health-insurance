"""
search.py - find the passages of the user's documents that answer a question.

The search of project 2 (ask-quantum-physics-papers, index.py), cut down to what one insurance policy
needs, plus three lookups a policy needs and a word search cannot do:

    idx = Index(embeddings=FastEmbedEmbeddings())    # or HashEmbeddings() in tests; None = BM25 only
    idx.add(document)                                # a reader.Document
    idx.search("Is cataract surgery covered?")       # -> [Hit]: clauses the question names, then hybrid
    idx.limits("cataract surgery")                   # exclusions, waiting periods, sub-limits, co-payment
    idx.definitions("What does room rent mean?")     # the definitions whose term the question uses

* BM25 (written out, as in project 2) over each passage's headings and text. Spelling variants are made
  one word before counting ("co-pay", "co pay", "copayment" -> "copay"; "Excl0l" -> "excl01"), and a
  few abbreviations that policies use are expanded in the question (PED, SI, NCB, TPA, ICU, OPD).
* Dense: sentence embeddings (fastembed, ONNX on CPU), compared with numpy. Project 2 used Qdrant for
  thousands of passages; one user has at most three documents of about 150 passages each, so a matrix in
  memory does the same with one dependency less.
* Hybrid: both rankings fused by reciprocal rank fusion (RRF, k = 60), as in project 2.

Nothing is written to disk: no embedding cache (project 2 cached embeddings by the PDF's hash; here the
documents are the users' own). Blank forms and specimen schedules (reader kind "template") are never
searched, so an example schedule is never quoted as the user's policy.

limits() exists because the most harmful answer says "this is covered" and misses an exclusion, a waiting
period or a sub-limit (handoff, section 5): the agent searches those passages separately, for the topic
asked, every time.
"""
import hashlib
import math
import os
import re
import threading
import unicodedata
from collections import Counter
from dataclasses import dataclass

RRF_K = 60
DEPTH = 30                      # how many passages each retriever ranks before fusion
# project 2's choice, measured on physics papers (9 Nov 2026); to be measured on policies (eval_search.py)
DEFAULT_MODEL = os.getenv("EMBED_MODEL", "snowflake/snowflake-arctic-embed-s")
PREFIXES = {
    "BAAI/bge-small-en-v1.5": ("Represent this sentence for searching relevant passages: ", ""),
    "snowflake/snowflake-arctic-embed-xs": ("Represent this sentence for searching relevant passages: ", ""),
    "snowflake/snowflake-arctic-embed-s": ("Represent this sentence for searching relevant passages: ", ""),
    "snowflake/snowflake-arctic-embed-m": ("Represent this sentence for searching relevant passages: ", ""),
    "intfloat/multilingual-e5-small": ("query: ", "passage: "),
    "intfloat/multilingual-e5-large": ("query: ", "passage: "),
}

# ---------------------------------------------------------------- words

_STOP = set("""a an and are as at be been being but by can could did do does for from had has have how if in
into is it its may might more most of on or our so such than that the their them then there these they
this those to was we were what when where which while who why will with would you your also all any each
both between over under via within i me my am get got much many policy please tell""".split())
# kept: "not", "no", "without", "after", "before" - in a policy they change the meaning

# spelling variants made one word before counting
_VARIANTS = [
    (re.compile(r"\bco[\s\-]?pay(?:ments?|s)?\b", re.I), "copay"),
    (re.compile(r"\bpre[\s\-]?existing\b", re.I), "preexisting"),
    (re.compile(r"\bsub[\s\-]?limits?\b", re.I), "sublimit"),
    (re.compile(r"\bday[\s\-]?care\b", re.I), "daycare"),
    (re.compile(r"\bin[\s\-]?patient\b", re.I), "inpatient"),
    (re.compile(r"\bout[\s\-]?patient\b", re.I), "outpatient"),
    (re.compile(r"\bcheck[\s\-]?ups?\b", re.I), "checkup"),
    (re.compile(r"\bfree[\s\-]?look\b", re.I), "freelook"),
    (re.compile(r"\bpre[\s\-]?hospitali[sz]ation\b", re.I), "prehospitalisation"),
    (re.compile(r"\bpost[\s\-]?hospitali[sz]ation\b", re.I), "posthospitalisation"),
    (re.compile(r"hospitali[sz]", re.I), "hospitalis"),
    (re.compile(r"\bhealth[\s\-]?care\b", re.I), "healthcare"),
    # exclusion codes, also as misprinted in the sample wordings ("Excl0l", "Exc116", "Exc115")
    (re.compile(r"\bExc[l1I]\s?[-–]?\s?([0-9lI]{2})\b"),
     lambda m: " excl" + m.group(1).replace("l", "1").replace("I", "1") + " "),
]
# abbreviations policies use, expanded in the question only (the policies write both forms somewhere)
_ABBREVIATIONS = {
    "ped": "preexisting disease", "peds": "preexisting disease", "si": "sum insured",
    "ncb": "no claim bonus cumulative bonus", "cb": "cumulative bonus", "tpa": "third party administrator",
    "icu": "intensive care unit", "iccu": "intensive cardiac care unit", "opd": "outpatient",
}
_TOKEN = re.compile(r"[a-z0-9]+")


def _stem(w: str) -> str:
    """A light suffix strip, so that "covered" finds "cover" and "expenses" finds "expense"."""
    for suffix in ("ations", "ation", "ings", "ing", "ies", "ed", "s"):
        if len(w) > len(suffix) + 2 and w.endswith(suffix) and not w.endswith(("ss", "us", "is")):
            w = w[:-len(suffix)] + ("y" if suffix == "ies" else "")
            break
    return w


def normalise(text: str) -> str:
    t = unicodedata.normalize("NFKC", text or "")
    for rx, repl in _VARIANTS:
        t = rx.sub(repl, t)
    return t.casefold()


def tokenize(text: str) -> list:
    """Lower-case word stems for BM25, without stop words. Digits stay ("30", "excl02")."""
    return [_stem(w) for w in _TOKEN.findall(normalise(text)) if w not in _STOP]


def expand_question(question: str) -> str:
    """The question with the long forms of the abbreviations it uses: "PED" -> "preexisting disease"."""
    words = re.findall(r"[a-z]+", normalise(question))
    extra = [_ABBREVIATIONS[w] for w in dict.fromkeys(words) if w in _ABBREVIATIONS]
    if "no claim bonus" in normalise(question):
        extra.append("cumulative bonus")
    return question + (" " + " ".join(extra) if extra else "")


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs, self.lens, self.df = [], [], Counter()

    def add(self, tokens: list):
        c = Counter(tokens)
        self.docs.append(c)
        self.lens.append(len(tokens))
        self.df.update(c.keys())

    def scores(self, query: list, allowed=None) -> list:
        n = len(self.docs)
        if not n:
            return []
        avg = sum(self.lens) / n or 1.0
        q = Counter(query)
        out = []
        for i in (allowed if allowed is not None else range(n)):
            d, s = self.docs[i], 0.0
            for term, qf in q.items():
                f = d.get(term)
                if not f:
                    continue
                idf = math.log(1 + (n - self.df[term] + 0.5) / (self.df[term] + 0.5))
                s += qf * idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.lens[i] / avg))
            if s > 0:
                out.append((i, s))
        return sorted(out, key=lambda x: -x[1])


# ---------------------------------------------------------------- embeddings (LangChain interface)
try:
    from langchain_core.embeddings import Embeddings
except ImportError:          # pragma: no cover - langchain-core is a requirement
    Embeddings = object


class FastEmbedEmbeddings(Embeddings):
    """fastembed (ONNX, CPU) with the model's prefixes, as in project 2. The model is downloaded from
    Hugging Face on first use (snowflake-arctic-embed-s: about 130 MB) into fastembed_cache/."""

    def __init__(self, model: str = DEFAULT_MODEL, batch_size: int = 32, threads=None):
        self.model_name, self.batch_size, self.threads = model, batch_size, threads
        self.query_prefix, self.doc_prefix = PREFIXES.get(model, ("", ""))
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        with self._lock:
            if self._model is None:
                os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
                from fastembed import TextEmbedding
                self._model = TextEmbedding(self.model_name, threads=self.threads,
                                            cache_dir=os.getenv("FASTEMBED_CACHE_PATH") or "fastembed_cache")
        return self._model

    def embed_documents(self, texts: list) -> list:
        m = self._load()
        return [v.tolist() for v in m.embed([self.doc_prefix + t for t in texts], batch_size=self.batch_size)]

    def embed_query(self, text: str) -> list:
        return next(iter(self._load().embed([self.query_prefix + text]))).tolist()


class HashEmbeddings(Embeddings):
    """Deterministic stand-in for tests: hashed word and character-trigram counts, L2-normalised. It
    knows no meaning, so it is never used for real search."""

    model_name = "hash-256"

    def __init__(self, dim: int = 256):
        self.dim = dim

    def _vec(self, text: str) -> list:
        v = [0.0] * self.dim
        toks = tokenize(text)
        for f in toks + [w[i:i + 3] for w in toks for i in range(max(1, len(w) - 2))]:
            h = int(hashlib.md5(f.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 8) & 1 else -1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts: list) -> list:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list:
        return self._vec(text)


# ---------------------------------------------------------------- what a passage is

_LIMIT = re.compile(r"exclu|waiting|sub-?limit|co-?pay|\blimit|deductible|\bexc[l1I]\s?[-–]?\s?[0-9lI]{2}|"
                    r"not payable|non[\s-]payable|not covered|items for which|optional items|subsumed|"
                    r"table of benefits|proportionate|maximum", re.I)
_DEFINITIONS = re.compile(r"definition", re.I)


def is_limit(p) -> bool:
    """An exclusion, a waiting period, a sub-limit, a co-payment or a list of items not paid: by the
    headings above the passage, or by its own heading."""
    return bool(_LIMIT.search(" ".join(p.path))) or (p.kind == "table" and bool(_LIMIT.search(p.text[:300])))


def is_definition(p) -> bool:
    return any(_DEFINITIONS.search(h) for h in p.path[:-1])


def search_text(p) -> str:
    """What is searched for a passage: its headings (the clause titles carry the words a question uses:
    "Cataract Treatment", "Specific Waiting Period") and its text. What is shown and cited stays p.text."""
    heads = [h for h in p.path if h not in p.text[:len(h) + 5]]
    return " ".join(heads + [p.text])


@dataclass
class Hit:
    passage: object
    score: float
    why: str                     # "clause named" | "search" | "limit" | "definition"
    bm25_rank: int = None
    dense_rank: int = None

    @property
    def id(self) -> str:
        return self.passage.id


def rrf(rankings: list, k: int = RRF_K) -> list:
    """Reciprocal rank fusion of several ranked id lists."""
    score = {}
    for ranking in rankings:
        for r, pid in enumerate(ranking, start=1):
            score[pid] = score.get(pid, 0.0) + 1.0 / (k + r)
    return sorted(score.items(), key=lambda x: -x[1])


# a clause the question names: "clause C.I.3", "section 4.3", "Clause III.A.1.2", or an exclusion code
_NAMED = re.compile(r"\b(?:clause|section|sec\.|condition|para(?:graph)?|article)\s+(?:no\.\s*)?"
                    r"(?P<ref>(?-i:(?:\d{1,3}|[IVX]{1,5}|[A-Z])(?:\.(?:\d{1,3}|[IVX]{1,5}|[A-Z]|[ivx]{1,4}))*))"
                    r"(?![\w])", re.I)
_CODE = re.compile(r"\bexcl(\d{2})\b")


class Index:
    """The passages of one visitor's documents (at most three), searchable by BM25, embeddings or both.
    Kept in memory for the session only."""

    def __init__(self, embeddings=None):
        self.embeddings = embeddings
        self.passages, self.by_id = [], {}
        self.bm25 = BM25()
        self._vectors = None          # numpy array, one L2-normalised row per passage
        self._lock = threading.RLock()

    # ---- adding and removing documents
    def add(self, document, progress=None, vectors=None) -> int:
        """Index the passages of a reader.Document (not its templates); returns how many. vectors: the
        embeddings of its non-template passages, already computed (a listed wording, catalogue.py)."""
        searchable = [p for p in document.passages if p.kind != "template"]
        new = [p for p in searchable if p.id not in self.by_id]
        if not new:
            return 0
        texts = [search_text(p) for p in new]
        vecs = None
        if self.embeddings is not None:
            import numpy as np
            if vectors is not None and len(vectors) == len(searchable):
                keep = [i for i, p in enumerate(searchable) if p.id not in self.by_id]
                vecs = np.array(np.asarray(vectors, dtype=np.float32)[keep])
            else:
                vecs = np.asarray(self.embeddings.embed_documents(texts), dtype=np.float32)
            vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
        with self._lock:
            for p, t in zip(new, texts):
                self.passages.append(p)
                self.by_id[p.id] = p
                self.bm25.add(tokenize(t))
            if vecs is not None:
                import numpy as np
                self._vectors = vecs if self._vectors is None else np.vstack([self._vectors, vecs])
        return len(new)

    def remove(self, doc_id: str):
        """Forget every passage of one document (the visitor removed it, or the session ended)."""
        with self._lock:
            keep = [i for i, p in enumerate(self.passages) if p.doc != doc_id]
            passages = [self.passages[i] for i in keep]
            self.passages, self.by_id, self.bm25 = [], {}, BM25()
            for p in passages:
                self.passages.append(p)
                self.by_id[p.id] = p
                self.bm25.add(tokenize(search_text(p)))
            if self._vectors is not None:
                self._vectors = self._vectors[keep] if keep else None

    # ---- the three retrievers
    def _allowed(self, docs=None, only=None) -> list:
        return [i for i, p in enumerate(self.passages)
                if (not docs or p.doc in docs) and (only is None or only(p))]

    def search_bm25(self, query: str, k: int = DEPTH, docs=None, only=None) -> list:
        with self._lock:
            ranked = self.bm25.scores(tokenize(expand_question(query)), self._allowed(docs, only))
            return [self.passages[i].id for i, _ in ranked[:k]]

    def search_dense(self, query: str, k: int = DEPTH, docs=None, only=None) -> list:
        if self.embeddings is None or self._vectors is None:
            return []
        import numpy as np
        q = np.asarray(self.embeddings.embed_query(expand_question(query)), dtype=np.float32)
        q /= max(float(np.linalg.norm(q)), 1e-12)
        with self._lock:
            allowed = self._allowed(docs, only)
            if not allowed:
                return []
            sims = self._vectors[allowed] @ q
            order = np.argsort(-sims)[:k]
            return [self.passages[allowed[j]].id for j in order]

    def _fused(self, query, k, docs, only, mode, why) -> list:
        if mode not in ("bm25", "dense", "hybrid"):
            raise ValueError(f"unknown mode {mode!r}")
        sparse = self.search_bm25(query, DEPTH, docs, only) if mode != "dense" else []
        dense = self.search_dense(query, DEPTH, docs, only) if mode != "bm25" else []
        b_rank = {pid: r for r, pid in enumerate(sparse, start=1)}
        d_rank = {pid: r for r, pid in enumerate(dense, start=1)}
        lists = [x for x in (sparse, dense) if x]
        fused = rrf(lists) if lists else []
        return [Hit(self.by_id[pid], s, why, b_rank.get(pid), d_rank.get(pid)) for pid, s in fused[:k]]

    # ---- what the agent calls
    def named(self, question: str, docs=None, limit: int = 4) -> list:
        """The passages of the clauses the question names: "What does clause C.I.3 say?", "section 4.3",
        "Excl02". A word search does not find "C.I.3": it is not a word of the clause."""
        refs = [m.group("ref") for m in _NAMED.finditer(question or "")]
        codes = _CODE.findall(normalise(question or ""))
        out = []
        for p in self.passages:
            if docs and p.doc not in docs:
                continue
            heading = normalise(p.path[-1]) if p.path else ""
            if any(p.ref == r or p.ref.startswith(r + ".") and len(refs) == 1 and r.count(".") >= 1
                   for r in refs) or any(f"excl{c}" in heading.replace(" ", "") for c in codes):
                out.append(Hit(p, 1.0, "clause named"))
        return out[:limit]

    def search(self, question: str, k: int = 6, docs=None, mode: str = "hybrid") -> list:
        """The clauses the question names first, then the best of the hybrid search."""
        first = self.named(question, docs)
        ids = {h.id for h in first}
        rest = [h for h in self._fused(question, k + len(first), docs, None, mode, "search") if h.id not in ids]
        return (first + rest)[:max(k, len(first))]

    def limits(self, question: str, k: int = 4, docs=None, mode: str = "hybrid", exclude=()) -> list:
        """The exclusions, waiting periods, sub-limits, co-payments and lists of items not paid that are
        closest to the question: searched separately, so that an answer about cover always sees them."""
        hits = self._fused(question, k + len(exclude), docs, is_limit, mode, "limit")
        return [h for h in hits if h.id not in set(exclude)][:k]

    def definitions(self, question: str, docs=None, limit: int = 3) -> list:
        """The definitions whose term the question uses: "room rent" -> "Room Rent means ...". Longest
        terms first ("Pre-Existing Disease" before "Disease")."""
        asked = set(tokenize(expand_question(question)))
        found = []
        for p in self.passages:
            if (docs and p.doc not in docs) or not is_definition(p) or not p.title:
                continue
            term = re.sub(r"\s*\(.*?\)\s*", " ", p.title).split(":")[0]
            words = tokenize(term)
            if words and set(words) <= asked:
                found.append((len(words), p))
        found.sort(key=lambda x: -x[0])
        seen, out = set(), []
        for _n, p in found:
            if p.ref not in seen:
                seen.add(p.ref)
                out.append(Hit(p, 1.0, "definition"))
        return out[:limit]
