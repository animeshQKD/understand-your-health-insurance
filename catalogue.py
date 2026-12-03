"""
catalogue.py - the policy wordings a visitor can choose instead of uploading one: type, insurer, product.

documents.json lists the wordings: insurer, product, its UIN, the type of policy, the insurer's own
address for the PDF, and "checked": the date on which the reader's passages for the wording were
checked (documents/reader_report.txt) and the test questions were run on it. A wording is offered only
if it has that date and its PDF is in documents/ on this computer (fetch_documents.py; see the README).

The UIN the reader finds in the PDF must be the one in the list: a file that is another version of the
product is refused, because another version can have other terms.

Each wording is read, and its passages embedded, once per process (prepare), then copied for each
visitor under the visitor's own document number (for_session). So choosing a listed policy does not read
the PDF again, and nothing of a visitor's is kept here: only the insurer's published wording.
"""
import dataclasses
import hashlib
import os
import threading

import fetch_documents
import reader
import search
import session

LIST = fetch_documents.LIST              # documents.json
FOLDER = fetch_documents.FOLDER          # documents/
ANY_TYPE = "Any type"
_MASTER = "D0"                           # the document number of the copy kept here (never a visitor's)
_CACHE = {}                              # key -> (sha256 of the file, Document, vectors or None)
_LOCK = threading.Lock()


class NotUsable(Exception):
    """The listed wording cannot be used: its file is missing, unreadable or another version."""


def _path(entry: dict, folder: str = FOLDER) -> str:
    return os.path.join(folder, f"{entry['key']}.pdf")


def entries(list_path: str = LIST, folder: str = FOLDER) -> list:
    """The wordings that can be offered: checked, and their PDF present in folder and, where documents.json
    records the SHA-256 of the file that was checked, that very file (an insurer can replace its PDF with a
    new version at the same address: Niva Bupa's, 2026-12-01)."""
    try:
        items = fetch_documents.load_list(list_path)
    except (OSError, ValueError):
        return []
    return [e for e in items
            if e.get("checked") and e.get("insurer") and e.get("product") and e.get("uin")
            and os.path.isfile(_path(e, folder)) and is_checked_file(e, folder)]


_HASHED = {}                             # path -> (modified, size, sha256): a file is hashed again only if it changed


def is_checked_file(entry: dict, folder: str = FOLDER) -> bool:
    """True if documents.json records no SHA-256 for the wording, or its file has that SHA-256."""
    want = entry.get("sha256")
    if not want:
        return True
    path = _path(entry, folder)
    try:
        st = os.stat(path)
    except OSError:
        return False
    hit = _HASHED.get(path)
    if not hit or hit[:2] != (st.st_mtime_ns, st.st_size):
        hit = (st.st_mtime_ns, st.st_size, _sha256(path))
        _HASHED[path] = hit
    return hit[2] == want


def by_key(items: list, key: str):
    return next((e for e in items if e["key"] == key), None)


def types(items: list) -> list:
    return [ANY_TYPE] + sorted({e.get("type") or "Other" for e in items})


def _of_type(items: list, kind: str | None) -> list:
    if not kind or kind == ANY_TYPE:
        return list(items)
    return [e for e in items if (e.get("type") or "Other") == kind]


def insurers(items: list, kind: str | None = None) -> list:
    return sorted({e["insurer"] for e in _of_type(items, kind)})


def products(items: list, insurer: str | None, kind: str | None = None) -> list:
    """[(label, key)] of one insurer's listed wordings, for a dropdown."""
    return [(product_label(e), e["key"]) for e in _of_type(items, kind) if e["insurer"] == insurer]


def product_label(entry: dict) -> str:
    """The product's name alone: a long name with its UIN was cut off in the dropdown (2026-11-24), so the
    UIN is shown on its own line under it (app.py)."""
    return entry["product"]


def _sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def sha256_of(entry: dict, folder: str = FOLDER) -> str:
    return _sha256(_path(entry, folder))


def prepare(entry: dict, embeddings=None, folder: str = FOLDER) -> tuple:
    """(Document, vectors or None) of a listed wording, read once per process (again if the file
    changed). Raises NotUsable."""
    path = _path(entry, folder)
    try:
        sha = _sha256(path)
    except OSError:
        raise NotUsable("its file is not on this computer") from None
    with _LOCK:
        hit = _CACHE.get(entry["key"])
        if hit and hit[0] == sha and (embeddings is None or hit[2] is not None):
            return hit[1], hit[2]
        try:
            with session.COMPUTE_LOCK:
                doc = reader.read(path, doc_id=_MASTER, name=entry.get("short") or entry["product"])
        except Exception as e:  # noqa: BLE001 - a broken file
            raise NotUsable(f"its file could not be read ({type(e).__name__})") from None
        if doc.uin != entry["uin"]:
            raise NotUsable(f"its file has UIN {doc.uin or 'none'}, the list says {entry['uin']}: "
                            "it is another version")
        vectors = None
        if embeddings is not None:
            import numpy as np
            texts = [search.search_text(p) for p in doc.passages if p.kind != "template"]
            with session.COMPUTE_LOCK:
                vectors = np.asarray(embeddings.embed_documents(texts), dtype=np.float32)
        _CACHE[entry["key"]] = (sha, doc, vectors)
        return doc, vectors


def for_session(entry: dict, doc_id: str, embeddings=None, folder: str = FOLDER) -> tuple:
    """(a copy of the wording numbered doc_id, its vectors or None). Raises NotUsable."""
    doc, vectors = prepare(entry, embeddings, folder)
    passages = [dataclasses.replace(p, id=doc_id + p.id[len(_MASTER):], doc=doc_id,
                                    path=list(p.path), plans=list(p.plans)) for p in doc.passages]
    copy = dataclasses.replace(doc, doc_id=doc_id, passages=passages,
                               name=entry.get("short") or entry["product"])
    return copy, vectors


def warm(items: list, embeddings_fn, log=None):
    """Prepare every listed wording (at the start of the app, in a thread), so that choosing one is
    quick for the first visitor too."""
    for e in items:
        try:
            prepare(e, embeddings_fn())
        except NotUsable as x:
            if log:
                log.error("listed wording %s not usable: %s", e["key"], x)
        except Exception as x:  # noqa: BLE001 - the app works without it
            if log:
                log.error("listed wording %s not prepared: %s", e["key"], type(x).__name__)
