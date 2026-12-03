"""
space_documents.py - on the Hugging Face Space, put the listed policy wordings and the OCR language file in
place when the app starts.

The insurers' PDFs are never in the GitHub repository or among the Space's files: their terms decide
whether they may be passed on, and three of the insurers' sites refuse downloads by script. So the
checked files are kept in a PRIVATE Hugging Face dataset of the app's author (upload_documents.py puts
them there), and the Space downloads them from it at start:

    DOCUMENTS_DATASET   a Space variable: the dataset, e.g. animesh1986/health-insurance-wordings
    DOCUMENTS_TOKEN     a Space secret: a token that can read it (HF_TOKEN is tried if it is not set)

Each file must have the SHA-256 that documents.json records for the checked version; any other file is
deleted, and its wording is not listed (catalogue.entries lists only wordings whose checked file is
present). Nothing of a visitor's is involved: these are the insurers' published wordings, and visitors are
given the insurer's own address for a PDF, never this copy.

On a computer where DOCUMENTS_DATASET is not set, nothing is done: there the files come from
fetch_documents.py.
"""
import hashlib
import os
import shutil
import tempfile

import fetch_documents

LIST = fetch_documents.LIST
FOLDER = fetch_documents.FOLDER


def _sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def wanted(list_path: str = LIST) -> list:
    """The listed wordings: checked, with the SHA-256 of the checked file."""
    return [d for d in fetch_documents.load_list(list_path) if d.get("checked") and d.get("sha256")]


def hub_download(dataset: str, token: str | None):
    """A function (file name, folder) -> path that downloads one file of the dataset."""
    from huggingface_hub import hf_hub_download

    def get(name: str, folder: str) -> str:
        return hf_hub_download(dataset, name, repo_type="dataset", token=token, local_dir=folder)
    return get


def ensure(list_path: str = LIST, folder: str = FOLDER, get=None, log=print) -> dict:
    """Put each listed wording's checked file in folder, downloading those that are missing or not the
    checked file. Returns {"present": [...], "downloaded": [...], "failed": {key: reason}}. Never raises:
    a wording that cannot be had is only not listed."""
    dataset = os.getenv("DOCUMENTS_DATASET", "").strip()
    result = {"present": [], "downloaded": [], "failed": {}}
    if get is None and not dataset:
        return result
    if get is None:
        get = hub_download(dataset, os.getenv("DOCUMENTS_TOKEN") or os.getenv("HF_TOKEN") or None)
    os.makedirs(folder, exist_ok=True)
    try:
        items = wanted(list_path)
    except (OSError, ValueError) as e:
        log(f"documents: {list_path} unreadable ({type(e).__name__})")
        return result
    for d in items:
        name = f"{d['key']}.pdf"
        path = os.path.join(folder, name)
        if os.path.isfile(path) and _sha256(path) == d["sha256"]:
            result["present"].append(d["key"])
            continue
        tmp = tempfile.mkdtemp(prefix="wording_")
        try:
            got = get(name, tmp)
            if _sha256(got) != d["sha256"]:
                result["failed"][d["key"]] = "not the checked file"
                continue
            shutil.move(got, path)
            result["downloaded"].append(d["key"])
        except Exception as e:  # noqa: BLE001 - the app works without it
            result["failed"][d["key"]] = type(e).__name__
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    for key in result["failed"]:              # a wrong file left from before must not be listed either
        p = os.path.join(folder, f"{key}.pdf")
        if os.path.isfile(p):
            os.remove(p)
    log(f"documents: {len(result['present']) + len(result['downloaded'])} of {len(items)} listed wordings ready"
        + (f"; not available: {', '.join(f'{k} ({v})' for k, v in result['failed'].items())}"
           if result["failed"] else ""))
    return result


def ensure_ocr(log=print) -> bool:
    """The OCR language file (fetch_ocr_data.py), so that scanned PDFs can be read. False if it cannot be had:
    the app then reads only PDFs with text (ocr.py says so for a scan)."""
    import fetch_ocr_data
    if fetch_ocr_data.here():
        return True
    try:
        fetch_ocr_data.fetch()
        return True
    except Exception as e:  # noqa: BLE001
        log(f"OCR language file not available ({type(e).__name__}): scanned PDFs cannot be read")
        return False
