"""
fetch_documents.py - download the public policy wordings listed in documents.json into documents/.

    python fetch_documents.py            download the ones not yet here (or changed)
    python fetch_documents.py --check    only report what is here

Some insurers' sites refuse downloads by script. Such a document is marked "download": "by hand" in
documents.json: open its url in your browser, save the PDF as documents\\<key>.pdf, and run this script
again: it checks the file and records it like a downloaded one. A file saved by hand is also used when
an automatic download fails.

The wordings are the insurers' documents: they are fetched on your computer and never committed
(documents/ is in .gitignore), and nothing personal is in them. A file is kept only if it really is a
PDF (it starts with %PDF) and is at most MAX_MB. documents/manifest.json records, for each file, the
URL, the date it was fetched, its size, its SHA-256 and its number of pages, so a later test can say
exactly which version it used.

Each line of the report also says which UIN the file itself prints, against the UIN in documents.json:
"UIN as listed", "UIN DIFFERS" (the insurer may have replaced the file with a newer version; the script
then ends with 1), "no UIN in the list" (an entry whose UIN is still to be read from the PDF) or "no UIN
found in the file".
"""
import argparse
import datetime
import hashlib
import json
import os
import re
import sys

FILES_VERSION = "2026-11-23a"

LIST = "documents.json"
FOLDER = "documents"
MAX_MB = 30
UIN = re.compile(r"\b[A-Z]{6,8}\d{5}V\d{6}\b")        # the same pattern as reader.py
USER_AGENT = "UnderstandYourHealthInsurance/0.1 (development; fetches public policy wordings)"


def load_list(path: str = LIST) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        items = json.load(f)
    keys = [d["key"] for d in items]
    if len(set(keys)) != len(keys):
        raise ValueError("documents.json: every key must be different")
    for d in items:
        if not d.get("url", "").startswith("https://"):
            raise ValueError(f"documents.json: {d['key']}: the url must start with https://")
        if d.get("download", "script") not in ("script", "by hand"):
            raise ValueError(f"documents.json: {d['key']}: download must be 'script' or 'by hand'")
    return items


def pages_of(path: str):
    try:
        import pymupdf
        with pymupdf.open(path) as doc:
            return doc.page_count
    except Exception:  # noqa: BLE001 - only for the report
        return None


def info(path: str) -> dict:
    with open(path, "rb") as f:
        data = f.read()
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "pages": pages_of(path)}


def uins_in(path: str) -> list:
    """The distinct UINs printed in the PDF, in order of first appearance."""
    try:
        import pymupdf
        with pymupdf.open(path) as doc:
            found = [m.group(0) for page in doc for m in UIN.finditer(page.get_text())]
    except Exception:  # noqa: BLE001 - only for the report
        return []
    return list(dict.fromkeys(found))


def uin_note(listed: str, found: list) -> str:
    if not found:
        return "no UIN found in the file"
    shown = ", ".join(found)
    if not listed:
        return f"no UIN in the list; the file shows {shown}"
    if listed in found:
        return "UIN as listed" + (f" (the file also shows {', '.join(u for u in found if u != listed)})"
                                  if len(found) > 1 else "")
    return f"UIN DIFFERS: the file shows {shown}, the list says {listed}"


def download(get, url: str) -> bytes:
    """get(url) -> object with .status_code and .content (requests.get with our headers)."""
    r = get(url)
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}")
    body = r.content
    if len(body) > MAX_MB * 1024 * 1024:
        raise RuntimeError(f"larger than {MAX_MB} MB")
    if not body.startswith(b"%PDF"):
        raise RuntimeError("not a PDF (the site may have sent a web page instead)")
    return body


def fetch_all(items: list[dict], get, folder: str = FOLDER, check_only: bool = False) -> tuple[dict, list[str]]:
    """Returns (manifest, lines of the report)."""
    os.makedirs(folder, exist_ok=True)
    manifest_path = os.path.join(folder, "manifest.json")
    try:
        with open(manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)
    except (OSError, ValueError):
        manifest = {}
    lines = []
    for d in items:
        path = os.path.join(folder, d["key"] + ".pdf")
        if check_only:
            if not os.path.isfile(path):
                lines.append(f"{d['key']}: missing")
                continue
            meta = info(path)
            checked = "" if not d.get("sha256") else ", the checked file" if d["sha256"] == meta["sha256"] else \
                f", sha256 {meta['sha256'][:12]}: NOT THE CHECKED FILE (documents.json: sha256 {d['sha256'][:12]})"
            lines.append(f"{d['key']}: here, {meta['pages']} pages{checked}")
            continue
        by_hand = d.get("download") == "by hand"
        error = ""
        if not by_hand:
            try:
                body = download(get, d["url"])
                with open(path, "wb") as f:
                    f.write(body)
            except Exception as e:  # noqa: BLE001 - report and go on with the next document
                error = f"{type(e).__name__}: {str(e)[:150]}"
        if by_hand or error:
            if not os.path.isfile(path):
                lines.append(f"{d['key']}: " + (f"FAILED ({error})" if error else "MISSING") +
                             f" - open {d['url']} in your browser and save the PDF as {path}")
                continue
            with open(path, "rb") as f:
                if not f.read(5).startswith(b"%PDF"):
                    lines.append(f"{d['key']}: FAILED - {path} is not a PDF (saved a web page instead?)")
                    continue
        old = manifest.get(d["key"], {}).get("sha256")
        meta = info(path)
        changed = "" if old in (None, meta["sha256"]) else " (CHANGED since it was last recorded)"
        if d.get("sha256") and d["sha256"] != meta["sha256"]:      # the app will not list it (catalogue.py)
            changed += f" NOT THE CHECKED FILE (documents.json: sha256 {d['sha256'][:12]})"
        source = "saved by hand" if by_hand else (f"download failed ({error}); using the copy saved by hand"
                                                  if error else "downloaded")
        found = uins_in(path)
        manifest[d["key"]] = {"url": d["url"], "uin": d.get("uin", ""), "uin_in_file": found, "source": source,
                              "recorded": datetime.date.today().isoformat(), **meta}
        lines.append(f"{d['key']}: ok ({source}), {meta['pages']} pages, {meta['bytes'] / 1e6:.2f} MB, "
                     f"sha256 {meta['sha256'][:12]}{changed}; {uin_note(d.get('uin', ''), found)}")
    if not check_only:
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=1)
    return manifest, lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="only report what is already here")
    a = ap.parse_args(argv)
    import requests
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    _, lines = fetch_all(load_list(), lambda url: session.get(url, timeout=60), check_only=a.check)
    print("\n".join(lines))
    return 1 if any("FAILED" in x or "MISSING" in x or "UIN DIFFERS" in x or "NOT THE CHECKED FILE" in x
                    for x in lines) else 0


if __name__ == "__main__":
    sys.exit(main())
