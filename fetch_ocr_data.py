"""
fetch_ocr_data.py - download Tesseract's language file for English into tessdata/, for reading scans
(ocr.py).

    python fetch_ocr_data.py            download it if it is not here (or not the right file)
    python fetch_ocr_data.py --check    only report whether it is here

PyMuPDF has Tesseract built in; it needs only this file, not the Tesseract program. The file is
eng.traineddata from Tesseract's "tessdata_fast" models, release 4.1.0 (Apache License 2.0), about
4 MB. It is kept only if its SHA-256 is the one below, the same file the OCR was measured with on
2026-11-27, so that a scan is read the same way on every computer. tessdata/ is not committed.
"""
import argparse
import hashlib
import os
import sys

FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tessdata")
FILES = {
    "eng": ("https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/4.1.0/eng.traineddata",
            "7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2", 4113088),
}


def _sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def here(language: str = "eng") -> bool:
    path = os.path.join(FOLDER, f"{language}.traineddata")
    return os.path.isfile(path) and _sha256(path) == FILES[language][1]


def fetch(language: str = "eng") -> str:
    import requests
    url, sha, size = FILES[language]
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    data = r.content
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f"the file from {url} ({len(data)} bytes) is not the expected one ({size} bytes, "
                         f"SHA-256 {sha[:12]}...): not saved")
    os.makedirs(FOLDER, exist_ok=True)
    path = os.path.join(FOLDER, f"{language}.traineddata")
    with open(path, "wb") as f:
        f.write(data)
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Download the OCR language file (English) into tessdata/.")
    ap.add_argument("--check", action="store_true", help="only report whether it is here")
    a = ap.parse_args(argv)
    if here():
        print("tessdata/eng.traineddata is here and is the right file.")
        return 0
    if a.check:
        print("tessdata/eng.traineddata is not here (or is another file): run  python fetch_ocr_data.py")
        return 1
    try:
        path = fetch()
    except Exception as e:  # noqa: BLE001 - report and stop
        print(f"Download failed: {e}")
        return 1
    print(f"Saved {os.path.relpath(path)} ({os.path.getsize(path):,} bytes, SHA-256 as expected).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
