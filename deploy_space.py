"""
deploy_space.py - publish the web app (app.py) as a Hugging Face Space. Adapted from
ask-quantum-physics-papers' deploy_space.py (2026-11-16), which deployed that Space.

    python deploy_space.py --repo YOUR_NAME/understand-your-health-insurance --documents YOUR_NAME/health-insurance-wordings --dry-run
    python deploy_space.py --repo ... --documents ... --private             # first upload, private
    python deploy_space.py --repo ... --documents ... --settings            # + Space secrets and variables

Safety:
  * Only the files in APP_FILES and DATA_FILES are uploaded (a whitelist). .env, documents/ (the insurers'
    PDFs: the Space downloads them from your private dataset, see space_documents.py), data/, logs/,
    results/, tessdata/ and the tests can never reach the Space.
  * Every uploaded file is scanned for API keys first; if one is found, nothing is uploaded.
  * --settings sends the keys from your local .env to the Space as SECRETS (encrypted, never in a file,
    not visible to visitors): HF_TOKEN, GROQ_API_KEY and DOCUMENTS_TOKEN (a read token for the private
    dataset; HF_TOKEN is used if it is not set). OPENAI_API_KEY and GOOGLE_API_KEY are never sent: the
    public app uses free models only, and llm.py refuses paid and Gemini models on a Space anyway.
  * The Space card (its README.md) and requirements.txt are generated from THIS Python environment, so the
    Space runs the same Gradio, Python and package versions that passed the tests here.

Uploading needs a Hugging Face token with WRITE access: run `hf auth login` once (or set HF_DEPLOY_TOKEN).
The inference token (HF_TOKEN) is NEVER used for uploading, even when it is set in the shell:
huggingface_hub would otherwise prefer it silently over `hf auth login`, and an inference token usually
cannot write (2026-11-04: "403 Forbidden ... pass create_pr=1" right after a fresh login).
"""
import argparse
import os
import re
import shutil
import sys
import tempfile
from importlib import metadata

APP_FILES = ["app.py", "agent.py", "calculator.py", "catalogue.py", "checks.py", "dates.py", "fetch_documents.py",
             "fetch_ocr_data.py", "llm.py", "money.py", "ocr.py", "reader.py", "search.py", "session.py",
             "space_documents.py", "translate.py", "ui_text.py", "units.py"]
DATA_FILES = ["documents.json", "glossary.json", "ui_text.json", "LICENSE"]

# packages the app imports, pinned to the versions tested here (gradio itself comes from the Space's
# sdk_version). NOT pinned: pydantic - the Space installs gradio[oauth,mcp], whose 'mcp' extra limits
# pydantic, so a pin copied from this computer can make the build fail (project 2, 2026-11-16).
PACKAGES = ["traceground", "python-dotenv", "requests", "langgraph", "langchain-core", "langchain-openai",
            "langchain-groq", "pymupdf", "numpy", "pillow", "fastembed", "huggingface_hub"]
UNPINNED = ["pydantic"]
SPACE_EXTRAS = ['gradio[oauth,mcp]=={gradio}', "uvicorn>=0.14.0", "websockets>=10.4", "spaces"]

SECRET_KEYS = ["HF_TOKEN", "GROQ_API_KEY", "DOCUMENTS_TOKEN"]        # never OPENAI_API_KEY, GOOGLE_API_KEY
NEVER_SENT = ["OPENAI_API_KEY", "GOOGLE_API_KEY"]
VARIABLES = {                                                       # public settings (not secret)
    "USE_HF": "1",
    "HF_MODEL": None,                 # None: copied from your .env if set there
    "HF_FALLBACK_MODEL": None,
    "GROQ_MODEL": None,
    "GROQ_FALLBACK_MODEL": None,
    "TRANSLATE_HF_MODEL": None,
    "TRANSLATE_HF_FALLBACK": None,
    "PROVIDER_ORDER": "hf,hf_backup,groq,groq_backup",
    "DAILY_HF_CALLS": "150",
    "QUESTIONS_PER_HOUR": "40",           # per visitor (session.py)
    "QUESTIONS_PER_ADDRESS_HOUR": "120",  # per network address: a reload starts a new session
    "MAX_PDF_MB": "20",
    "MAX_PDF_PAGES": "80",
    "EMBED_MODEL": None,
    "DOCUMENTS_DATASET": None,        # from --documents
    # print() goes to the Space's logs at once, not when a buffer is full: on 2026-12-02 the first start's logs
    # showed the logging lines but not llm.py's "LLM order: ..." nor its "[llm]" lines
    "PYTHONUNBUFFERED": "1",
}

# a key starts a word: "ask-quantum-physics-papers" in a GitHub link is no OpenAI key "sk-..." (16 Nov 2026)
KEY_PATTERNS = [r"(?<![A-Za-z0-9])hf_[A-Za-z0-9]{30,}", r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{20,}",
                r"(?<![A-Za-z0-9])gsk_[A-Za-z0-9]{20,}", r"(?<![A-Za-z0-9])AIza[0-9A-Za-z_-]{30,}"]

EMBED_DEFAULT = "snowflake/snowflake-arctic-embed-s"      # = search.DEFAULT_MODEL (a test checks it)
HUB_IDS = {"snowflake/snowflake-arctic-embed-s": "Snowflake/snowflake-arctic-embed-s"}   # fastembed name -> Hub id
SHORT_DESCRIPTION = "Cited, checked answers from Indian health policy wordings"   # at most 60 characters
TAGS = ["health-insurance", "insurance", "india", "pdf", "citations", "rag", "agent", "langgraph",
        "hindi", "bengali", "marathi", "telugu"]


def find_keys(paths: list[str]) -> list[str]:
    """Files that contain something that looks like an API key."""
    bad = []
    for p in paths:
        with open(p, encoding="utf-8", errors="ignore") as f:
            text = f.read()
        if any(re.search(k, text) for k in KEY_PATTERNS):
            bad.append(p)
    return bad


def requirements() -> str:
    lines = []
    for pkg in PACKAGES:
        try:
            lines.append(f"{pkg}=={metadata.version(pkg)}")
        except metadata.PackageNotFoundError:
            lines.append(pkg)
    lines += UNPINNED
    return "\n".join(lines) + "\n"


def check_install(req_file: str) -> str | None:
    """Ask pip whether the Space's build would succeed: the Space's install command (requirements.txt plus
    gradio[oauth,mcp] and the extras its build adds), resolved WITHOUT installing anything, for this computer
    (version conflicts do not depend on the platform). Returns None if it resolves, else pip's explanation."""
    import subprocess
    import gradio
    cmd = [sys.executable, "-m", "pip", "install", "--dry-run", "--ignore-installed", "--disable-pip-version-check",
           "-r", req_file] + [x.format(gradio=gradio.__version__) for x in SPACE_EXTRAS]
    try:
        out = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=900)
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"could not run pip: {e}"
    if out.returncode == 0:
        return None
    lines = [x for x in ((out.stdout or "") + "\n" + (out.stderr or "")).splitlines() if x.strip()]
    start = next((i for i, x in enumerate(lines) if x.startswith("ERROR")), max(0, len(lines) - 25))
    return "\n".join(lines[start:start + 30])


def model_ids(env: dict) -> list[str]:
    """Hub model ids the Space uses (the answer and translation models, without the ':provider' suffix).
    Listing them puts the Space on each model's page under 'Spaces using this model'."""
    import llm
    out = []
    for k, default in (("HF_MODEL", llm.DEFAULT_HF_MODEL), ("HF_FALLBACK_MODEL", llm.DEFAULT_HF_FALLBACK),
                       ("TRANSLATE_HF_MODEL", ""), ("TRANSLATE_HF_FALLBACK", "")):
        m = (env.get(k) or default or "").split(":")[0].strip()
        if m.count("/") == 1 and m not in out:
            out.append(m)
    return out


def listed(list_path: str = "documents.json") -> list:
    import space_documents
    return space_documents.wanted(list_path)


def readme(title: str, env: dict | None = None, github: str = "") -> str:
    """The Space card. Every sentence in it must be true of the version being deployed."""
    import gradio
    import session
    env = env or {}
    py = f"{sys.version_info.major}.{sys.version_info.minor}"
    emb = env.get("EMBED_MODEL") or EMBED_DEFAULT
    models = [HUB_IDS.get(emb, emb)] + [m for m in model_ids(env) if m != emb]
    yaml_list = lambda key, xs: (f"{key}:\n" + "".join(f"  - {x}\n" for x in xs)) if xs else ""   # noqa: E731
    items = listed()
    insurers = len({d["insurer"] for d in items})
    return f"""---
title: {title}
emoji: 📄
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: {gradio.__version__}
python_version: "{py}"
app_file: app.py
pinned: true
license: agpl-3.0
short_description: {SHORT_DESCRIPTION}
{yaml_list("tags", TAGS)}{yaml_list("models", models)}---

# {title}

*Choose your health insurance policy from the list, or upload its policy wording (a PDF), and ask about it in
plain words. Every sentence of the answer cites the clause it comes from.*

**{len(items)} policy wordings of {insurers} Indian insurers** can be chosen from the list; any other wording
can be uploaded (PDFs up to {VARIABLES['MAX_PDF_MB']} MB and {VARIABLES['MAX_PDF_PAGES']} pages; a scan is
read by OCR). A listed wording is offered only after checking how this app reads it into clauses, and only
as the very file that was checked; the app shows its UIN, to be matched with the UIN on your policy schedule.

How it answers: the document is read into clauses with their numbers (PyMuPDF), searched by words (BM25) and
by meaning (sentence embeddings), and a LangGraph agent answers from the clauses found. Amounts that have to
be worked out go through a calculator, and the end of a waiting period through a date tool: the language
model computes nothing. Every sentence is then checked without a model (traceground plus checks made for
insurance answers): its numbers, amounts, durations, quotes and clause numbers must be in the clauses it
cites, and a date must be your own or come from the date tool. A sentence that fails is shown with a warning, never removed. For a question about cover, the
answer ends with the waiting periods, exclusions and limits found. Questions and answers can also be in
Hindi, Bengali, Marathi or Telugu: the answer is written and checked in English, then translated, and the
English is kept beside each quotation.

The language models come through Hugging Face Inference Providers, and the free tier of Groq if those
fail (the one used is named under each answer); a paid model is never used here.

**Your document.** An uploaded PDF is read and then deleted; its text stays only in your browser tab's
session, until you press *Remove my documents*, after 2 hours without a question, or when the app stops.
The question and the clauses found for it are sent to the language model provider named under each answer;
in another language than English, the question and the answer are also sent to be translated. This app logs
and keeps nothing of your document or your questions.

**Limits of this free app:** {VARIABLES['QUESTIONS_PER_HOUR']} questions per hour per visitor
({VARIABLES['QUESTIONS_PER_ADDRESS_HOUR']} from one network address), up to {session.MAX_DOCUMENTS} documents at a
time, and a daily cap on model calls, so that the model quotas last for everyone.

**It explains what your document says; it is not legal or financial advice**, and it does not say whether
a claim will be paid.

Built by Dr. Animesh Sinha Roy.{chr(10) + chr(10) + "**Source code and tests:** " + github if github else ""}
"""


def stage(folder: str, title: str, env: dict | None = None, github: str = "") -> list[str]:
    """Copy the whitelisted files and the generated README and requirements into `folder`."""
    missing = [p for p in APP_FILES + DATA_FILES if not os.path.isfile(p)]
    if missing:
        raise SystemExit(f"Missing file(s): {', '.join(missing)}. Run this script in the project folder.")
    for p in APP_FILES + DATA_FILES:
        shutil.copy(p, os.path.join(folder, p))
    with open(os.path.join(folder, "README.md"), "w", encoding="utf-8") as f:
        f.write(readme(title, env, github))
    with open(os.path.join(folder, "requirements.txt"), "w", encoding="utf-8") as f:
        f.write(requirements())
    return sorted(os.path.relpath(os.path.join(r, n), folder).replace("\\", "/")
                  for r, _, names in os.walk(folder) for n in names)


def local_env() -> dict:
    from dotenv import dotenv_values
    return {k: v for k, v in dotenv_values(".env").items() if v} if os.path.isfile(".env") else {}


def deploy_token() -> tuple[str | None, str]:
    """The token for uploading and where it comes from: HF_DEPLOY_TOKEN, else the `hf auth login` token.
    HF_TOKEN in the environment is ignored here (it is the inference token, see the docstring)."""
    if os.getenv("HF_DEPLOY_TOKEN"):
        return os.environ["HF_DEPLOY_TOKEN"], "HF_DEPLOY_TOKEN"
    from huggingface_hub import get_token
    hidden = {k: os.environ.pop(k) for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN") if k in os.environ}
    try:
        return get_token(), "hf auth login"
    finally:
        os.environ.update(hidden)


NOT_ALLOWED = ("Hugging Face refused the upload (403): the token from {src} cannot write to {repo}.\n"
               "Create a token of type Write (huggingface.co -> Settings -> Access Tokens), run\n"
               "`hf auth login`, choose 'paste a token', paste it at the hidden prompt, and run this again.")


def settings(env: dict, documents: str) -> tuple[dict, dict]:
    """(secrets, variables) for the Space. The secrets never include NEVER_SENT."""
    secrets = {k: env[k] for k in SECRET_KEYS if env.get(k) and k not in NEVER_SENT}
    variables = {k: (v if v is not None else env.get(k)) for k, v in VARIABLES.items()}
    variables["DOCUMENTS_DATASET"] = documents
    return secrets, {k: v for k, v in variables.items() if v}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True, help="Space id, e.g. YOUR_NAME/understand-your-health-insurance")
    ap.add_argument("--documents", required=True, help="the private dataset of the wordings (upload_documents.py)")
    ap.add_argument("--title", default="Understand Your Health Insurance")
    ap.add_argument("--private", action="store_true", help="create the Space as private (first deploy)")
    ap.add_argument("--settings", action="store_true", help="also set the Space secrets and variables from .env")
    ap.add_argument("--dry-run", action="store_true", help="show what would be uploaded and set; change nothing")
    ap.add_argument("--github", default="", help="URL of the GitHub repository, linked from the Space card")
    ap.add_argument("--no-check", action="store_true", help="skip the pip check of the Space's install")
    a = ap.parse_args(argv)

    folder = tempfile.mkdtemp(prefix="uyhi_space_")
    try:
        env = local_env()
        files = stage(folder, a.title, env, a.github)
        bad = find_keys([os.path.join(folder, f) for f in files])
        if bad:
            raise SystemExit("STOP: these files contain something that looks like an API key; nothing was "
                             f"uploaded: {', '.join(os.path.relpath(b, folder) for b in bad)}")
        print(f"Files for {a.repo} ({len(files)}):")
        for f in files:
            print("  ", f)
        print("\nrequirements.txt:\n" + "".join("   " + x + "\n" for x in requirements().splitlines()))
        if not a.no_check:
            print("Checking that the Space can install these packages (pip resolves them, installs nothing; "
                  "1-3 min) ...")
            problem = check_install(os.path.join(folder, "requirements.txt"))
            if problem:
                raise SystemExit("STOP: the Space's build would fail; nothing was uploaded. pip says:\n" + problem)
            print("   OK: the Space's install resolves.\n")
        print("Space card (README.md) header:")
        with open(os.path.join(folder, "README.md"), encoding="utf-8") as f:
            print("".join("   " + x for x in f.read().split("\n---\n")[0].splitlines(True)) + "\n")
        secrets, variables = settings(env, a.documents)
        if a.settings:
            print("Space secrets (values hidden):", ", ".join(secrets) or "none found in .env")
            if "DOCUMENTS_TOKEN" not in secrets:
                print("   (no DOCUMENTS_TOKEN in .env: the Space reads the private dataset with HF_TOKEN, which "
                      "must then be allowed to read it)")
            print("Space variables:", ", ".join(f"{k}={v}" for k, v in variables.items()))
            for k in NEVER_SENT:
                if k in env:
                    print(f"{k} is NOT sent (the public app uses free models only).")
        if a.dry_run:
            print("\nDry run: nothing was uploaded.")
            return 0

        from huggingface_hub import HfApi
        from huggingface_hub.errors import HfHubHTTPError
        token, src = deploy_token()
        if not token:
            raise SystemExit("No Hugging Face login found; nothing was uploaded. Run `hf auth login` "
                             "with a Write token (choose 'paste a token').")
        api = HfApi(token=token)
        me = api.whoami()
        role = me.get("auth", {}).get("accessToken", {}).get("role", "unknown")
        print(f"Uploading as {me.get('name')} (token from {src}, type: {role}).")
        owner = a.repo.split("/")[0]
        if me.get("name") != owner and owner not in [o.get("name") for o in me.get("orgs", [])]:
            raise SystemExit(f"STOP: you are logged in as {me.get('name')}, but the Space belongs to {owner}; "
                             "nothing was uploaded.")
        try:
            api.create_repo(a.repo, repo_type="space", space_sdk="gradio", private=a.private, exist_ok=True)
            api.upload_folder(folder_path=folder, repo_id=a.repo, repo_type="space",
                              commit_message="Deploy Understand Your Health Insurance",
                              delete_patterns=["*.py", "*.json"])  # files removed from the whitelist go too
            if a.settings:
                for k, v in secrets.items():
                    api.add_space_secret(a.repo, k, v)
                for k, v in variables.items():
                    api.add_space_variable(a.repo, k, v)
        except HfHubHTTPError as e:
            if getattr(e.response, "status_code", None) == 403:
                raise SystemExit(NOT_ALLOWED.format(src=src, repo=a.repo)) from None
            raise
        print(f"\nDone: https://huggingface.co/spaces/{a.repo} (it builds for a few minutes).")
        return 0
    finally:
        shutil.rmtree(folder, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
