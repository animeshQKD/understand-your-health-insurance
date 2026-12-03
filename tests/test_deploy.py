"""deploy_space.py, upload_documents.py and space_documents.py, offline: nothing is uploaded or downloaded."""
import ast
import json
import os
import shutil

import catalogue
import deploy_space as ds
import search
import space_documents as sd
import upload_documents as ud
from policy_factory import numbered_policy


def _local_imports(start: str = "app") -> set:
    local = {f[:-3] for f in os.listdir(".") if f.endswith(".py")}
    seen, todo = set(), [start]
    while todo:
        m = todo.pop()
        if m in seen:
            continue
        seen.add(m)
        for n in ast.walk(ast.parse(open(f"{m}.py", encoding="utf-8").read())):
            names = [a.name.split(".")[0] for a in n.names] if isinstance(n, ast.Import) else \
                [n.module.split(".")[0]] if isinstance(n, ast.ImportFrom) and n.module else []
            todo += [x for x in names if x in local and x not in seen]
    return seen


def test_the_space_gets_every_module_the_app_imports_and_nothing_else():
    needed = {f"{m}.py" for m in _local_imports()}
    assert needed <= set(ds.APP_FILES), needed - set(ds.APP_FILES)
    assert set(ds.APP_FILES) - needed == set()
    for f in ("glossary.json", "ui_text.json", "documents.json"):
        assert f in ds.DATA_FILES


def test_staged_files_are_the_whitelist(tmp_path):
    folder = tmp_path / "space"
    folder.mkdir()
    files = ds.stage(str(folder), "Understand Your Health Insurance", {})
    assert set(files) == set(ds.APP_FILES + ds.DATA_FILES + ["README.md", "requirements.txt"])
    assert not any(f.startswith(("documents/", "data/", "results/", "tessdata/", "tests/")) or f == ".env"
                   for f in files)
    assert ds.find_keys([str(folder / f) for f in files]) == []


def test_the_space_card():
    card = ds.readme("Understand Your Health Insurance", {})
    head = card.split("\n---\n")[0]
    assert "app_file: app.py" in head and "license: agpl-3.0" in head
    assert "Snowflake/snowflake-arctic-embed-s" in head and "deepseek-ai/DeepSeek-V4-Flash-0731" in head
    assert len(ds.SHORT_DESCRIPTION) <= 60
    assert "**11 policy wordings of 10 Indian insurers**" in card
    assert "not legal or financial advice" in card and "a paid model is never used" in card
    assert ds.EMBED_DEFAULT == search.DEFAULT_MODEL


def test_paid_keys_are_never_sent():
    env = {"HF_TOKEN": "x", "GROQ_API_KEY": "y", "OPENAI_API_KEY": "z", "GOOGLE_API_KEY": "w", "HF_MODEL": "a/b:c"}
    secrets, variables = ds.settings(env, "me/wordings")
    assert set(secrets) == {"HF_TOKEN", "GROQ_API_KEY"}
    assert variables["DOCUMENTS_DATASET"] == "me/wordings" and variables["HF_MODEL"] == "a/b:c"
    assert "OPENAI_API_KEY" not in variables and "ALLOW_OPENAI" not in variables
    assert variables["PYTHONUNBUFFERED"] == "1"          # llm.py's print() lines reach the Space's logs


def test_a_key_in_a_file_stops_the_upload(tmp_path):
    p = tmp_path / "x.py"
    p.write_text('TOKEN = "hf_' + "a" * 34 + '"\n')
    q = tmp_path / "y.py"
    q.write_text('URL = "https://github.com/x/ask-quantum-physics-papers"\n')
    assert ds.find_keys([str(p), str(q)]) == [str(p)]


def _list(tmp_path, body: bytes) -> str:
    import hashlib
    items = [{"key": "a", "url": "https://x/a", "checked": "2026-12-01", "sha256": hashlib.sha256(body).hexdigest()},
             {"key": "b", "url": "https://x/b", "checked": "2026-12-01", "sha256": "0" * 64},
             {"key": "c", "url": "https://x/c"}]                     # not listed: never fetched
    p = tmp_path / "documents.json"
    p.write_text(json.dumps(items), encoding="utf-8")
    return str(p)


def test_the_space_downloads_only_the_checked_files(tmp_path, monkeypatch):
    pdf = numbered_policy(str(tmp_path / "source.pdf"))
    body = open(pdf, "rb").read()
    list_path, folder = _list(tmp_path, body), str(tmp_path / "documents")
    asked = []

    def get(name, into):                       # the "dataset" has the same synthetic file under every name
        asked.append(name)
        dest = os.path.join(into, name)
        shutil.copy(pdf, dest)
        return dest
    os.makedirs(folder)
    with open(os.path.join(folder, "b.pdf"), "wb") as f:      # a wrong file left from before
        f.write(b"%PDF old")
    lines = []
    r = sd.ensure(list_path, folder, get, lines.append)
    assert asked == ["a.pdf", "b.pdf"]
    assert r["downloaded"] == ["a"] and r["failed"] == {"b": "not the checked file"}
    assert sorted(os.listdir(folder)) == ["a.pdf"]
    assert lines == ["documents: 1 of 2 listed wordings ready; not available: b (not the checked file)"]
    r = sd.ensure(list_path, folder, get, lines.append)          # the next start: a is here already
    assert r["present"] == ["a"] and asked.count("a.pdf") == 1
    # a failed download only leaves the wording out
    r = sd.ensure(list_path, str(tmp_path / "other"), lambda n, d: (_ for _ in ()).throw(OSError("no")), lines.append)
    assert r["failed"] == {"a": "OSError", "b": "OSError"}


def test_nothing_is_fetched_without_a_dataset(tmp_path, monkeypatch):
    monkeypatch.delenv("DOCUMENTS_DATASET", raising=False)
    assert sd.ensure(_list(tmp_path, b"%PDF"), str(tmp_path / "d")) == {"present": [], "downloaded": [], "failed": {}}
    assert not (tmp_path / "d").exists()


def test_upload_needs_every_listed_wording_as_the_checked_file(tmp_path, monkeypatch):
    pdf = numbered_policy(str(tmp_path / "source.pdf"))
    list_path, folder = _list(tmp_path, open(pdf, "rb").read()), tmp_path / "documents"
    folder.mkdir()
    shutil.copy(pdf, folder / "a.pdf")
    ok, problems = ud.files(list_path, str(folder))
    assert [k for k, _ in ok] == ["a"] and problems == ["b: missing in " + str(folder) + "/ (python fetch_documents.py)"]
    shutil.copy(pdf, folder / "b.pdf")
    ok, problems = ud.files(list_path, str(folder))
    assert len(problems) == 1 and "b:" in problems[0] and "not the checked file" in problems[0]
    monkeypatch.chdir(tmp_path)
    assert ud.main(["--dataset", "me/w", "--dry-run"]) == 1           # documents.json here lists b: stop


def test_the_listed_wordings_are_those_the_space_fetches():
    assert {d["key"] for d in sd.wanted()} == {d["key"] for d in json.load(open("documents.json", encoding="utf-8"))
                                               if d.get("checked")}
    assert len(sd.wanted()) == 11
