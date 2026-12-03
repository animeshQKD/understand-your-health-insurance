"""Per-visitor sessions: separate, deleted with their files, nothing kept. Adapted from project 2."""
import os
import time

import pytest

import session


def test_sessions_are_separate_and_dropping_deletes_the_files():
    with session.use("alice") as a:
        a.documents["D1"] = "a policy"
        a.question["text"] = "Is cataract covered?"
        os.makedirs(a.data_dir, exist_ok=True)
        with open(os.path.join(a.data_dir, "D1.pdf"), "wb") as f:
            f.write(b"%PDF-1.4 test")
        folder = a.data_dir
    with session.use("bob") as b:
        assert b.documents == {} and b.question["text"] == ""
    session.drop("alice")
    assert not os.path.exists(folder) and not session.exists("alice")
    session.drop("bob")


def test_drop_clears_everything_in_memory():
    with session.use("carol") as c:
        c.documents["D1"] = "x"
        c.turns.append(("q", "a"))
        c.question["text"] = "q"
    s = session._SESSIONS["carol"]
    session.drop("carol")
    assert s.documents == {} and s.turns == [] and s.question["text"] == "" and s.index is None


def test_idle_sessions_expire():
    session.get("old")
    session._SESSIONS["old"].last_used = time.time() - session.SESSION_TTL_S - 1
    assert not session.exists("old")


def test_the_sweeper_deletes_idle_sessions_without_a_request(monkeypatch):
    monkeypatch.setattr(session, "SESSION_TTL_S", 0)
    monkeypatch.setattr(session, "_SWEEPER", [])
    with session.use("sweep-me"):
        folder = session.current().data_dir
        os.makedirs(folder, exist_ok=True)
    assert "sweep-me" in session.active_ids() and os.path.isdir(folder)
    t = session.start_sweeper(every_s=0.05)
    assert session.start_sweeper(every_s=0.05) is t                 # one sweeper per process
    deadline = time.time() + 5
    while "sweep-me" in session.active_ids() and time.time() < deadline:
        time.sleep(0.05)
    assert "sweep-me" not in session.active_ids() and not os.path.isdir(folder)


def test_session_ids_are_checked():
    with pytest.raises(ValueError):
        session.get("../../etc")


def test_session_dict_is_per_visitor():
    docs = session.SessionDict("documents")
    with session.use("s1"):
        docs["D1"] = "one"
    with session.use("s2"):
        assert "D1" not in docs and len(docs) == 0
    with session.use("s1"):
        assert docs["D1"] == "one"
    session.drop("s1")
    session.drop("s2")


def test_display_path_hides_the_session_folder():
    assert session.display_path("saved data/sessions/abc123/D1.pdf") == "saved uploads/D1.pdf"


def test_questions_per_hour(monkeypatch):
    monkeypatch.setattr(session, "QUESTIONS_PER_HOUR", 2)
    monkeypatch.setattr(session, "QUESTIONS_PER_ADDRESS_HOUR", 0)
    s = session.get("asker")
    assert session.allow_question(s, now=1000.0) == (0, "")
    assert session.allow_question(s, now=1001.0) == (0, "")
    wait, which = session.allow_question(s, now=1002.0)
    assert which == "session" and wait == 3600 - 2
    assert session.allow_question(s, now=1000.0 + 3600) == (0, "")
    session.drop("asker")


def test_addresses_are_kept_only_as_salted_hashes():
    k = session.address_key("203.0.113.7")
    assert k and "203" not in k and len(k) == 16 and session.address_key("") == ""


def test_files_version_matches_everywhere():
    import calculator
    import checks
    import llm
    import money
    import units
    versions = {m.__name__: m.FILES_VERSION for m in (calculator, checks, llm, money, session, units)}
    assert len(set(versions.values())) == 1, versions
