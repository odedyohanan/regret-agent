"""Experiments may be published, so what they save must not name the user's home folder."""

from pathlib import Path

import pytest

from regret_engine.log import Log
from regret_engine.sandbox import SandboxError, run_python
from regret_engine.web import DocumentStore


def test_saved_text_does_not_name_the_home_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path.resolve())
    (tmp_path / "bad.py").write_text("raise ValueError('broken')")
    with pytest.raises(SandboxError) as error:
        run_python("bad.py", [], tmp_path, timeout=30)
    assert "broken" in str(error.value) and "~/bad.py" in str(error.value)
    assert str(tmp_path) not in str(error.value)

    Log(tmp_path / "log.jsonl", quiet=True).event("done", report=tmp_path.resolve() / "report.md")
    assert '"~/report.md"' in (tmp_path / "log.jsonl").read_text()


def test_a_source_without_its_saved_text_is_downloaded_again(tmp_path):
    asked = []

    def get(url):
        asked.append(url)
        return b"<html><title>T</title><body>some words</body></html>"

    first = DocumentStore(tmp_path / "documents", get=get).fetch("https://example.org/a")
    (tmp_path / "documents" / first.doc_id / "text.txt").unlink()  # as in a fresh clone
    store = DocumentStore(tmp_path / "documents", get=get)
    store.fetch("https://example.org/b")
    assert store.twin(store.fetch("https://example.org/a")) == "https://example.org/b"
    assert len(asked) == 3
