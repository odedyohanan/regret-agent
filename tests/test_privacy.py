"""Experiments may be published, so what they save must not name the user's home folder."""

from pathlib import Path

import pytest

from regret_engine.log import Log
from regret_engine.sandbox import SandboxError, run_python


def test_saved_text_does_not_name_the_home_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path.resolve())
    (tmp_path / "bad.py").write_text("raise ValueError('broken')")
    with pytest.raises(SandboxError) as error:
        run_python("bad.py", [], tmp_path, timeout=30)
    assert "broken" in str(error.value) and "~/bad.py" in str(error.value)
    assert str(tmp_path) not in str(error.value)

    Log(tmp_path / "log.jsonl", quiet=True).event("done", report=tmp_path.resolve() / "report.md")
    assert '"~/report.md"' in (tmp_path / "log.jsonl").read_text()
