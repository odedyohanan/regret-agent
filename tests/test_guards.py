"""The mechanical guards: each stops one way a number could enter without evidence."""

import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

import regret_engine
from regret_engine import runner
from regret_engine.research import printed_numbers, verify_dataset, verify_scalar
from regret_engine.sandbox import (
    MAX_PROCESSES,
    MODEL_IMPORTS,
    NICENESS,
    CodeRejected,
    SandboxError,
    check_code,
    run_python,
)
from regret_engine.schemas import Correlation, Distribution, Edge, Extract, Hypothesis, ModelSpec, ScalarClaim
from regret_engine.web import DocumentStore, FetchError, _check_public

from .conftest import URL, hypothesis


@pytest.mark.parametrize(
    "text,value",
    [
        ("rate 9.56%", 9.56),
        ("1,234 members", 1234),
        ("1 234,5 rub", 1234.5),
        ("9,56", 9.56),
        ("1.234.567", 1234567),
        ("12\u00a0500", 12500),
        ("9.56 9.87", 9.87),
    ],
)
def test_printed_number_formats(text, value):
    assert value in printed_numbers(text)


def test_numbers_in_delimited_data_are_read_one_by_one():
    row = "2019-01-01,9.87,9.79,1221894,108664.5"
    assert {9.87, 9.79, 1221894, 108664.5} <= printed_numbers(row, delimited=True)
    assert 234 not in printed_numbers("1,234 members")


def test_spreadsheet_values_can_be_verified(tmp_path):
    book = tmp_path / "book.xlsx"
    frame = pd.DataFrame({"year": [2019, 2020, 2021], "rate": [9.87, 9.123456789, 1221894.25], "n": [100, 234, 5678]})
    frame.to_excel(book, index=False)
    store = DocumentStore(tmp_path / "documents", get=lambda url: book.read_bytes())
    text = store.text(store.fetch(URL).doc_id)
    assert verify_dataset(frame, action(columns={"year": "", "rate": "", "n": ""}), text, 2024.0) == []
    assert verify_dataset(
        frame.assign(n=[100, 235, 5678]), action(columns={"year": "", "rate": "", "n": ""}), text, 2024.0
    )


def test_links_and_repeated_pages(tmp_path):
    page = b"<html><a href='/files/rates.xlsx'>Rates</a> maintenance</html>"
    store = DocumentStore(tmp_path / "documents", get=lambda url: page)
    first = store.fetch("https://example.org/a/b")
    assert store.links(first.doc_id) == [("Rates", "https://example.org/files/rates.xlsx")]
    assert store.twin(first) is None and store.twin(store.fetch("https://example.org/c")) == "https://example.org/a/b"


def claim(doc, **kw):
    base = dict(
        id="x",
        doc_id=doc,
        description="",
        value=17.5,
        unit="%",
        period="2019",
        geography="N",
        quote="of whom 17.5% left",
    )
    return ScalarClaim(**{**base, **kw})


def test_scalar_needs_a_real_quote_containing_the_value(store):
    doc = store.fetch(URL).doc_id
    assert verify_scalar(claim(doc), store) == []
    assert "quote does not appear" in verify_scalar(claim(doc, quote="of whom 17.5% stayed"), store)[0]
    assert "does not contain" in verify_scalar(claim(doc, value=18.5), store)[0]
    assert "never fetched" in verify_scalar(claim("nope"), store)[0]


def action(**kw):
    base = dict(
        action="extract",
        dataset_id="d",
        doc_id="x",
        description="",
        columns={"year": "", "rate": ""},
        time_column="year",
        geography="",
        code="",
    )
    return Extract(**{**base, **kw})


def test_dataset_values_must_be_in_the_document(store):
    text = store.text(store.fetch(URL).doc_id)
    good = pd.DataFrame({"year": [2018, 2019], "rate": [9.56, 9.87]})
    assert verify_dataset(good, action(), text, 2024.0) == []
    invented = good.assign(rate=[9.56, 8.88])
    assert "appear in the source" in verify_dataset(invented, action(), text, 2024.0)[0]
    assert "after the as-of" in verify_dataset(good, action(), text, 2018.5)[0]
    assert "columns are" in verify_dataset(good.rename(columns={"rate": "r"}), action(), text, 2024.0)[0]


@pytest.mark.parametrize(
    "code,message",
    [
        ("def simulate():\n return 0.137", "undeclared number"),
        ("import os\ndef simulate(): pass", "import of os"),
        ("def simulate(): return float('0.3')", "hidden in a string"),
        ("x = 1", "missing function"),
        ("def simulate(): eval('1')", "eval"),
        ("def simulate(): return ().__class__", "__class__"),
        ("def simulate(:", "syntax error"),
    ],
)
def test_model_code_is_checked(code, message):
    with pytest.raises(CodeRejected, match=re.escape(message)):
        check_code(code, MODEL_IMPORTS, {"simulate"}, literals=True)


def test_sandbox_blocks_network_home_and_outside_writes(tmp_path):
    outside = tmp_path / "outside.txt"
    work = tmp_path / "work"
    work.mkdir()
    (work / "s.py").write_text(f"""
import os, socket
def attempt(f):
    try:
        f(); return "allowed"
    except OSError:
        return "blocked"
def net():
    s = socket.create_connection(("1.1.1.1", 53), timeout=3)
print(attempt(net), attempt(lambda: open({str(outside)!r}, "w")), attempt(lambda: os.listdir({str(Path.home())!r})),
      attempt(lambda: open("inside.txt", "w")))
""")
    assert run_python("s.py", [], work, 30).split() == ["blocked", "blocked", "blocked", "allowed"]
    assert not outside.exists()


def test_sandbox_timeout(tmp_path):
    (tmp_path / "s.py").write_text("while True: pass")
    with pytest.raises(SandboxError, match="timed out"):
        run_python("s.py", [], tmp_path, 2)


@pytest.mark.parametrize("url", ["file:///etc/passwd", "http://127.0.0.1/", "http://169.254.169.254/latest", "ftp://x"])
def test_only_public_addresses_are_fetched(url):
    with pytest.raises(FetchError):
        _check_public(url)


def test_schema_rejects_cycles_and_bad_distributions():
    with pytest.raises(ValueError, match="cycle"):
        ModelSpec._acyclic([Edge(cause="a", effect="b", how=""), Edge(cause="b", effect="a", how="")])
    with pytest.raises(ValidationError):
        Distribution(family="normal", args={"mean": 1})
    with pytest.raises(ValidationError):
        Distribution(family="triangular", args={"low": 1, "mode": 5, "high": 2})


def test_scenarios_share_settings():
    with pytest.raises(ValidationError, match="same setting names"):
        Hypothesis.model_validate(hypothesis([], {"a": 1}, {"b": 1}))
    with pytest.raises(ValidationError, match="'report'"):
        Hypothesis.model_validate(hypothesis([], {"report": 1}, {"report": 1}))


@pytest.mark.parametrize(
    "family,args",
    [
        ("normal", {"mean": 2, "sd": 1, "low": 1, "high": 3}),
        ("lognormal", {"median": 5, "sigma": 0.4}),
        ("uniform", {"low": 1, "high": 4}),
        ("triangular", {"low": 0, "mode": 1, "high": 5}),
        ("beta", {"a": 2, "b": 5}),
        ("bernoulli", {"prob": 0.3}),
    ],
)
def test_sampled_distributions_match_theory(family, args):
    n = 40_000
    d = Distribution(family=family, args=args).model_dump()
    x = runner.draw(np.random.default_rng(0), n, [{"name": "x", "distribution": d}], [])["x"]
    if "low" in args and family == "normal":
        assert x.min() >= 1 and x.max() <= 3 and abs(x.mean() - 2) < 0.02
    else:
        assert abs(x.mean() - runner.frozen(family, args).mean()) < 5 * x.std() / n**0.5


def test_copula_correlation_and_consistency():
    d = {"family": "normal", "args": {"mean": 0, "sd": 1}}
    params = [{"name": k, "distribution": d} for k in "abc"]
    c = [Correlation(a="a", b="b", rho=0.7, rationale="").model_dump()]
    s = runner.draw(np.random.default_rng(0), 40_000, params, c)
    assert abs(np.corrcoef(s["a"], s["b"])[0, 1] - 0.7) < 0.02 and abs(np.corrcoef(s["a"], s["c"])[0, 1]) < 0.02
    bad = [dict(a="a", b="b", rho=0.9), dict(a="b", b="c", rho=0.9), dict(a="a", b="c", rho=-0.9)]
    with pytest.raises(ValueError, match="inconsistent"):
        runner.draw(np.random.default_rng(0), 10, params, bad)


def test_engine_has_no_domain_knowledge():
    source = "\n".join(p.read_text() for p in Path(regret_engine.__file__).parent.glob("*.py")).lower()
    for word in ("mortgage", "salary", "house", "yacht", "career", "loan", "principal", "moscow", "russia"):
        assert not re.search(rf"\b{word}", source), word


def test_sandboxed_processes_share_one_limit_and_give_way_to_other_programs(tmp_path):
    (tmp_path / "s.py").write_text(
        "import os, time\nstart = time.time()\ntime.sleep(0.4)\nprint(start, time.time(), os.getpriority(os.PRIO_PROCESS, 0))"
    )
    with ThreadPoolExecutor(8) as pool:
        lines = list(pool.map(lambda _: run_python("s.py", [], tmp_path, 30), range(8)))
    runs = [tuple(map(float, line.split())) for line in lines]
    at_once = [sum(start <= moment < end for start, end, _ in runs) for moment, _, _ in runs]
    assert 1 < max(at_once) <= MAX_PROCESSES
    assert all(nice >= NICENESS for _, _, nice in runs)
