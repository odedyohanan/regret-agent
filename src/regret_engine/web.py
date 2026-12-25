"""Search and document retrieval. Every document is saved with its hash; agents see only previews and matches."""

from __future__ import annotations

import hashlib
import html
import ipaddress
import json
import os
import re
import socket
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urljoin, urlparse

import httpx

from .sandbox import SandboxError, run_python
from .schemas import Source

USER_AGENT = "Mozilla/5.0 (compatible; regret-engine/0.1)"
MAX_BYTES = 20_000_000

# Runs in the sandbox: downloaded files are untrusted input to complex parsers.
CONVERTER = """
import json, sys
raw, out = sys.argv[1], sys.argv[2]
head = open(raw, "rb").read(2048)
title = ""
if head.startswith(b"%PDF"):
    import pypdf
    text = "\\n".join(f"[page {i + 1}]\\n{p.extract_text() or ''}" for i, p in enumerate(pypdf.PdfReader(raw).pages[:200]))
elif head.startswith(b"PK"):
    import pandas as pd
    sheets = pd.read_excel(raw, sheet_name=None, header=None)
    title = "Sheets: " + ", ".join(sheets)
    text = "\\n".join(f"[sheet {k!r}]\\n" + v.to_csv(index=False, header=False, sep="|") for k, v in sheets.items())
elif b"<html" in head.lower() or b"<!doctype html" in head.lower():
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(open(raw, "rb").read(), "lxml")
    links = [(" ".join(a.get_text(" ").split())[:120], a["href"]) for a in soup.find_all("a", href=True)]
    open("links.json", "w").write(json.dumps(links))
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer"]):
        tag.decompose()
    for row in soup.find_all("tr"):
        cells = [c.get_text(" ", strip=True) for c in row.find_all(["td", "th"])]
        row.replace_with("\\n" + " | ".join(cells) + "\\n")
    text = soup.get_text("\\n")
else:
    data = open(raw, "rb").read()
    for enc in ("utf-8", "windows-1251", "latin-1"):
        try:
            text = data.decode(enc)
            break
        except UnicodeDecodeError:
            pass
lines = [" ".join(line.split()) for line in text.splitlines()]
open(out, "w", encoding="utf-8").write(title[:200] + "\\n" + "\\n".join(line for line in lines if line))
"""


class FetchError(Exception):
    pass


def _check_public(url: str) -> None:
    parts = urlparse(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise FetchError("only http and https URLs can be fetched")
    try:
        addresses = {info[4][0] for info in socket.getaddrinfo(parts.hostname, None)}
    except (socket.gaierror, UnicodeError):
        raise FetchError(f"cannot resolve {parts.hostname}") from None
    if any(not ipaddress.ip_address(a.split("%")[0]).is_global for a in addresses):
        raise FetchError("address is not public")


def http_get(url: str) -> bytes:
    for _ in range(6):
        _check_public(url)
        try:
            with httpx.stream("GET", url, headers={"User-Agent": USER_AGENT}, timeout=30) as response:
                if response.is_redirect:
                    url = urljoin(url, response.headers["location"])
                    continue
                if response.status_code != 200:
                    raise FetchError(f"HTTP {response.status_code}")
                body = bytearray()
                for chunk in response.iter_bytes():
                    body += chunk
                    if len(body) > MAX_BYTES:
                        raise FetchError("document is larger than 20 MB")
                return bytes(body)
        except (httpx.HTTPError, httpx.InvalidURL) as exc:
            raise FetchError(f"{type(exc).__name__}: {exc}") from None
    raise FetchError("too many redirects")


_wikipedia = threading.Lock()


def _search_wikipedia(query: str, language: str) -> list[dict[str, str]]:
    params = {"action": "query", "list": "search", "srsearch": query, "format": "json", "srlimit": 6}
    for wait in (1, 5, 15, None):
        with _wikipedia:  # one request at a time, as Wikipedia asks of automated clients
            time.sleep(0.3)
            try:
                body = json.loads(
                    http_get(str(httpx.URL(f"https://{language}.wikipedia.org/w/api.php", params=params)))
                )
                break
            except FetchError as exc:
                if "429" not in str(exc) or wait is None:
                    raise
        time.sleep(wait)
    if "query" not in body:
        raise FetchError(body.get("error", {}).get("info", "unexpected reply")[:200])
    base = f"https://{language}.wikipedia.org/wiki/"
    return [
        {"title": h["title"], "url": base + h["title"].replace(" ", "_"),
         "snippet": html.unescape(re.sub(r"<[^>]+>", "", h["snippet"]))[:300]}
        for h in body["query"]["search"]
    ]  # fmt: skip


def _search_crossref(query: str, language: str) -> list[dict[str, str]]:
    params = {"query": query, "rows": 4, "select": "title,URL,published,container-title"}
    body = json.loads(http_get(str(httpx.URL("https://api.crossref.org/works", params=params))))
    return [
        {"title": (w.get("title") or ["untitled"])[0][:200], "url": w["URL"],
         "snippet": f"paper; {(w.get('container-title') or [''])[0]} "
                    f"{(w.get('published', {}).get('date-parts') or [['']])[0][0]}"}
        for w in body["message"]["items"]
    ]  # fmt: skip


def _search_brave(query: str, language: str) -> list[dict[str, str]]:
    response = httpx.get(
        "https://api.search.brave.com/res/v1/web/search",
        params={"q": query, "count": 8},
        headers={"X-Subscription-Token": os.environ["BRAVE_API_KEY"], "Accept": "application/json"},
        timeout=30,
    )
    if response.status_code != 200:
        raise FetchError(f"HTTP {response.status_code}")
    return [
        {
            "title": r["title"],
            "url": r["url"],
            "snippet": html.unescape(re.sub(r"<[^>]+>", "", r.get("description", "")))[:300],
        }
        for r in response.json().get("web", {}).get("results", [])
    ]


def web_search(query: str, language: str = "en") -> list[dict[str, str]]:
    """General web search needs BRAVE_API_KEY. Without it, only Wikipedia and Crossref are searched."""
    engines = [_search_wikipedia, _search_crossref]
    if os.environ.get("BRAVE_API_KEY"):
        engines.insert(0, _search_brave)
    results, failures = [], []
    for engine in engines:
        try:
            results += engine(query, language)
        except (FetchError, httpx.HTTPError, ValueError, KeyError, IndexError) as exc:
            failures.append(f"{engine.__name__.removeprefix('_search_')}: {exc}")
    if not results and failures:
        raise FetchError("; ".join(failures))
    return results


class DocumentStore:
    def __init__(
        self,
        folder: Path,
        get: Callable[[str], bytes] = http_get,
        search: Callable[[str, str], list[dict[str, str]]] = web_search,
        origin: str = "real",
        unsafe: bool = False,
    ):
        self.folder, self.get, self.search, self.origin, self.unsafe = folder, get, search, origin, unsafe
        self.sources: dict[str, Source] = {}
        self._lock = threading.Lock()
        folder.mkdir(parents=True, exist_ok=True)
        for meta in folder.glob("*/source.json"):
            if not (meta.parent / "text.txt").exists():
                continue  # copied text is not kept in git; the source is downloaded again if needed
            source = Source.model_validate_json(meta.read_text())
            self.sources[source.doc_id] = source

    def fetch(self, url: str) -> Source:
        doc_id = "d" + hashlib.sha256(url.encode()).hexdigest()[:8]
        if doc_id in self.sources:
            return self.sources[doc_id]
        body = self.get(url)
        home = self.folder / doc_id
        home.mkdir(exist_ok=True)
        (home / "raw").write_bytes(body)
        (home / "convert.py").write_text(CONVERTER)
        try:
            run_python("convert.py", ["raw", "text.txt"], home, timeout=90, unsafe=self.unsafe)
        except SandboxError as exc:
            raise FetchError(f"could not read the document: {str(exc).strip().splitlines()[-1][:200]}") from None
        title, _, text = (home / "text.txt").read_text().partition("\n")
        (home / "text.txt").write_text(text)
        source = Source(
            doc_id=doc_id, url=url, title=title or url, retrieved_at=datetime.now(UTC).isoformat(timespec="seconds"),
            sha256=hashlib.sha256(body).hexdigest(), path=str(home.relative_to(self.folder.parent) / "raw"),
        )  # fmt: skip
        (home / "source.json").write_text(source.model_dump_json(indent=1))
        with self._lock:
            self.sources[doc_id] = source
        return source

    def links(self, doc_id: str) -> list[tuple[str, str]]:
        path = self.folder / doc_id / "links.json"
        base = self.sources[doc_id].url
        return [(t, urljoin(base, h)) for t, h in json.loads(path.read_text())] if path.exists() else []

    def twin(self, source: Source) -> str | None:
        """Another address that returned the same text, usually an error or maintenance page."""
        text = self.text(source.doc_id)
        others = [s for s in list(self.sources.values()) if s.doc_id != source.doc_id]
        return next((s.url for s in others if self.text(s.doc_id) == text), None)

    def text(self, doc_id: str) -> str:
        return (self.folder / doc_id / "text.txt").read_text()

    def extractable(self, doc_id: str) -> Path:
        """File handed to extraction code: the original, or its text for PDFs."""
        raw = self.folder / doc_id / "raw"
        with raw.open("rb") as handle:
            return self.folder / doc_id / "text.txt" if handle.read(4) == b"%PDF" else raw
