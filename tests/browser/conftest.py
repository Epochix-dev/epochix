"""What the dashboard's code runs in a real browser, measured when CI asks.

The frontend's unit tests run under Vitest in jsdom, which has no canvas and
never loads `main.js`, the dashboard's entry point: both read 0-1% there,
though every browser test here runs them. With `EPOCHIX_BROWSER_COVERAGE`
set to a folder, every Chromium page a test opens records V8's own precise
coverage (the Chrome DevTools Protocol's `Profiler`; Playwright for Python
has no coverage API), and the pages' scripts are written to that folder in
the layout `NODE_V8_COVERAGE` uses, their URLs pointed at the built files
the server served. `scripts/browser_coverage.mjs` merges the pages and maps
them to frontend/src through the build's source maps, and
`scripts/coverage_summary.py` adds that to Vitest's figure.

Firefox and WebKit run the same code and have no such profiler; Chromium's
figure is the browsers'. Unset, nothing here changes a test.
"""

from __future__ import annotations

import itertools
import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pytest

ENV = "EPOCHIX_BROWSER_COVERAGE"
ROOT = Path(__file__).resolve().parents[2]
# Where the server serves the dashboard's assets from (server/app.py), and
# where Vite built them. The source maps name their sources relative to the
# build (`../../src/main.js`), so a file is pointed at its build when the
# same hashed name is there: Vite's hash is of the content.
SERVED = ROOT / "src" / "epochix" / "_frontend" / "dist"
BUILT = ROOT / "frontend" / "dist"

_written = itertools.count()


def _local_file(url: str) -> Path | None:
    """The built file a served asset URL came from, or None for anything else."""
    path = urlsplit(url).path
    if not path.startswith("/assets/") or not path.endswith(".js"):
        return None
    for dist in (BUILT, SERVED):
        local = dist / path.lstrip("/")
        if local.is_file():
            return local
    return None


def _write(out: Path, scripts: list[dict[str, Any]]) -> None:
    kept = []
    for script in scripts:
        local = _local_file(script.get("url", ""))
        if local is not None:
            kept.append({**script, "url": local.as_uri()})
    if kept:
        out.mkdir(parents=True, exist_ok=True)
        name = f"coverage-{os.getpid()}-{next(_written)}.json"
        test = os.environ.get("PYTEST_CURRENT_TEST", "")
        (out / name).write_text(json.dumps({"result": kept, "test": test}), encoding="utf-8")


@pytest.fixture(autouse=True)
def _measure_chromium(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    where = os.environ.get(ENV)
    if not where:
        yield
        return
    from playwright.sync_api._generated import Browser, BrowserContext, Locator, Page

    out = Path(where)
    watched: dict[int, tuple[Page, Any]] = {}

    def _watch(page: Page) -> Page:
        if page.context.browser is None or page.context.browser.browser_type.name != "chromium":
            return page
        session = page.context.new_cdp_session(page)
        # A bundle the browser has loaded before runs from Chromium's code
        # cache, compiled without block counters: V8 then reports only that
        # a function was called, and every line of it reads as run. With the
        # HTTP cache off and the debugger attached (as Puppeteer's and
        # Playwright for Node's coverage do), each page compiles the bundle
        # afresh, counted. scripts/browser_coverage.mjs reads a function that
        # still was not as not run on that page, and says so.
        session.send("Network.enable")
        session.send("Network.setCacheDisabled", {"cacheDisabled": True})
        session.send("Debugger.enable")
        session.send("Debugger.setSkipAllPauses", {"skip": True})
        session.send("Profiler.enable")
        session.send("Profiler.startPreciseCoverage", {"callCount": True, "detailed": True})
        watched[id(page)] = (page, session)

        return page

    def _take(page: Page, *, forget: bool) -> None:
        entry = watched.pop(id(page), None) if forget else watched.get(id(page))
        if entry is None or page.is_closed():
            return
        # Taking resets V8's counters, so each reading is of what ran since
        # the last: one file per document, added up by the merge.
        taken = entry[1].send("Profiler.takePreciseCoverage")
        _write(out, taken.get("result", []))

    def _collect(pages: list[Page]) -> None:
        for page in pages:
            _take(page, forget=True)

    browser_new_page = Browser.new_page
    context_new_page = BrowserContext.new_page
    browser_close = Browser.close
    context_close = BrowserContext.close
    page_close = Page.close
    page_goto = Page.goto
    page_reload = Page.reload
    page_click = Page.click
    locator_click = Locator.click

    def b_new_page(self: Browser, *a: object, **k: object) -> Page:
        return _watch(browser_new_page(self, *a, **k))

    def c_new_page(self: BrowserContext, *a: object, **k: object) -> Page:
        return _watch(context_new_page(self, *a, **k))

    def b_close(self: Browser, *a: object, **k: object) -> None:
        _collect([p for c in self.contexts for p in c.pages])
        browser_close(self, *a, **k)

    def c_close(self: BrowserContext, *a: object, **k: object) -> None:
        _collect(list(self.pages))
        context_close(self, *a, **k)

    def p_close(self: Page, *a: object, **k: object) -> None:
        _collect([self])
        page_close(self, *a, **k)

    # A document's scripts go with it: the export test downloads from a run's
    # page and then goes to /compare in the same tab, and what the run's page
    # ran (the export menu, the download) was lost, read as never run. So
    # what a document ran is taken before the tab leaves it.
    def p_goto(self: Page, *a: object, **k: object) -> object:
        _take(self, forget=False)
        return page_goto(self, *a, **k)

    def p_reload(self: Page, *a: object, **k: object) -> object:
        _take(self, forget=False)
        return page_reload(self, *a, **k)

    # A page also leaves by itself: the run list's Compare button sets
    # location.href. Taken before every click, what the document ran up to
    # the click is kept; only the handler of a click that navigates is lost.
    def p_click(self: Page, *a: object, **k: object) -> None:
        _take(self, forget=False)
        page_click(self, *a, **k)

    def l_click(self: Locator, *a: object, **k: object) -> None:
        _take(self.page, forget=False)
        locator_click(self, *a, **k)

    monkeypatch.setattr(Browser, "new_page", b_new_page)
    monkeypatch.setattr(BrowserContext, "new_page", c_new_page)
    monkeypatch.setattr(Browser, "close", b_close)
    monkeypatch.setattr(BrowserContext, "close", c_close)
    monkeypatch.setattr(Page, "close", p_close)
    monkeypatch.setattr(Page, "goto", p_goto)
    monkeypatch.setattr(Page, "reload", p_reload)
    monkeypatch.setattr(Page, "click", p_click)
    monkeypatch.setattr(Locator, "click", l_click)
    yield
    # A page a test left open is measured when the test ends.
    _collect([page for page, _ in list(watched.values())])
