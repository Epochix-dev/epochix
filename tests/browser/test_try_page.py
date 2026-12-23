"""The try-it page on epochix.dev, as deployed: the built ``site/try/``.

The page says a pasted log never leaves the browser. These tests make that
claim fail the build if it stops being true: every request the page makes is
recorded from the first byte, none may go anywhere but the site itself, and
none at all may follow the load — not when a demo is told, a log is pasted,
or a log tells nothing.

They drive the output of ``npm --prefix epochix-vscode run build:try`` then
``mkdocs build``, the steps docs.yml deploys, never a dev build. That the
page's bundle reads every corpus log as corpus_truth.json says is
epochix-vscode/web/tryParity.test.mjs; here a demo is checked end to end in a
real browser against the same truth.
"""

from __future__ import annotations

import functools
import json
import os
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from epochix import check_advice

if TYPE_CHECKING:
    from collections.abc import Iterator

    from playwright.sync_api import Browser, Page, Playwright

playwright_api = pytest.importorskip("playwright.sync_api")
sync_playwright = playwright_api.sync_playwright

_REPO = Path(__file__).parents[2]
_SITE = _REPO / "site"
_PAGE = _SITE / "try" / "index.html"
_TRUTH = json.loads((_REPO / "tests" / "fixtures" / "corpus_truth.json").read_text("utf-8"))

BROWSERS = ["chromium", "firefox", "webkit"]
_REQUIRE_ALL = os.environ.get("EPOCHIX_REQUIRE_ALL_BROWSERS") == "1"


class _Quiet(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        pass


@pytest.fixture(scope="module")
def site() -> Iterator[str]:
    """The built docs site, served as GitHub Pages serves it."""
    if not (_PAGE.is_file() and (_PAGE.parent / "try.js").is_file()):
        msg = (
            "site/try not built - run `npm --prefix epochix-vscode run build:try` "
            "then `mkdocs build`"
        )
        if _REQUIRE_ALL:
            pytest.fail(msg)
        pytest.skip(msg)
    handler = functools.partial(_Quiet, directory=str(_SITE))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        thread.join(timeout=15)


def _launch(pw: Playwright, browser_name: str) -> Browser:
    try:
        browser: Browser = getattr(pw, browser_name).launch()
        return browser
    except Exception as exc:  # noqa: BLE001 — engine unavailable, not an app bug
        if _REQUIRE_ALL:
            pytest.fail(f"{browser_name} failed to launch: {exc}")
        pytest.skip(f"{browser_name} unavailable on this host: {exc}")


class _Page:
    """A page on the try-it site with every request and error it makes recorded."""

    def __init__(self, page: Page, base: str) -> None:
        self.page = page
        self.base = base
        self.requests: list[str] = []
        self.errors: list[str] = []
        page.on("request", lambda req: self.requests.append(req.url))
        page.on("pageerror", lambda err: self.errors.append(str(err)))
        page.on(
            "console",
            lambda msg: self.errors.append(msg.text) if msg.type == "error" else None,
        )
        page.goto(f"{base}/try/", wait_until="networkidle")
        self.at_load = len(self.requests)

    def after_load(self) -> list[str]:
        return self.requests[self.at_load :]

    def tell(self, text: str) -> None:
        self.page.fill("#log", text)
        self.page.click("#tell")
        self.page.wait_for_selector("#result:not([hidden])", timeout=10000)


def _open(pw: Playwright, browser_name: str, base: str) -> tuple[Browser, _Page]:
    browser = _launch(pw, browser_name)
    return browser, _Page(browser.new_page(), base)


@pytest.mark.parametrize("browser_name", BROWSERS)
def test_a_demo_is_told_as_the_corpus_says_without_a_request(site: str, browser_name: str) -> None:
    want = _TRUTH["keras_image_classifier.log"]
    with sync_playwright() as pw:
        browser, tp = _open(pw, browser_name, site)
        try:
            claim = tp.page.inner_text("[data-testid=private]")
            tp.page.click("button[data-demo=keras]")
            tp.page.wait_for_selector("[data-testid=grade]", timeout=10000)
            grade = tp.page.inner_text("[data-testid=grade]")
            phase = tp.page.inner_text("[data-testid=phase]")
            story = tp.page.inner_text("[data-testid=story]")
            points = tp.page.locator(".curve-svg circle").count()
        finally:
            browser.close()

    # The recorder works: the page's own files were seen loading. Without this
    # a listener that recorded nothing would pass every "no request" check.
    assert any(u.endswith("/try/try.js") for u in tp.requests), tp.requests
    assert "never leaves your browser" in claim, claim
    assert grade == want["final_grade"]
    assert phase.lower() == want["final_phase"]
    assert story.strip(), "no story sentence"
    # One point per reading of the story metric; the Keras demo logs one per epoch.
    assert points == want["frames"], points
    assert not tp.errors, f"{browser_name}: errors on the page: {tp.errors}"
    assert not tp.after_load(), f"{browser_name}: requests after load: {tp.after_load()}"
    foreign = [u for u in tp.requests if not u.startswith((site, "data:"))]
    assert not foreign, f"{browser_name}: requests left the site: {foreign}"


@pytest.mark.parametrize("browser_name", BROWSERS)
def test_the_story_can_be_stepped_back_to_its_first_reading(site: str, browser_name: str) -> None:
    want = _TRUTH["keras_image_classifier.log"]
    with sync_playwright() as pw:
        browser, tp = _open(pw, browser_name, site)
        try:
            waiting_before = tp.page.is_visible("#waiting")
            tp.page.click("button[data-demo=keras]")
            tp.page.wait_for_selector("[data-testid=grade]", timeout=10000)
            waiting_after = tp.page.is_visible("#waiting")
            pressed = tp.page.get_attribute("button[data-demo=keras]", "aria-pressed")
            last = tp.page.inner_text("#result .metric")
            tp.page.focus("#step")
            tp.page.keyboard.press("Home")
            first = tp.page.inner_text("#result .metric")
            grade = tp.page.inner_text("[data-testid=grade]")
            now = tp.page.locator(".dot.now")
            marked = now.count(), now.locator("title").first.text_content()
            tp.page.fill("#log", "my own")
            released = tp.page.get_attribute("button[data-demo=keras]", "aria-pressed")
        finally:
            browser.close()

    assert waiting_before and not waiting_after
    assert (pressed, released) == ("true", "false")
    assert last == f"Val accuracy {want['last_value']:.1%} at epoch {want['frames']}"
    # 0.2933 is the log's first validation reading.
    assert first == "Val accuracy 29.3% at epoch 1"
    assert grade == "F"
    assert marked == (1, "epoch 1: 29.3%")
    assert not tp.errors, f"{browser_name}: errors on the page: {tp.errors}"
    assert not tp.after_load(), f"{browser_name}: requests after load: {tp.after_load()}"


@pytest.mark.parametrize("browser_name", BROWSERS)
def test_ctrl_enter_tells_the_log(site: str, browser_name: str) -> None:
    log = "\n".join(f"Epoch {i}/4 val_accuracy={0.5 + i / 10:.2f}" for i in range(1, 5))
    with sync_playwright() as pw:
        browser, tp = _open(pw, browser_name, site)
        try:
            tp.page.fill("#log", log)
            tp.page.press("#log", "Control+Enter")
            tp.page.wait_for_selector("[data-testid=grade]", timeout=10000)
            metric = tp.page.inner_text("#result .metric")
        finally:
            browser.close()
    assert metric == "Val accuracy 90.0% at epoch 4"


@pytest.mark.parametrize("browser_name", BROWSERS)
def test_an_unreadable_log_gets_check_s_explanation_not_a_story(
    site: str, browser_name: str
) -> None:
    garbage = (_REPO / "tests" / "fixtures" / "logs" / "garbage.log").read_text("utf-8")
    assert _TRUTH["garbage.log"]["frames"] == 0, "premise: garbage.log tells nothing"
    with sync_playwright() as pw:
        browser, tp = _open(pw, browser_name, site)
        try:
            tp.tell(garbage)
            nothing = tp.page.inner_text("[data-testid=nothing]")
            told_a_grade = tp.page.locator("[data-testid=grade]").count()
            tp.tell("")
            empty = tp.page.inner_text("[data-testid=nothing]")
        finally:
            browser.close()

    assert told_a_grade == 0, "an unreadable log was given a grade"
    for line in check_advice.NOTHING_RECOGNISED:
        assert line in nothing, nothing
    assert check_advice.EXAMPLE in nothing, nothing
    assert empty.strip() == check_advice.EMPTY_FILE
    assert not tp.errors, f"{browser_name}: errors on the page: {tp.errors}"
    assert not tp.after_load(), f"{browser_name}: requests after load: {tp.after_load()}"


@pytest.mark.parametrize("browser_name", BROWSERS)
def test_metrics_that_are_not_a_score_are_named(site: str, browser_name: str) -> None:
    """A log of only a learning rate: read, but nothing in it can carry a story."""
    log = "\n".join(f"epoch={i} lr={0.1 / (i + 1):.4f}" for i in range(6))
    with sync_playwright() as pw:
        browser, tp = _open(pw, browser_name, site)
        try:
            tp.tell(log)
            nothing = tp.page.inner_text("[data-testid=nothing]")
        finally:
            browser.close()

    assert "Nothing in this log can carry a story: lr is not a score." in nothing, nothing
    assert not tp.after_load(), f"{browser_name}: requests after load: {tp.after_load()}"
