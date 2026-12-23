"""epochix.dev as built: the landing page's replay, and the theme around it.

The replay's steps are held to the corpus by tests/unit/test_docs_site.py.
Here the built page is driven: it plays, it scrubs, it survives the theme's
instant navigation, it holds still while it plays, and it asks no font host
for anything.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from tests.browser.test_try_page import _REPO, _SITE, BROWSERS, _launch, site, sync_playwright

if TYPE_CHECKING:
    from playwright.sync_api import Page, Route

__all__ = ["site"]  # the fixture, shared with the try-it page's tests

_WANT = json.loads((_REPO / "tests" / "fixtures" / "corpus_truth.json").read_text("utf-8"))[
    "keras_image_classifier.log"
]
_LAST = _WANT["frames"]


def _shown(page: Page) -> tuple[str, str, int]:
    """Grade, epoch, and how many epochs of the log are on screen."""
    return (
        page.inner_text("[data-replay] [data-out=grade]"),
        page.inner_text("[data-replay] [data-out=epoch]"),
        page.locator("[data-replay] li:visible").count(),
    )


@pytest.mark.parametrize("browser_name", BROWSERS)
def test_the_replay_plays_scrubs_and_survives_navigation(site: str, browser_name: str) -> None:  # noqa: F811
    errors: list[str] = []
    requests: list[str] = []
    with sync_playwright() as pw:
        browser = _launch(pw, browser_name)
        try:
            page = browser.new_page(viewport={"width": 1300, "height": 900})
            page.on("pageerror", lambda err: errors.append(str(err)))
            page.on("request", lambda req: requests.append(req.url))
            # The theme navigates instantly only to addresses in the sitemap,
            # which names epochix.dev; here the site is at another address.
            sitemap = (_SITE / "sitemap.xml").read_text("utf-8")
            local = sitemap.replace("https://epochix.dev", site)
            assert local != sitemap, "premise: the sitemap names the live site"
            page.route(
                "**/sitemap.xml",
                lambda route: route.fulfill(body=local, content_type="application/xml"),
            )
            with page.expect_response("**/sitemap.xml"):
                page.goto(f"{site}/")
            page.wait_for_function(
                "Number(document.querySelector('[data-replay] [data-out=epoch]').textContent) >= 3"
            )
            page.click("[data-play]")
            paused = _shown(page)
            page.wait_for_timeout(1000)
            still = _shown(page)

            page.focus("#ex-epoch")
            page.keyboard.press("End")
            end = _shown(page)
            page.keyboard.press("Home")
            start = _shown(page)

            # Instant navigation: the content is swapped, not the page.
            page.evaluate("window.samePage = true")
            page.click(".md-tabs__link:has-text('Get started')")
            page.wait_for_selector("h1:has-text('Get started')")
            page.click(".md-tabs__link:has-text('Home')")
            page.wait_for_selector("[data-controls]:not([hidden])")
            same = page.evaluate("window.samePage === true")
            page.focus("#ex-epoch")
            page.keyboard.press("End")
            back = _shown(page)
        finally:
            browser.close()

    assert paused == still, "the replay moved after Pause"
    assert int(paused[1]) == paused[2] < _LAST
    assert end == (_WANT["final_grade"], str(_LAST), _LAST)
    assert start == ("F", "1", 1)
    assert same, "premise: the theme navigated without reloading"
    assert back == end
    assert not errors, f"{browser_name}: {errors}"
    # The recorder works, and no font host is among what it saw.
    assert any(u.endswith("dm-sans-latin-opsz-normal.woff2") for u in requests), requests
    assert not [u for u in requests if "googleapis" in u or "gstatic" in u]


@pytest.mark.parametrize(("width", "height"), [(1300, 900), (768, 1024), (390, 844), (320, 640)])
def test_the_page_fits_and_holds_still_at_every_step(
    site: str,  # noqa: F811
    width: int,
    height: int,
) -> None:
    with sync_playwright() as pw:
        browser = _launch(pw, "chromium")
        try:
            context = browser.new_context(
                viewport={"width": width, "height": height}, reduced_motion="reduce"
            )
            page = context.new_page()
            page.goto(f"{site}/")
            page.wait_for_selector("[data-controls]:not([hidden])")
            # Less motion asked for: the finished run, not a playback.
            assert _shown(page)[1] == str(_LAST)
            page.evaluate("document.fonts.ready")
            overflow = page.evaluate(
                "document.documentElement.scrollWidth - document.documentElement.clientWidth"
            )
            heights = page.evaluate(
                """() => {
                  const range = document.querySelector('#ex-epoch');
                  return Array.from({length: Number(range.max)}, (_, i) => {
                    range.value = String(i + 1);
                    range.dispatchEvent(new Event('input'));
                    const box = document.querySelector('[data-replay]').getBoundingClientRect();
                    return Math.round(box.height);
                  });
                }"""
            )
        finally:
            browser.close()
    assert overflow <= 0, f"the page scrolls sideways by {overflow}px at {width}px"
    assert len(heights) == _LAST
    assert len(set(heights)) == 1, f"the panel changes height while it plays: {heights}"


def test_the_newest_line_stays_in_view_when_the_fonts_arrive_late(site: str) -> None:  # noqa: F811
    with sync_playwright() as pw:
        browser = _launch(pw, "chromium")
        try:
            context = browser.new_context(
                viewport={"width": 1440, "height": 900}, reduced_motion="reduce"
            )
            page = context.new_page()
            held: list[Route] = []
            page.route("**/*.woff2", held.append)
            page.goto(f"{site}/", wait_until="domcontentloaded")
            page.wait_for_selector("[data-controls]:not([hidden])")
            page.wait_for_timeout(300)
            assert held, "premise: the page was drawn before its fonts"
            for route in held:
                route.continue_()
            page.unroute("**/*.woff2")
            page.evaluate("document.fonts.ready.then(() => new Promise(requestAnimationFrame))")
            hidden = page.evaluate(
                """() => {
                  const log = document.querySelector('[data-log]');
                  return log.scrollHeight - log.clientHeight - log.scrollTop;
                }"""
            )
        finally:
            browser.close()
    assert hidden <= 1, f"{hidden}px of the newest log line is out of view"


@pytest.mark.parametrize("browser_name", BROWSERS)
def test_get_started_shows_the_steps_for_the_place_picked(site: str, browser_name: str) -> None:  # noqa: F811
    first = {
        "VS Code": "code --install-extension epochix.epochix",
        "Terminal": "pip install epochix",
        "Jupyter and Colab": "%pip install epochix",
    }
    shown: dict[str, list[str]] = {}
    with sync_playwright() as pw:
        browser = _launch(pw, browser_name)
        try:
            page = browser.new_page(viewport={"width": 1300, "height": 900})
            page.goto(f"{site}/quickstart/")
            for place in first:
                page.click(f".tabbed-labels label:has-text('{place}')")
                page.wait_for_timeout(100)
                shown[place] = [
                    text.strip()
                    for text in page.locator(".ex-steps pre code:visible").all_inner_texts()
                ]
            step = page.locator(".ex-steps li:visible").first
            text = step.locator("p").last.bounding_box()
            code = step.locator(".highlight").bounding_box()
            sideways = {}
            for width in (1024, 768, 390, 320):
                page.set_viewport_size({"width": width, "height": 800})
                sideways[width] = page.evaluate(
                    "document.documentElement.scrollWidth - document.documentElement.clientWidth"
                )
        finally:
            browser.close()
    assert {place: codes[0] for place, codes in shown.items()} == first
    assert text and code
    assert code["x"] >= text["x"] + text["width"], "the code sits beside its step"
    assert all(px <= 0 for px in sideways.values()), sideways


def test_a_section_links_to_itself_and_the_page_title_does_not(site: str) -> None:  # noqa: F811
    with sync_playwright() as pw:
        browser = _launch(pw, "chromium")
        try:
            page = browser.new_page(viewport={"width": 1300, "height": 900})
            marks = {}
            for path in ("quickstart", "cli", "api"):
                page.goto(f"{site}/{path}/")
                marks[path] = set(page.locator(".headerlink").all_text_contents())
            page.goto(f"{site}/quickstart/")
            on_title = page.locator("h1 .headerlink").is_visible()
            page.hover("#what-youll-see")
            page.click("#what-youll-see .headerlink")
            address = page.evaluate("location.hash")
        finally:
            browser.close()
    assert marks == {"quickstart": {"#"}, "cli": {"#"}, "api": {"#"}}
    assert not on_title
    assert address == "#what-youll-see"


@pytest.mark.parametrize("width", [1440, 390])
def test_the_try_page_s_header_is_the_site_s(site: str, width: int) -> None:  # noqa: F811
    with sync_playwright() as pw:
        browser = _launch(pw, "chromium")
        try:
            page = browser.new_page(viewport={"width": width, "height": 900})
            page.goto(f"{site}/quickstart/")
            docs = page.locator(".md-tabs__link").evaluate_all(
                "links => links.map(a => [a.textContent.trim(), new URL(a.href).pathname])"
            )
            page.goto(f"{site}/try/")
            here = page.locator(".tabs a").evaluate_all(
                "links => links.map(a => [a.textContent.trim(), new URL(a.href).pathname])"
            )
            page.evaluate("document.fonts.ready.then(() => {})")
            own = page.locator(".tabs [aria-current]").bounding_box()
            strip = page.locator(".tabs").bounding_box()
        finally:
            browser.close()
    assert len(docs) == 5, docs
    assert here == docs
    assert own and strip
    hidden = own["x"] + own["width"] - (strip["x"] + strip["width"])
    assert hidden <= 1, f"{hidden}px of this page's own tab is out of view"


def test_every_page_ends_with_the_same_links_and_ours_open(site: str) -> None:  # noqa: F811
    links = "links => links.map(a => [a.textContent.trim(), new URL(a.href).href])"
    with sync_playwright() as pw:
        browser = _launch(pw, "chromium")
        try:
            page = browser.new_page()
            page.goto(f"{site}/cli/")
            docs = page.locator(".ex-foot a").evaluate_all(links)
            page.goto(f"{site}/try/")
            here = page.locator(".foot a").evaluate_all(links)
            ours = [url for _, url in docs if url.startswith(site)]
            answers = {url: page.request.get(url).status for url in ours}
        finally:
            browser.close()
    assert [name for name, _ in docs] == [name for name, _ in here]
    assert {u.removesuffix("index.html") for _, u in docs} == {u for _, u in here}
    assert len(ours) == 6, ours
    assert set(answers.values()) == {200}, answers


@pytest.mark.parametrize("scheme", ["light", "dark"])
def test_each_feature_shows_its_panel_in_the_theme_in_use(site: str, scheme: str) -> None:  # noqa: F811
    with sync_playwright() as pw:
        browser = _launch(pw, "chromium")
        try:
            page = browser.new_context(color_scheme=scheme).new_page()
            page.goto(f"{site}/")
            shown = []
            for picture in page.locator(".ex-bento img").all():
                if not picture.is_visible():
                    continue
                picture.scroll_into_view_if_needed()
                picture.evaluate("img => img.decode()")
                shown.append(picture.get_attribute("src"))
        finally:
            browser.close()
    assert len(shown) == 5, shown
    assert all(f"-{scheme}.webp" in str(src) for src in shown), shown


@pytest.mark.parametrize("width", [1220, 1440, 1920])
def test_the_header_is_one_row_and_nothing_in_it_overlaps(site: str, width: int) -> None:  # noqa: F811
    with sync_playwright() as pw:
        browser = _launch(pw, "chromium")
        try:
            page = browser.new_page(viewport={"width": width, "height": 900})
            page.goto(f"{site}/cli/")
            page.evaluate("document.fonts.ready.then(() => {})")
            page.evaluate("scrollTo(0, 900)")
            page.wait_for_timeout(500)
            boxes = [
                page.locator(f".md-header {part}").first.bounding_box()
                for part in (
                    ".md-logo",
                    ".md-header__topic .md-ellipsis",
                    ".md-tabs__list",
                    ".md-header__option",
                    ".md-search__form",
                    ".md-source",
                )
            ]
            page.click(".md-tabs__link:text('Get started')")
            page.wait_for_url("**/quickstart/")
        finally:
            browser.close()
    assert all(boxes)
    ends = [(b["x"], b["x"] + b["width"], b["y"] + b["height"] / 2) for b in boxes if b]
    for left, right in zip(ends, ends[1:], strict=False):
        assert left[1] <= right[0] + 1, ends
    middles = [middle for _, _, middle in ends]
    assert max(middles) - min(middles) <= 4, ends


def test_a_theme_chosen_on_the_try_page_holds_in_the_docs(site: str) -> None:  # noqa: F811
    with sync_playwright() as pw:
        browser = _launch(pw, "chromium")
        try:
            context = browser.new_context(color_scheme="light")
            page = context.new_page()
            page.goto(f"{site}/try/")
            page.click("button[aria-label='Switch to dark mode']")
            here = page.evaluate("document.documentElement.dataset.theme")
            page.goto(f"{site}/quickstart/")
            docs = page.evaluate("document.body.dataset.mdColorScheme")
            page.click("label[title='Switch to light mode']")
            page.goto(f"{site}/try/")
            back = page.evaluate("document.documentElement.dataset.theme")
        finally:
            browser.close()
    assert (here, docs, back) == ("dark", "slate", "light")


def test_the_try_page_follows_the_site_s_theme(site: str) -> None:  # noqa: F811
    with sync_playwright() as pw:
        browser = _launch(pw, "chromium")
        try:
            context = browser.new_context(
                color_scheme="light", viewport={"width": 1300, "height": 900}
            )
            page = context.new_page()
            page.goto(f"{site}/try/")
            by_default = page.evaluate("document.documentElement.dataset.theme ?? null")
            page.goto(f"{site}/")
            page.click("label[title='Switch to dark mode']")
            page.goto(f"{site}/try/")
            chosen = page.evaluate("document.documentElement.dataset.theme ?? null")
        finally:
            browser.close()
    assert by_default is None
    assert chosen == "dark"
