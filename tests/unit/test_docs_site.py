"""epochix.dev's landing page shows a run Epochix told, not one written for it.

``scripts/docs_hooks.py`` runs the recorded Keras demo while MkDocs builds and
``overrides/home.html`` prints what it returns. These hold the hook to the
corpus and to the log, and the page's own files to each other. The built page
is driven in a real browser by tests/browser/test_docs_site.py.
"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from types import ModuleType

ROOT = Path(__file__).parents[2]
TRUTH = json.loads((ROOT / "tests" / "fixtures" / "corpus_truth.json").read_text("utf-8"))
SITE_CSS = (ROOT / "docs" / "_assets" / "site.css").read_text("utf-8")
TRY_CSS = (ROOT / "docs" / "try" / "try.css").read_text("utf-8")


@pytest.fixture(scope="module")
def hooks() -> ModuleType:
    spec = importlib.util.spec_from_file_location("docs_hooks", ROOT / "scripts" / "docs_hooks.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def replay(hooks: ModuleType) -> dict[str, Any]:
    told: dict[str, Any] = hooks.replay()
    return told


def test_the_replay_ends_as_the_corpus_says(replay: dict[str, Any]) -> None:
    want = TRUTH["keras_image_classifier.log"]
    last = replay["last"]
    assert len(replay["steps"]) == want["frames"]
    assert last["grade"] == want["final_grade"]
    assert last["phase"].lower() == want["final_phase"]
    assert last["value"] == f"{want['last_value']:.1%}"


def test_every_line_shown_is_in_the_log_and_carries_its_step_s_value(
    hooks: ModuleType, replay: dict[str, Any]
) -> None:
    plain = re.sub(r"\x1b\[[0-9;]*m", "", hooks.LOG.read_text(encoding="utf-8"))
    for step in replay["steps"]:
        line = step["before"] + step["reading"] + step["after"]
        assert line in plain, line
        assert step["header"] == f"Epoch {step['epoch']}/{len(replay['steps'])}"
        value = float(step["reading"].split(": ")[1])
        assert step["value"] == f"{value:.1%}"
        assert step["value"] in step["story"]


def test_a_readers_own_thresholds_do_not_grade_the_public_page(
    hooks: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".epochix.yaml").write_text(
        "version: 1\ngrade_thresholds:\n  classification:\n    A: 0.999\n    F: 0.0\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("EPOCHIX_GRADE_CONFIG", "")
    hooks.replay.cache_clear()
    want = TRUTH["keras_image_classifier.log"]["final_grade"]
    assert hooks.replay()["last"]["grade"] == want


def test_a_log_that_tells_nothing_fails_the_build(
    hooks: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(hooks, "LOG", ROOT / "tests" / "fixtures" / "logs" / "garbage.log")
    hooks.replay.cache_clear()
    with pytest.raises(RuntimeError, match=r"garbage\.log: 0 frames told"):
        hooks.replay()
    hooks.replay.cache_clear()


def _colours(css: str, selector: str, prefix: str) -> dict[str, str]:
    start = css.index(selector + " {")
    block = css[start : css.index("}", start)]
    found = re.findall(rf"--{prefix}([a-z-]+):\s*(#[0-9a-f]{{6}});", block)
    return dict(found)


@pytest.mark.parametrize(
    ("site", "page"),
    [
        ('[data-md-color-scheme="default"]', ":root"),
        ('[data-md-color-scheme="slate"]', ':root[data-theme="dark"]'),
        ('[data-md-color-scheme="slate"]', ":root:not([data-theme])"),
    ],
)
def test_the_try_page_wears_the_site_s_colours(site: str, page: str) -> None:
    """The page's security policy keeps it off the theme, so it repeats them."""
    want = _colours(SITE_CSS, site, "ex-")
    got = _colours(TRY_CSS, page, "")
    assert len(want) > 10, want
    assert {k: got.get(k) for k in want} == want


def test_the_site_s_fonts_are_its_own() -> None:
    assert "font: false" in (ROOT / "mkdocs.yml").read_text("utf-8")
    fonts = ROOT / "docs" / "_assets" / "fonts"
    css = (fonts.parent / "fonts.css").read_text("utf-8")
    urls = re.findall(r'url\("([^"]+)"\)', css)
    assert urls
    for url in urls:
        assert (fonts.parent / url).stat().st_size > 1000, url
    for licence in ("OFL-DM-Sans.txt", "OFL-Instrument-Serif.txt"):
        assert (fonts / licence).is_file(), licence
