"""The PDF lists a run's milestones, as the HTML and Markdown reports do.

Since 0.7.41 a run's milestones are stored and read back, and the HTML and
Markdown reports list them with their epochs. The PDF listed none: nothing in
the PDF exporter read them. It now has a page for them, after the phases.

Driven through the real pipeline and the real exporter, over every corpus
log in English and a sample in French; the Farsi page is in
test_pdf_persian.py, where the text of an embedded font can be read.

A Farsi run on a machine that cannot draw Farsi is reported in English, and
its milestones were stored in Farsi. They are written again in English from
what each one holds; every English milestone in the corpus is held to the
sentence the engine stored, so the two cannot drift apart.
"""

from __future__ import annotations

import asyncio
import re
import zlib
from pathlib import Path

import pytest

from epochix.exporters import _pdf_render
from epochix.exporters.pdf_export import build_pdf
from epochix.i18n import t
from epochix.ingester.file_batch import FileBatchIngester
from epochix.pipeline import run_pipeline
from epochix.server.hub import Hub
from epochix.store.sqlite_store import RunStore
from epochix.story_engine.messages import frames_counter
from tests.corpus import corpus_files

LOGS = {p.name: p for p in corpus_files()}
# A run counted by epoch, one by boosting round and one by step.
SAMPLE = ("keras_50ep.log", "xgboost_real_classifier.log", "nanogpt_real.log")


def _told(path: Path, locale: str) -> RunStore:
    store = RunStore(":memory:")
    asyncio.run(
        run_pipeline(
            ingester=FileBatchIngester("r", str(path)),
            run_id="r",
            store=store,
            hub=Hub(),
            locale=locale,
        )
    )
    return store


def _pdf_text(pdf: bytes) -> str:
    """The text drawn on every page, in order (Latin-1 core fonts: plain Tj strings)."""
    out: list[bytes] = []
    for stream in re.findall(rb"stream\r?\n(.*?)endstream", pdf, re.S):
        try:
            out += re.findall(rb"\((.*?)\) ?Tj", zlib.decompress(stream))
        except zlib.error:
            continue
    assert out, "no text was read from the PDF"
    return " ".join(b" ".join(out).decode("latin-1").split())


def _flat(text: str) -> str:
    return " ".join(text.split())


def _page(text: str, locale: str) -> str:
    """The milestones page: from its title to the next page's."""
    title = t("md.milestones", locale)
    assert text.count(title) == 1, f"{title!r} is not one page's title"
    return text.split(title, 1)[1].split(t("pdf.final_metrics", locale), 1)[0]


def _check(store: RunStore, locale: str) -> int:
    """Every stored milestone is on the page, after when it was reached."""
    milestones = store.get_milestones("r")
    text = _pdf_text(build_pdf(run_id="r", store=store))
    if not milestones:
        assert t("md.milestones", locale) not in text
        return 0
    page = _page(text, locale)
    counter = frames_counter(store.get_story_frames("r"))
    for m in milestones:
        said = _flat(m.message)
        if m.epoch is not None:
            said = f"{t('cover.epoch_n', locale, counter)} {m.epoch:g} {said}"
        assert said in page, (m, page)
    return len(milestones)


@pytest.mark.parametrize("name", sorted(LOGS))
def test_every_stored_milestone_is_in_the_pdf(name: str) -> None:
    store = _told(LOGS[name], "en")
    _check(store, "en")
    counter = frames_counter(store.get_story_frames("r"))
    for m in store.get_milestones("r"):
        assert _pdf_render.milestone_in_english(m, counter) == m.message, m


@pytest.mark.parametrize("name", SAMPLE)
def test_a_french_report_lists_them_in_french(name: str) -> None:
    assert _check(_told(LOGS[name], "fr"), "fr") >= 3


@pytest.mark.parametrize("name", SAMPLE)
def test_a_farsi_run_that_cannot_be_drawn_lists_them_in_english(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    english = _told(LOGS[name], "en").get_milestones("r")
    farsi = _told(LOGS[name], "fa")
    assert [m.kind for m in farsi.get_milestones("r")] == [m.kind for m in english]

    monkeypatch.setattr(_pdf_render, "can_draw_persian", lambda: False)
    text = _pdf_text(build_pdf(run_id="r", store=farsi))
    assert "This report is in English" in text, "not the fallback this test is about"
    page = _page(text, "en")
    for m in english:
        assert _flat(m.message) in page, m


def test_the_corpus_tells_milestones() -> None:
    """Guard: the walk above checks something."""
    assert len(LOGS) >= 39, "the corpus went missing"
    told = sum(_check(_told(LOGS[name], "en"), "en") for name in SAMPLE)
    assert told >= 9, told
