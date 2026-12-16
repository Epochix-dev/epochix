"""A comparison and a PDF judge a run on its graded metric, and only where a
direction is known.

Two ways the reports said more than the numbers do:

* a metric whose direction nothing gives (not its name, not the project's
  ``.epochix.yaml``) was read as higher-is-better: the higher of two runs
  finished "ahead", a falling run was "past its peak", and the PDF named the
  largest reading of a learning rate or an epoch time the run's "best";
* a story that starts on one metric and moves to another (a training loss
  until the first validation pass) carries frames of both, and the PDF's best
  was taken over all of them: 16 corpus logs put a loss such as 1.925 on the
  cover as the run's best validation accuracy, and listed the loss readings
  under the accuracy's heading.
"""

from __future__ import annotations

import json
import re
import zlib
from pathlib import Path

import pytest

from epochix.exporters.compare_export import build_comparison
from epochix.exporters.pdf_export import build_pdf
from epochix.i18n import t
from epochix.sdk.parse import parse
from epochix.store.sqlite_store import RunStore
from epochix.story_engine.comparison import told_on
from epochix.story_engine.grade import metric_lower_better
from epochix.story_engine.narrator import _load_special

REPO = Path(__file__).resolve().parents[2]
TRUTH = json.loads((REPO / "tests" / "fixtures" / "corpus_truth.json").read_text("utf-8"))
_LOGS = sorted(name for name, entry in TRUTH.items() if isinstance(entry, dict) and "path" in entry)


def _text_runs(pdf: bytes) -> list[str]:
    """Every drawn string. Content streams are deflate-compressed by fpdf2."""
    blob = ""
    for m in re.finditer(rb"stream\r?\n(.*?)endstream", pdf, re.S):
        try:
            blob += zlib.decompress(m.group(1)).decode("latin-1")
        except zlib.error:
            continue
    return [s.replace("\\(", "(").replace("\\)", ")") for s in re.findall(r"\((.*?)\)\s*Tj", blob)]


def _two_runs(
    tmp_path: Path, first: list[float], second: list[float]
) -> tuple[list[str], RunStore]:
    db = str(tmp_path / "runs.db")
    ids = []
    for name, values in (("one", first), ("two", second)):
        log = tmp_path / f"{name}.log"
        log.write_text(
            "\n".join(f"Epoch {e}/{len(values)} - widgets: {v}" for e, v in enumerate(values, 1))
            + "\n",
            encoding="utf-8",
        )
        ids.append(parse(log, db=db, run_name=name).id)
    return ids, RunStore(db_path=db)


_FALLING = [180.0, 150.0, 120.0, 90.0, 60.0, 30.0]
_RISING = [30.0, 60.0, 90.0, 120.0, 150.0, 200.0]


@pytest.mark.parametrize("locale", ["en", "fr", "fa"])
def test_runs_on_a_metric_with_no_direction_are_not_ranked(tmp_path: Path, locale: str) -> None:
    ids, store = _two_runs(tmp_path, _FALLING, _RISING)
    comparison = build_comparison(ids, store, locale)

    template = _load_special("_compare_undirected", locale, "")[0]
    opening = template.split("{metric}")[0]
    assert opening and comparison.narrative.startswith(opening), comparison.narrative
    assert "one 30.0000" in comparison.narrative
    assert "two 200.0000" in comparison.narrative
    for win in _load_special("_compare_win", locale, ""):
        # The words a win is told in ("finished ahead of"), not its names.
        words = max(re.split(r"\{[^}]*\}", win), key=len).strip()
        assert words and words not in comparison.narrative
    assert [row.best for row in comparison.rows] == ["—", "—"]


def test_the_projects_file_gives_the_comparison_a_direction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".epochix.yaml").write_text(
        "version: 1\nlower_better:\n  custom: true\n", encoding="utf-8"
    )
    monkeypatch.setenv("EPOCHIX_GRADE_CONFIG", str(tmp_path / ".epochix.yaml"))
    ids, store = _two_runs(tmp_path, _FALLING, _RISING)
    comparison = build_comparison(ids, store, "en")

    assert comparison.narrative.startswith("one finished ahead of two"), comparison.narrative
    assert [row.best for row in comparison.rows] == ["30 (epoch 6)", "30 (epoch 1)"]


@pytest.fixture(scope="module")
def corpus_pdfs(
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[str, tuple[list[str], list[object]]]:
    """Every corpus log told and exported, once for the module."""
    out: dict[str, tuple[list[str], list[object]]] = {}
    root = tmp_path_factory.mktemp("pdfs")
    for name in _LOGS:
        db = str(root / f"{len(out)}.db")
        run = parse(REPO / TRUTH[name]["path"], db=db)
        store = RunStore(db_path=db)
        frames = store.get_story_frames(run.id)
        if frames:
            out[name] = (_text_runs(build_pdf(run.id, store)), list(frames))
    return out


def test_every_corpus_log_was_exported(corpus_pdfs: dict[str, object]) -> None:
    # The test below passes over nothing if nothing was told.
    assert len(corpus_pdfs) >= 50
    assert "catboost_real_flat_auc.log" in corpus_pdfs
    assert "huggingface_real_trainer.log" in corpus_pdfs


@pytest.mark.parametrize("name", _LOGS)
def test_the_cover_states_the_best_of_the_graded_metric(
    corpus_pdfs: dict[str, tuple[list[str], list[object]]], name: str
) -> None:
    if name not in corpus_pdfs:
        pytest.skip("tells no story")
    runs, frames = corpus_pdfs[name]
    metric = told_on(frames)
    assert metric is not None
    label = f"{t('cover.best', 'en')} {metric}"
    direction = metric_lower_better(metric)

    if direction is None:
        assert label not in runs
        assert t("cover.since_best", "en") not in runs
        return

    own = [f.primary_metric_value for f in frames if f.primary_metric == metric]  # type: ignore[attr-defined]
    best = min(own) if direction else max(own)
    assert label in runs, f"{name}: no {label!r} on the cover"
    stated = runs[runs.index(label) + 1]
    assert stated.split(" ")[0] == f"{best:.4g}", f"{name}: {stated} is not the best {metric}"


@pytest.mark.parametrize("name", _LOGS)
def test_the_epoch_table_names_a_reading_of_another_metric(
    corpus_pdfs: dict[str, tuple[list[str], list[object]]], name: str
) -> None:
    if name not in corpus_pdfs:
        pytest.skip("tells no story")
    runs, frames = corpus_pdfs[name]
    metric = told_on(frames)
    others = [f for f in frames if f.primary_metric not in (metric, None)]  # type: ignore[attr-defined]
    for frame in others:
        cell = f"{frame.primary_metric_value:.4g} ({frame.primary_metric})"  # type: ignore[attr-defined]
        assert cell in runs, f"{name}: {cell!r} is not in the epoch table"


def test_a_series_with_no_direction_has_no_best_in_the_final_table(
    corpus_pdfs: dict[str, tuple[list[str], list[object]]],
) -> None:
    runs, _ = corpus_pdfs["catboost_real_flat_auc.log"]
    table = runs.index(t("pdf.final_metrics", "en"))
    row = runs.index("val_metric", table)
    assert runs[row + 2] == "-", runs[row : row + 4]
