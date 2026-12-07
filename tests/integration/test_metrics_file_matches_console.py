"""A run's metrics file is told as its console output is.

Each results.csv here was written by the same Ultralytics run as a console
log in the corpus (tests/fixtures/logs/README.md). Both go through the whole
pipeline: every reading the console printed is in the file, to the digits
the console prints, and the 30-epoch run's story ends the same from either.

Where the two may differ, and why:

- The file has columns the console does not print (the validation losses
  and the learning rates); they are read, and are not compared.
- The console prints ``1/3``, so the run's length is known and the phase
  clock can advance it; the file never states its length, so the 3-epoch
  run's phase is placed by its improvement alone. Its story is not compared
  here; its corpus_truth.json entry pins it.
- The console's first frame is told on the box loss, before the first
  validation; the file's first row already holds the mAP. The file has one
  frame fewer.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from epochix.ingester.file_batch import FileBatchIngester
from epochix.models import MetricEvent, Milestone, StoryFrame
from epochix.pipeline import run_pipeline
from epochix.server.hub import Hub
from epochix.store.sqlite_store import RunStore

ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / "tests" / "fixtures" / "logs"
PAIRS = [
    (LOGS / "yolo_real_ultralytics_results.csv", LOGS / "yolo_real_ultralytics.log"),
    (LOGS / "yolov8_detection_results.csv", ROOT / "demo" / "yolov8_detection.log"),
]


def _tell(path: Path) -> tuple[str, list[StoryFrame], list[MetricEvent], list[Milestone]]:
    store = RunStore(":memory:")
    asyncio.run(
        run_pipeline(ingester=FileBatchIngester("c", str(path)), run_id="c", store=store, hub=Hub())
    )
    run = store.get_run("c")
    assert run is not None
    return (
        run.parser_used,
        store.get_story_frames("c"),
        store.get_metric_events("c"),
        store.get_milestones("c"),
    )


def _last_per_epoch(events: list[MetricEvent]) -> dict[tuple[str, float | None], float]:
    """Each metric's last reading of each epoch: a redrawn bar prints several."""
    return {(e.canonical_key, e.epoch): e.value for e in events}


@pytest.mark.parametrize("file, console", PAIRS, ids=[p[0].name for p in PAIRS])
def test_every_reading_the_console_printed_is_in_the_file(file: Path, console: Path) -> None:
    parser, _, file_events, _ = _tell(file)
    _, _, console_events, _ = _tell(console)
    assert parser == "metrics_file"
    in_file = _last_per_epoch(file_events)
    printed = _last_per_epoch(console_events)
    assert len(printed) >= 21, "the console told nothing to compare"
    for (key, epoch), value in printed.items():
        # Ultralytics prints a loss to four significant digits, a metric to three.
        digits = ".4g" if key.endswith("loss") else ".3g"
        assert (key, epoch) in in_file, (key, epoch)
        assert float(format(in_file[key, epoch], digits)) == value, (key, epoch)


def test_the_file_tells_the_story_its_console_tells() -> None:
    file, console = PAIRS[1]
    _, from_file, _, file_milestones = _tell(file)
    _, from_console, _, console_milestones = _tell(console)
    a, b = from_file[-1], from_console[-1]
    assert (a.primary_metric, a.epoch) == (b.primary_metric, b.epoch)
    assert round(a.primary_metric_value, 3) == b.primary_metric_value
    assert (a.grade, a.grade_basis, a.grade_note, a.phase) == (
        b.grade,
        b.grade_basis,
        b.grade_note,
        b.phase,
    )
    assert a.narrative == b.narrative
    # The same milestones at the same epochs. The console's first "best" is
    # its box-loss frame; the file has none.
    assert [(m.kind, m.epoch) for m in file_milestones] == [
        (m.kind, m.epoch) for m in console_milestones
    ]
    assert len(from_file) == len(from_console) - 1
    assert from_console[0].primary_metric == "box_loss"
