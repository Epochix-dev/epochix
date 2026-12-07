"""A run's metrics file is told as its console output is.

Each metrics file here was written by the same run as a console log in the
corpus (tests/fixtures/logs/README.md): two Ultralytics runs' results.csv, a
Keras 2 CSVLogger's file, a PyTorch Lightning CSVLogger's metrics.csv and the
Hugging Face Trainer's trainer_state.json.
Both go through the whole pipeline: every reading the console printed is in
the file, to the digits the console prints, and each run's story ends the
same from either, except where the two files say different things.

Where they differ, and why:

- A file can hold what its console does not print (Ultralytics' validation
  losses and learning rates); that is read, and not compared.
- Ultralytics' console prints ``1/3``, so the run's length is known and the
  phase clock can advance it; its file never states the length, so the
  3-epoch run's phase is placed by improvement alone. Its story is pinned by
  corpus_truth.json, not compared here. Its console's first frame is told on
  the box loss, before the first validation; the file has one frame fewer.
- Keras's CSVLogger counts epochs from 0 and its console from 1, so the
  file's epoch is the console's less one. And the file keeps the float32 the
  console rounds: epoch 5's validation accuracy is 0.8999999761581421 in the
  file and 0.9000 on the console, so the file crosses 90% one reading later.
- Lightning counts epochs on its bar as the file does, from 0, but the bar
  of epoch N shows epoch N-1's results; Epochix tells them as epoch N, from
  1, so the console's epoch is the file's plus one. Before anything is
  logged the bar carries only ``loss=``, its running mean over recent
  batches: epoch 0 of the console, which the file has no row for. Beside a
  logged ``train_loss=`` that running mean is not read. And the file holds
  each epoch's training loss once; the bar redrawn after validation still
  shows the epoch before's, and that drawing ends every line of the
  recording, so read in its final state the console told every training
  loss one epoch late.
- The Trainer's console prints each logged dict with its numbers to four
  significant digits; trainer_state.json keeps the same dicts whole.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from epochix.ingester.file_batch import FileBatchIngester
from epochix.models import MetricEvent, Milestone, StoryFrame
from epochix.pipeline import run_pipeline
from epochix.server.hub import Hub
from epochix.store.sqlite_store import RunStore

ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / "tests" / "fixtures" / "logs"


def _ultralytics_digits(key: str) -> str:
    # Ultralytics prints a loss to four significant digits, a metric to three.
    return ".4g" if key.endswith("loss") else ".3g"


@dataclass(frozen=True)
class Pair:
    file: Path
    console: Path
    digits: Callable[[str], str]  # how the console prints a key's value
    epoch_offset: float = 0.0  # the console's epoch less the file's
    unfiled: frozenset[float] = field(default_factory=frozenset)  # console epochs with no row
    not_compared: frozenset[str] = field(default_factory=frozenset)
    least: int = 1  # readings the console must have told
    parser: str = "metrics_file"  # the parser that reads the file


PAIRS = [
    Pair(
        LOGS / "yolo_real_ultralytics_results.csv",
        LOGS / "yolo_real_ultralytics.log",
        _ultralytics_digits,
        least=21,
    ),
    Pair(
        LOGS / "yolov8_detection_results.csv",
        ROOT / "demo" / "yolov8_detection.log",
        _ultralytics_digits,
        least=210,
    ),
    Pair(
        LOGS / "keras2_csvlogger_real.csv",
        LOGS / "keras2_csvlogger_real.log",
        lambda _key: ".4f",
        epoch_offset=1.0,
        least=60,
    ),
    Pair(
        LOGS / "lightning_csvlogger_real.csv",
        LOGS / "lightning_csvlogger_real.log",
        lambda _key: ".3g",
        epoch_offset=1.0,
        unfiled=frozenset({0.0}),
        least=23,
    ),
    Pair(
        LOGS / "huggingface_trainer_state_real.json",
        LOGS / "huggingface_trainer_state_real.log",
        lambda _key: ".4g",
        least=50,
        parser="trainer_state",
    ),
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


@pytest.mark.parametrize("pair", PAIRS, ids=[p.file.name for p in PAIRS])
def test_every_reading_the_console_printed_is_in_the_file(pair: Pair) -> None:
    parser, _, file_events, _ = _tell(pair.file)
    _, _, console_events, _ = _tell(pair.console)
    assert parser == pair.parser
    in_file = _last_per_epoch(file_events)
    printed = {
        (key, epoch): value
        for (key, epoch), value in _last_per_epoch(console_events).items()
        if key not in pair.not_compared and epoch not in pair.unfiled
    }
    assert len(printed) >= pair.least, "the console told less than it did when recorded"
    for (key, epoch), value in printed.items():
        at = None if epoch is None else epoch - pair.epoch_offset
        assert (key, at) in in_file, (key, epoch)
        assert float(format(in_file[key, at], pair.digits(key))) == value, (key, epoch)


def _ends(path: Path) -> tuple[StoryFrame, list[StoryFrame], list[Milestone]]:
    _, frames, _, milestones = _tell(path)
    return frames[-1], frames, milestones


def _same_ending(a: StoryFrame, b: StoryFrame, digits: str) -> None:
    assert a.primary_metric == b.primary_metric
    assert float(format(a.primary_metric_value, digits)) == b.primary_metric_value
    assert (a.grade, a.grade_basis, a.grade_note, a.phase) == (
        b.grade,
        b.grade_basis,
        b.grade_note,
        b.phase,
    )


def test_ultralytics_file_tells_the_story_its_console_tells() -> None:
    pair = PAIRS[1]
    a, from_file, file_milestones = _ends(pair.file)
    b, from_console, console_milestones = _ends(pair.console)
    _same_ending(a, b, ".3g")
    assert a.epoch == b.epoch
    assert a.narrative == b.narrative
    # The same milestones at the same epochs. The console's first "best" is
    # its box-loss frame; the file has none.
    assert [(m.kind, m.epoch) for m in file_milestones] == [
        (m.kind, m.epoch) for m in console_milestones
    ]
    assert len(from_file) == len(from_console) - 1
    assert from_console[0].primary_metric == "box_loss"


def test_lightning_file_tells_the_story_its_console_tells() -> None:
    pair = PAIRS[3]
    a, from_file, file_milestones = _ends(pair.file)
    b, from_console, console_milestones = _ends(pair.console)
    _same_ending(a, b, ".3g")
    # One frame an epoch from either, the console's an epoch higher.
    assert [f.epoch for f in from_file] == [(f.epoch or 0) - 1 for f in from_console]
    assert b.epoch is not None and a.narrative == b.narrative.replace(
        f"epoch {b.epoch:g}", f"epoch {b.epoch - 1:g}"
    )
    assert [(m.kind, m.epoch) for m in file_milestones] == [
        (m.kind, (m.epoch or 0) - 1) for m in console_milestones
    ]


def test_lightning_console_reads_the_logged_training_loss() -> None:
    pair = PAIRS[3]
    logged = {
        float(format(e.value, ".3g"))
        for e in _tell(pair.file)[2]
        if e.canonical_key == "train_loss"
    }
    told = [e for e in _tell(pair.console)[2] if e.canonical_key == "train_loss"]
    # The first epoch's bar names no training loss but its own running one.
    first = min(e.epoch or 0 for e in told)
    later = [e for e in told if e.epoch != first]
    assert {e.raw_key for e in told if e.epoch == first} == {"loss"}
    assert len(later) >= 7
    assert {e.raw_key for e in later} == {"train_loss"}
    assert {e.value for e in later} <= logged
    # What it used to read: the running mean, which the run never logged.
    assert 0.495 not in logged


def test_keras_file_tells_the_story_its_console_tells_counted_from_zero() -> None:
    pair = PAIRS[2]
    a, from_file, file_milestones = _ends(pair.file)
    b, from_console, console_milestones = _ends(pair.console)
    _same_ending(a, b, ".4f")
    assert len(from_file) == len(from_console)
    assert [f.epoch for f in from_file] == [f.epoch - 1 for f in from_console if f.epoch]
    # The sentence differs only in the epoch it names.
    assert b.epoch is not None and a.narrative == b.narrative.replace(
        f"epoch {b.epoch:g}", f"epoch {b.epoch - 1:g}"
    )
    # Every milestone one epoch earlier, but the console's rounded 0.9000.
    rounded = [(m.kind, m.epoch) for m in console_milestones if m.kind != "first_above_90"]
    assert [
        (m.kind, (m.epoch or 0) + 1) for m in file_milestones if m.kind != "first_above_90"
    ] == [(kind, epoch) for kind, epoch in rounded]
    crossed = {m.kind: m for m in file_milestones}["first_above_90"]
    printed = {m.kind: m for m in console_milestones}["first_above_90"]
    assert (crossed.epoch, printed.epoch) == (6.0, 5.0)
    events = _last_per_epoch(_tell(pair.file)[2])
    assert events["val_accuracy", 4.0] < 0.9 <= round(events["val_accuracy", 4.0], 4)


def test_trainer_state_tells_the_story_its_console_tells() -> None:
    pair = PAIRS[4]
    a, from_file, file_milestones = _ends(pair.file)
    b, from_console, console_milestones = _ends(pair.console)
    _same_ending(a, b, ".4g")
    assert a.epoch == b.epoch
    assert a.narrative == b.narrative
    assert [f.epoch for f in from_file] == [f.epoch for f in from_console]
    assert [(m.kind, m.epoch) for m in file_milestones] == [
        (m.kind, m.epoch) for m in console_milestones
    ]
