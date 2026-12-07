"""MMEngine's logger, line by line (parsers/mmengine.py).

The lines are copied from the recorded run
(tests/fixtures/logs/mmengine_real.log). Where a test needs a line no
recording has, an iteration-counted loop's row or a test pass, it changes the
recorded line and says so. The lines are fed to the parser directly, so they
are recorded for the extension's replay (parsers.golden.json): each test
starts from an empty context.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from epochix.ingester.file_batch import FileBatchIngester
from epochix.models import RawMetric
from epochix.parsers.base import LINE_CLAIMED, ParserContext
from epochix.parsers.mmengine import MMEngineParser
from epochix.parsers.registry import detect_parser
from epochix.pipeline import run_pipeline
from epochix.server.hub import Hub
from epochix.store.sqlite_store import RunStore

LOG = Path(__file__).resolve().parents[1] / "fixtures" / "logs" / "mmengine_real.log"

STAMP = "12/07 11:41:26 - mmengine - INFO - "
TRAIN = (
    STAMP + "Epoch(train) [1][10/32]  lr: 1.0000e-03  eta: 0:00:20  time: 0.1380  "
    "data_time: 0.0151  memory: 159  loss: 2.1917"
)
VAL_PASS = (
    "12/07 11:41:27 - mmengine - INFO - Epoch(val) [1][10/10]    eta: 0:00:00  "
    "time: 0.0269  data_time: 0.0104  memory: 159  "
)
VAL_RESULT = (
    "12/07 11:41:27 - mmengine - INFO - Epoch(val) [1][10/10]    accuracy: 92.0000  "
    "data_time: 0.0104  time: 0.0269"
)


def _read(line: str, ctx: ParserContext) -> tuple[list[RawMetric], bool]:
    """The line's readings, and whether it was claimed as the parser's own."""
    ctx.seq += 1
    got = MMEngineParser().parse_line(line, ctx)
    return got, bool(ctx.extra.pop(LINE_CLAIMED, False))


def test_a_training_row_gives_its_loss_and_learning_rate_at_its_place() -> None:
    ctx = ParserContext(run_id="t")
    got, _ = _read(TRAIN, ctx)
    assert [(m.key, m.value) for m in got] == [("lr", 0.001), ("loss", 2.1917)]
    # Epoch 1 counted from 1, ten iterations of 32 in.
    assert (ctx.current_epoch, ctx.current_step) == (10 / 32, 10)
    assert {(m.epoch, m.step) for m in got} == {(10 / 32, 10)}


def test_a_validation_result_is_told_at_the_epochs_finished() -> None:
    ctx = ParserContext(run_id="t")
    _read(TRAIN, ctx)
    assert _read(VAL_PASS, ctx) == ([], True)
    got, _ = _read(VAL_RESULT, ctx)
    assert [(m.key, m.value, m.epoch) for m in got] == [("val_accuracy", 92.0, 1.0)]


def test_the_runs_own_lines_are_claimed_and_read_nothing() -> None:
    """`Exp name: 20261207_114120` was a metric called `name`."""
    ctx = ParserContext(run_id="t")
    for line in (
        "12/07 11:41:26 - mmengine - INFO - Exp name: 20261207_114120",
        "12/07 11:41:31 - mmengine - INFO - Saving checkpoint at 5 epochs",
    ):
        assert _read(line, ctx) == ([], True), line
    assert ctx.current_epoch is None


def test_rows_no_recording_has_shown_are_left_to_the_other_parsers() -> None:
    """TRAIN as an iteration-counted loop and a test pass would print it."""
    ctx = ParserContext(run_id="t")
    iteration = TRAIN.replace("Epoch(train) [1][10/32]", "Iter(train) [  10/1000]")
    test_pass = VAL_RESULT.replace("Epoch(val)", "Epoch(test)")
    for line in (iteration, test_pass, "    seed: 3", ""):
        assert _read(line, ctx) == ([], False), line


def test_the_sniff_needs_the_loggers_stamp() -> None:
    parser = MMEngineParser()
    assert parser.sniff([TRAIN, VAL_RESULT]) == 0.95
    assert parser.sniff([TRAIN]) == 0.0
    assert parser.sniff(["Epoch(train) [1][10/32]  loss: 2.1917"] * 2) == 0.0


def test_the_recorded_run_chooses_this_parser_and_is_told_epoch_by_epoch() -> None:
    lines = LOG.read_text(encoding="utf-8").splitlines()
    assert detect_parser(lines[:200]).name == "mmengine"
    store = RunStore(":memory:")
    asyncio.run(
        run_pipeline(ingester=FileBatchIngester("m", str(LOG)), run_id="m", store=store, hub=Hub())
    )
    events = store.get_metric_events("m")
    # Nothing but the loss, the learning rate and the validation result.
    assert {e.canonical_key for e in events} == {"train_loss", "lr", "val_accuracy"}
    assert all(e.epoch is not None for e in events)
    told = [f for f in store.get_story_frames("m") if f.primary_metric == "val_accuracy"]
    assert [f.epoch for f in told] == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert [round(f.primary_metric_value, 6) for f in told] == [
        0.92,
        0.943333,
        0.943333,
        0.96,
        0.966667,
    ]
    assert all("epoch ?" not in f.narrative for f in told)
