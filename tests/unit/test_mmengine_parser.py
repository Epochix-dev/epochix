"""MMEngine's logger, line by line (parsers/mmengine.py).

The lines are copied from the recorded runs
(tests/fixtures/logs/mmengine_real.log, counted in epochs, and
mmengine_iter_real.log, counted in iterations). Where a test needs a line no
recording has, an epoch-counted test pass, it changes a recorded line and
says so. The lines are fed to the parser directly, so they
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

LOGS = Path(__file__).resolve().parents[1] / "fixtures" / "logs"
LOG = LOGS / "mmengine_real.log"
ITER_LOG = LOGS / "mmengine_iter_real.log"

STAMP = "12/14 12:39:56 - mmengine - INFO - "
TRAIN = (
    STAMP + "Epoch(train) [1][10/32]  lr: 1.0000e-03  eta: 0:00:26  time: 0.1757  "
    "data_time: 0.0251  memory: 159  loss: 2.1723"
)
VAL_PASS = (
    "12/14 12:39:58 - mmengine - INFO - Epoch(val) [1][10/10]    eta: 0:00:00  "
    "time: 0.0374  data_time: 0.0179  memory: 159  "
)
VAL_RESULT = (
    "12/14 12:39:58 - mmengine - INFO - Epoch(val) [1][10/10]    accuracy: 88.3333  "
    "data_time: 0.0179  time: 0.0374"
)
# runner.test() after training, the last two lines of the log.
TEST_PASS = (
    "12/14 12:40:02 - mmengine - INFO - Epoch(test) [10/10]    eta: 0:00:00  "
    "time: 0.0117  data_time: 0.0088  memory: 115  "
)
TEST_RESULT = (
    "12/14 12:40:02 - mmengine - INFO - Epoch(test) [10/10]    accuracy: 95.6667  "
    "data_time: 0.0088  time: 0.0117"
)

# An iteration-counted loop (mmengine_iter_real.log), in the order it printed.
ITER_STAMP = "12/14 11:01:12 - mmengine - INFO - "
ITER_TRAIN = (
    ITER_STAMP + "Iter(train) [ 60/320]  lr: 1.0000e-03  eta: 0:01:17  time: 0.0198  "
    "data_time: 0.0104  memory: 159  loss: 0.1438"
)
ITER_SAVED = ITER_STAMP + "Saving checkpoint at 64 iterations"
ITER_VAL_PASS = (
    ITER_STAMP + "Iter(val) [10/10]    eta: 0:00:00  time: 0.0393  data_time: 0.0095  memory: 159  "
)
ITER_VAL_RESULT = (
    ITER_STAMP + "Iter(val) [10/10]    accuracy: 94.6667  data_time: 0.0095  time: 0.0393"
)
ITER_TEST_RESULT = (
    "12/14 11:01:35 - mmengine - INFO - Iter(test) [10/10]    accuracy: 95.6667  "
    "data_time: 0.0097  time: 0.0129"
)


def _read(line: str, ctx: ParserContext) -> tuple[list[RawMetric], bool]:
    """The line's readings, and whether it was claimed as the parser's own."""
    ctx.seq += 1
    got = MMEngineParser().parse_line(line, ctx)
    return got, bool(ctx.extra.pop(LINE_CLAIMED, False))


def test_a_training_row_gives_its_loss_and_learning_rate_at_its_place() -> None:
    ctx = ParserContext(run_id="t")
    got, _ = _read(TRAIN, ctx)
    assert [(m.key, m.value) for m in got] == [("lr", 0.001), ("loss", 2.1723)]
    # Epoch 1 counted from 1, ten iterations of 32 in.
    assert (ctx.current_epoch, ctx.current_step) == (10 / 32, 10)
    assert {(m.epoch, m.step) for m in got} == {(10 / 32, 10)}


def test_a_validation_result_is_told_at_the_epochs_finished() -> None:
    ctx = ParserContext(run_id="t")
    _read(TRAIN, ctx)
    assert _read(VAL_PASS, ctx) == ([], True)
    got, _ = _read(VAL_RESULT, ctx)
    assert [(m.key, m.value, m.epoch) for m in got] == [("val_accuracy", 88.3333, 1.0)]


def test_the_runs_own_lines_are_claimed_and_read_nothing() -> None:
    """`Exp name: 20261214_123949` was a metric called `name`."""
    ctx = ParserContext(run_id="t")
    for line in (
        "12/14 12:39:57 - mmengine - INFO - Exp name: 20261214_123949",
        "12/14 12:40:02 - mmengine - INFO - Saving checkpoint at 5 epochs",
    ):
        assert _read(line, ctx) == ([], True), line
    assert ctx.current_epoch is None


def test_an_epoch_counted_test_pass_is_claimed_and_read_nothing() -> None:
    """runner.test() after training: the finished model evaluated, not a
    point in the run. Left to the other parsers before it was recorded."""
    ctx = ParserContext(run_id="t")
    for line in (TEST_PASS, TEST_RESULT):
        assert _read(line, ctx) == ([], True), line
    assert ctx.current_epoch is None


def test_lines_not_the_loggers_are_left_to_the_other_parsers() -> None:
    ctx = ParserContext(run_id="t")
    for line in ("    seed: 3", ""):
        assert _read(line, ctx) == ([], False), line


def test_an_iteration_row_counts_the_run_in_iterations() -> None:
    """It was handed to the other parsers, and none of them read it."""
    ctx = ParserContext(run_id="t")
    got, _ = _read(ITER_TRAIN, ctx)
    assert [(m.key, m.value) for m in got] == [("lr", 0.001), ("loss", 0.1438)]
    assert {(m.epoch, m.step) for m in got} == {(60.0, 60)}
    assert ctx.extra.get("counted_by") == "iteration"


def test_a_validation_result_is_told_at_the_checkpoint_before_it() -> None:
    """The console never says at which iteration validation ran; the
    checkpoint line printed just before it does."""
    ctx = ParserContext(run_id="t")
    _read(ITER_TRAIN, ctx)
    assert _read(ITER_SAVED, ctx) == ([], True)
    assert (ctx.current_epoch, ctx.current_step) == (64.0, 64)
    assert _read(ITER_VAL_PASS, ctx) == ([], True)
    got, _ = _read(ITER_VAL_RESULT, ctx)
    assert [(m.key, m.value, m.epoch, m.step) for m in got] == [("val_accuracy", 94.6667, 64.0, 64)]


def test_without_a_checkpoint_a_validation_stands_at_the_last_training_row() -> None:
    ctx = ParserContext(run_id="t")
    _read(ITER_TRAIN, ctx)
    got, _ = _read(ITER_VAL_RESULT, ctx)
    assert [(m.key, m.epoch, m.step) for m in got] == [("val_accuracy", 60.0, 60)]


def test_the_test_loop_after_training_is_claimed_and_read_nothing() -> None:
    ctx = ParserContext(run_id="t")
    assert _read(ITER_TEST_RESULT, ctx) == ([], True)
    assert ctx.current_epoch is None


def test_the_sniff_needs_the_loggers_stamp() -> None:
    parser = MMEngineParser()
    assert parser.sniff([TRAIN, VAL_RESULT]) == 0.95
    assert parser.sniff([TRAIN]) == 0.0
    assert parser.sniff(["Epoch(train) [1][10/32]  loss: 2.1723"] * 2) == 0.0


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
        0.883333,
        0.926667,
        0.96,
        0.95,
        0.956667,
    ]
    assert all("epoch ?" not in f.narrative for f in told)


def test_the_recorded_iteration_run_is_told_by_iteration() -> None:
    lines = ITER_LOG.read_text(encoding="utf-8").splitlines()
    assert detect_parser(lines[:200]).name == "mmengine"
    store = RunStore(":memory:")
    asyncio.run(
        run_pipeline(
            ingester=FileBatchIngester("i", str(ITER_LOG)), run_id="i", store=store, hub=Hub()
        )
    )
    events = store.get_metric_events("i")
    assert {e.canonical_key for e in events} == {"train_loss", "lr", "val_accuracy"}
    assert len([e for e in events if e.canonical_key == "train_loss"]) == 32
    told = [f for f in store.get_story_frames("i") if f.primary_metric == "val_accuracy"]
    # Every 64 iterations, where the checkpoint before each pass says it ran.
    assert [f.epoch for f in told] == [64.0, 128.0, 192.0, 256.0, 320.0]
    assert [round(f.primary_metric_value, 6) for f in told] == [
        0.946667,
        0.936667,
        0.95,
        0.953333,
        0.956667,
    ]
    assert all("iteration" in f.narrative.lower() for f in told)
    assert all("epoch" not in f.narrative.lower() for f in told)
