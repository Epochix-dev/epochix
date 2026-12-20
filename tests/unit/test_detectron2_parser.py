"""Detectron2's logger, line by line (parsers/detectron2.py).

The lines are copied from the recorded runs
(tests/fixtures/logs/detectron2_real.log on a CPU, and
detectron2_logfile_real.log, the log.txt the same run wrote;
detectron2_gpu_real.log on a GPU, which diverged). Where a test needs a line no
recording has, another task's results, it changes a recorded line and says
so. The lines are fed to the parser directly, so they are recorded for the
extension's replay (parsers.golden.json): each test starts from an empty
context.
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path

import pytest

from epochix.ingester.file_batch import FileBatchIngester
from epochix.models import RawMetric
from epochix.parsers.base import LINE_CLAIMED, ParserContext
from epochix.parsers.detectron2 import Detectron2Parser
from epochix.parsers.registry import detect_parser
from epochix.pipeline import run_pipeline
from epochix.server.hub import Hub
from epochix.store.sqlite_store import RunStore

LOGS = Path(__file__).resolve().parents[1] / "fixtures" / "logs"
LOG = LOGS / "detectron2_real.log"
FILE_LOG = LOGS / "detectron2_logfile_real.log"
GPU_LOG = LOGS / "detectron2_gpu_real.log"

ROW = (
    "[12/19 22:46:20 d2.utils.events]:  eta: 0:13:44  iter: 19  total_loss: 2.039  "
    "loss_cls: 1.154  loss_box_reg: 0.932    time: 0.5521  last_time: 0.6420  "
    "data_time: 0.0054  last_data_time: 0.0048   lr: 0.00047703  "
)
FILE_ROW = ROW.replace(" d2.utils.events]: ", "] d2.utils.events INFO: ")
TESTING = "[12/19 22:51:34 d2.evaluation.testing]: copypaste: "
TASK = TESTING + "Task: bbox"
NAMES = TESTING + "AP,AP50,AP75,APs,APm,APl"
VALUES = TESTING + "0.0138,0.0359,0.0050,0.0006,0.0395,0.0036"
# The GPU run: `max_mem` ends every row, and the run broke at iteration 992.
GPU_ROW = (
    "[12/20 22:04:57 d2.utils.events]:  eta: 0:03:43  iter: 19  total_loss: 2.224  "
    "loss_cls: 1.335  loss_box_reg: 0.8602    time: 0.1655  last_time: 0.1616  "
    "data_time: 0.0051  last_data_time: 0.0032   lr: 0.00047703  max_mem: 3273M"
)
DIVERGED = "FloatingPointError: Loss became infinite or NaN at iteration=992!"
COCO = " Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.000"


def _read(line: str, ctx: ParserContext) -> tuple[list[RawMetric], bool]:
    """The line's readings, and whether it was claimed as the parser's own."""
    ctx.seq += 1
    got = Detectron2Parser().parse_line(line, ctx)
    return got, bool(ctx.extra.pop(LINE_CLAIMED, False))


@pytest.mark.parametrize("row", [ROW, FILE_ROW], ids=["console", "log.txt"])
def test_a_row_gives_its_losses_and_learning_rate_at_its_iteration(row: str) -> None:
    """Not eta or the four timers."""
    ctx = ParserContext(run_id="t")
    got, _ = _read(row, ctx)
    assert [(m.key, m.value) for m in got] == [
        ("train_loss", 2.039),
        ("loss_cls", 1.154),
        ("loss_box_reg", 0.932),
        ("lr", 0.00047703),
    ]
    assert {(m.epoch, m.step) for m in got} == {(19.0, 19)}
    assert ctx.extra.get("counted_by") == "iteration"


def test_a_gpu_row_is_read_without_its_memory() -> None:
    ctx = ParserContext(run_id="t")
    got, _ = _read(GPU_ROW, ctx)
    assert [(m.key, m.value) for m in got] == [
        ("train_loss", 2.224),
        ("loss_cls", 1.335),
        ("loss_box_reg", 0.8602),
        ("lr", 0.00047703),
    ]


def test_a_diverged_run_is_counted_at_the_iteration_it_broke() -> None:
    """The logger prints the error before the row of the last iterations, so
    the last row read said 979."""
    ctx = ParserContext(run_id="t")
    _read(GPU_ROW.replace("iter: 19 ", "iter: 979 "), ctx)
    assert _read(DIVERGED, ctx) == ([], True)
    assert (ctx.current_epoch, ctx.current_step) == (992.0, 992)
    assert ctx.extra.get("counted_by") == "iteration"


def test_an_evaluation_is_told_at_the_last_iteration_stated() -> None:
    ctx = ParserContext(run_id="t")
    _read(ROW, ctx)
    assert _read(TASK, ctx) == ([], True)
    assert _read(NAMES, ctx) == ([], True)
    got, _ = _read(VALUES, ctx)
    # Percentages below 1%, stored as fractions: 0.0138% is not 1.38%.
    assert [(m.key, m.value) for m in got] == [
        ("mAP", 0.000138),
        ("mAP50", 0.000359),
        ("bbox/AP75", 0.00005),
        ("bbox/APs", 0.000006),
        ("bbox/APm", 0.000395),
        ("bbox/APl", 0.000036),
    ]
    assert {(m.epoch, m.step) for m in got} == {(19.0, 19)}


def test_another_tasks_results_keep_its_name() -> None:
    """The recorded rows as an instance segmentation model prints them: the
    masks' AP is not the boxes'."""
    ctx = ParserContext(run_id="t")
    for line in (TASK, NAMES, VALUES, TASK.replace("bbox", "segm"), NAMES):
        _read(line, ctx)
    got, _ = _read(VALUES, ctx)
    assert [m.key for m in got][:3] == ["segm/AP", "segm/AP50", "segm/AP75"]


def test_a_nan_is_no_reading() -> None:
    """What Detectron2 printed when the model had predicted nothing."""
    ctx = ParserContext(run_id="t")
    for line in (TASK, NAMES, TESTING + "nan,nan,nan,nan,nan,nan"):
        assert _read(line, ctx) == ([], True), line


def test_the_runs_own_lines_are_claimed_and_read_nothing() -> None:
    ctx = ParserContext(run_id="t")
    for line in (
        "[12/19 22:51:34 d2.evaluation.evaluator]: Total inference time: 0:00:13.310568 "
        "(0.140111 s / iter per device, on 1 devices)",
        COCO,
        "[12/19 22:51:34 d2.evaluation.coco_evaluation]: Evaluation results for bbox: ",
        "|  AP   |  AP50  |  AP75  |  APs  |  APm  |  APl  |",
        "| 0.014 | 0.036  | 0.005  | 0.001 | 0.039 | 0.004 |",
    ):
        assert _read(line, ctx) == ([], True), line
    assert ctx.current_epoch is None


def test_lines_not_the_loggers_are_left_to_the_other_parsers() -> None:
    ctx = ParserContext(run_id="t")
    _read(ROW, ctx)
    for line in (
        "val_acc: 0.91",
        "",
        # A recorded stamp under another project's logger.
        "[12/19 22:51:34 myproject.train]: val_acc: 0.91",
    ):
        assert _read(line, ctx) == ([], False), line


def test_the_sniff_needs_the_loggers_stamp() -> None:
    parser = Detectron2Parser()
    assert parser.sniff([ROW, VALUES]) == 0.95
    assert parser.sniff([FILE_ROW, FILE_ROW]) == 0.95
    assert parser.sniff([ROW]) == 0.0
    assert parser.sniff(["eta: 0:13:44  iter: 19  total_loss: 2.039"] * 2) == 0.0


def _store(path: Path) -> RunStore:
    store = RunStore(":memory:")
    asyncio.run(
        run_pipeline(ingester=FileBatchIngester("d", str(path)), run_id="d", store=store, hub=Hub())
    )
    return store


def test_the_recorded_run_chooses_this_parser_and_is_told_by_iteration() -> None:
    text = LOG.read_bytes().decode("utf-8")
    assert detect_parser(text.split("\n")[:200]).name == "detectron2"
    store = _store(LOG)
    events = store.get_metric_events("d")
    # Nothing but the losses, the learning rate and the evaluations' results:
    # not the configuration's numbers, printed before the first iteration.
    assert {e.canonical_key for e in events} == {
        "train_loss",
        "loss_cls",
        "loss_box_reg",
        "lr",
        "mAP",
        "mAP50",
        "bbox/AP75",
        "bbox/APs",
        "bbox/APm",
        "bbox/APl",
    }
    # Every row and every evaluation, read off the raw file.
    losses = re.findall(r"iter: (\d+)  total_loss: (\S+)", text)
    assert len(losses) == 75
    got = [(e.epoch, e.value) for e in events if e.canonical_key == "train_loss"]
    assert got == [(float(n), float(v)) for n, v in losses]
    results = re.findall(r"copypaste: AP,.*\n.*copypaste: [\d.]+,([\d.]+),", text)
    assert len(results) == 3
    # The other two found no prediction, and said so.
    assert text.count("copypaste: nan,nan,nan,nan,nan,nan") == 2
    told = [(e.epoch, e.value) for e in events if e.canonical_key == "mAP50"]
    # The last is after training, at its own iteration; the others ran at 299
    # and 899, and print before that iteration's row.
    assert [n for n, _ in told] == [279.0, 879.0, 1499.0]
    assert [v for _, v in told] == [pytest.approx(float(v) / 100) for v in results]
    frames = store.get_story_frames("d")
    assert frames[-1].primary_metric == "mAP50"
    assert all("epoch" not in f.narrative.lower() for f in frames)


def test_the_gpu_run_that_diverged_says_so_at_the_iteration_it_broke() -> None:
    """It ended `loss_dict = {'loss_cls': np.float64(nan), ...}`, and was told
    as a finished run graded B+."""
    store = _store(GPU_LOG)
    events = store.get_metric_events("d")
    # Every row was read, max_mem on each, and none of it is a metric.
    text = GPU_LOG.read_text("utf-8")
    assert text.count("max_mem: ") == 50
    assert len([e for e in events if e.canonical_key == "train_loss"]) == 50
    assert not [e for e in events if "mem" in e.canonical_key]
    last = store.get_story_frames("d")[-1]
    assert last.grade.value == "F"
    # Every wording of the divergence names the iteration and the metric.
    assert "992" in last.narrative
    assert "loss cls" in last.narrative


def test_the_runs_log_file_is_told_as_its_console() -> None:
    assert detect_parser(FILE_LOG.read_text("utf-8").split("\n")[:200]).name == "detectron2"

    def told(path: Path) -> list[tuple[str, float, float | None]]:
        return [(e.canonical_key, e.value, e.epoch) for e in _store(path).get_metric_events("d")]

    assert told(FILE_LOG) == told(LOG)
