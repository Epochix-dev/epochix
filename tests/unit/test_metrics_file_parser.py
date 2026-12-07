"""A metrics file, line by line (parsers/metrics_file.py).

The header and rows are copied from Ultralytics' results.csv of two recorded
runs (tests/fixtures/logs/yolo_real_ultralytics_results.csv and
yolov8_detection_results.csv). Where a test needs a row no recording has, an
empty cell or a cell that is not a number, it changes one cell of a recorded
row and says so. The lines are fed to the parser directly, so they are
recorded for the extension's replay (parsers.golden.json): each test starts
from an empty context.
"""

from __future__ import annotations

from pathlib import Path

from epochix.models import RawMetric
from epochix.parsers.base import LINE_CLAIMED, ParserContext
from epochix.parsers.metrics_file import MetricsFileParser
from epochix.parsers.registry import detect_parser

LOGS = Path(__file__).resolve().parents[1] / "fixtures" / "logs"

HEADER = (
    "epoch,time,train/box_loss,train/cls_loss,train/dfl_loss,metrics/precision(B),"
    "metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B),val/box_loss,val/cls_loss,"
    "val/dfl_loss,lr/pg0,lr/pg1,lr/pg2"
)
ROW_1 = (
    "1,0.327301,1.13497,2.61264,1.33303,0.64934,0.63333,0.61957,0.44761,"
    "1.63536,1.47444,1.28496,0,0,0"
)
ROW_3 = (
    "3,1.88896,0.94739,2.73721,1.21339,0.67177,0.55,0.62044,0.43171,"
    "1.62201,1.51167,1.26228,4.046e-05,4.046e-05,4.046e-05"
)


def _read(line: str, ctx: ParserContext) -> tuple[list[RawMetric], bool]:
    """The line's readings, and whether it was claimed as the parser's own."""
    ctx.seq += 1
    got = MetricsFileParser().parse_line(line, ctx)
    return got, bool(ctx.extra.pop(LINE_CLAIMED, False))


def test_the_header_is_claimed_and_reads_nothing() -> None:
    ctx = ParserContext(run_id="t")
    assert _read(HEADER, ctx) == ([], True)


def test_a_row_is_one_reading_per_cell_under_its_column_name() -> None:
    ctx = ParserContext(run_id="t")
    _read(HEADER, ctx)
    got, _ = _read(ROW_3, ctx)
    assert {m.key: m.value for m in got} == {
        "train/box_loss": 0.94739,
        "train/cls_loss": 2.73721,
        "train/dfl_loss": 1.21339,
        "metrics/precision(B)": 0.67177,
        "metrics/recall(B)": 0.55,
        "metrics/mAP50(B)": 0.62044,
        "metrics/mAP50-95(B)": 0.43171,
        "val/box_loss": 1.62201,
        "val/cls_loss": 1.51167,
        "val/dfl_loss": 1.26228,
        "lr/pg0": 4.046e-05,
        "lr/pg1": 4.046e-05,
        "lr/pg2": 4.046e-05,
    }
    # The epoch is the row's own; the seconds elapsed are not a reading.
    assert {m.epoch for m in got} == {3.0}
    assert ctx.current_epoch == 3.0


def test_a_zero_is_a_reading() -> None:
    """The first epoch's learning rates are 0 in the file, and 0 is a value."""
    ctx = ParserContext(run_id="t")
    _read(HEADER, ctx)
    got, _ = _read(ROW_1, ctx)
    assert {m.key: m.value for m in got if m.key.startswith("lr/")} == {
        "lr/pg0": 0.0,
        "lr/pg1": 0.0,
        "lr/pg2": 0.0,
    }


def test_an_empty_cell_is_no_reading_not_a_zero() -> None:
    """ROW_3 with its mAP50 cell emptied, as a logger that writes training
    and validation on separate rows leaves the other half."""
    ctx = ParserContext(run_id="t")
    _read(HEADER, ctx)
    got, _ = _read(ROW_3.replace(",0.62044,", ",,"), ctx)
    keys = {m.key for m in got}
    assert "metrics/mAP50(B)" not in keys
    assert "metrics/mAP50-95(B)" in keys


def test_a_cell_that_is_not_a_number_is_no_reading() -> None:
    """ROW_3 with three cells changed: none of them is a value."""
    ctx = ParserContext(run_id="t")
    _read(HEADER, ctx)
    row = ROW_3.replace(",0.62044,", ",nan,").replace(",0.43171,", ",1_000,")
    row = row.replace(",0.55,", ",1e999,")
    got, _ = _read(row, ctx)
    keys = {m.key for m in got}
    assert not {"metrics/mAP50(B)", "metrics/mAP50-95(B)", "metrics/recall(B)"} & keys
    assert "metrics/precision(B)" in keys


def test_a_row_of_another_width_is_not_this_files() -> None:
    """ROW_3 with its last cell dropped: not a row of this header."""
    ctx = ParserContext(run_id="t")
    _read(HEADER, ctx)
    assert _read(ROW_3.rsplit(",", 1)[0], ctx) == ([], False)
    assert _read(ROW_3 + ",0", ctx) == ([], False)


def test_a_row_without_an_epoch_is_not_this_files() -> None:
    ctx = ParserContext(run_id="t")
    _read(HEADER, ctx)
    assert _read(ROW_3.replace("3,", ",", 1), ctx) == ([], False)
    assert ctx.current_epoch is None


def test_a_step_column_is_the_readings_step() -> None:
    """The recorded header with a step column added after the epoch."""
    ctx = ParserContext(run_id="t")
    _read(HEADER.replace("epoch,", "epoch,step,", 1), ctx)
    got, _ = _read(ROW_3.replace("3,", "3,96,", 1), ctx)
    assert {(m.epoch, m.step) for m in got} == {(3.0, 96)}
    assert "step" not in {m.key for m in got}


def test_a_header_must_name_an_epoch() -> None:
    ctx = ParserContext(run_id="t")
    assert _read(HEADER.replace("epoch,", "round,", 1), ctx) == ([], False)
    assert _read(ROW_3, ctx) == ([], False)


def test_a_line_of_numbers_is_not_a_header() -> None:
    ctx = ParserContext(run_id="t")
    assert _read(ROW_3, ctx) == ([], False)


def test_the_sniff_needs_the_header_first_and_a_row_after_it() -> None:
    parser = MetricsFileParser()
    assert parser.sniff([HEADER, ROW_1]) == 0.97
    assert parser.sniff(["", HEADER, ROW_1]) == 0.97
    assert parser.sniff([HEADER]) == 0.0
    assert parser.sniff(["Ultralytics 8.4", HEADER, ROW_1]) == 0.0
    assert parser.sniff([ROW_1, ROW_3]) == 0.0


def test_the_recorded_files_choose_this_parser() -> None:
    for name in ("yolo_real_ultralytics_results.csv", "yolov8_detection_results.csv"):
        lines = (LOGS / name).read_text(encoding="utf-8").splitlines()
        assert detect_parser(lines).name == "metrics_file", name


def test_no_console_log_chooses_this_parser() -> None:
    """Every console log in the corpus is still read by another parser.

    Through detect_parser, not this parser's sniff: a sniff called from a
    test is recorded for the extension, and these are whole logs."""
    from tests.corpus import corpus_files

    logs = [p for p in corpus_files() if p.suffix == ".log"]
    assert len(logs) >= 50, "the corpus went missing"
    for path in logs:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()[:200]
        assert detect_parser(lines).name != "metrics_file", path.name
