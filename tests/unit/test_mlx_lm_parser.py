"""MLX-LM's training table, line by line (parsers/mlx_lm.py).

The lines are copied from the recorded run (tests/fixtures/logs/mlx_lm_real.log)
with its colour codes removed, as the pipeline removes them. They are fed to
the parser directly, so they are recorded for the extension's replay
(parsers.golden.json): each test starts from an empty context.
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path

from epochix.ingester.file_batch import FileBatchIngester
from epochix.models import RawMetric
from epochix.parsers.base import LINE_CLAIMED, ParserContext
from epochix.parsers.mlx_lm import MLXLMParser
from epochix.parsers.registry import detect_parser
from epochix.pipeline import _clean_line, run_pipeline
from epochix.server.hub import Hub
from epochix.store.sqlite_store import RunStore

LOG = Path(__file__).resolve().parents[1] / "fixtures" / "logs" / "mlx_lm_real.log"

HEADER = "  iter   train_loss     tok/s     tokens"
VAL = "     1    val 3.146    26.84s"
TRAIN = "    10    2.695 ▼       25      0.9k"
TRAIN_UP = "    40    2.144 ▲       22      3.9k"


def _read(line: str, ctx: ParserContext) -> tuple[list[RawMetric], bool]:
    """The line's readings, and whether it was claimed as the parser's own."""
    ctx.seq += 1
    got = MLXLMParser().parse_line(line, ctx)
    return got, bool(ctx.extra.pop(LINE_CLAIMED, False))


def test_a_row_gives_its_training_loss_and_nothing_else() -> None:
    """Not the tokens per second, nor the tokens so far."""
    ctx = ParserContext(run_id="t")
    for line, iteration, loss in ((TRAIN, 10, 2.695), (TRAIN_UP, 40, 2.144)):
        got, _ = _read(line, ctx)
        assert [(m.key, m.value, m.epoch, m.step) for m in got] == [
            ("train_loss", loss, float(iteration), iteration)
        ]
    assert ctx.extra.get("counted_by") == "iteration"


def test_a_val_row_gives_the_validation_loss_not_its_seconds() -> None:
    ctx = ParserContext(run_id="t")
    got, _ = _read(VAL, ctx)
    assert [(m.key, m.value, m.epoch, m.step) for m in got] == [("val_loss", 3.146, 1.0, 1)]


def test_the_runs_own_lines_are_claimed_and_read_nothing() -> None:
    ctx = ParserContext(run_id="t")
    for raw in _lines():
        line = _clean_line(raw)
        if not re.match(r"\s*(?:Test loss|save |train █|│|Trainable|iter )", line):
            continue
        assert _read(line, ctx) == ([], True), line
    assert ctx.current_epoch is None


def test_other_lines_are_left_to_the_other_parsers() -> None:
    ctx = ParserContext(run_id="t")
    for line in ("Loading pretrained model", "", "10 2.695 25 0.9k"):
        assert _read(line, ctx) == ([], False), line


def test_the_sniff_needs_the_tables_header() -> None:
    parser = MLXLMParser()
    assert parser.sniff([HEADER]) == 0.95
    assert parser.sniff([TRAIN, VAL]) == 0.0
    assert parser.sniff(["iter train_loss", "step  train_loss  tok/s  tokens"]) == 0.0


def _lines() -> list[str]:
    return LOG.read_bytes().decode("utf-8").split("\n")


def test_the_recorded_run_chooses_this_parser_and_is_told_by_iteration() -> None:
    assert detect_parser([_clean_line(x) for x in _lines()][:200]).name == "mlx_lm"
    store = RunStore(":memory:")
    asyncio.run(
        run_pipeline(ingester=FileBatchIngester("m", str(LOG)), run_id="m", store=store, hub=Hub())
    )
    events = store.get_metric_events("m")
    # Every row of the table, read off the raw file, and nothing else: not the
    # speeds, not the test loss after training.
    text = re.sub(r"\x1b\[[0-9;]*m", "", LOG.read_bytes().decode("utf-8"))
    train = re.findall(r"^ +(\d+) +(\d+\.\d+) [▼▲]", text, re.M)
    val = re.findall(r"^ +(\d+) +val +(\d+\.\d+)", text, re.M)
    assert len(train) == 20
    assert len(val) == 5
    for key, rows in (("train_loss", train), ("val_loss", val)):
        got = [(e.epoch, e.value) for e in events if e.canonical_key == key]
        assert got == [(float(n), float(v)) for n, v in rows]
    assert len(events) == len(train) + len(val)
    frames = store.get_story_frames("m")
    assert frames
    assert all("iteration" in f.narrative.lower() for f in frames)
    assert all("epoch" not in f.narrative.lower() for f in frames)
