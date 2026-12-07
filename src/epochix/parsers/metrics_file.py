"""A metrics file: a header row naming the columns, then one row per reading.

Ultralytics writes ``results.csv`` beside its weights, one row per epoch
(tests/fixtures/logs/yolo_real_ultralytics_results.csv, from the same run as
yolo_real_ultralytics.log):

    epoch,time,train/box_loss,train/cls_loss,...,metrics/mAP50(B),...,lr/pg0
    1,0.327301,1.13497,2.61264,...,0.61957,...,0

It was read as nothing: parser ``universal``, no metrics. The column names are
exact and the epoch is a column, so the file is read by its header, not by
the shape of a line. A header names an ``epoch`` column and nothing that is a
number; a row has as many cells as the header has names and a number in the
epoch's cell. Each other cell is a reading under its column's name, as the
library wrote it, and the normaliser maps the names it knows. A ``step``
column, where there is one, is the reading's step.

An empty cell is no reading, not a zero: a logger that writes training and
validation on separate rows leaves the other half empty.

Not read as metrics: the epoch and step columns, and ``time``, the
seconds elapsed that Ultralytics writes in the second column.

The header must be the first line of the file. A console log that prints a
comma-separated line partway through is not a metrics file, and the sniff
does not look past the first line for one.
"""

from __future__ import annotations

import math
import re

from epochix.models import RawMetric
from epochix.parsers._never_metrics import NEVER_METRICS
from epochix.parsers.base import ParserContext, claim
from epochix.parsers.registry import register_parser

# A column name: starts with a letter or underscore, no whitespace or comma.
_NAME = re.compile(r"^[A-Za-z_][^\s,]{0,79}$")
_MAX_COLUMNS = 400

# A number as a logger writes one. Python's float() also takes "1_000",
# "nan" and "inf"; none is a reading here, and the extension's port matches
# this pattern, not float().
_NUMBER = re.compile(r"^[-+]?(?:\d{1,40}(?:\.\d{0,40})?|\.\d{1,40})(?:[eE][-+]?\d{1,4})?$")

# Counted, not measured: the counters, and Ultralytics' seconds elapsed.
_NOT_READINGS = frozenset({"epoch", "step", "time"})

_HEADER = "metrics_file_header"


def _number(cell: str) -> float | None:
    """The cell's number, or None; "1e999" overflows and is no reading."""
    if not _NUMBER.match(cell):
        return None
    value = float(cell)
    return value if math.isfinite(value) else None


def header_of(line: str) -> list[str] | None:
    """The column names if *line* is a metrics file's header, else None."""
    if "," not in line:
        return None
    names = [cell.strip() for cell in line.split(",", _MAX_COLUMNS)]
    if len(names) < 2 or len(names) > _MAX_COLUMNS:
        return None
    if not all(_NAME.match(name) and _number(name) is None for name in names):
        return None
    if "epoch" not in [name.lower() for name in names]:
        return None
    return names


def _cells(line: str, width: int) -> list[str] | None:
    cells = [cell.strip() for cell in line.split(",", width)]
    return cells if len(cells) == width else None


@register_parser
class MetricsFileParser:
    name = "metrics_file"
    priority = 96

    def sniff(self, sample_lines: list[str]) -> float:
        lines = [line for line in sample_lines if line.strip()]
        if not lines:
            return 0.0
        names = header_of(lines[0])
        if names is None:
            return 0.0
        epoch = [name.lower() for name in names].index("epoch")
        for line in lines[1:]:
            cells = _cells(line, len(names))
            if cells is not None and _number(cells[epoch]) is not None:
                return 0.97
        return 0.0

    def parse_line(self, line: str, ctx: ParserContext) -> list[RawMetric]:
        names = ctx.extra.get(_HEADER)
        if not isinstance(names, list):
            found = header_of(line)
            if found is None:
                return []
            ctx.extra[_HEADER] = found
            return claim(ctx)

        cells = _cells(line, len(names))
        if cells is None:
            return []
        lowered = [name.lower() for name in names]
        epoch = _number(cells[lowered.index("epoch")])
        if epoch is None:
            return []
        ctx.current_epoch = epoch
        if "step" in lowered:
            step = _number(cells[lowered.index("step")])
            if step is not None:
                ctx.current_step = int(step)

        readings = []
        for name, low, cell in zip(names, lowered, cells, strict=True):
            if low in _NOT_READINGS or low in NEVER_METRICS or not cell:
                continue
            value = _number(cell)
            if value is None:
                continue
            readings.append(
                RawMetric(
                    seq=ctx.seq,
                    epoch=ctx.current_epoch,
                    step=ctx.current_step,
                    key=name,
                    value=value,
                    parser_name=self.name,
                    confidence=0.95,
                )
            )
        return readings or claim(ctx)
