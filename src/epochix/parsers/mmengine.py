"""MMEngine's logger: the training loop under OpenMMLab's libraries.

A recorded run (tests/fixtures/logs/mmengine_real.log, MMEngine 0.10.7's own
getting-started example) prints through one logger, every line stamped:

    12/07 11:41:26 - mmengine - INFO - Epoch(train) [1][10/32]  lr: 1.0000e-03
        eta: 0:00:20  time: 0.1380  data_time: 0.0151  memory: 159  loss: 2.1917
    12/07 11:41:27 - mmengine - INFO - Epoch(val) [1][10/10]    eta: 0:00:00
        time: 0.0269  data_time: 0.0104  memory: 159
    12/07 11:41:27 - mmengine - INFO - Epoch(val) [1][10/10]    accuracy: 92.0000
        data_time: 0.0104  time: 0.0269

(Each is one line, wrapped here.) It was read by the universal parser,
which saw no epoch, read `time`, `data_time`, `memory` and `eta` as metrics,
and took the date in `Exp name: 20261207_114120` for a metric called `name`. What each
line is:

* `Epoch(train) [E][i/N]`: every `log_interval` iterations, the iteration's
  loss and the learning rate, and how long it took. MMEngine counts epochs
  from 1, so the row is `E - 1 + i/N` epochs in, as the PyTorch example's
  rows are placed (parsers/progress_meter.py).
* `Epoch(val) [E][i/N]` with only timers: the validation pass, part-way.
* `Epoch(val) [E][N/N]` with a metric: the pass's result, the evaluator's
  names as it returns them, told as validation at the number of epochs
  finished. The getting-started `Accuracy` returns a percentage; the
  normalizer stores a percentage as a fraction, as for any accuracy.

`time`, `data_time` and `memory` time an iteration and measure the GPU; `eta`
is a clock (`0:00:20`) and is never a number. None of them is read. Every
other line the logger stamps is the run describing itself and is claimed.
Iteration-counted loops (`Iter(train)`) and `Epoch(test)` have not been
recorded; their lines are left to the other parsers, as before.
"""

from __future__ import annotations

import re

from epochix.models import RawMetric
from epochix.parsers.base import ParserContext, claim
from epochix.parsers.registry import register_parser

# "12/07 11:34:10 - mmengine - INFO - " — MMEngine's MMFormatter.
_STAMP = re.compile(r"^\d{2}/\d{2} \d{2}:\d{2}:\d{2} - mmengine - [A-Z]{4,8} - ")
# "Epoch(train) [1][10/32]" — the split, the epoch from 1, the iteration.
_ROW = re.compile(r"Epoch\((train|val)\) {1,4}\[(\d{1,7})\]\[\s{0,9}(\d{1,9})/(\d{1,9})\]")
# Rows of a kind no recording has shown: left to the other parsers.
_UNRECORDED = re.compile(r"(?:Iter\(\w{1,8}\)|Epoch\(test\)) {1,4}\[")
# "  loss: 2.2621" — a name, a number; "eta: 0:01:01" is no number.
_PAIR = re.compile(
    r"(?<=\s)([A-Za-z][\w/.@-]{0,63}):\s{1,8}([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d{1,4})?)(?=\s|$)"
)
# How long an iteration took, its data loading, and the GPU memory in use.
_TIMERS = frozenset({"time", "data_time", "memory"})


@register_parser
class MMEngineParser:
    name = "mmengine"
    priority = 85

    def sniff(self, sample_lines: list[str]) -> float:
        stamped = sum(1 for line in sample_lines if _STAMP.match(line))
        return 0.95 if stamped >= 2 else 0.0

    def parse_line(self, line: str, ctx: ParserContext) -> list[RawMetric]:
        stamp = _STAMP.match(line)
        if stamp is None:
            return []
        message = line[stamp.end() :]
        row = _ROW.match(message)
        if row is None:
            if _UNRECORDED.match(message):
                return []
            return claim(ctx)  # the run describing itself
        split = row.group(1)
        epoch, done, of = int(row.group(2)), int(row.group(3)), int(row.group(4))
        pairs = [
            (key, float(value))
            for key, value in _PAIR.findall(message[row.end() :])
            if key not in _TIMERS
        ]
        if split == "train":
            if of > 0:
                ctx.current_epoch = epoch - 1 + done / of
                ctx.current_step = (epoch - 1) * of + done
            readings = pairs
        else:
            if not pairs:
                return claim(ctx)  # a validation pass caught part-way through
            ctx.current_epoch = float(epoch)
            readings = [(f"val_{key}", value) for key, value in pairs]
        return [
            RawMetric(
                seq=ctx.seq,
                epoch=ctx.current_epoch,
                step=ctx.current_step,
                key=key,
                value=value,
                parser_name=self.name,
                confidence=0.9,
            )
            for key, value in readings
        ] or claim(ctx)
