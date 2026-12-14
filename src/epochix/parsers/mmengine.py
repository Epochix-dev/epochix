"""MMEngine's logger: the training loop under OpenMMLab's libraries.

A recorded run (tests/fixtures/logs/mmengine_real.log, MMEngine 0.10.7's own
getting-started example) prints through one logger, every line stamped:

    12/14 12:39:56 - mmengine - INFO - Epoch(train) [1][10/32]  lr: 1.0000e-03
        eta: 0:00:26  time: 0.1757  data_time: 0.0251  memory: 159  loss: 2.1723
    12/14 12:39:58 - mmengine - INFO - Epoch(val) [1][10/10]    eta: 0:00:00
        time: 0.0374  data_time: 0.0179  memory: 159
    12/14 12:39:58 - mmengine - INFO - Epoch(val) [1][10/10]    accuracy: 88.3333
        data_time: 0.0179  time: 0.0374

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

An iteration-counted loop (tests/fixtures/logs/mmengine_iter_real.log, the
same example with `train_cfg=dict(by_epoch=False, ...)`) prints the same
rows without an epoch, and was read by nothing at all:

    12/14 11:01:12 - mmengine - INFO - Iter(train) [ 60/320]  lr: 1.0000e-03
        eta: 0:01:17  time: 0.0198  data_time: 0.0104  memory: 159  loss: 0.1438
    12/14 11:01:12 - mmengine - INFO - Saving checkpoint at 64 iterations
    12/14 11:01:12 - mmengine - INFO - Iter(val) [10/10]    accuracy: 94.6667
        data_time: 0.0095  time: 0.0393

* `Iter(train) [i/N]`: the run is counted in iterations, and this row is `i`
  of them in.
* `Iter(val) [i/N]`: the validation pass, its `[i/N]` the pass's own
  progress. The console never says at which iteration it ran, so its result
  is told at the last count the log stated: the checkpoint line when one
  came first (`Saving checkpoint at 64 iterations`, exact when the two
  intervals agree, as in the recording), otherwise the last training row,
  which can be up to a logging interval short of it.
* `Iter(test) [i/N]`: `runner.test()` after training, the finished model
  evaluated. It is no point in the run's training and is claimed unread.

An epoch-counted run's test loop prints `Epoch(test) [10/10]`, no epoch in
it (mmengine_real.log ends with one): claimed unread for the same reason.

`time`, `data_time` and `memory` time an iteration and measure the GPU; `eta`
is a clock (`0:00:20`) and is never a number. None of them is read. Every
other line the logger stamps is the run describing itself and is claimed.
"""

from __future__ import annotations

import re

from epochix.models import RawMetric
from epochix.parsers.base import ParserContext, claim, count_by
from epochix.parsers.registry import register_parser

# "12/07 11:34:10 - mmengine - INFO - " — MMEngine's MMFormatter.
_STAMP = re.compile(r"^\d{2}/\d{2} \d{2}:\d{2}:\d{2} - mmengine - [A-Z]{4,8} - ")
# "Epoch(train) [1][10/32]" — the split, the epoch from 1, the iteration.
_ROW = re.compile(r"Epoch\((train|val)\) {1,4}\[(\d{1,7})\]\[\s{0,9}(\d{1,9})/(\d{1,9})\]")
# "Iter(train) [ 60/320]" — an iteration-counted loop: the split, the count.
_ITER = re.compile(r"Iter\((train|val|test)\) {1,4}\[\s{0,9}(\d{1,9})/(\d{1,9})\]")
# "Saving checkpoint at 64 iterations" — how many have run, as the log says.
_SAVED_AT = re.compile(r"Saving checkpoint at (\d{1,9}) iterations$")
# "Epoch(test) [10/10]" — the test loop after training, no epoch in it.
_EPOCH_TEST = re.compile(r"Epoch\(test\) {1,4}\[")
# Rows of a kind no recording has shown: left to the other parsers.
_UNRECORDED = re.compile(r"Iter\(\w{1,8}\) {1,4}\[")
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
        it = _ITER.match(message)
        if it is not None:
            return self._iteration_row(it, message, ctx)
        saved = _SAVED_AT.match(message)
        if saved is not None:
            ctx.current_step = int(saved.group(1))
            count_by(ctx, "iteration", float(saved.group(1)))
            return claim(ctx)
        if _EPOCH_TEST.match(message):
            return claim(ctx)  # the finished model evaluated, after training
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

    def _iteration_row(
        self, it: re.Match[str], message: str, ctx: ParserContext
    ) -> list[RawMetric]:
        split = it.group(1)
        if split == "test":
            return claim(ctx)  # the finished model evaluated, after training
        pairs = [
            (key, float(value))
            for key, value in _PAIR.findall(message[it.end() :])
            if key not in _TIMERS
        ]
        if split == "train":
            ctx.current_step = int(it.group(2))
            count_by(ctx, "iteration", float(it.group(2)))
            readings = pairs
        else:
            if not pairs:
                return claim(ctx)  # a validation pass caught part-way through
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
