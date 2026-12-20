"""Detectron2's logger: `tools/train_net.py` and any `DefaultTrainer`.

A recorded run (tests/fixtures/logs/detectron2_real.log, a RetinaNet on
Detectron2's own 100-image COCO sample) stamps every record with the logger
that wrote it:

    [12/19 22:46:20 d2.utils.events]:  eta: 0:13:44  iter: 19  total_loss: 2.039
        loss_cls: 1.154  loss_box_reg: 0.932    time: 0.5521  last_time: 0.6420
        data_time: 0.0054  last_data_time: 0.0048   lr: 0.00047703
    [12/19 22:51:34 d2.evaluation.testing]: copypaste: Task: bbox
    [12/19 22:51:34 d2.evaluation.testing]: copypaste: AP,AP50,AP75,APs,APm,APl
    [12/19 22:51:34 d2.evaluation.testing]: copypaste: 0.0138,0.0359,0.0050,...

(The first is one line, wrapped here.) The same run's `output/log.txt`
(detectron2_logfile_real.log) holds the same records stamped
`[12/19 22:46:20] d2.utils.events INFO: `; both are read.

The universal parser read the losses, but saw no iteration, listed `eta`,
`time` and `max_mem` as metrics, and read the configuration the run prints
before it starts (`BASE_LR: 0.0025`, several hundred lines) as readings.

* `iter: N` rows: the losses (each the median of the last 20 iterations, as
  Detectron2 smooths them) and the learning rate, counted in iterations, at
  the number printed. `total_loss` is the loss being trained on, and is told
  as the training loss. The timers, `max_mem` and `eta` are not read.
* `copypaste:` rows: an evaluation, the task, then the names, then the values.
  They are percentages by construction, so they are stored as fractions here:
  the normalizer only divides a value above 1, and would have told the AP
  above, 0.0138%, as 1.38%. The boxes' `AP` and `AP50` are the mAP and mAP50 every detector
  reports; any other result keeps its task in its name, as Detectron2's own
  `metrics.json` does (`bbox/AP75`, `segm/AP`). A `nan` (no predictions yet,
  or no object of that size) is not a reading.
* A diverged run stops on `FloatingPointError: Loss became infinite or NaN at
  iteration=992!` (detectron2_gpu_real.log). Detectron2's logger prints that
  traceback before the row of the last iterations, so the count is taken from
  the line: the NaN under it broke at 992, not at the last row read (979).
* An evaluation never says at which iteration it ran, and is printed just
  before that iteration's own row. It is told at the last count the log
  stated, which can be up to a logging interval (20) short of it.

Everything else these loggers print is the run describing itself and is
claimed. So are the unstamped lines under a record that opens a block (the
environment table, the configuration, the model, the evaluation's own tables),
which end at the next stamp, and the COCO evaluator's unstamped summary.
"""

from __future__ import annotations

import re

from epochix.models import RawMetric
from epochix.parsers.base import ParserContext, claim, count_by
from epochix.parsers.registry import register_parser

# "[12/19 22:46:20 d2.utils.events]: " on the console, with "WARNING " before
# it for one; "[12/19 22:46:20] d2.utils.events INFO: " in output/log.txt.
_STAMP = re.compile(
    r"^(?:[A-Z]{4,8} )?\[\d{2}/\d{2} \d{2}:\d{2}:\d{2}"
    r"(?: ([\w.]{1,80})\]:|\] ([\w.]{1,80}) [A-Z]{4,8}:) ?"
)
# The libraries that log through Detectron2's logger.
_OURS = re.compile(r"^(?:detectron2|d2|fvcore|iopath)(?:\.|$)")
_ITER = re.compile(r"(?:^|\s)iter: (\d{1,9})(?=\s|$)")
# "  loss_cls: 1.154" — a name, a number; "max_mem: 3000M" is no number.
_PAIR = re.compile(
    r"(?<=\s)([A-Za-z][\w/.@-]{0,63}): ([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d{1,4})?)(?=\s|$)"
)
# The COCO evaluator's own summary, unstamped: the copypaste rows' numbers as
# fractions of 1, cut to three digits.
_COCO = re.compile(r"^ Average (?:Precision|Recall) {1,8}\((?:AP|AR)\) @\[")
_COPYPASTE = "copypaste: "
_DIVERGED = re.compile(r"^FloatingPointError: Loss became infinite or NaN at iteration=(\d{1,9})!")
_TASK = re.compile(r"^Task: ([\w-]{1,40})$")
_NUMBER = re.compile(r"^-?\d+\.\d+$")
# How long an iteration took and its data loading.
_TIMERS = frozenset({"iter", "time", "last_time", "data_time", "last_data_time"})
_BOX = {"AP": "mAP", "AP50": "mAP50"}

_BLOCK = "detectron2_block"
_EVAL_TASK = "detectron2_task"
_EVAL_NAMES = "detectron2_names"


@register_parser
class Detectron2Parser:
    name = "detectron2"
    priority = 85

    def sniff(self, sample_lines: list[str]) -> float:
        stamped = 0
        for line in sample_lines:
            stamp = _STAMP.match(line)
            if stamp is None:
                continue
            logger = stamp.group(1) or stamp.group(2)
            stamped += logger == "detectron2" or logger.startswith(("d2.", "detectron2."))
        return 0.95 if stamped >= 2 else 0.0

    def parse_line(self, line: str, ctx: ParserContext) -> list[RawMetric]:
        stamp = _STAMP.match(line)
        if stamp is None:
            diverged = _DIVERGED.match(line)
            if diverged is not None:
                ctx.current_step = int(diverged.group(1))
                count_by(ctx, "iteration", float(diverged.group(1)))
                return claim(ctx)
            # The rest of a record that opened a block: configuration, tables.
            return claim(ctx) if ctx.extra.get(_BLOCK) or _COCO.match(line) else []
        message = line[stamp.end() :].rstrip()
        ctx.extra[_BLOCK] = message.endswith((":", "..."))
        if _OURS.match(stamp.group(1) or stamp.group(2)) is None:
            return []  # somebody's own logger, set up with Detectron2's
        if message.startswith(_COPYPASTE):
            return self._evaluation(message[len(_COPYPASTE) :], ctx)
        row = _ITER.search(message)
        if row is None:
            return claim(ctx)
        ctx.current_step = int(row.group(1))
        count_by(ctx, "iteration", float(row.group(1)))
        return self._told(
            [
                ("train_loss" if key == "total_loss" else key, float(value))
                for key, value in _PAIR.findall(" " + message)
                if key not in _TIMERS
            ],
            ctx,
        )

    def _evaluation(self, row: str, ctx: ParserContext) -> list[RawMetric]:
        task = _TASK.match(row)
        if task is not None:
            ctx.extra[_EVAL_TASK] = task.group(1)
            ctx.extra.pop(_EVAL_NAMES, None)
            return claim(ctx)
        names = ctx.extra.pop(_EVAL_NAMES, None)
        if not isinstance(names, str):
            ctx.extra[_EVAL_NAMES] = row
            return claim(ctx)
        of = str(ctx.extra.get(_EVAL_TASK, ""))
        readings: list[tuple[str, float]] = []
        for key, value in zip(names.split(","), row.split(","), strict=False):
            if not _NUMBER.match(value):
                continue  # nan: nothing was predicted, or nothing to find
            name = _BOX.get(key) if of == "bbox" else None
            # The decimal point moved in the text: 88.33 is 0.8833 exactly.
            readings.append((name or f"{of}/{key}", float(f"{value}e-2")))
        return self._told(readings, ctx)

    def _told(self, readings: list[tuple[str, float]], ctx: ParserContext) -> list[RawMetric]:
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
