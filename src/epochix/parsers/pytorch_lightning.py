from __future__ import annotations

import contextlib
import re
from typing import cast

from epochix.models import RawMetric
from epochix.normalizer.canonical_keys import canonicalize_key
from epochix.parsers.base import ParserContext, claim
from epochix.parsers.registry import register_parser

# Two shapes of progress line.
#
# What Lightning itself prints (its tqdm bar; epochs count from 0, no total):
#   Epoch 3: 100%|####| 148/148 [00:03<00:00, 38.67it/s, v_num=0, val_loss=1.660, val_acc=0.704]
#
# What a hand-written tqdm loop usually prints, and all this parser used to
# accept — so a real Lightning log matched nothing, and the universal parser
# skips progress bars by design: no metric, no frame, no story.
#   Epoch 3/10: 100%|████| 250/250 [00:12<00:00, loss=0.432, acc=0.867]
_EPOCH_HEADER = re.compile(r"Epoch\s+(\d{1,7})(?:/(\d{1,7})|(?=:))")
_PROGRESS_LINE = re.compile(r"Epoch\s+\d{1,7}(?:/\d{1,7})?:.{0,400}\|")
# "100%|#####| 148/148" — percent, done, total.
_BAR = re.compile(r"(\d{1,3})%\|[^|]{0,400}\|\s*(\d{1,12})/(\d{1,12})")
# The bar's own bracket: "[00:03<00:00, 38.67it/s, val_loss=1.660, ...]".
_POSTFIX = re.compile(r"\|\s*\d{1,12}/\d{1,12}\s*\[([^\]]{0,2000})\]")
_KV_PAIR = re.compile(r"(\w{1,64})\s*=\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)")
# Lines only Lightning prints. Its preamble (device report, model summary) and
# the validation bars between epochs outnumber the epoch lines, so counting
# epoch lines alone left a real log under the detection threshold.
_LIGHTNING_SIGN = re.compile(
    r"^GPU available: |^LOCAL_RANK: \d|\|\s*Name\s*\|\s*Type\s*\|\s*Params"
    r"|^Validation DataLoader \d|`Trainer\.fit` stopped"
)
_MAX_EPOCHS = re.compile(r"`max_epochs=(\d{1,7})` reached")
# A drawing of Lightning's own bar at the end of an epoch: "Epoch 3: 100%|".
_DONE_BAR_START = re.compile(r"^Epoch\s{1,8}\d{1,7}:\s{1,8}100%\|")
# Any drawing of it: "Epoch 3:  97%|".
_EPOCH_BAR_START = re.compile(r"^Epoch\s{1,8}\d{1,7}:\s{1,8}\d{1,3}%\|")
# Lightning's validation bar: "Validation DataLoader 0:  50%|", "Validation: 100%|".
_VALIDATION_BAR = re.compile(r"^Validation(?: DataLoader \d{1,3})?:\s{0,8}\d{1,3}%\|")
# A name logged in the validation loop, by the convention Lightning's own
# examples follow ("val_loss", "val_acc", "val_bleu"). By the name as printed:
# a canonical name says nothing of a metric it does not know.
_VALIDATION_NAME = re.compile(r"^(?:val|valid|validation|eval)_", re.IGNORECASE)


def done_bar_redraws(text: str) -> list[str] | None:
    """The drawings of Lightning's bars held in one line, or None.

    *text* is a line as it was written, carriage returns included: its
    finished epoch bar's drawings, its validation bar's, and the epoch bar's
    drawing before each validation bar (whose epoch the validation is), in
    order, the line's final state last whatever it is, because that is what
    a line is read as. None when the line holds no finished epoch bar before
    its end.

    Lightning draws a finished epoch's bar three times: when training is
    done, once validation is done, and once the epoch's training metrics are
    logged, after validation. Where a line ends depends on the validation
    bar, so a line's final state can be the drawing between the last two,
    holding this epoch's validation beside the epoch before's training
    metrics. In a recorded Lightning 1.9 run every line ended there, and
    every epoch's training loss was told one epoch late.
    """
    if "\r" not in text:
        return None
    segments = text.split("\r")
    if not any(_DONE_BAR_START.match(segment) for segment in segments[:-1]):
        return None
    bars = [
        segment
        for segment, after in zip(segments[:-1], segments[1:], strict=True)
        if _DONE_BAR_START.match(segment)
        or _VALIDATION_BAR.match(segment)
        or (_EPOCH_BAR_START.match(segment) and _VALIDATION_BAR.match(after))
    ]
    # Lightning's stop notice, the only place it states the run's length,
    # lands on the bar's last drawing; the last epoch's validation is told
    # from a drawing before it. Read first, it is known for that epoch too.
    stopped = _MAX_EPOCHS.search(segments[-1])
    notice = [stopped.group(0)] if stopped else []
    return [*notice, *bars, segments[-1]]


def _fresh(
    pairs: list[tuple[str, str]], epoch: float, first_drawing: bool, ctx: ParserContext
) -> list[tuple[str, str, float]]:
    """What a drawing of Lightning's bar says that it has not said, and of
    which epoch.

    The bar keeps every value until it is logged again, and validation and
    the training metrics are logged at different times: a finished epoch's
    bar shows the epoch before's results, then this epoch's validation
    beside the epoch before's training metrics, then this epoch's training
    metrics too. Read whole, the middle drawing told the epoch before's
    training loss as this one's. So each set is told once, when it is new:

    - the validation readings are the results of the validation run under
      the bar of the epoch before them (the validation under "Epoch 6" is
      epoch 7's), told on the first drawing after that validation bar that
      shows them: one whose validation changed, or any but an epoch's first
      drawing, which can be drawn after the validation bar and still show
      the epoch before's (the last epoch of a recorded run). A recorded
      run's validation read 1.050 and 0.822 two epochs running;
    - the others when they change, and on an epoch's first drawing, which
      shows the whole of the epoch before's results.

    A run whose validation bar is hidden has its validation readings told
    as the others are.
    """
    shown = cast("dict[str, dict[str, str]]", ctx.extra.get("pl_shown", {}))
    validation = {k: v for k, v in pairs if _VALIDATION_NAME.match(k)}
    rest = {k: v for k, v in pairs if k not in validation}
    sets = {"validation": validation, "rest": rest}
    ctx.extra["pl_shown"] = sets
    when: dict[str, float] = {}
    if validation:
        changed = validation != shown.get("validation")
        validated = cast("int | None", ctx.extra.get("pl_validating"))
        if validated is not None:
            if changed or not first_drawing:
                del ctx.extra["pl_validating"]
                when["validation"] = float(validated + 1)
        elif not ctx.extra.get("pl_saw_validation") and (changed or first_drawing):
            when["validation"] = epoch
    if rest and (first_drawing or rest != shown.get("rest")):
        when["rest"] = epoch
    told = cast("dict[str, float]", ctx.extra.setdefault("pl_told", {}))
    at: dict[str, float] = {}
    for name, told_at in when.items():
        if told.get(name) != told_at:
            told[name] = told_at
            at.update(dict.fromkeys(sets[name], told_at))
    return [(k, v, at[k]) for k, v in pairs if k in at]


# Not metrics: counters, tqdm's rate, the logger's version number, and the
# stopping condition Lightning appends to the last line.
_SKIP_KEYS = frozenset({"epoch", "step", "it", "v_num", "max_epochs", "max_steps"})


@register_parser
class PLParser:
    name = "pytorch_lightning"
    priority = 90

    def sniff(self, sample_lines: list[str]) -> float:
        if any(_LIGHTNING_SIGN.search(line) for line in sample_lines) and any(
            _PROGRESS_LINE.search(line) for line in sample_lines
        ):
            return 0.92
        matches = sum(1 for line in sample_lines if _PROGRESS_LINE.search(line))
        return min(matches / max(len(sample_lines), 1) * 3, 0.95)

    def parse_line(self, line: str, ctx: ParserContext) -> list[RawMetric]:
        if _VALIDATION_BAR.match(line):
            # A validation of the epoch whose bar is on screen (see _fresh).
            ctx.extra["pl_saw_validation"] = True
            if ctx.extra.get("pl_on_screen") is not None:
                ctx.extra["pl_validating"] = ctx.extra["pl_on_screen"]
            return []
        m = _EPOCH_HEADER.search(line)
        stopped = _MAX_EPOCHS.search(line)
        if stopped and not (m and m.group(2) is not None):
            ctx.total_epochs = int(stopped.group(1))
        if not m:
            if stopped:
                return claim(ctx)  # the run's length, and nothing else
            # No epoch header → this is not a training-progress line. Skip
            # metric extraction so config/trailer lines such as
            # "`Trainer.fit` stopped: `max_epochs=30` reached." aren't parsed
            # as bogus 'custom' metrics.
            return []

        printed = int(m.group(1))
        hand_written = m.group(2) is not None
        if hand_written:
            ctx.total_epochs = int(m.group(2))

        bar = _BAR.search(line)
        postfix = _POSTFIX.search(line)
        # Metrics live in the bar's bracket; anything after it is other output
        # that landed on the same line.
        text = postfix.group(1) if postfix else line
        pairs = [
            (kv.group(1), kv.group(2))
            for kv in _KV_PAIR.finditer(text)
            if kv.group(1).lower() not in _SKIP_KEYS
        ]

        told: list[tuple[str, str, float]]
        if hand_written:
            epoch = float(printed)
            told = [(k, v, epoch) for k, v in pairs]
        else:
            ctx.extra["pl_on_screen"] = printed
            if bar is not None and bar.group(2) != bar.group(3):
                return claim(ctx)  # a bar caught mid-epoch is not an epoch's result
            # Lightning's bar for epoch N carries the values logged at the end
            # of the epoch before it: validation runs after the bar reaches
            # 100%, and epoch-level training metrics are logged after that. So
            # counted from 0 as printed, "Epoch N" shows epoch N-1's results —
            # which, counted from 1, is simply epoch N. The last epoch has no
            # next bar; Lightning redraws its own line once validation is done,
            # so a second complete "Epoch N" with different values is N+1.
            values = tuple(pairs)
            first_drawing = ctx.extra.get("pl_printed") != printed
            if not first_drawing:
                if ctx.extra.get("pl_values") == values:
                    return claim(ctx)  # the same line, drawn again
                epoch = float(printed + 1)
            else:
                epoch = float(printed)
            ctx.extra["pl_printed"], ctx.extra["pl_values"] = printed, values
            # Lightning 1.x puts its own `loss=` on the bar: a running mean of
            # the last batches' losses, which nobody logged. Beside a logged
            # training loss (`train_loss=`) it is not the training loss, and
            # read first it was kept as one: every epoch's training loss in a
            # recorded run was the running mean, not what its CSVLogger wrote.
            # With nothing else naming the training loss it is the only one.
            if any(k != "loss" and canonicalize_key(k) == "train_loss" for k, _ in pairs):
                pairs = [(k, v) for k, v in pairs if k != "loss"]
            told = _fresh(pairs, epoch, first_drawing, ctx)
            if not told:
                ctx.current_epoch = epoch
                return claim(ctx)  # nothing the bar had not shown
        ctx.current_epoch = epoch

        metrics: list[RawMetric] = []
        for key, val, at in told:
            with contextlib.suppress(ValueError):
                metrics.append(
                    RawMetric(
                        seq=ctx.seq,
                        epoch=at,
                        step=ctx.current_step,
                        key=key,
                        value=float(val),
                        parser_name=self.name,
                        confidence=0.90,
                    )
                )
        return metrics
