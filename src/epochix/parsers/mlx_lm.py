"""MLX-LM's training table: `mlx_lm.lora`.

A recorded run (tests/fixtures/logs/mlx_lm_real.log, MLX-LM 0.32.2 fine-tuning
a small model on its default data) prints a table, coloured even in a file:

      iter   train_loss     tok/s     tokens
         1    val 3.146    26.84s
        10    2.695 ▼       25      0.9k
        40    2.144 ▲       22      3.9k
       100    val 1.640    25.10s
      save  0000100_adapters.safetensors

Until it was recorded this project expected an older layout, `Iter 10: Train
loss 2.695, Learning Rate 1.000e-05, ...`, described from memory. Nothing has
shown that one here, and nothing here reads it.

* `N  LOSS ▼`: the mean training loss since the last report, at iteration N.
  The arrow is against the report before. The tokens per second and the tokens
  trained so far time the run and are not read.
* `N  val LOSS  SECONDSs`: the validation loss, at iteration N.
* `Test loss ..., Test ppl ...` after training (`--test`): the finished model
  evaluated. It is no point in the run's training and is claimed unread:
  `test loss` would have been told as one more validation reading.

The table's header names the format, so it decides.
"""

from __future__ import annotations

import re

from epochix.models import RawMetric
from epochix.parsers.base import ParserContext, claim, count_by
from epochix.parsers.registry import register_parser

_HEADER = re.compile(r"^\s{0,8}iter\s{1,8}train_loss\s{1,8}tok/s\s{1,8}tokens\s{0,8}$")
# "    10    2.695 ▼       25      0.9k"
_TRAIN = re.compile(
    r"^\s{0,12}(\d{1,9})\s{1,8}(\d{1,9}\.\d{3}) [▼▲]"
    r"\s{1,12}[\d,]{1,12}\s{1,12}[\d,.]{1,14}k\s{0,8}$"
)
# "     1    val 3.146    26.84s"
_VAL = re.compile(
    r"^\s{0,12}(\d{1,9})\s{1,8}val\s{1,8}(\d{1,9}\.\d{3})"
    r"\s{1,8}\d{1,9}\.\d{2}s\s{0,8}$"
)
# "Test loss 1.664, Test ppl 5.280."; "  save  0000100_adapters.safetensors";
# the box above the table; the bar that closes it.
_OTHER = re.compile(
    r"^\s{0,8}(?:Test loss |save\s{1,8}\S|[│╭╰]|Trainable parameters: "
    r"|(?:train|val)\s{1,8}[█▏▎▍▌▋▊▉░])"
)


@register_parser
class MLXLMParser:
    name = "mlx_lm"
    priority = 85

    def sniff(self, sample_lines: list[str]) -> float:
        return 0.95 if any(_HEADER.match(line) for line in sample_lines) else 0.0

    def parse_line(self, line: str, ctx: ParserContext) -> list[RawMetric]:
        row = _TRAIN.match(line)
        key = "train_loss"
        if row is None:
            row = _VAL.match(line)
            key = "val_loss"
        if row is None:
            return claim(ctx) if _OTHER.match(line) or _HEADER.match(line) else []
        ctx.current_step = int(row.group(1))
        count_by(ctx, "iteration", float(row.group(1)))
        return [
            RawMetric(
                seq=ctx.seq,
                epoch=ctx.current_epoch,
                step=ctx.current_step,
                key=key,
                value=float(row.group(2)),
                parser_name=self.name,
                confidence=0.9,
            )
        ]
