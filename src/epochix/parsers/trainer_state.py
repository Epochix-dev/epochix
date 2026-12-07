"""The Hugging Face Trainer's `trainer_state.json`.

The Trainer keeps its own record of a run and writes it into every
checkpoint, and `trainer.save_state()` writes it into the output folder
(tests/fixtures/logs/huggingface_trainer_state_real.json, from the same run
as huggingface_trainer_state_real.log). It is JSON, indented as
`json.dumps(..., indent=2, sort_keys=True)` writes it, and its
`log_history` holds the dicts the console prints, one a line in the console
and one key a line here:

    "log_history": [
      {
        "epoch": 1.0,
        "grad_norm": 2.584275722503662,
        "learning_rate": 0.0027069767441860464,
        "loss": 1.9245969195698582,
        "step": 43
      },
      ...
    ],

Each entry is read when it closes, by the Hugging Face parser's own reading
of a logged dict (`read_logged`), so the file and the console cannot come to
read one run differently. The other keys of the file (`global_step`,
`num_train_epochs`, the callbacks' state) say how the run was set up and
where it stopped, not how it went; they are claimed and not read.

A value JSON cannot hold as a number is no reading: `NaN`, which `json.dumps`
writes for a loss that diverged, is not one either.
"""

from __future__ import annotations

import json
import re

from epochix.models import RawMetric
from epochix.parsers.base import ParserContext, claim
from epochix.parsers.huggingface import read_logged
from epochix.parsers.registry import register_parser

_HISTORY_OPENS = re.compile(r'^\s{0,40}"log_history":\s{0,8}\[\s*$')
# One key of an entry: '      "eval_loss": 1.3678773641586304,'.
_KEY_VALUE = re.compile(r'^\s{0,40}"([^"\\]{1,80})":\s{0,8}(.{0,200}?),?\s*$')

_IN_HISTORY = "trainer_state_in_history"
_ENTRY = "trainer_state_entry"


def _value(text: str) -> object:
    """A scalar as JSON writes it; None for anything else, NaN included."""
    try:
        return json.loads(text, parse_constant=lambda _constant: None)
    except json.JSONDecodeError:
        return None


@register_parser
class TrainerStateParser:
    name = "trainer_state"
    priority = 95

    def sniff(self, sample_lines: list[str]) -> float:
        lines = [line for line in sample_lines if line.strip()]
        if lines and lines[0].strip() == "{" and any(_HISTORY_OPENS.match(line) for line in lines):
            return 0.97
        return 0.0

    def parse_line(self, line: str, ctx: ParserContext) -> list[RawMetric]:
        stripped = line.strip()
        if not stripped:
            return []
        if not ctx.extra.get(_IN_HISTORY):
            if _HISTORY_OPENS.match(line):
                ctx.extra[_IN_HISTORY] = True
            return claim(ctx)  # how the run was set up, not how it went
        entry = ctx.extra.get(_ENTRY)
        if not isinstance(entry, dict):
            if stripped == "{":
                ctx.extra[_ENTRY] = {}
            elif stripped in ("]", "],"):
                ctx.extra[_IN_HISTORY] = False
            return claim(ctx)
        if stripped in ("}", "},"):
            del ctx.extra[_ENTRY]
            return read_logged(entry, ctx, self.name) or claim(ctx)
        pair = _KEY_VALUE.match(line)
        if pair:
            entry[pair.group(1)] = _value(pair.group(2))
        return claim(ctx)
