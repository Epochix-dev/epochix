"""Regression: a pathologically long log line must not hang the parser.

The key-capture groups in the metric regexes used an unbounded ``\\w+`` which
backtracks O(n²) on a long run of word characters before a missing delimiter —
a single 100k-char line (a tensor dump, base64 blob, …) froze the pipeline for
tens of seconds. Keys are now bounded to 64 chars so matching stays linear.
"""

from __future__ import annotations

import time

import pytest

from epochix.parsers.base import ParserContext
from epochix.parsers.detectron2 import Detectron2Parser
from epochix.parsers.keras_tensorflow import KerasParser
from epochix.parsers.metrics_file import MetricsFileParser
from epochix.parsers.mlx_lm import MLXLMParser
from epochix.parsers.mmengine import MMEngineParser
from epochix.parsers.progress_meter import ProgressMeterParser
from epochix.parsers.pytorch_lightning import PLParser
from epochix.parsers.step_bar import StepBarParser
from epochix.parsers.trainer_state import TrainerStateParser
from epochix.parsers.universal import UniversalParser

_PARSERS = [
    UniversalParser,
    KerasParser,
    PLParser,
    ProgressMeterParser,
    StepBarParser,
    MetricsFileParser,
    MMEngineParser,
    MLXLMParser,
    Detectron2Parser,
    TrainerStateParser,
]


def _time_parse(factory: type, line: str) -> float:
    """Best of three — a shared CI runner gets descheduled mid-measurement."""
    best = float("inf")
    for _ in range(3):
        parser = factory()
        ctx = ParserContext(run_id="t")
        start = time.perf_counter()
        parser.parse_line(line, ctx)  # must not raise or hang
        best = min(best, time.perf_counter() - start)
    return best


_LINES = {
    "digits": lambda n: "loss=" + "9" * (25_000 * n),  # digits are \w
    "words": lambda n: "a" * (25_000 * n) + " loss=0.5",
    "long_keys": lambda n: ("x" * 60 + "=1 ") * (500 * n),
    # "name value" pairs with no delimiter, on a row that opens with a counter.
    "leader_words": lambda n: "step 1: " + "a" * (25_000 * n) + " 0.5, loss 0.3",
    "leader_pairs": lambda n: "step 1: " + "train x " * (5_000 * n),
    "meter_row": lambda n: "Epoch: [0][1/2]" + chr(9) + "Loss 1.0 " * (5_000 * n),
    "step_bar": lambda n: "Steps:  10%|" + "#" * (25_000 * n) + "| 1/2 [",
    # A metrics file's header: one long name, then many short ones.
    "csv_name": lambda n: "epoch," + "x" * (25_000 * n),
    "csv_columns": lambda n: "epoch" + ",loss" * (5_000 * n),
    # An MMEngine row whose pairs never end, or whose name never does.
    "mmengine_pairs": lambda n: (
        "12/07 11:34:10 - mmengine - INFO - Epoch(train) [1][10/32] " + " loss: 1.0" * (5_000 * n)
    ),
    "mmengine_name": lambda n: (
        "12/07 11:34:10 - mmengine - INFO - Epoch(val) [1][10/10]  " + "a" * (25_000 * n)
    ),
    # A Detectron2 row whose pairs never end, or whose name never does; its
    # evaluation's names and values; an MLX-LM row that runs on.
    "detectron2_pairs": lambda n: (
        "[12/19 22:46:20 d2.utils.events]:  iter: 19 " + " loss: 1.0" * (5_000 * n)
    ),
    "detectron2_name": lambda n: (
        "[12/19 22:46:20 d2.utils.events]:  iter: 19  " + "a" * (25_000 * n)
    ),
    "detectron2_copypaste": lambda n: (
        "[12/19 22:46:20 d2.evaluation.testing]: copypaste: " + "AP," * (5_000 * n)
    ),
    "mlx_spaces": lambda n: "    10    2.695 ▼ " + " " * (25_000 * n) + "x",
    # A trainer_state.json key: a long name, or a value with no end.
    "json_name": lambda n: '  "' + "x" * (25_000 * n) + '": 1,',
    "json_value": lambda n: '  "loss": ' + "9" * (25_000 * n) + " ,",
}


@pytest.mark.parametrize("factory", _PARSERS, ids=lambda f: f.__name__)
@pytest.mark.parametrize("shape", list(_LINES), ids=list(_LINES))
def test_long_line_scales_linearly(factory: type, shape: str) -> None:
    """Catastrophic backtracking is *superlinear growth*, not slowness.

    This asserted a flat 1.0 s wall-clock budget and went red on a Windows CI
    runner that took 2.44 s — where the same input parses in 0.04 s locally and
    scales perfectly linearly. The test was measuring how busy the runner was,
    not how the regex behaves.

    Quadrupling the input multiplies a linear scan by ~4 and a quadratic
    blow-up by ~16, and that ratio holds however slow the machine is. The
    allowance below sits well clear of 4 and well under 16.
    """
    make = _LINES[shape]
    small = _time_parse(factory, make(1))
    large = _time_parse(factory, make(4))

    # The additive term keeps sub-millisecond baselines from making the ratio
    # meaningless; the multiplier is what actually catches backtracking.
    assert large < small * 9 + 0.05, (
        f"{factory.__name__} on {shape}: {small:.4f}s → {large:.4f}s for 4x the "
        f"input ({large / max(small, 1e-9):.1f}x). Linear would be ~4x; "
        f"quadratic backtracking ~16x."
    )


@pytest.mark.parametrize("factory", _PARSERS, ids=lambda f: f.__name__)
def test_a_pathological_line_never_hangs(factory: type) -> None:
    """A generous ceiling purely as a hang guard — a real ReDoS on these
    inputs took tens of seconds, so this catches it even on slow hardware
    without failing merely because the runner is loaded."""
    assert _time_parse(factory, ("x" * 60 + "=1 ") * 2000) < 20.0


def test_normal_line_still_parses() -> None:
    parser = UniversalParser()
    ctx = ParserContext(run_id="t")
    metrics = parser.parse_line("epoch=1 train_loss=0.5 val_loss=0.31 val_accuracy=0.92", ctx)
    keys = {m.key for m in metrics}
    assert {"train_loss", "val_loss", "val_accuracy"} <= keys


def test_key_at_length_limit_still_captured() -> None:
    parser = UniversalParser()
    ctx = ParserContext(run_id="t")
    key = "k" * 64  # exactly at the bound
    # An unrecognised name is released once it recurs (a single print is
    # indistinguishable from prose), so read it twice: both readings come out.
    assert parser.parse_line(f"{key}=0.5", ctx) == []
    metrics = parser.parse_line(f"{key}=0.6", ctx)
    assert [m.value for m in metrics if m.key == key] == [0.5, 0.6]


def test_keras_sniff_fast_on_long_digit_run() -> None:
    """The Keras progress-bar sniff regex (\\d+/\\d+ …) backtracked O(n²) on a
    long digit run — a 200k-digit line froze detection for ~12s."""
    line = "loss=" + "9" * 200_000
    start = time.perf_counter()
    KerasParser().sniff([line] * 5)
    # A hang guard, not a performance budget: the bug this covers took ~12 s,
    # so a loaded CI runner has room without the test crying wolf.
    assert time.perf_counter() - start < 20.0


def test_parse_architecture_fast_on_long_line() -> None:
    from epochix.parsers.architecture_parser import parse_architecture

    start = time.perf_counter()
    parse_architecture(["a" * 200_000, "X" * 200_000 + " summary: 100 params"])
    assert time.perf_counter() - start < 20.0  # hang guard, see above


def test_keras_progress_bar_still_detected() -> None:
    score = KerasParser().sniff(
        ["Epoch 1/50", "1563/1563 [====] - 10s - loss: 0.42 - accuracy: 0.87"]
    )
    assert score > 0.5  # a real keras log is still recognised
