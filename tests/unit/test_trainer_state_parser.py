"""The Hugging Face Trainer's trainer_state.json, line by line
(parsers/trainer_state.py).

The lines are copied from the recorded file
(tests/fixtures/logs/huggingface_trainer_state_real.json). Where a test needs
an entry no recording has, a loss that diverged, it changes one value of a
recorded entry and says so. The lines are fed to the parser directly, so they
are recorded for the extension's replay (parsers.golden.json): each test
starts from an empty context.
"""

from __future__ import annotations

from pathlib import Path

from epochix.models import RawMetric
from epochix.parsers.base import LINE_CLAIMED, ParserContext
from epochix.parsers.registry import detect_parser
from epochix.parsers.trainer_state import TrainerStateParser

LOGS = Path(__file__).resolve().parents[1] / "fixtures" / "logs"

TOP = [
    "{",
    '  "best_global_step": null,',
    '  "best_metric": null,',
    '  "epoch": 10.0,',
    '  "global_step": 430,',
]
OPENS = '  "log_history": ['
TRAIN = [
    "    {",
    '      "epoch": 1.0,',
    '      "grad_norm": 2.584275722503662,',
    '      "learning_rate": 0.0027069767441860464,',
    '      "loss": 1.9245969195698582,',
    '      "step": 43',
    "    },",
]
EVAL = [
    "    {",
    '      "epoch": 1.0,',
    '      "eval_accuracy": 0.8177777777777778,',
    '      "eval_loss": 1.3678773641586304,',
    '      "eval_runtime": 0.0446,',
    '      "eval_samples_per_second": 10095.458,',
    '      "eval_steps_per_second": 89.737,',
    '      "step": 43',
    "    },",
]
SUMMARY = [
    "    {",
    '      "epoch": 10.0,',
    '      "step": 430,',
    '      "total_flos": 0.0,',
    '      "train_loss": 0.505941458635552,',
    '      "train_runtime": 17.29,',
    '      "train_samples_per_second": 779.064,',
    '      "train_steps_per_second": 24.87',
    "    }",
]
CLOSES = "  ],"
AFTER = ['  "logging_steps": 500,', '  "max_steps": 430,', '  "num_train_epochs": 10,']


def _read(line: str, ctx: ParserContext) -> tuple[list[RawMetric], bool]:
    """The line's readings, and whether it was claimed as the parser's own."""
    ctx.seq += 1
    got = TrainerStateParser().parse_line(line, ctx)
    return got, bool(ctx.extra.pop(LINE_CLAIMED, False))


def _read_all(lines: list[str], ctx: ParserContext) -> list[list[RawMetric]]:
    return [_read(line, ctx)[0] for line in lines]


def test_the_keys_before_the_history_are_claimed_and_read_nothing() -> None:
    """`epoch` and `global_step` say where the run stopped, not how it went."""
    ctx = ParserContext(run_id="t")
    for line in [*TOP, OPENS]:
        assert _read(line, ctx) == ([], True), line
    assert ctx.current_epoch is None


def test_an_entry_is_read_when_it_closes() -> None:
    ctx = ParserContext(run_id="t")
    _read_all([*TOP, OPENS], ctx)
    got = _read_all(TRAIN, ctx)
    assert all(not read for read in got[:-1])
    assert {m.key: m.value for m in got[-1]} == {
        "grad_norm": 2.584275722503662,
        "learning_rate": 0.0027069767441860464,
        "loss": 1.9245969195698582,
    }
    assert {(m.epoch, m.step, m.parser_name) for m in got[-1]} == {(1.0, 43, "trainer_state")}


def test_an_evaluation_reads_its_metrics_not_its_timings() -> None:
    ctx = ParserContext(run_id="t")
    _read_all([*TOP, OPENS, *TRAIN], ctx)
    read = _read_all(EVAL, ctx)[-1]
    assert {m.key: m.value for m in read} == {
        "eval_accuracy": 0.8177777777777778,
        "eval_loss": 1.3678773641586304,
    }


def test_the_summary_entry_is_claimed_and_read_nothing() -> None:
    """Its `train_loss` is the average over the whole run, as the console's."""
    ctx = ParserContext(run_id="t")
    _read_all([*TOP, OPENS, *TRAIN], ctx)
    got = [_read(line, ctx) for line in SUMMARY]
    assert all(read == ([], True) for read in got)
    assert ctx.current_epoch == 10.0


def test_the_keys_after_the_history_are_claimed_and_read_nothing() -> None:
    ctx = ParserContext(run_id="t")
    _read_all([*TOP, OPENS, *TRAIN, CLOSES], ctx)
    for line in [*AFTER, "}"]:
        assert _read(line, ctx) == ([], True), line


def test_a_loss_written_as_nan_is_no_reading() -> None:
    """TRAIN with its loss as `json.dumps` writes one that diverged."""
    ctx = ParserContext(run_id="t")
    _read_all([*TOP, OPENS], ctx)
    entry = [line.replace("1.9245969195698582", "NaN") for line in TRAIN]
    read = _read_all(entry, ctx)[-1]
    assert {m.key for m in read} == {"grad_norm", "learning_rate"}


def test_an_entry_of_nothing_but_progress_is_claimed() -> None:
    """TRAIN with only its epoch and step kept: no reading, still this file's."""
    ctx = ParserContext(run_id="t")
    _read_all([*TOP, OPENS], ctx)
    entry = [TRAIN[0], TRAIN[1], TRAIN[5], TRAIN[6]]
    assert [_read(line, ctx) for line in entry][-1] == ([], True)
    assert (ctx.current_epoch, ctx.current_step) == (1.0, 43)


def test_the_sniff_needs_an_object_holding_a_log_history() -> None:
    parser = TrainerStateParser()
    assert parser.sniff([*TOP, OPENS, *TRAIN]) == 0.97
    assert parser.sniff(["", *TOP, OPENS]) == 0.97
    assert parser.sniff(TOP) == 0.0
    assert parser.sniff([OPENS, *TRAIN]) == 0.0


def test_the_recorded_file_chooses_this_parser() -> None:
    lines = (LOGS / "huggingface_trainer_state_real.json").read_text(encoding="utf-8").splitlines()
    assert detect_parser(lines[:200]).name == "trainer_state"


def test_no_other_file_of_the_corpus_chooses_this_parser() -> None:
    """Every console log and metrics file is still read by its own parser.

    Through detect_parser, not this parser's sniff: a sniff called from a
    test is recorded for the extension, and these are whole logs."""
    from tests.corpus import corpus_files

    others = [p for p in corpus_files() if p.suffix != ".json"]
    assert len(others) >= 50, "the corpus went missing"
    for path in others:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()[:200]
        assert detect_parser(lines).name != "trainer_state", path.name
