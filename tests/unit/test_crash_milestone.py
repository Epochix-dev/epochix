"""A run whose log ends in a crash does not end on "Training completed."

Every run ended on that milestone, because it was added wherever the stream
ended. tests/fixtures/logs/detectron2_gpu_real.log stops on Python's traceback
for `FloatingPointError` at iteration 992, and interrupted.log on
`KeyboardInterrupt`; both were told as completed. They now end on
`training_stopped`, naming the exception, in both engines (corpus_truth.json
pins each log's milestones for both).
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from epochix.enums import TaskType
from epochix.exporters._pdf_render import milestone_in_english
from epochix.ingester.file_batch import FileBatchIngester
from epochix.models import Milestone
from epochix.pipeline import run_pipeline
from epochix.server.hub import Hub
from epochix.store.sqlite_store import RunStore
from epochix.story_engine.crash import CrashWatch
from epochix.story_engine.messages import MESSAGES
from epochix.story_engine.milestones import MilestoneTracker

ROOT = Path(__file__).resolve().parents[2]
TRUTH = json.loads((ROOT / "tests/fixtures/corpus_truth.json").read_text("utf-8"))
TRACEBACK = "Traceback (most recent call last):"
FRAME = '  File "train.py", line 87, in <module>'


def _watched(*lines: str | tuple[str, bool]) -> str | None:
    """The error a CrashWatch holds after *lines*; a tuple's flag is `read`."""
    watch = CrashWatch()
    for line in lines:
        text, read = line if isinstance(line, tuple) else (line, False)
        watch.feed(text, read=read)
    return watch.error


class TestTheWatch:
    def test_an_exception_with_no_message(self) -> None:
        assert _watched(TRACEBACK, FRAME, "    trainer.fit(model)", "KeyboardInterrupt") == (
            "KeyboardInterrupt"
        )

    def test_an_exception_whose_message_runs_on(self) -> None:
        """Detectron2's: the loss dict is the message's second line."""
        assert (
            _watched(
                TRACEBACK,
                FRAME,
                "FloatingPointError: Loss became infinite or NaN at iteration=992!",
                "loss_dict = {'loss_cls': np.float64(nan), 'loss_box_reg': np.float64(nan)}",
            )
            == "FloatingPointError"
        )

    def test_a_qualified_name(self) -> None:
        assert _watched(TRACEBACK, FRAME, "torch.OutOfMemoryError: CUDA out of memory.") == (
            "torch.OutOfMemoryError"
        )

    def test_a_traceback_the_run_carried_on_after_is_not_where_it_stopped(self) -> None:
        """Detectron2 logs the same error once, caught, before its last row."""
        assert _watched(TRACEBACK, FRAME, "FloatingPointError: x", ("iter: 992 loss", True)) is None

    def test_the_last_of_two_chained_exceptions(self) -> None:
        assert (
            _watched(
                TRACEBACK,
                FRAME,
                "ValueError: bad",
                "",
                "During handling of the above exception, another exception occurred:",
                "",
                TRACEBACK,
                FRAME,
                "RuntimeError: worse",
            )
            == "RuntimeError"
        )

    @pytest.mark.parametrize(
        "lines",
        [
            # A log cut off inside the traceback names no error.
            (TRACEBACK, FRAME),
            # A line that is not an exception's ends the traceback, naming none.
            (TRACEBACK, FRAME, "[12/20 22:07:32 d2.engine.hooks]: Total training time"),
            (TRACEBACK, FRAME, "loss = 0.5"),
            # Nothing that is not Python's own traceback.
            ("Epoch 4/100:  45%|===>   | 112/250, loss=1.34", "KeyboardInterrupt"),
            ("RuntimeError: printed by the script, not raised",),
        ],
    )
    def test_what_is_not_a_crash(self, lines: tuple[str, ...]) -> None:
        assert _watched(*lines) is None


class TestTheMilestone:
    @pytest.mark.parametrize("locale", sorted(MESSAGES))
    def test_it_names_the_error_in_every_language(self, locale: str) -> None:
        tracker = MilestoneTracker(run_id="r", task=TaskType.CLASSIFICATION, locale=locale)
        last = tracker.finalize(5, 3.0, stopped_on="KeyboardInterrupt")[-1]
        assert last.kind == "training_stopped"
        assert "KeyboardInterrupt" in last.message
        assert last.message != MESSAGES[locale]["ms_complete"]

    def test_a_run_that_did_not_crash_still_completes(self) -> None:
        tracker = MilestoneTracker(run_id="r", task=TaskType.CLASSIFICATION)
        last = tracker.finalize(5, 3.0)[-1]
        assert (last.kind, last.message) == ("training_complete", "Training completed.")

    @pytest.mark.parametrize("locale", sorted(MESSAGES))
    def test_a_report_in_english_names_the_error(self, locale: str) -> None:
        """The PDF's English fallback builds the sentence again; the error's
        name is read from the stored one, in whatever language it is."""
        tracker = MilestoneTracker(run_id="r", task=TaskType.CLASSIFICATION, locale=locale)
        m = tracker.finalize(5, 3.0, stopped_on="torch.OutOfMemoryError")[-1]
        assert milestone_in_english(m, None) == (
            "Training stopped on an error: torch.OutOfMemoryError."
        )

    def test_a_report_in_english_without_the_name_still_says_it_stopped(self) -> None:
        m = Milestone(run_id="r", seq=6, kind="training_stopped", epoch=3.0, value=None, message="")
        assert milestone_in_english(m, None) == "Training stopped on an error."


def _last_milestone(name: str) -> Milestone:
    store = RunStore(":memory:")
    path = ROOT / TRUTH[name]["path"]
    asyncio.run(
        run_pipeline(ingester=FileBatchIngester("r", str(path)), run_id="r", store=store, hub=Hub())
    )
    return store.get_milestones("r")[-1]


@pytest.mark.parametrize(
    ("name", "error"),
    [("detectron2_gpu_real.log", "FloatingPointError"), ("interrupted.log", "KeyboardInterrupt")],
)
def test_a_log_that_ends_in_a_crash_ends_on_it(name: str, error: str) -> None:
    last = _last_milestone(name)
    assert last.kind == "training_stopped"
    assert last.message == f"Training stopped on an error: {error}."


def test_only_a_log_that_ends_in_a_traceback_stops() -> None:
    """Every other corpus log ends on training_complete; the guard below
    fails if no log of either kind is left to check."""
    stopped = []
    for name, entry in TRUTH.items():
        kinds = [m["kind"] for m in entry.get("milestones", [])]
        if not kinds:
            continue
        text = (ROOT / entry["path"]).read_text("utf-8", errors="replace")
        ends_in_traceback = TRACEBACK in text
        if kinds[-1] == "training_stopped":
            stopped.append(name)
            assert ends_in_traceback, name
        else:
            assert kinds[-1] == "training_complete", name
    assert sorted(stopped) == ["detectron2_gpu_real.log", "interrupted.log"]
