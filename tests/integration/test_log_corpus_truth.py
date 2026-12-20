"""Every log in the repository, through the real pipeline, against what it contains.

Two fixtures here (ansi_colors.log, mixed_frameworks.log) were never read by
any test, and both came out wrong. Driving the whole corpus found more:

* garbage.log — a web server's log — got a training story: "Response sent: 200"
  and "keys: 0.234" were filed under one name, "custom", and narrated as a
  model "past its best, 200.0 -> 0.234", graded F.
* fingerprint_matching.log, a headline demo, told 50 epochs as ONE reading: the
  Keras parser won detection on its "Epoch 15/50" lines and could not read the
  `train_loss=... EER=...` lines under them. It also charted the dataset sizes
  ("Train: 4200 | Val: 800").
* Every Keras / Lightning run's first frame was TRAINING accuracy and the rest
  validation accuracy — one chart, two series, and the baseline from the wrong
  one; a one-epoch run was graded on training accuracy.
* A tqdm "[00:12<00:00" became a metric named `00`; an orphaned colour code a
  metric named `1mloss`.

The expectations were reviewed against the files, not copied from a run: the
frame count is the number of epochs that print the story's metric, the value is
the last one the log prints, and the key set is exactly the metrics it reports.
A log added to demo/ or tests/fixtures/logs without an entry here fails.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from epochix.ingester.file_batch import FileBatchIngester
from epochix.pipeline import run_pipeline
from epochix.server.hub import Hub
from epochix.store.sqlite_store import RunStore
from tests.corpus import corpus_files

ROOT = Path(__file__).resolve().parents[2]
LOGS = {
    **{p.name: p for p in corpus_files()},
    "vscode-demo.log": ROOT / "epochix-vscode" / "media" / "demo.log",
}

# Reviewed expectations, shared with the VS Code extension's engine test
# (epochix-vscode/src/test/suite/corpusParity.test.ts): one truth, two engines.
TRUTH_FILE = ROOT / "tests" / "fixtures" / "corpus_truth.json"
TRUTH: dict[str, dict[str, Any]] = json.loads(TRUTH_FILE.read_text(encoding="utf-8"))


def test_every_log_has_an_expectation() -> None:
    assert len(LOGS) >= 39, "the corpus went missing"
    # At least one log must exercise the fold path, or the cross_validation
    # comparison below passes by comparing None with None everywhere.
    assert any(t["cross_validation"] for t in TRUTH.values())
    assert set(LOGS) == set(TRUTH)


def _run(
    path: Path,
) -> tuple[str, str | None, int, float | None, tuple[str, ...], float | None, str | None, object]:
    store = RunStore(":memory:")
    run = asyncio.run(
        run_pipeline(ingester=FileBatchIngester("c", str(path)), run_id="c", store=store, hub=Hub())
    )
    frames = store.get_story_frames("c")
    events = store.get_metric_events("c")
    last = frames[-1] if frames else None
    # The epoch the story's metric first appears at: a run whose first epochs
    # were told on a different series shows up here, not in the frame count.
    starts = [f.epoch for f in frames if last and f.primary_metric == last.primary_metric]
    return (
        run.task_type.value if run.task_type else "custom",
        last.primary_metric if last else None,
        len(frames),
        round(last.primary_metric_value, 4) if last else None,
        tuple(sorted({e.canonical_key for e in events})),
        min((e for e in starts if e is not None), default=None),
        # Why the final letter deserves less weight, if it does. Derived, but
        # both engines must reach it from the same log.
        last.grade_note if last else None,
        # Every setting's folds, kept for the reports and the dashboard's
        # Parameter search panel; the extension must collect the same.
        (run.config or {}).get("cross_validation"),
    )


@pytest.mark.parametrize("name", sorted(TRUTH))
def test_the_log_tells_what_it_contains(name: str) -> None:
    task, metric, frames, last_value, keys, from_epoch, grade_note, cv = _run(LOGS[name])
    want = TRUTH[name]
    assert (ROOT / want["path"]).resolve() == LOGS[name].resolve()
    assert keys == tuple(want["keys"]), f"metrics stored: {keys}"
    assert (task, metric) == (want["task"], want["metric"])
    assert frames == want["frames"]
    assert last_value == want["last_value"]
    assert from_epoch == want["metric_from_epoch"]
    assert grade_note == want["grade_note"]
    assert cv == want["cross_validation"]


@pytest.mark.parametrize("name", sorted(TRUTH))
def test_the_final_letter_and_phase(name: str) -> None:
    """The grade and phase the story ends on — pinned for both engines.

    The extension's grading, direction and phase logic was ported by hand and
    had drifted (a single bounded reading placed in AWAKENING, an unclamped
    improvement ratio). Its function-level parity is grading.golden.json;
    this is the same check through the whole engine, on every real log.
    """
    store = RunStore(":memory:")
    asyncio.run(
        run_pipeline(
            ingester=FileBatchIngester("c", str(LOGS[name])), run_id="c", store=store, hub=Hub()
        )
    )
    frames = store.get_story_frames("c")
    last = frames[-1] if frames else None
    want = TRUTH[name]
    assert (last.grade.value if last else None) == want["final_grade"]
    assert (last.grade_basis if last else None) == want["final_grade_basis"]
    assert (last.phase.value if last else None) == want["final_phase"]


@pytest.mark.parametrize("name", sorted(TRUTH))
def test_what_the_run_counts_by(name: str) -> None:
    """A boosting round, an iteration and a step were each told as an epoch.

    Every frame of a log counts by the one thing its truth entry names — a
    recorded nanoGPT run by steps, although its `iter` rows share the slot —
    and a frame with nothing in its epoch slot counts by nothing.
    """
    store = RunStore(":memory:")
    asyncio.run(
        run_pipeline(
            ingester=FileBatchIngester("c", str(LOGS[name])), run_id="c", store=store, hub=Hub()
        )
    )
    frames = store.get_story_frames("c")
    want = TRUTH[name]["counter"]
    assert {f.counter for f in frames} == ({want} if frames else set())
    assert all((f.counter is None) == (f.epoch is None) for f in frames)


def test_the_corpus_has_a_run_of_each_kind_it_can() -> None:
    # Or the test above passes on "epoch" alone.
    kinds = {t["counter"] for t in TRUTH.values()}
    assert {"epoch", "round", "step", None} <= kinds, kinds


@pytest.mark.parametrize("name", sorted(TRUTH))
def test_the_milestones(name: str) -> None:
    """Every milestone the run reaches, in order — pinned for both engines.

    The extension's engine raised a set of its own (a first reading, grade and
    phase changes) and none of these, so the same log listed one set of
    milestones in VS Code and another in the browser and the reports.
    """
    store = RunStore(":memory:")
    asyncio.run(
        run_pipeline(
            ingester=FileBatchIngester("c", str(LOGS[name])), run_id="c", store=store, hub=Hub()
        )
    )
    got = [
        {
            "kind": m.kind,
            "epoch": m.epoch,
            "value": None if m.value is None else round(m.value, 4),
            "message": m.message,
        }
        for m in store.get_milestones("c")
    ]
    assert got == TRUTH[name]["milestones"]


def test_the_milestone_expectations_are_not_empty() -> None:
    """The comparison above passes vacuously if every list is empty."""
    kinds = {m["kind"] for t in TRUTH.values() for m in t["milestones"]}
    assert {
        "best_so_far",
        "first_above_90",
        "biggest_jump",
        "training_complete",
        "training_stopped",
    } <= kinds
    # One story per told run, and its end said once: completed, or stopped on
    # an error.
    for name, t in TRUTH.items():
        ends = [
            m for m in t["milestones"] if m["kind"] in ("training_complete", "training_stopped")
        ]
        assert len(ends) == (1 if t["frames"] else 0), name
        assert len({m["kind"] for m in t["milestones"]}) == len(t["milestones"]), name


def test_one_story_metric_per_run() -> None:
    """The first frame is not a different series from the rest."""
    for name in ("pytorch_lightning_30ep.log", "keras_short.log", "pl_high_accuracy.log"):
        store = RunStore(":memory:")
        asyncio.run(
            run_pipeline(
                ingester=FileBatchIngester("s", str(LOGS[name])), run_id="s", store=store, hub=Hub()
            )
        )
        assert {f.primary_metric for f in store.get_story_frames("s")} == {"val_accuracy"}, name
