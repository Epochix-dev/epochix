"""A caller may name the metric a run is told by; the name is all they give.

``parse(..., primary_metric=)``, ``StoryCallback(primary_metric=)`` and
``LiveReporter(primary_metric=)`` hand the engine a name, and nothing else:
not its direction, not whether epochix knows it. Two things went wrong on that
path and nothing ran it:

* a name the engine does not know was canonicalised to ``custom``, a key no
  event carries (the normalizer files an unknown metric under its own name),
  so the run was told nothing at all, while the same log with no name was told
  on that very metric;
* a name with no known direction took the task's default, so a reinforcement
  run told on ``ep_len_mean`` was graded F for episodes that got shorter,
  which is the goal in some environments and a failure in others.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from epochix.enums import Grade, TaskType
from epochix.models import MetricEvent
from epochix.normalizer.canonical_keys import CANONICAL_SET
from epochix.sdk.parse import parse
from epochix.store.sqlite_store import RunStore
from epochix.story_engine import StoryEngine
from epochix.story_engine.config_loader import GradeConfig
from epochix.story_engine.grade import metric_lower_better


def _write(path: Path, lines: list[str]) -> Path:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _told(log: Path, tmp_path: Path, **kwargs: object) -> tuple[object, list[object]]:
    db = str(tmp_path / f"{log.stem}-{len(list(tmp_path.glob('*.db')))}.db")
    run = parse(log, db=db, **kwargs)  # type: ignore[arg-type]
    return run, RunStore(db_path=db).get_story_frames(run.id)


def test_a_metric_the_engine_does_not_know_is_told_when_named(tmp_path: Path) -> None:
    log = _write(
        tmp_path / "pearson.log",
        [
            f"Epoch {e}/10 - loss: {1.0 / e:.4f} - val_mae: {0.9 / e:.4f}"
            f" - val_pearson: {0.30 + 0.06 * e:.4f}"
            for e in range(1, 11)
        ],
    )
    run, frames = _told(log, tmp_path, task="regression", primary_metric="val_pearson")

    assert run.primary_metric == "val_pearson"  # type: ignore[attr-defined]
    assert [f.primary_metric for f in frames] == ["val_pearson"] * 10  # type: ignore[attr-defined]
    assert [round(f.primary_metric_value, 4) for f in frames] == [  # type: ignore[attr-defined]
        round(0.30 + 0.06 * e, 4) for e in range(1, 11)
    ]


def test_naming_an_unknown_metric_tells_what_leaving_it_unnamed_tells(tmp_path: Path) -> None:
    """A run that logs only the one metric is told on it unnamed; naming it
    must not change a frame."""
    log = _write(
        tmp_path / "only.log",
        [f"Epoch {e}/10 - val_pearson: {0.30 + 0.06 * e:.4f}" for e in range(1, 11)],
    )
    _, unnamed = _told(log, tmp_path)
    _, named = _told(log, tmp_path, primary_metric="val_pearson")

    assert len(unnamed) == 10

    def told(frames: list[object]) -> list[tuple[object, ...]]:
        return [
            (f.primary_metric, f.primary_metric_value, f.grade, f.grade_basis, f.phase)  # type: ignore[attr-defined]
            for f in frames
        ]

    assert told(named) == told(unnamed)


def _rl_log(tmp_path: Path) -> Path:
    return _write(
        tmp_path / "rl.log",
        [
            f"Epoch {e}/10 - ep_rew_mean: {20.0 * e:.1f} - ep_len_mean: {200.0 - 15 * e:.1f}"
            for e in range(1, 11)
        ],
    )


def test_a_named_metric_with_no_direction_is_not_graded_on_its_tasks(tmp_path: Path) -> None:
    log = _rl_log(tmp_path)
    run, frames = _told(log, tmp_path, task="reinforcement", primary_metric="ep_len_mean")

    assert len(frames) == 10
    assert {f.primary_metric for f in frames} == {"ep_len_mean"}  # type: ignore[attr-defined]
    assert [f.grade_basis for f in frames] == [None] * 10  # type: ignore[attr-defined]
    assert run.final_grade == Grade.INCOMPLETE  # type: ignore[attr-defined]

    # Not because the log cannot be graded: told on its reward, whose
    # direction is known, the same run is graded on its improvement.
    run, frames = _told(log, tmp_path, task="reinforcement")
    assert frames[-1].primary_metric == "ep_rew_mean"  # type: ignore[attr-defined]
    assert frames[-1].grade_basis == "improvement"  # type: ignore[attr-defined]
    assert run.final_grade not in (None, Grade.INCOMPLETE)  # type: ignore[attr-defined]


def _event(key: str, value: float, seq: int) -> MetricEvent:
    return MetricEvent(
        run_id="r",
        seq=seq,
        timestamp=datetime.now(tz=UTC),
        epoch=float(seq),
        canonical_key=key,
        raw_key=key,
        value=value,
    )


def _frames(engine: StoryEngine, key: str, values: list[float]) -> list[object]:
    return [f for seq, v in enumerate(values, 1) if (f := engine.process(_event(key, v, seq)))]


_UNDIRECTED = sorted(k for k in CANONICAL_SET if metric_lower_better(k) is None)


def test_the_engine_knows_names_with_no_direction() -> None:
    # The parametrised test below runs over this list; an empty one would
    # pass it by doing nothing.
    assert "ep_len_mean" in _UNDIRECTED


@pytest.mark.parametrize("task", [t for t in TaskType if t is not TaskType.CUSTOM])
@pytest.mark.parametrize("key", _UNDIRECTED)
def test_no_task_lends_its_direction_to_a_named_metric(task: TaskType, key: str) -> None:
    engine = StoryEngine(run_id="r", task=task, primary_metric=key)
    frames = _frames(engine, key, [10.0, 8.0, 6.0, 4.0, 3.0, 2.0, 1.5, 1.0])

    assert frames, f"{task.value} told nothing on {key}"
    assert [f.grade_basis for f in frames] == [None] * len(frames)  # type: ignore[attr-defined]


@pytest.mark.parametrize(("lower_better", "graded_well"), [(True, True), (False, False)])
def test_the_projects_file_can_say_which_way_a_named_metric_runs(
    lower_better: bool, graded_well: bool
) -> None:
    engine = StoryEngine(
        run_id="r",
        task=TaskType.REINFORCEMENT,
        primary_metric="ep_len_mean",
        grade_config=GradeConfig(lower_better_override={"reinforcement": lower_better}),
    )
    frames = _frames(engine, "ep_len_mean", [200.0, 170.0, 140.0, 110.0, 80.0, 50.0])

    assert frames[-1].grade_basis == "improvement"  # type: ignore[attr-defined]
    good = {Grade.A_PLUS, Grade.A, Grade.A_MINUS}
    assert (frames[-1].grade in good) is graded_well  # type: ignore[attr-defined]
