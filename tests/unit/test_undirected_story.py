"""A metric whose direction nothing gives is told, never judged.

Neither its name nor the project's ``.epochix.yaml`` says whether the metric
is better higher or lower. The grade already stood aside (no letter from its
improvement), but the story did not: phase, best and stall were all read as if
higher were better, so a falling metric was "worse than the best of 185 at
epoch 1" and a rising one was in its "Mastering phase". The one corpus log
told on such a metric (``catboost_real_flat_auc.log``) had a "New best"
milestone. Every reading is now told as its value and its change, and that no
reading is called better or worse than another.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from epochix.enums import TaskType
from epochix.models import MetricEvent
from epochix.story_engine import StoryEngine
from epochix.story_engine.config_loader import GradeConfig
from epochix.story_engine.messages import message
from epochix.story_engine.narrator import _load_special, states_a_change

_LOCALES = ("en", "fr", "fa")
_FALLING = [185.0, 170.0, 155.0, 140.0, 125.0, 110.0, 95.0, 80.0, 65.0, 50.0]
_RISING = list(reversed(_FALLING))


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


def _tell(engine: StoryEngine, key: str, values: list[float]) -> list[object]:
    frames = [f for seq, v in enumerate(values, 1) for f in engine.process_all(_event(key, v, seq))]
    assert len(frames) == len(values)
    return frames


def _engines(locale: str, run_id: str) -> list[tuple[StoryEngine, str]]:
    """A run with no task, and a run of a known task told on a named metric."""
    return [
        (StoryEngine(run_id=run_id, locale=locale), "widgets"),
        (
            StoryEngine(
                run_id=run_id,
                task=TaskType.REINFORCEMENT,
                primary_metric="ep_len_mean",
                locale=locale,
            ),
            "ep_len_mean",
        ),
    ]


@pytest.mark.parametrize("locale", _LOCALES)
@pytest.mark.parametrize("values", [_FALLING, _RISING], ids=["falling", "rising"])
@pytest.mark.parametrize("run_id", ["a", "b", "c", "d"])
def test_every_reading_is_told_and_none_is_judged(
    locale: str, values: list[float], run_id: str
) -> None:
    after = message("next_undirected", locale)
    for engine, key in _engines(locale, run_id):
        frames = _tell(engine, key, values)
        for i, frame in enumerate(frames):
            told = frame.narrative  # type: ignore[attr-defined]
            assert told.endswith(after), told
            assert f"{values[i]:.4f}" in told
            if i:
                assert f"{values[i] - values[i - 1]:+.4f}" in told, told
            assert frame.milestones == []  # type: ignore[attr-defined]
            assert frame.grade_basis is None  # type: ignore[attr-defined]
            assert frame.grade_note is None  # type: ignore[attr-defined]


@pytest.mark.parametrize("locale", _LOCALES)
def test_each_language_can_tell_a_first_reading_and_a_change(locale: str) -> None:
    templates = _load_special("_undirected", locale, "")
    assert any(states_a_change(t) for t in templates)
    assert any(not states_a_change(t) for t in templates)


@pytest.mark.parametrize("values", [_FALLING, _RISING], ids=["falling", "rising"])
def test_the_phase_does_not_follow_a_direction_it_was_not_given(values: list[float]) -> None:
    """With the run's length unknown, phase moves only on improvement, and an
    undirected metric has none: a rising metric is not walked to Mastering."""
    frames = _tell(StoryEngine(run_id="r"), "widgets", values)
    assert {f.phase for f in frames} == {frames[0].phase}  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    "config",
    [
        GradeConfig(lower_better_override={"custom": True}),
        GradeConfig(metric_thresholds={"widgets": {"A": 60.0, "B": 100.0, "C": 150.0}}),
    ],
    ids=["lower_better", "bands"],
)
def test_the_projects_file_gives_it_a_direction(config: GradeConfig) -> None:
    after = message("next_undirected", "en")
    engine = StoryEngine(run_id="r", grade_config=config)
    frames = _tell(engine, "widgets", _FALLING)

    assert not any(f.narrative.endswith(after) for f in frames)  # type: ignore[attr-defined]
    assert any(m.kind == "best_so_far" for f in frames for m in f.milestones)  # type: ignore[attr-defined]
    assert frames[-1].grade_basis is not None  # type: ignore[attr-defined]
