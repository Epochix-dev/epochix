"""Explain *why* one run beat another.

Every tool can overlay two curves. None of them says what the overlay means.
This assembles a plain-English account of the difference from facts the engine
already computes per run — the best value and the epoch it happened, whether a
run continued past its peak, whether it was still improving when it stopped.

Honesty rules, in order of precedence:

1. Runs measured on different primary metrics are **not comparable**, and this
   says so rather than comparing them anyway.
2. A gap smaller than the runs' own epoch-to-epoch movement is **not a result**.
   It is reported as no meaningful difference, never as a winner.
3. Nothing here implies causation. It reports what the curves did; it does not
   claim a hyperparameter caused it.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import TYPE_CHECKING

from epochix.story_engine.config_loader import active_grade_config
from epochix.story_engine.grade import metric_direction, metric_lower_better
from epochix.story_engine.messages import counter_words
from epochix.story_engine.narrator import _load_special

if TYPE_CHECKING:
    from collections.abc import Sequence

    from epochix.enums import TaskType
    from epochix.models import Counter, Run, StoryFrame
    from epochix.story_engine.config_loader import GradeConfig

# A gap must exceed this multiple of the runs' own median epoch-to-epoch
# movement before it is called a difference. Two runs of the same config
# routinely land a fraction of a point apart; that is noise, not a finding.
_NOISE_MULTIPLE = 1.0

# Below this relative change over the closing epochs, a run is treated as
# having settled rather than still climbing.
_STILL_IMPROVING_REL = 0.002


@dataclass(frozen=True)
class RunTrajectory:
    """The facts about one run that a comparison may honestly use."""

    name: str
    primary_metric: str
    values: list[tuple[float, float]]  # (epoch, value), in epoch order
    grade: str | None = None
    # What the first number of each pair counts (StoryFrame.counter).
    counter: Counter | None = None
    # Which way is better where the metric's name does not say: the
    # project's .epochix.yaml (grade.metric_direction), or None.
    direction: bool | None = None

    @property
    def lower_better(self) -> bool | None:
        """True when lower is better, False when higher is, None when nothing says.

        Read as higher-is-better when the name said nothing, so a run whose
        metric fell was "past its peak" and the higher of two was ranked
        ahead, on a metric where lower might be the goal.
        """
        named = metric_lower_better(self.primary_metric)
        return named if named is not None else self.direction

    @property
    def final_value(self) -> float:
        return self.values[-1][1]

    @property
    def final_epoch(self) -> float:
        return self.values[-1][0]

    @property
    def best(self) -> tuple[float, float] | None:
        """``(epoch, value)`` of this run's best point; None with no direction."""
        if self.lower_better is None:
            return None
        key = min if self.lower_better else max
        return key(self.values, key=lambda ev: ev[1])

    @property
    def noise(self) -> float:
        """Median absolute change between consecutive epochs."""
        deltas = [
            abs(self.values[i][1] - self.values[i - 1][1]) for i in range(1, len(self.values))
        ]
        return statistics.median(deltas) if deltas else 0.0

    def is_past_peak(self) -> bool:
        """True when the run ended meaningfully worse than its own best."""
        if self.best is None:
            return False
        best_epoch, best_value = self.best
        if best_epoch >= self.final_epoch:
            return False
        drop = self.final_value - best_value if self.lower_better else best_value - self.final_value
        return drop > self.noise

    def was_still_improving(self) -> bool:
        """True when the closing epochs were still moving in the good direction."""
        if len(self.values) < 4 or self.lower_better is None:
            return False
        window = self.values[-3:]
        change = window[0][1] - window[-1][1] if self.lower_better else window[-1][1] - window[0][1]
        scale = abs(window[0][1]) or 1.0
        return change / scale > _STILL_IMPROVING_REL


def _fmt(value: float) -> str:
    return f"{value:.4f}"


def _epoch(value: float) -> str:
    return str(int(value))


def _fill(template: str, **kwargs: str) -> str:
    for key, replacement in kwargs.items():
        template = template.replace("{" + key + "}", replacement)
    return template


def narrate_comparison(runs: list[RunTrajectory], locale: str = "en") -> str:
    """Explain the difference between runs, or why they cannot be compared."""
    usable = [r for r in runs if len(r.values) >= 2]
    if len(usable) < 2:
        return _load_special(
            "_compare_insufficient", locale, "Not enough of the runs have data to compare."
        )[0]

    metrics = {r.primary_metric for r in usable}
    if len(metrics) > 1:
        return _fill(
            _load_special(
                "_compare_incomparable",
                locale,
                "These runs measure different things ({metrics}), so their numbers "
                "are not comparable.",
            )[0],
            metrics=", ".join(sorted(metrics)),
        )

    lower_better = usable[0].lower_better
    # Highest first where nothing says which way is better: the gap is the
    # same, and no order is stated from it.
    ranked = sorted(usable, key=lambda r: r.final_value, reverse=lower_better is not True)
    winner, loser = ranked[0], ranked[-1]

    gap = abs(winner.final_value - loser.final_value)
    noise = max(winner.noise, loser.noise)

    if gap <= noise * _NOISE_MULTIPLE:
        # Name the two runs the gap is measured between, in the order given.
        # This named the first two runs given, so with three the sentence
        # could quote the best-to-worst gap between a pair it did not describe.
        pair = [r for r in usable if r is winner or r is loser]
        # The movement is from one reading to the next. That is one epoch only
        # where both runs count epochs; any other counter says "reading".
        counted = [r.counter for r in pair if r.counter not in (None, "epoch")]
        return _fill(
            counter_words(
                _load_special(
                    "_compare_noise",
                    locale,
                    "{a} and {b} finished within {gap} of each other ({metric}), which is "
                    "no larger than the {counter_to_counter} movement in either run. On "
                    "this evidence there is no meaningful difference between them.",
                )[0],
                counted[0] if counted else None,
                locale,
            ),
            a=pair[0].name,
            b=pair[1].name,
            gap=_fmt(gap),
            metric=winner.primary_metric,
        )

    if lower_better is None:
        # Nothing says which way is better, so no run is ahead of another.
        # The higher value was the winner, whatever the metric measured.
        separator = "، " if locale == "fa" else ", "
        return _fill(
            _load_special(
                "_compare_undirected",
                locale,
                "Nothing says whether {metric} is better higher or lower, so these runs "
                "are not ranked. They finished at {finals}.",
            )[0],
            metric=winner.primary_metric,
            finals=separator.join(f"{r.name} {_fmt(r.final_value)}" for r in usable),
        )

    parts = [
        _fill(
            _load_special(
                "_compare_win",
                locale,
                "{winner} finished ahead of {loser}: {win_value} against {lose_value} ({metric}).",
            )[0],
            winner=winner.name,
            loser=loser.name,
            win_value=_fmt(winner.final_value),
            lose_value=_fmt(loser.final_value),
            metric=winner.primary_metric,
        )
    ]

    peak = loser.best
    if peak is not None and loser.is_past_peak():
        best_epoch, best_value = peak
        recovered = abs(best_value - winner.final_value)
        parts.append(
            _fill(
                counter_words(
                    _load_special(
                        "_compare_pastpeak",
                        locale,
                        "{loser} peaked at {best} on {counter} {best_epoch} and ended "
                        "worse, at {lose_value}. Had it stopped at its best the gap would "
                        "have been {recovered} rather than {gap}.",
                    )[0],
                    loser.counter,
                    locale,
                ),
                loser=loser.name,
                best=_fmt(best_value),
                best_epoch=_epoch(best_epoch),
                lose_value=_fmt(loser.final_value),
                recovered=_fmt(recovered),
                gap=_fmt(gap),
            )
        )

    if winner.was_still_improving():
        parts.append(
            _fill(
                _load_special(
                    "_compare_stillimproving",
                    locale,
                    "{winner} was still improving when it stopped, so its result is "
                    "probably not its ceiling.",
                )[0],
                winner=winner.name,
            )
        )

    return " ".join(parts)


def told_on(frames: Sequence[object]) -> str | None:
    """The metric a run's story is told on, as its latest frame names it.

    A story can start on one metric and move to another: training accuracy
    until the first validation pass, a box loss until the first mAP. The grade
    belongs to the metric the run ended on, so that is the one a run is
    compared, tabulated and animated on. The dashboard reads it the same way
    (``latestPrimaryKey``). None when no frame names a metric.
    """
    for frame in reversed(frames):
        key = getattr(frame, "primary_metric", None)
        if key:
            return str(key)
    return None


def trajectory_from_frames(
    name: str,
    frames: list[object],
    grade: str | None = None,
    fallback_metric: str | None = None,
    task: TaskType | None = None,
    config: GradeConfig | None = None,
) -> RunTrajectory | None:
    """Build a trajectory from stored :class:`StoryFrame` records.

    Only the frames on the metric the story ended on (:func:`told_on`): an
    earlier frame can measure something else, and mixing them would compare
    two different quantities.

    That metric was once the one most frames carried. A run that validates
    late has more frames on what it started with, so a Lightning run graded A-
    on a validation accuracy of 0.876 at epoch 30 was tabulated as training
    accuracy 0.719 at epoch 9 and called not comparable with a run on
    validation accuracy, and two detection runs graded on mAP50 were ranked on
    their box loss. Of the 55 corpus logs that tell a story, 12 change metric
    once; the majority was the wrong one in 3, the latest in none.
    """
    told = told_on(frames)
    # No frame names a metric: frames can carry a value without one — every
    # run written before that name was stored on the frame does. Refusing here
    # made the comparison narrative come back *empty* rather than wrong, which
    # is worse: the feature looked absent instead of broken. The run record
    # still knows which metric these values are, when the caller passes it.
    if told is None and not fallback_metric:
        return None

    values: list[tuple[float, float]] = []
    counter: Counter | None = None
    for frame in frames:
        if told is not None and getattr(frame, "primary_metric", None) != told:
            continue
        epoch = getattr(frame, "epoch", None)
        value = getattr(frame, "primary_metric_value", None)
        if epoch is None or value is None:
            continue
        values.append((float(epoch), float(value)))
        counter = getattr(frame, "counter", None)

    if len(values) < 2:
        return None
    values.sort(key=lambda ev: ev[0])
    metric = told or fallback_metric or ""
    return RunTrajectory(
        name=name,
        primary_metric=metric,
        values=values,
        grade=grade,
        counter=counter,
        direction=metric_direction(metric, task, config),
    )


def run_labels(runs: Sequence[Run]) -> list[str]:
    """A name per run, with a short id suffix only where two names collide.

    Two runs of the same experiment usually carry the same name, and "X
    finished ahead of X" is correct and unreadable.
    """
    seen: dict[str, int] = {}
    for run in runs:
        label = run.name or run.id
        seen[label] = seen.get(label, 0) + 1
    return [
        f"{run.name or run.id} ({run.id[-4:]})"
        if seen[run.name or run.id] > 1
        else run.name or run.id
        for run in runs
    ]


def run_trajectories(
    entries: Sequence[tuple[Run, Sequence[StoryFrame]]],
) -> list[RunTrajectory | None]:
    """Each run's trajectory, labelled for a comparison; None where too short.

    A metric whose name does not say which way is better takes its direction
    from the project's ``.epochix.yaml``, as the story's grade does.
    """
    labels = run_labels([run for run, _ in entries])
    config = active_grade_config()
    return [
        trajectory_from_frames(
            label,
            list(frames),
            grade=run.final_grade.value if run.final_grade else None,
            # Frames written before the metric name was stored on them carry a
            # value and no key; the run record still knows what it is.
            fallback_metric=run.primary_metric,
            task=run.task_type,
            config=config,
        )
        for (run, frames), label in zip(entries, labels, strict=True)
    ]
