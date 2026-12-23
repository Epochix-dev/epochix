"""One run as a short JSON document, for a script or a coding agent.

`epochix run --json` printed a grade and a sentence: no value, no best, nothing
to say that the run had diverged or died. A caller deciding what to do next had
to read English for it, or take the whole export and work it out again.

Everything here is read from what the story already recorded. A field nothing
in the log supports is ``None`` — a best with no direction to judge it by, a
latest reading of a run that had none — never a zero.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from epochix.story_engine.comparison import run_trajectories, told_on
from epochix.story_engine.config_loader import active_grade_config
from epochix.story_engine.grade import metric_direction
from epochix.story_engine.messages import message
from epochix.story_engine.warnings import standing_warnings

if TYPE_CHECKING:
    from epochix.models import MetricEvent, Run
    from epochix.store.sqlite_store import RunStore


def _name(event: MetricEvent) -> str:
    """A metric epochix has no name for goes by the log's own."""
    return event.raw_key if event.canonical_key == "custom" else event.canonical_key


def _error_named(run: Run, sentence: str) -> str:
    """The exception a `training_stopped` milestone names.

    The milestone holds a sentence in the run's language; a script wants the
    name. What the template puts around it is taken off again.
    """
    before, after = message("ms_stopped", run.config.get("locale", "en"), error="\0").split("\0")
    return sentence.removeprefix(before).removesuffix(after)


def summarize_run(run: Run, store: RunStore) -> dict[str, Any]:
    """What *run* came to, as a JSON-ready dict."""
    frames = store.get_story_frames(run.id)
    last = frames[-1] if frames else None
    # The metric the story ended on, which is the one the grade belongs to
    # (AGENTS.md); the run record's name for a run that told no story.
    metric = told_on(frames) or run.primary_metric
    trajectory = run_trajectories([(run, frames)])[0]
    best = trajectory.best if trajectory is not None else None

    standing = standing_warnings(w for frame in frames for w in frame.warnings)
    ended = [m for m in store.get_milestones(run.id) if m.kind == "training_stopped"]

    metrics: dict[str, float] = {}
    for event in store.get_metric_events(run.id):
        metrics[_name(event)] = event.value

    return {
        "id": run.id,
        "name": run.name,
        "final_grade": run.final_grade.value if run.final_grade else None,
        "grade_basis": last.grade_basis if last else None,
        "phase": last.phase.value if last else None,
        "task": run.task_type.value,
        "primary_metric": metric,
        "lower_is_better": metric_direction(metric, run.task_type, active_grade_config()),
        "counter": last.counter if last else None,
        "latest": {"value": last.primary_metric_value, "epoch": last.epoch} if last else None,
        "best": {"value": best[1], "epoch": best[0]} if best else None,
        "diverged": any(w.kind == "divergence" for w in standing),
        "stopped_on_error": _error_named(run, ended[-1].message) if ended else None,
        "warnings": [{"kind": w.kind, "epoch": w.epoch, "message": w.message} for w in standing],
        "metrics": metrics,
        "story_summary": run.story_summary,
    }
