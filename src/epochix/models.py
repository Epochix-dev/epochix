from __future__ import annotations

import math
from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, PlainSerializer

from epochix.enums import Grade, Phase, TaskType

# A float whose non-finite values (NaN / ±Inf — e.g. a diverged training metric)
# serialize to JSON ``null`` instead of the literal ``NaN`` / ``Infinity`` tokens,
# which are not valid JSON: Starlette's JSONResponse raises on them (500) and a
# browser's JSON.parse rejects them, so a single diverged epoch would otherwise
# break the whole dashboard. The in-memory value is untouched, so divergence
# detection (which needs to *see* the NaN) still works.
FiniteFloat = Annotated[
    float,
    PlainSerializer(
        lambda v: v if math.isfinite(v) else None,
        return_type=float | None,
        when_used="json",
    ),
]


class RawLogLine(BaseModel):
    seq: int
    timestamp: datetime
    source: Literal["stdin", "file", "sdk", "ssh"]
    text: str


class RawMetric(BaseModel):
    seq: int
    epoch: float | None = None
    step: int | None = None
    key: str
    value: float | str
    parser_name: str
    confidence: float = Field(ge=0.0, le=1.0)


class MetricEvent(BaseModel):
    run_id: str
    seq: int
    timestamp: datetime
    epoch: float | None = None
    step: int | None = None
    canonical_key: str
    raw_key: str
    value: FiniteFloat
    unit: str | None = None
    task_hint: TaskType | None = None


class MetaphorCard(BaseModel):
    title: str
    body: str
    icon: str = ""
    color: str = ""


class Milestone(BaseModel):
    run_id: str
    seq: int
    kind: str
    epoch: float | None = None
    value: float | None = None
    message: str


class Warning(BaseModel):
    kind: Literal[
        "overfit",
        "overfit_cleared",
        "plateau",
        "plateau_cleared",
        "divergence",
        "divergence_cleared",
        "loss_spike",
        "loss_spike_cleared",
        "lr_drop",
    ]
    epoch: float | None = None
    message: str


# Why a frame's letter deserves less weight than it looks, derived from the
# log alone. None when there is nothing to qualify. The surfaces render it in
# the reader's language; see story_engine.grade.grade_note.
GradeNote = Literal["few_readings", "still_improving", "unsteady", "running_mean"]

# How a frame's letter was reached: against fixed thresholds (built in, or a
# project's own), or by how far the metric improved since its first reading.
# None when there is no letter to explain — an "I", or the F given to a run
# that diverged. The card said "graded against fixed thresholds" of every run,
# which was false of each one graded on improvement.
GradeBasis = Literal["thresholds", "improvement"]

# What the number in a frame's `epoch` slot counts. A run with no epochs has
# its own counter there — a boosting round, an iteration, a step — and the
# story called every one of them an epoch. Set where the parser reads the
# number (parsers.base.count_by) and carried to the frame; None when the slot
# is empty, and on a frame stored before this was recorded.
Counter = Literal["epoch", "step", "iteration", "round"]


class StoryFrame(BaseModel):
    run_id: str
    seq: int
    epoch: float | None = None
    counter: Counter | None = None
    progress: float = Field(ge=0.0, le=1.0)
    phase: Phase
    grade: Grade
    primary_metric_value: FiniteFloat
    # The canonical key primary_metric_value was measured from. Early frames can
    # predate task detection and so carry a different metric than the run's final
    # primary — without this the dashboard formatted a train_loss of 1.2364 with
    # the run's accuracy formatter and displayed "123.6%".
    primary_metric: str | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    grade_note: GradeNote | None = None
    grade_basis: GradeBasis | None = None
    narrative: str
    metaphor_cards: list[MetaphorCard] = Field(default_factory=list)
    skill_dimensions: dict[str, float] = Field(default_factory=dict)
    milestones: list[Milestone] = Field(default_factory=list)
    warnings: list[Warning] = Field(default_factory=list)
    task_type: TaskType


class Run(BaseModel):
    id: str
    name: str | None = None
    task_type: TaskType
    started_at: datetime
    finished_at: datetime | None = None
    primary_metric: str
    framework_detected: str | None = None
    parser_used: str
    total_epochs_est: int | None = None
    final_grade: Grade | None = None
    story_summary: str | None = None
    config: dict[str, Any] = Field(default_factory=dict)


class WSMessage(BaseModel):
    v: int = 1
    type: Literal[
        "story_frame",
        "milestone",
        "warning",
        "complete",
        "ping",
        "architecture",
        "activations",
    ]
    run_id: str
    seq: int
    ts: datetime
    payload: dict[str, Any] = Field(default_factory=dict)
