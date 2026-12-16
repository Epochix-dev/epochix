from __future__ import annotations

import math
from typing import Literal

from epochix.enums import Grade, TaskType
from epochix.story_engine.config_loader import LABEL_ALIASES as _LABEL_ALIASES
from epochix.story_engine.config_loader import GradeConfig, bands_lower_better

# Default thresholds per task type.
# For accuracy/mAP/F1: higher = better (threshold = minimum value for that grade).
# For EER/loss/perplexity: lower = better (threshold = maximum value for that grade).
# Format: list of (Grade, threshold) sorted from best to worst.
_DEFAULT_THRESHOLDS: dict[TaskType, list[tuple[Grade, float]]] = {
    # Segmentation is graded on mIoU/IoU, a stricter scale than accuracy:
    # an IoU of 0.75 is a strong result where a 0.75 accuracy is mediocre.
    TaskType.SEGMENTATION: [
        (Grade.A_PLUS, 0.85),
        (Grade.A, 0.78),
        (Grade.A_MINUS, 0.72),
        (Grade.B_PLUS, 0.66),
        (Grade.B, 0.60),
        (Grade.B_MINUS, 0.54),
        (Grade.C_PLUS, 0.47),
        (Grade.C, 0.40),
        (Grade.C_MINUS, 0.32),
        (Grade.D, 0.20),
    ],
    TaskType.CLASSIFICATION: [
        (Grade.A_PLUS, 0.95),
        (Grade.A, 0.90),
        (Grade.A_MINUS, 0.87),
        (Grade.B_PLUS, 0.82),
        (Grade.B, 0.75),
        (Grade.B_MINUS, 0.70),
        (Grade.C_PLUS, 0.65),
        (Grade.C, 0.60),
        (Grade.C_MINUS, 0.55),
        (Grade.D, 0.50),
        (Grade.F, 0.0),
    ],
    TaskType.DETECTION: [
        (Grade.A_PLUS, 0.75),
        (Grade.A, 0.65),
        (Grade.A_MINUS, 0.58),
        (Grade.B_PLUS, 0.50),
        (Grade.B, 0.42),
        (Grade.B_MINUS, 0.35),
        (Grade.C_PLUS, 0.28),
        (Grade.C, 0.20),
        (Grade.C_MINUS, 0.15),
        (Grade.D, 0.08),
        (Grade.F, 0.0),
    ],
    TaskType.NLP: [
        # Perplexity: lower = better. Thresholds are MAXIMUM values for each grade.
        (Grade.A_PLUS, 10.0),
        (Grade.A, 20.0),
        (Grade.A_MINUS, 30.0),
        (Grade.B_PLUS, 50.0),
        (Grade.B, 80.0),
        (Grade.B_MINUS, 120.0),
        (Grade.C_PLUS, 180.0),
        (Grade.C, 250.0),
        (Grade.C_MINUS, 350.0),
        (Grade.D, 500.0),
        (Grade.F, float("inf")),
    ],
    TaskType.BIOMETRIC: [
        # EER: lower = better
        (Grade.A_PLUS, 0.01),
        (Grade.A, 0.03),
        (Grade.A_MINUS, 0.05),
        (Grade.B_PLUS, 0.08),
        (Grade.B, 0.10),
        (Grade.B_MINUS, 0.15),
        (Grade.C_PLUS, 0.20),
        (Grade.C, 0.25),
        (Grade.C_MINUS, 0.30),
        (Grade.D, 0.40),
        (Grade.F, float("inf")),
    ],
    TaskType.GAZE: [
        # MAE in degrees: lower = better
        (Grade.A_PLUS, 0.5),
        (Grade.A, 1.0),
        (Grade.A_MINUS, 1.5),
        (Grade.B_PLUS, 2.5),
        (Grade.B, 4.0),
        (Grade.B_MINUS, 6.0),
        (Grade.C_PLUS, 9.0),
        (Grade.C, 12.0),
        (Grade.C_MINUS, 16.0),
        (Grade.D, 22.0),
        (Grade.F, float("inf")),
    ],
    TaskType.REGRESSION: [
        # Generic MAE — same as gaze but wider range
        (Grade.A_PLUS, 0.01),
        (Grade.A, 0.05),
        (Grade.A_MINUS, 0.10),
        (Grade.B_PLUS, 0.20),
        (Grade.B, 0.35),
        (Grade.B_MINUS, 0.50),
        (Grade.C_PLUS, 0.70),
        (Grade.C, 1.00),
        (Grade.C_MINUS, 1.50),
        (Grade.D, 2.50),
        (Grade.F, float("inf")),
    ],
}

# Tasks where lower = better (built-in defaults; can be overridden via GradeConfig)
_LOWER_BETTER: frozenset[TaskType] = frozenset(
    {
        TaskType.NLP,
        TaskType.BIOMETRIC,
        TaskType.GAZE,
        TaskType.REGRESSION,
    }
)


# Metric-name fragments that reveal a metric's direction — used for CUSTOM runs,
# where the task can't tell us (a script that logs only `val_loss` and no
# accuracy detects as CUSTOM, but the *name* still says "lower is better").
_LOWER_NAME_HINTS = (
    "loss",
    "error",
    "err",
    "mae",
    "mse",
    "rmse",
    "perplexity",
    "ppl",
    "eer",
    "nll",
)
_HIGHER_NAME_HINTS = (
    "acc",
    "accuracy",
    "f1",
    "auc",
    "map",
    "precision",
    "recall",
    "iou",
    "dice",
    "bleu",
    "psnr",
    "ssim",
    "r2",
)


# Exact canonical keys whose direction substring-matching gets wrong or misses.
# `mape` matched a higher-is-better hint despite being an ERROR — a model whose
# percentage error grew would have been graded as improving.
_DIRECTION_BY_KEY: dict[str, bool] = {
    # lower is better
    "mape": True,
    "smape": True,
    "wer": True,
    "cer": True,
    "bpc": True,
    "lpips": True,
    "nll": True,
    # Classical-ML metrics the substring hints do NOT reach: none of "brier",
    # "huber", "rmsle", "mcc", "kappa", "explained_variance" or "silhouette"
    # contains a hint fragment, so each returned None and fell back to the
    # task's direction. For a regression task that means "lower is better", so
    # a rising explained_variance — the model improving — was read as decline.
    # The rest are pinned rather than left to substring luck: "rmsle" missing
    # while "rmse" matches is precisely the kind of near-miss that inverts a
    # grade silently.
    "log_loss": True,
    "val_log_loss": True,
    # Reachable as a PRIMARY key (each is listed in _PREFERRED_KEYS_FOR_TASK)
    # and matched by no substring hint, so each fell back to its task's default
    # direction and inverted:
    #
    #   rouge — NLP defaults to lower-is-better for perplexity, so a summariser
    #     whose ROUGE climbed 0.23 -> 0.50 was graded F and narrated "past its
    #     best ... stopping earlier would have been better".
    #   TAR — a true-accept rate, higher-is-better, under BIOMETRIC's
    #     lower-is-better default (which belongs to EER).
    #   FID — a distance, LOWER-is-better, under GENERATIVE's higher-is-better
    #     default. It is the first preferred key for the task, so the standard
    #     generative metric was graded backwards.
    #
    # "bleu" is already covered by a substring hint; the rest are pinned here
    # rather than left to hint luck.
    "rouge": False,
    "val_rouge": False,
    "rouge1": False,
    "rouge2": False,
    "rougel": False,
    "meteor": False,
    "val_meteor": False,
    "tar": False,
    "val_tar": False,
    # A false-accept rate is an error (lower better); a true-accept rate at a
    # fixed FAR is a hit rate (higher better). Both classify a run as
    # BIOMETRIC, whose default is lower-is-better — correct for FAR by luck,
    # backwards for TAR_at_FAR_0_001.
    "far": True,
    "val_far": True,
    "tar_at_far_0_001": False,
    "val_tar_at_far_0_001": False,
    "fid": True,
    "val_fid": True,
    "kid": True,
    "val_kid": True,
    "is_score": False,
    "inception_score": False,
    "spearman": False,
    "pearson": False,
    "error_rate": True,
    "val_error_rate": True,
    # Every val_ form is pinned rather than left to the substring hints. This
    # is not defensive tidying: "val_mape" contains "map", a higher-is-better
    # hint, so a run whose percentage error was FALLING graded F while a
    # worsening one graded A+. Plain "mape" was already pinned for exactly this
    # reason; adding the split form without its pin reopened the hole.
    "val_mae": True,
    "val_rmse": True,
    "val_mse": True,
    "val_mape": True,
    "val_medae": True,
    "val_rmsle": True,
    "val_r2": False,
    "val_auc": False,
    "val_f1": False,
    "val_accuracy": False,
    "brier": True,
    "huber": True,
    "quantile_loss": True,
    "medae": True,
    "rmsle": True,
    # higher is better
    "ndcg": False,
    "mrr": False,
    "specificity": False,
    "sensitivity": False,
    "pixel_accuracy": False,
    "top5_accuracy": False,
    "balanced_accuracy": False,
    "mcc": False,
    "kappa": False,
    "explained_variance": False,
    "silhouette": False,
    # LightGBM's names for MAE / MSE. Canonical keys already map them to
    # MAE / MSE, but the raw names contain no hint fragment, so anything
    # asking by the name the log printed got no direction at all. The
    # extension's engine had pinned these; the pins live here now and are
    # generated into it (scripts/gen_ts_engine_tables.py).
    "l1": True,
    "l2": True,
    "val_l1": True,
    "val_l2": True,
    "train_l1": True,
    "train_l2": True,
    # A score is higher-is-better: scikit-learn's convention (its losses are
    # negated to fit it), and what the boosting parser calls CatBoost's
    # unnamed eval metric when its running best follows the maximum. Unpinned,
    # a CUSTOM run inherited lower-is-better and a CatBoost AUC climbing to
    # 0.99 was told "past its best".
    "score": False,
    "val_score": False,
    "train_score": False,
    # An episode's reward is what the agent is trained to raise. No hint
    # fragment reaches it, so unpinned it took its task's default.
    "ep_rew_mean": False,
}


def metric_direction(
    metric: str | None, task: TaskType | None = None, config: GradeConfig | None = None
) -> bool | None:
    """Whether lower is better for *metric*, or None when nothing says.

    Its name first; where the name says nothing, the project's
    ``.epochix.yaml``: a ``lower_better`` entry for the run's task, or the
    order of the bands it sets for the metric. Never the task's default: that
    is right for the task's headline metric and silently inverts any other.
    """
    named = metric_lower_better(metric)
    if named is not None or config is None or task is None:
        return named
    stated = config.get_lower_better(task)
    if stated is not None:
        return stated
    bands = config.bands_for(task, metric or "")
    return bands_lower_better(bands) if bands else None


def metric_lower_better(metric_name: str | None) -> bool | None:
    """Infer grade direction from a metric name, or ``None`` if unknown."""
    if not metric_name:
        return None
    n = metric_name.lower()
    # Exact match first: substring hints are a heuristic and get some names
    # backwards, which silently inverts the grade for that metric.
    if n in _DIRECTION_BY_KEY:
        return _DIRECTION_BY_KEY[n]
    if any(h in n for h in _LOWER_NAME_HINTS):
        return True
    if any(h in n for h in _HIGHER_NAME_HINTS):
        return False
    return None


# Improvement-fraction → grade, for metrics with no absolute quality scale
# (CUSTOM runs — typically a bare loss curve). Sorted best-first; the value is
# the minimum fraction of improvement-from-baseline for that grade.
_TRAJECTORY_THRESHOLDS: list[tuple[Grade, float]] = [
    (Grade.A_PLUS, 0.70),
    (Grade.A, 0.55),
    (Grade.A_MINUS, 0.45),
    (Grade.B_PLUS, 0.35),
    (Grade.B, 0.25),
    (Grade.B_MINUS, 0.16),
    (Grade.C_PLUS, 0.09),
    (Grade.C, 0.04),
    (Grade.C_MINUS, 0.005),
    (Grade.D, -0.03),  # essentially flat
    # anything worse (the metric moved the wrong way — a diverging loss) → F
]


# Below this many readings of the primary metric a letter is provisional: a
# trajectory grade is measured against the first reading, and an absolute one
# is a single noisy epoch. Five is a judgement, not a statistic — it is the
# threshold for saying so, never a number shown as a measurement.
FEW_READINGS = 5


def grade_note(
    grade: Grade,
    readings: int,
    *,
    has_epoch: bool,
    new_best: bool,
    unsteady: bool = False,
    running_mean: bool = False,
) -> Literal["few_readings", "still_improving", "unsteady", "running_mean"] | None:
    """Why this letter deserves less weight than it looks, or None.

    An 11-epoch run and a 200-epoch run received equally confident letters.
    Two things the log does show make a letter provisional: it rests on few
    readings, or the metric was still setting new bests when it was taken, so
    the letter says where the run got to rather than where it was heading.
    A single fit-and-score result (no epoch, one reading) is a finished
    result, not an early epoch, and an ``I`` grade has nothing to qualify.

    A metric whose readings cannot be compared one with another
    (story_engine/steadiness.py) is not graded at all, and that is why: an
    ``I`` otherwise means there was nothing to measure against, which is not
    true of a run with a hundred readings. Nor is one whose readings are
    running averages over overlapping batches (steadiness.RUNNING_MEANS):
    that is a fact of how the metric is computed, so it is said first.
    """
    if running_mean:
        return "running_mean"
    if unsteady:
        return "unsteady"
    if grade is Grade.INCOMPLETE:
        return None
    if not has_epoch and readings <= 1:
        return None
    if readings < FEW_READINGS:
        return "few_readings"
    if new_best:
        return "still_improving"
    return None


def improvement_from_baseline(baseline: float, current: float, lower_better: bool) -> float:
    """How far *current* moved the right way from *baseline*, as a share of it.

    Unclamped: 0.6 is a 60% rise (or fall, for an error), a negative value
    moved the wrong way. The size of the first reading is the only scale a
    metric with no ideal has, so this is what grade_by_trajectory grades and
    what the phase and the stall read for such a metric (NO_IDEAL_METRICS).
    """
    denom = abs(baseline) if abs(baseline) > 1e-9 else 1e-9
    return (baseline - current) / denom if lower_better else (current - baseline) / denom


def grade_by_trajectory(baseline: float, current: float, lower_better: bool) -> Grade:
    """Grade a metric that has no absolute scale by how far it improved.

    For a bare loss/error there is no "an 0.19 loss is a B" — the number only
    means something relative to where it started. So a run whose loss fell a
    lot earns an A; one that barely moved earns a C/D; one that got *worse*
    (a diverging loss) earns an F. This keeps the grade coherent with the
    "the trend is positive/negative" narrative instead of scoring a healthy,
    decreasing loss as if it were 19% accuracy.
    """
    improvement = improvement_from_baseline(baseline, current, lower_better)
    for grade, threshold in _TRAJECTORY_THRESHOLDS:
        if improvement >= threshold:
            return grade
    return Grade.F


def _dict_to_thresholds(
    d: dict[str, float], *, lower_better: bool = False
) -> list[tuple[Grade, float]]:
    """Convert ``{grade_label: threshold}`` dict to sorted internal list.

    For *higher-is-better* tasks the list is sorted **descending** so the best
    grade (highest threshold) is checked first.  For *lower-is-better* tasks
    it is sorted **ascending** so the strictest threshold (lowest value) is
    checked first — mirroring the layout of ``_DEFAULT_THRESHOLDS``.
    """
    result: list[tuple[Grade, float]] = []
    for raw_label, threshold in d.items():
        canonical = _LABEL_ALIASES.get(raw_label.upper(), raw_label)
        result.append((Grade(canonical), threshold))
    reverse = not lower_better  # descending for higher-is-better, ascending for lower
    return sorted(result, key=lambda x: x[1], reverse=reverse)


# ── Bands that belong to a METRIC rather than a task ───────────────────────
#
# The task tables above assume every task has one natural scale. Regression
# does not: its bands are MAE bands, and MAE means nothing without knowing what
# the target is measured in. A real Ridge model scoring R² 0.996 was graded F
# because its targets ran into the hundreds — confidently wrong, which is worse
# than the dataset-blindness we already disclose.
#
# R² is the one regression metric that carries its own scale: it is the
# fraction of variance explained, 1.0 is perfect, and below 0 means the model
# is worse than predicting the mean. That makes it gradeable on its own terms
# the way accuracy is. It remains domain-dependent — 0.6 is strong in social
# science and poor in physics — but it is no longer *unit*-dependent, which is
# the fault being fixed.
_METRIC_THRESHOLDS: dict[str, list[tuple[Grade, float]]] = {
    "R2": [
        (Grade.A_PLUS, 0.95),
        (Grade.A, 0.90),
        (Grade.A_MINUS, 0.85),
        (Grade.B_PLUS, 0.80),
        (Grade.B, 0.70),
        (Grade.B_MINUS, 0.60),
        (Grade.C_PLUS, 0.50),
        (Grade.C, 0.40),
        (Grade.C_MINUS, 0.30),
        (Grade.D, 0.10),
        # Below zero the model loses to the mean predictor.
        (Grade.F, float("-inf")),
    ],
}
_METRIC_THRESHOLDS["val_R2"] = _METRIC_THRESHOLDS["R2"]

# ROC AUC carries its own scale too: 0.5 is a coin toss whatever the class
# balance, and 1.0 is a perfect ranking. Without bands it was graded on how far
# it had moved, and AUC starts high and moves little: a real LightGBM
# classifier ending at 0.984 on validation was graded C- for a 2.1% gain from
# its first reading.
#
# The four anchors are the rule of thumb in Hosmer and Lemeshow, "Applied
# Logistic Regression": 0.5 is no discrimination, 0.7 acceptable, 0.8
# excellent, 0.9 outstanding. They map to the letters — below acceptable is a
# D, acceptable a C, excellent a B, outstanding an A. The plus and minus steps
# inside a letter are this project's own: each range cut into thirds, to two
# decimal places. That part is a judgement, not a measurement, and like every
# band here it knows the metric and not the dataset.
#
# A D starts strictly above 0.5: a model that predicts one constant scores
# exactly 0.5, and that is the coin toss, not a pass.
#
# Not given bands here: PR AUC. Its chance level is not a constant — it is the
# positive class's share of the data, which no log states — so it stays graded
# on improvement.
_ABOVE_CHANCE_AUC = math.nextafter(0.5, 1.0)
_METRIC_THRESHOLDS["AUC"] = [
    (Grade.A_PLUS, 0.97),
    (Grade.A, 0.93),
    (Grade.A_MINUS, 0.90),
    (Grade.B_PLUS, 0.87),
    (Grade.B, 0.83),
    (Grade.B_MINUS, 0.80),
    (Grade.C_PLUS, 0.77),
    (Grade.C, 0.73),
    (Grade.C_MINUS, 0.70),
    (Grade.D, _ABOVE_CHANCE_AUC),
    (Grade.F, float("-inf")),
]
_METRIC_THRESHOLDS["val_AUC"] = _METRIC_THRESHOLDS["AUC"]

# F1 shares accuracy's bands. This one is a decision, not a derivation, and is
# written down as one (2026-10-02). F1's floor follows the class balance, so
# no scale for it is exact — but accuracy's does too (a 95% majority class
# makes 95% accuracy worthless) and accuracy has always been graded on these
# bands, with the card saying the grade does not know the dataset. Graded on
# improvement instead, an F1 run going 0.90 to 0.91 was a C-: the letter
# described how little it moved, beside a number that reads as strong. Treating
# the two alike is the smaller inconsistency. A project that knows its class
# balance can set its own with a `val_f1` entry in .epochix.yaml.
_METRIC_THRESHOLDS["f1"] = _DEFAULT_THRESHOLDS[TaskType.CLASSIFICATION]
_METRIC_THRESHOLDS["val_f1"] = _METRIC_THRESHOLDS["f1"]


def has_absolute_scale(metric: str | None) -> bool:
    """Whether *metric* can be graded without knowing the dataset's units."""
    return bool(metric) and metric in _METRIC_THRESHOLDS


def compute_grade(
    task: TaskType,
    primary_value: float,
    custom_thresholds: dict[str, float] | None = None,
    config: GradeConfig | None = None,
    metric: str | None = None,
    *,
    direction: bool | None = None,
) -> Grade:
    """Return the letter grade for the current primary metric value.

    Priority for thresholds (highest → lowest):

    1. *custom_thresholds* — explicit dict passed by the caller.
    2. *config* — :class:`GradeConfig` loaded from ``.epochix.yaml``.
    3. *_METRIC_THRESHOLDS* — bands belonging to *metric* itself.
    4. Built-in *_DEFAULT_THRESHOLDS* for the task.

    The lower-better direction is taken from *config.get_lower_better(task)*
    when a config is supplied, falling back to the built-in ``_LOWER_BETTER``
    set — except where the metric brings its own bands, which carry their own
    direction. Regression is a lower-is-better task, so grading R² by the task
    direction scores a perfect fit as F.

    *direction*, when given, is the last word on it: True if lower is better.
    The engine passes it with *custom_thresholds* taken from a project's
    ``.epochix.yaml``, whose bands say which way they run.
    """
    thresholds, lower_better = grade_bands(
        task, custom_thresholds, config, metric, direction=direction
    )
    for grade, threshold in thresholds:
        if lower_better:
            if primary_value <= threshold:
                return grade
        else:
            if primary_value >= threshold:
                return grade

    return Grade.F


def grade_bands(
    task: TaskType,
    custom_thresholds: dict[str, float] | None = None,
    config: GradeConfig | None = None,
    metric: str | None = None,
    *,
    direction: bool | None = None,
) -> tuple[list[tuple[Grade, float]], bool]:
    """The bands compute_grade grades against, best first, and whether lower
    is better — the one place they are chosen, so what a chart draws is what
    the letter was measured against."""
    thresholds = _DEFAULT_THRESHOLDS.get(task, _DEFAULT_THRESHOLDS[TaskType.CLASSIFICATION])

    # Determine lower-better direction first — config override takes precedence
    if config is not None:
        lb_override = config.get_lower_better(task)
        lower_better = lb_override if lb_override is not None else task in _LOWER_BETTER
    else:
        lower_better = task in _LOWER_BETTER

    metric_bands = _METRIC_THRESHOLDS.get(metric or "")
    if metric_bands is not None:
        thresholds = metric_bands
        name_dir = metric_lower_better(metric)
        if name_dir is not None:
            lower_better = name_dir

    if direction is not None:
        lower_better = direction

    if custom_thresholds:
        thresholds = _dict_to_thresholds(custom_thresholds, lower_better=lower_better)
    elif config is not None:
        cfg_thresholds = config.get_thresholds(task)
        if cfg_thresholds:
            thresholds = _dict_to_thresholds(cfg_thresholds, lower_better=lower_better)
    return list(thresholds), lower_better


# Metrics that live in [0, 1] by construction. A value outside that range is not
# a very good model — it is a units mistake or corrupt data, and presenting it
# as fact is the same fault as the 123.6% this project shipped once.
UNIT_BOUNDED_METRICS = frozenset(
    {
        "accuracy",
        "val_accuracy",
        "train_accuracy",
        "top5_accuracy",
        "AUC",
        "PR_AUC",
        "f1",
        "precision",
        "recall",
        "specificity",
        "IoU",
        "mIoU",
        "Dice",
        "pixel_accuracy",
        "mAP",
        "mAP50",
        "mAP75",
        "SSIM",
        "R2",
        "TAR",
        "EER",
        "NDCG",
        "MRR",
    }
)


# Higher-is-better metrics with no ideal value to measure a share of. PSNR is
# in decibels and grows without bound as the error shrinks; the inception score
# runs from 1 to the number of classes, which no log states. Every other
# higher-is-better metric's improvement is read as a share of the way to 1.0,
# the top of an accuracy's scale; these start above 1, so that share was
# negative, clamped to nothing, and a GENERATIVE run whose PSNR climbed 20 to
# 32 was placed in Awakening and told "No meaningful progress yet ... a setup
# problem" beside an A. Their improvement is measured from the first reading
# instead (improvement_from_baseline).
#
# An episode reward has no ideal either: it is what the environment pays, 500
# at most in CartPole and below zero throughout in Pendulum. A recorded PPO
# run (sb3_ppo_real.log) climbing 21.2 to 395 would otherwise have been told
# it had not moved.
NO_IDEAL_METRICS = frozenset({"PSNR", "is_score", "ep_rew_mean"})


def has_no_ideal(metric: str | None) -> bool:
    """True when *metric* rises without a known best value (NO_IDEAL_METRICS)."""
    return bool(metric) and metric in NO_IDEAL_METRICS


def is_unit_bounded(metric: str | None) -> bool:
    """True when *metric* cannot legitimately leave [0, 1]."""
    return bool(metric) and metric in UNIT_BOUNDED_METRICS


# Quantities with a hard floor at zero. A negative loss or error is not a very
# good model — it is broken instrumentation.
_NON_NEGATIVE_HINTS = ("loss", "error", "mae", "rmse", "mse", "mape", "perplexity", "distance")


def is_non_negative(metric: str | None) -> bool:
    """True when *metric* cannot legitimately go below zero."""
    if not metric:
        return False
    lowered = metric.lower()
    return is_unit_bounded(metric) or any(h in lowered for h in _NON_NEGATIVE_HINTS)


def impossible_reason(metric: str | None, value: float | None) -> str | None:
    """Why *value* cannot be a real reading of *metric*, or None if it can.

    Three ways a number reaches the story without meaning anything, all seen in
    testing and all previously narrated as fact — the worst of them attaching a
    verdict, "Excellence within reach", to a NaN.
    """
    if value is None:
        return None
    if math.isnan(value):
        return "is not a number (NaN) — usually a diverged loss"
    if math.isinf(value):
        return "is infinite — usually a diverged loss"
    if is_unit_bounded(metric) and not (0.0 <= value <= 1.0):
        return "is outside the 0–1 range this metric can take — check whether it is a percentage"
    if is_non_negative(metric) and value < 0:
        return "is negative, which this metric cannot be"
    return None


def value_is_impossible(metric: str | None, value: float | None) -> bool:
    """True when *value* cannot be a real reading of *metric*."""
    return impossible_reason(metric, value) is not None
