from __future__ import annotations

from pathlib import Path

from epochix.enums import Phase, TaskType
from epochix.models import Counter
from epochix.story_engine.messages import counter_words, message

# Template variants per task × phase (loaded lazily, cached)
_template_cache: dict[str, list[str]] = {}
_TEMPLATES_DIR = Path(__file__).parent / "templates"


def _load_templates(task: TaskType, phase: Phase, locale: str = "en") -> list[str]:
    key = f"{task.value}/{phase.value}/{locale}"
    if key in _template_cache:
        return _template_cache[key]

    # Try locale-specific file, fall back to English
    for suffix in (f".{locale}.txt", ".txt"):
        path = _TEMPLATES_DIR / task.value / f"{phase.value}{suffix}"
        if path.exists():
            raw = path.read_text(encoding="utf-8").splitlines()
            lines = [ln.strip() for ln in raw if ln.strip()]
            _template_cache[key] = lines or ["Training in progress."]
            return _template_cache[key]

    # Hard fallback — should not happen once all templates exist
    fallback = f"The model is in the {phase.value} phase."
    _template_cache[key] = [fallback]
    return [fallback]


def states_a_change(template: str) -> bool:
    """Whether a phase template quotes the change since the reading before."""
    return "{delta}" in template or "{delta_pct}" in template


def _pick(templates: list[str], run_id: str) -> str:
    """One variant, the same for a run id every time it is told.

    A djb2 hash of the run id's UTF-16 code units, as the extension's
    `pickIndex` (narrator.ts) computes it, so the two engines tell a run id
    with the same variant. The pick was an MD5-seeded `random.Random` here
    and djb2 there, and the same log told under the same id in both differed
    in 4,194 of its 4,206 frames over the corpus; nothing compared them.
    """
    h = 5381
    units = run_id.encode("utf-16-le")
    for i in range(0, len(units), 2):
        h = ((h * 33) ^ int.from_bytes(units[i : i + 2], "little")) & 0xFFFFFFFF
    return templates[h % len(templates)]


def _load_special(name: str, locale: str, fallback: str) -> list[str]:
    """Load a phase-independent template set (``_stalled``, ``_pastpeak``)."""
    key = f"{name}/{locale}"
    if key in _template_cache:
        return _template_cache[key]
    for suffix in (f".{locale}.txt", ".txt"):
        path = _TEMPLATES_DIR / f"{name}{suffix}"
        if path.exists():
            lines = [
                ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()
            ]
            _template_cache[key] = lines or [fallback]
            return _template_cache[key]
    _template_cache[key] = [fallback]
    return [fallback]


def narrate_past_peak(
    epoch: float | None,
    primary_value: float,
    best_value: float,
    best_epoch: float | None,
    run_id: str,
    locale: str = "en",
    counter: Counter | None = None,
) -> str:
    """Say the run is past its best instead of calling it "peak form".

    The phase templates are progress-driven, so a run that peaked at epoch 7
    and declined afterwards was still narrated "Final refinements bring the
    model to peak form" at epoch 10 — contradicting the diagnostics panel on
    the same page, which correctly reported the earlier best checkpoint.
    """
    templates = _load_special("_pastpeak", locale, "The run is past its best value.")
    template = counter_words(_pick(templates, run_id), counter, locale)
    best_at = str(int(best_epoch)) if best_epoch is not None else "?"
    story = (
        template.replace("{epoch}", str(int(epoch)) if epoch is not None else "?")
        .replace("{value}", f"{primary_value:.4f}")
        .replace("{best}", f"{best_value:.4f}")
        .replace("{best_epoch}", best_at)
    )
    return f"{story} {message('next_pastpeak', locale, counter, best_epoch=best_at)}"


def narrate_below_best(
    epoch: float | None,
    primary_value: float,
    best_value: float,
    best_epoch: float | None,
    run_id: str,
    locale: str = "en",
    counter: Counter | None = None,
) -> str:
    """Say a reading is off the run's best, and nothing more.

    For a reading more than 1% below the best when the ones before it were
    not, or not for long enough (_PAST_PEAK_READINGS). The past-peak story
    says the run has slipped and should have stopped; on a plateau that was
    one reading's wobble. The phase stories say the reading is within 1% of
    the best, which it is not. This says what it is.
    """
    templates = _load_special("_belowbest", locale, "{value}, below the best of {best}.")
    template = counter_words(_pick(templates, run_id), counter, locale)
    best_at = str(int(best_epoch)) if best_epoch is not None else "?"
    story = (
        template.replace("{epoch}", str(int(epoch)) if epoch is not None else "?")
        .replace("{value}", f"{primary_value:.4f}")
        .replace("{best}", f"{best_value:.4f}")
        .replace("{best_epoch}", best_at)
    )
    return f"{story[:1].upper()}{story[1:]}"


def narrate_single_reading(
    primary_value: float,
    run_id: str,
    locale: str = "en",
    metric: str | None = None,
) -> str:
    """Report a result rather than a stage of training.

    The phase templates describe where a run is in its arc — "the model
    awakens", "first patterns emerge from the noise". A script that fits once
    and prints a score has no arc: training finished before the first line was
    printed. Narrating it as epoch one describes a journey that never happened,
    and says the model is "learning to see" when it has already stopped.
    """
    templates = _load_special(
        "_single_reading", locale, "A single result: {metric} {value}. There is no trend to read."
    )
    template = _pick(templates, run_id)
    return template.replace("{value}", f"{primary_value:.4f}").replace(
        "{metric}", _display_metric(metric, locale)
    )


def narrate_undirected(
    epoch: float | None,
    primary_value: float,
    *,
    delta: float | None,
    run_id: str,
    locale: str = "en",
    metric: str | None = None,
    counter: Counter | None = None,
) -> str:
    """Say what the reading is, and that it is not called better or worse.

    For a metric whose direction nothing gives: not its name, not the
    project's ``.epochix.yaml``. The phase stories and "past its best" read
    a direction into every reading, and were told as if higher were better.
    ``delta`` is the change since the reading before, or None at the first,
    which a variant stating no change tells.
    """
    templates = _load_special("_undirected", locale, "{Counter} {epoch}: {metric} {value}.")
    with_change = [t for t in templates if states_a_change(t)]
    without = [t for t in templates if not states_a_change(t)]
    picked = _pick((without if delta is None else with_change) or templates, run_id)
    change = delta if delta is not None else 0.0
    story = (
        counter_words(picked, counter, locale)
        .replace("{epoch}", str(int(epoch)) if epoch is not None else "?")
        .replace("{value}", f"{primary_value:.4f}")
        .replace("{delta}", f"{change:+.4f}" if change != 0 else "0")
        .replace("{metric}", _display_metric(metric, locale))
    )
    return f"{story[:1].upper()}{story[1:]} {message('next_undirected', locale)}"


def narrate_unsteady(
    epoch: float | None,
    primary_value: float,
    *,
    turns: int,
    readings: int,
    step: str,
    run_id: str,
    locale: str = "en",
    metric: str | None = None,
    counter: Counter | None = None,
) -> str:
    """Say what the readings are, and why one of them does not place the run.

    For a metric whose readings rise and fall from one to the next by more
    than any trend in them (story_engine/steadiness.py). Every other sentence
    compares this reading with another — "past its best", "a change of …
    since the previous reading", "has barely moved" — and here that
    comparison measures the luck of a batch.
    """
    templates = _load_special(
        "_unsteady", locale, "{Counter} {epoch}: {metric} {value}. One reading says little here."
    )
    template = counter_words(_pick(templates, run_id), counter, locale)
    story = (
        template.replace("{epoch}", str(int(epoch)) if epoch is not None else "?")
        .replace("{value}", f"{primary_value:.4f}")
        .replace("{metric}", _display_metric(metric, locale))
        .replace("{turns}", str(turns))
        .replace("{readings}", str(readings))
        .replace("{step}", step)
    )
    # A template that opens with the metric's name opens with a capital.
    return f"{story[:1].upper()}{story[1:]} {message('next_unsteady', locale)}"


def narrate_running_mean(
    epoch: float | None,
    primary_value: float,
    *,
    run_id: str,
    locale: str = "en",
    metric: str | None = None,
    counter: Counter | None = None,
) -> str:
    """Say what the reading is, and why it is not set against another.

    For a metric logged as a running average over the last epoch's batches
    (story_engine/steadiness.py, RUNNING_MEANS). The sentence states how the
    metric is computed and nothing about the run: the reading, where it was
    taken, and that its neighbours share all but one batch with it.
    """
    templates = _load_special(
        "_running_mean", locale, "{Counter} {epoch}: {metric} {value}, a running average."
    )
    template = counter_words(_pick(templates, run_id), counter, locale)
    story = (
        template.replace("{epoch}", str(int(epoch)) if epoch is not None else "?")
        .replace("{value}", f"{primary_value:.4f}")
        .replace("{metric}", _display_metric(metric, locale))
    )
    return f"{story[:1].upper()}{story[1:]} {message('next_running_mean', locale)}"


def _load_stalled(locale: str = "en") -> list[str]:
    """Templates for a run whose metric has not meaningfully moved."""
    key = f"_stalled/{locale}"
    if key in _template_cache:
        return _template_cache[key]
    for suffix in (f".{locale}.txt", ".txt"):
        path = _TEMPLATES_DIR / f"_stalled{suffix}"
        if path.exists():
            lines = [
                ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()
            ]
            _template_cache[key] = lines or ["The metric has not moved yet."]
            return _template_cache[key]
    fallback = ["The metric has not moved meaningfully yet."]
    _template_cache[key] = fallback
    return fallback


def narrate_stalled(
    epoch: float | None,
    primary_value: float,
    baseline: float,
    epochs_seen: int,
    run_id: str,
    locale: str = "en",
    counter: Counter | None = None,
    task: TaskType | None = None,
) -> str:
    """Narrate a run that is not learning — honestly, instead of encouragement.

    The phase templates are driven by how far through training we are, so a
    model stuck at chance level still got "the model is a diligent student".
    That asserts progress the data does not show; this says what is true and
    points at the usual causes.

    A reinforcement-learning run has its own sentences. The general ones say a
    flat metric "usually points to a setup problem" and send you to the data
    pipeline and the label mapping; an agent has neither, and the recorded DQN
    run (sb3_dqn_real.log) is flat for its first 32 readings by design, while
    it explores before it trains.
    """
    own = task is TaskType.REINFORCEMENT
    templates = _load_stalled_reinforcement(locale) if own else _load_stalled(locale)
    template = counter_words(_pick(templates, run_id), counter, locale)
    story = (
        template.replace("{epoch}", str(int(epoch)) if epoch is not None else "?")
        .replace("{value}", f"{primary_value:.4f}")
        .replace("{baseline}", f"{baseline:.4f}")
        .replace("{epochs_seen}", str(epochs_seen))
    )
    next_step = "next_stalled_reinforcement" if own else "next_stalled"
    return f"{story} {message(next_step, locale)}"


def _load_stalled_reinforcement(locale: str = "en") -> list[str]:
    """The stall sentences of a run told by its episode reward."""
    return _load_special(
        "_stalled_reinforcement",
        locale,
        "The mean episode reward has not moved meaningfully yet.",
    )


def _load_diverged(locale: str = "en") -> list[str]:
    """Templates for a run whose metric stopped being a number."""
    key = f"_diverged/{locale}"
    if key in _template_cache:
        return _template_cache[key]
    for suffix in (f".{locale}.txt", ".txt"):
        path = _TEMPLATES_DIR / f"_diverged{suffix}"
        if path.exists():
            lines = [
                ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()
            ]
            _template_cache[key] = lines or ["The run diverged."]
            return _template_cache[key]
    fallback = ["The run diverged — the metric stopped being a number."]
    _template_cache[key] = fallback
    return fallback


def narrate_diverged(
    epoch: float | None,
    metric: str | None,
    last_value: float | None,
    last_epoch: float | None,
    run_id: str,
    locale: str = "en",
    counter: Counter | None = None,
) -> str:
    """Narrate a run that ended with a NaN/infinite metric.

    A log that prints `loss: nan` is the plainest failure signal there is, and
    it was invisible: the parser cannot read a non-numeric value, so the story
    simply stopped at the last finite epoch and the run kept the grade it had
    earned before it blew up.
    """
    templates = _load_diverged(locale)
    template = counter_words(_pick(templates, run_id), counter, locale)
    last_at = str(int(last_epoch)) if last_epoch is not None else "?"
    story = (
        template.replace("{epoch}", str(int(epoch)) if epoch is not None else "?")
        .replace("{last_epoch}", last_at)
        .replace("{value}", "?" if last_value is None else f"{last_value:.4f}")
        .replace("{metric}", _display_metric(metric, locale))
    )
    return f"{story} {message('next_diverged', locale, counter, last_epoch=last_at)}"


# Most task template sets name their metric in the prose — "Accuracy
# {value_pct}", "mAP50 {value_pct}", "Perplexity {value}", "IoU {value}",
# "EER {value_pct}", "FID {value}". That sentence is only true when the run's
# primary metric IS that metric, and often it is not: a task is chosen from the
# metric NAMES a log contains, while the primary metric is the first PREFERRED
# key actually seen. The two disagree routinely.
#
# Observed, all from real log shapes:
#   * XGBoost prints its objective and nothing else. Task classification,
#     primary val_log_loss, narrated "Accuracy 41.8%" — a log loss of 0.418
#     relabelled as an accuracy and multiplied by 100.
#   * A segmentation run logging Dice was narrated "IoU 0.8900". Dice and IoU
#     are different numbers; Dice is always the larger.
#   * A summariser logging ROUGE was narrated "Perplexity falls to 0.5000"
#     while its ROUGE was RISING — wrong metric AND wrong direction.
#
# Prose with a directional verb ("falls to", "climbs to", "and rising") cannot
# be repaired by substituting a name, because the direction belongs to the
# metric too. So when the primary metric is not one a task's prose was written
# for, tell the story with the metric-neutral CUSTOM set instead, which names
# the series and claims nothing about what it measures.
_PROSE_ASSUMES: dict[TaskType, frozenset[str]] = {
    TaskType.CLASSIFICATION: frozenset({"accuracy", "val_accuracy"}),
    TaskType.DETECTION: frozenset({"mAP50", "val_mAP50"}),
    TaskType.SEGMENTATION: frozenset({"IoU", "mIoU", "val_IoU", "val_mIoU"}),
    TaskType.NLP: frozenset({"perplexity", "val_perplexity"}),
    TaskType.BIOMETRIC: frozenset({"EER", "val_EER"}),
    TaskType.GENERATIVE: frozenset({"fid", "FID", "val_fid", "val_FID"}),
    # Its prose names the mean episode reward in words.
    TaskType.REINFORCEMENT: frozenset({"ep_rew_mean"}),
    # REGRESSION and GAZE templates name the series with "{metric}", but their
    # prose is about an ERROR: "Error falls steadily", "l'erreur est en baisse".
    # R² is regression's first-choice metric and rises as the model improves,
    # so a good R² run was narrated "Error falls steadily. validation R2 0.84".
    # Only error metrics get that prose. CUSTOM names no metric at all.
    TaskType.REGRESSION: frozenset(
        {
            "MAE",
            "val_MAE",
            "RMSE",
            "val_RMSE",
            "MSE",
            "val_MSE",
            "MAPE",
            "val_MAPE",
            "MedAE",
            "RMSLE",
        }
    ),
    TaskType.GAZE: frozenset({"MAE", "val_MAE", "RMSE", "val_RMSE"}),
}


def _prose_fits_metric(task: TaskType, metric: str | None) -> bool:
    """Whether *task*'s templates can honestly describe *metric*."""
    assumed = _PROSE_ASSUMES.get(task)
    if assumed is None:
        return True
    if not metric:
        # No named series: the task's own metric is the only reading it could
        # be, which is what the templates already assume.
        return True
    return metric in assumed


def narrate(
    task: TaskType,
    phase: Phase,
    epoch: float | None,
    primary_value: float,
    delta: float | None,
    run_id: str,
    locale: str = "en",
    metric: str | None = None,
    counter: Counter | None = None,
) -> str:
    """Select and fill a narrative template deterministically for this run + epoch.

    ``delta`` is the change since the reading before, or None when there was
    none: a run's first reading, or the first of a metric the story moved to.
    Such a reading is told by a variant that states no change. It was given a
    change of 0, and 75 first frames of the corpus said "a change of 0 points
    since the previous reading" of a reading that never was.

    ``counter`` is what the number in ``epoch`` counts — an epoch, a step, an
    iteration, a boosting round — and the sentence names it by that.

    ``metric`` names the series the numbers came from. The regression and gaze
    templates used to write "MAE" into the sentence regardless, so an XGBoost
    run graded on RMSE was narrated as "MAE 68.0337" — a number correctly read
    and then labelled as a metric the run never logged.
    """
    prose_task = task if _prose_fits_metric(task, metric) else TaskType.CUSTOM
    templates = _load_templates(prose_task, phase, locale)
    picked = _pick(templates, run_id)
    if delta is None:
        # Picked again only if the variant states a change, so a first reading
        # already told without one keeps its sentence. Every phase's set has
        # such a variant (test_first_reading.py); the fallback is never taken.
        if states_a_change(picked):
            picked = _pick([t for t in templates if not states_a_change(t)] or templates, run_id)
        delta = 0.0

    template = counter_words(picked, counter, locale)

    epoch_str = str(int(epoch)) if epoch is not None else "?"
    delta_str = f"{delta:+.4f}" if delta != 0 else "0"
    # The same change in percentage points, for the metrics told as a
    # percentage: "accuracy 70.7%, a change of +0.0545" mixed two units.
    delta_pct_str = f"{delta * 100:+.1f}" if delta != 0 else "0"

    return (
        template.replace("{epoch}", epoch_str)
        .replace("{value}", f"{primary_value:.4f}")
        .replace("{delta_pct}", delta_pct_str)
        .replace("{delta}", delta_str)
        .replace("{value_pct}", f"{primary_value * 100:.1f}%")
        .replace("{metric}", _display_metric(metric, locale))
    )


# Canonical keys are stored in a machine form ("val_RMSE"); the story is a
# sentence, so it says "validation RMSE" — in the sentence's own language. The
# split word used to be English in every locale, so a French story read
# "L'erreur validation MAE descend" and a Farsi one carried an English word
# mid-sentence. Word order differs too: French and Farsi put it after.
_METRIC_SPLIT_WORDS: dict[str, tuple[tuple[str, str], ...]] = {
    "en": (("val_", "validation {}"), ("train_", "training {}")),
    "fr": (("val_", "{} de validation"), ("train_", "{} d'entraînement")),
    "fa": (("val_", "{} اعتبارسنجی"), ("train_", "{} آموزشی")),
}
# What a template's {metric} reads as when the run named no series.
_NO_METRIC: dict[str, str] = {"en": "error", "fr": "erreur", "fa": "خطا"}


def _display_metric(metric: str | None, locale: str = "en") -> str:
    if not metric:
        return _NO_METRIC.get(locale, _NO_METRIC["en"])
    for prefix, pattern in _METRIC_SPLIT_WORDS.get(locale, _METRIC_SPLIT_WORDS["en"]):
        if metric.startswith(prefix):
            return pattern.format(metric[len(prefix) :].replace("_", " "))
    return metric.replace("_", " ")
