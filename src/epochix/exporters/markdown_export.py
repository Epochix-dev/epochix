"""Markdown export — plain-English summary of a training run."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from epochix import cross_validation
from epochix.i18n import t
from epochix.story_engine.messages import frames_counter, phase_name
from epochix.story_engine.warnings import standing_warnings

if TYPE_CHECKING:
    from epochix.store.sqlite_store import RunStore

# Characters that turn text into markup. A run name comes from a log file, and
# these exports get pasted into VS Code previews, Notion and README renderers —
# several of which honour raw HTML, and most of which honour a link.
_MD_SPECIALS = re.compile(r"([\\`*_{}\[\]()#+\-.!|<>])")
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


def _md_escape(text: str) -> str:
    """Escape a log-derived string so it renders as the text it is.

    Without this, a run named ``[click](javascript:alert(1))`` exports as a
    working link, and ``<script>`` survives into any renderer that allows
    inline HTML. Neither is a name — both are markup the log author chose.
    """
    return _MD_SPECIALS.sub(r"\\\1", _CONTROL.sub("", text)).replace("\n", " ").replace("\r", " ")


def _code_safe(text: str) -> str:
    """Make a string safe *inside* a code span.

    Backslash escapes do not apply within backticks, so the only thing that can
    escape a code span is another backtick. Drop them, along with the pipe that
    would otherwise end the table cell.
    """
    return _CONTROL.sub("", text).replace("`", "").replace("|", "\\|").replace("\n", " ")


_GRADE_EMOJI: dict[str, str] = {
    "A+": "🏆",
    "A": "🥇",
    "A-": "🥈",
    "B+": "🥉",
    "B": "✅",
    "B-": "👍",
    "C+": "🙂",
    "C": "😐",
    "C-": "😕",
    "D": "⚠️",
    "F": "❌",
    "I": "⏳",
}

# The engine's own icons (story_engine/phases); the names are translated.
_PHASE_ICON: dict[str, str] = {
    "awakening": "🌱",
    "learning": "📚",
    "understanding": "💡",
    "mastering": "🎯",
    "polishing": "✨",
}

_MILESTONE_EMOJI: dict[str, str] = {
    "first_above_25": "🎯",
    "first_above_50": "🌟",
    "first_above_75": "🚀",
    "first_above_90": "🏆",
    "best_so_far": "✅",
    "biggest_jump": "⚡",
    "overfit_warning": "⚠️",
    "plateau": "😴",
    "lr_drop": "📉",
    "divergence": "💥",
    "training_complete": "🎓",
    "training_stopped": "⛔",
}


def build_markdown(run_id: str, store: RunStore) -> str:
    """Build a Markdown summary for a finished run.

    Returns
    -------
    str
        UTF-8 Markdown document.
    """
    run = store.get_run(run_id)
    if run is None:
        raise ValueError(f"Run not found: {run_id!r}")

    frames = store.get_story_frames(run_id)
    events = store.get_metric_events(run_id)

    lines: list[str] = []

    # ── Title & metadata ──────────────────────────────────────────────────
    title = _md_escape(run.name or run.id)
    # The language the run was narrated in, recorded at creation. Markdown is
    # UTF-8, so unlike the PDF it can carry every locale we ship.
    locale = str(run.config.get("locale", "en")) if run.config else "en"
    lines.append(f"# {title}")
    lines.append("")

    grade_str = run.final_grade.value if run.final_grade else "—"
    grade_emoji = _GRADE_EMOJI.get(grade_str, "")
    task_str = run.task_type.value if run.task_type else "custom"
    phase_str = ""
    if frames:
        last_phase = frames[-1].phase
        if last_phase is not None:
            icon = _PHASE_ICON.get(last_phase.value, "")
            phase_str = f"{icon} {phase_name(last_phase.value, locale)}".strip()

    lines.append(f"| {t('md.field', locale)} | {t('md.value', locale)} |")
    lines.append("|-------|-------|")
    lines.append(f"| **{t('md.grade', locale)}** | {grade_emoji} **{grade_str}** |")
    # Why the letter deserves less weight than it looks, if it does.
    if frames and frames[-1].grade_note is not None:
        note = t(f"grade_note.{frames[-1].grade_note}", locale)
        lines.append(f"| **{t('md.grade_note', locale)}** | {note} |")
    # How the letter was reached: fixed thresholds, or improvement. A run
    # stored before this was recorded says nothing rather than guess.
    if frames and frames[-1].grade_basis is not None:
        basis = t(f"grade_basis.{frames[-1].grade_basis}", locale)
        lines.append(f"| **{t('md.grade_basis', locale)}** | {basis} |")
    lines.append(f"| **{t('md.task', locale)}** | {task_str} |")
    lines.append(f"| **{t('md.final_phase', locale)}** | {phase_str or '—'} |")
    lines.append(
        f"| **{t('md.primary_metric', locale)}** | {_md_escape(str(run.primary_metric))} |"
    )
    if run.total_epochs_est:
        # The run's length, in what it counts by: a LoRA's 120 steps are not epochs.
        length = t("md.epochs", locale, frames_counter(frames))
        lines.append(f"| **{length}** | {run.total_epochs_est} |")
    if run.framework_detected:
        lines.append(f"| **{t('md.framework', locale)}** | {run.framework_detected} |")
    if run.finished_at:
        lines.append(
            f"| **{t('md.finished', locale)}** | {run.finished_at.strftime('%Y-%m-%d %H:%M')} |"
        )
    lines.append("")

    # ── Story summary ─────────────────────────────────────────────────────
    if run.story_summary:
        lines.append(f"## {t('md.summary', locale)}")
        lines.append("")
        lines.append(run.story_summary)
        lines.append("")

    # ── Final narrative ───────────────────────────────────────────────────
    if frames:
        last = frames[-1]
        if last.narrative:
            lines.append(f"## {t('md.final_state', locale)}")
            lines.append("")
            lines.append(f"*{last.narrative}*")
            lines.append("")

    # ── Key metrics ───────────────────────────────────────────────────────
    if events:
        # Latest value per canonical key
        latest: dict[str, float] = {}
        for ev in events:
            latest[ev.canonical_key] = ev.value

        lines.append(f"## {t('md.key_metrics', locale)}")
        lines.append("")
        lines.append(f"| {t('md.metric', locale)} | {t('md.final_value', locale)} |")
        lines.append("|--------|-------------|")
        for key, val in sorted(latest.items()):
            lines.append(f"| `{_code_safe(key)}` | `{val:.4f}` |")
        lines.append("")

    # ── Cross-validation / parameter search ───────────────────────────────
    lines.extend(_cv_section(run.config or {}, locale))

    # ── Milestones ────────────────────────────────────────────────────────
    # Read from the store's own list: frames came back from the store with
    # none, so this section never appeared, and the milestones a run ends
    # with belong to no frame.
    milestones = store.get_milestones(run_id)
    if milestones:
        lines.append(f"## {t('md.milestones', locale)}")
        lines.append("")
        # Dated by what the run counts: "(epoch 0)" beside a boosting round.
        counted = frames_counter(frames)
        for m in milestones:
            emoji = _MILESTONE_EMOJI.get(m.kind, "📌")
            epoch_str = (
                f" ({t('cover.epoch_n', locale, counted)} {m.epoch:g})"
                if m.epoch is not None
                else ""
            )
            msg = m.message or m.kind.replace("_", " ").title()
            lines.append(f"- {emoji} **{msg}**{epoch_str}")
        lines.append("")

    # ── Warnings ─────────────────────────────────────────────────────────
    # Only the warnings that still stand: the report listed a withdrawn overfit
    # warning, and then its withdrawal, both under a warning sign.
    standing = standing_warnings(w for f in frames for w in f.warnings)
    if standing:
        lines.append(f"## {t('md.warnings', locale)}")
        lines.append("")
        for w in standing:
            lines.append(f"> ⚠️ {w.message}")
        lines.append("")

    # ── Footer ────────────────────────────────────────────────────────────
    lines.append("---")
    lines.append("")
    repo = "https://github.com/epochix-dev/epochix"
    lines.append(f"*Generated by [epochix]({repo}) · Run ID: `{run_id}`*")
    lines.append("")

    return "\n".join(lines)


def _cv_section(config: dict[str, object], locale: str) -> list[str]:
    """Every setting a search tried, or a plain cross-validation's folds.

    Only one number per metric reaches the chart; this is where the rest go,
    so a search's comparison — the reason to run one — leaves the terminal.
    """
    cv = config.get("cross_validation")
    if not isinstance(cv, dict):
        return []
    rows = cross_validation.summarise(cv)
    if not rows:
        return []
    search = cross_validation.is_search(cv)
    out = [f"## {t('cv.search_title' if search else 'cv.title', locale)}", ""]
    head = [t("cv.metric", locale), t("cv.mean", locale), t("cv.spread", locale)]
    head += [t("cv.range", locale), t("cv.folds", locale)]
    if search:
        head.insert(0, t("cv.setting", locale))
    out.append("| " + " | ".join(head) + " |")
    out.append("|" + "---|" * len(head))
    for r in rows:
        cells = [
            f"`{_code_safe(r.metric)}`",
            f"**{r.mean:.4g}**" if r.chosen else f"{r.mean:.4g}",
            "" if r.std is None else f"{r.std:.4g}",
            f"{r.lowest:.4g} – {r.highest:.4g}",
            str(r.folds),
        ]
        if search:
            mark = f" ({t('cv.chosen', locale)})" if r.chosen else ""
            cells.insert(0, f"`{_code_safe(r.setting)}`{mark}")
        out.append("| " + " | ".join(cells) + " |")
    out += ["", f"*{t('cv.search_note' if search else 'cv.note', locale)}*", ""]
    return out
