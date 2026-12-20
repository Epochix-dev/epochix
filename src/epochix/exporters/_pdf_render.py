"""PDF rendering with no system libraries.

WeasyPrint produced a better-looking document and cannot be a default
dependency: on Windows ``pip install weasyprint`` succeeds and the import then
dies loading ``libgobject-2.0-0``, because it needs GTK. Shipping that in the
base install would break ``pip install epochix`` for a whole platform.

fpdf2 is pure Python (3.2 MB; fonttools, defusedxml, pillow — all wheels, no
system libraries), so PDF export works from the one install everyone already
does. The text stays real vector text, selectable and searchable, rather than
a rasterised page.

The layout mirrors the slides the HTML version produced: a cover carrying the
grade, one page per training phase, the milestones, and a final-metrics
appendix.
"""

from __future__ import annotations

import importlib.util
import re
import unicodedata
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any

from epochix import cross_validation
from epochix.i18n import is_rtl, t
from epochix.normalizer.canonical_keys import is_recognised
from epochix.story_engine.comparison import told_on
from epochix.story_engine.config_loader import GradeConfig, active_grade_config
from epochix.story_engine.grade import metric_direction
from epochix.story_engine.messages import frames_counter, message, phase_name

if TYPE_CHECKING:
    from collections.abc import Sequence

    from epochix.enums import TaskType
    from epochix.exporters.compare_export import Comparison
    from epochix.models import Counter, MetricEvent, Milestone, Run, StoryFrame

# Landscape A4 in mm — a report that is read on screen, not printed to be
# bound, so it matches a slide's proportions rather than a page's.
_W, _H = 297.0, 210.0
_MARGIN = 20.0

# Vazirmatn (SIL Open Font License 1.1; OFL.txt beside it) draws Persian and
# Latin. fpdf2's core fonts are Latin-1 only, so a Farsi report used to fall
# back to English chrome with its sentences left out. Persian also needs
# shaping — joined letters, right-to-left order — which fpdf2 does through
# the optional uharfbuzz (`pip install "epochix[pdf]"`). Without it the
# letters would be drawn isolated and backwards, which is worse than English.
_FONT_DIR = Path(__file__).parent / "fonts"
_UNICODE_FAMILY = "vazirmatn"

_INK = (26, 30, 46)
_MUTED = (122, 132, 160)
_RULE = (222, 226, 238)

_GRADE_RGB: dict[str, tuple[int, int, int]] = {
    "A+": (34, 160, 96),
    "A": (34, 160, 96),
    "A-": (52, 168, 110),
    "B+": (86, 156, 214),
    "B": (86, 156, 214),
    "B-": (104, 164, 216),
    "C+": (214, 158, 46),
    "C": (214, 158, 46),
    "C-": (216, 168, 70),
    "D": (214, 108, 46),
    "F": (198, 62, 62),
}


def can_draw_persian() -> bool:
    """Whether this install has what a Persian PDF needs: the font and a shaper."""
    return (
        importlib.util.find_spec("uharfbuzz") is not None
        and (_FONT_DIR / "Vazirmatn-Regular.ttf").is_file()
        and (_FONT_DIR / "Vazirmatn-Bold.ttf").is_file()
    )


def _pdf(*, unicode: bool = False) -> Any:  # noqa: ANN401 - fpdf2 ships no py.typed
    from fpdf import FPDF

    class _Doc(FPDF):
        # Whether text is drawn with the embedded font (see _s and _text).
        epx_unicode = False

    doc = _Doc(orientation="L", unit="mm", format="A4")
    doc.set_auto_page_break(auto=True, margin=_MARGIN)
    # Core fonts unless the report needs more: identical output everywhere,
    # nothing embedded. A report that needs Persian embeds Vazirmatn and
    # shapes its text, each paragraph taking the direction of its script.
    doc.epx_unicode = unicode
    if unicode:
        doc.add_font(_UNICODE_FAMILY, "", str(_FONT_DIR / "Vazirmatn-Regular.ttf"))
        doc.add_font(_UNICODE_FAMILY, "B", str(_FONT_DIR / "Vazirmatn-Bold.ttf"))
        doc.set_text_shaping(use_shaping_engine=True)
    doc.set_font(_UNICODE_FAMILY if unicode else "helvetica", size=12)
    return doc


def _text(doc: Any, size: int, colour: tuple[int, int, int], style: str = "") -> None:  # noqa: ANN401
    family = _UNICODE_FAMILY if getattr(doc, "epx_unicode", False) else "helvetica"
    doc.set_font(family, style=style, size=size)
    doc.set_text_color(*colour)


def _s(doc: Any, value: object) -> str:  # noqa: ANN401
    """Text as this document can draw it: the core fonts' Latin-1, or with the
    embedded font, laid out right to left where it is Farsi."""
    if getattr(doc, "epx_unicode", False):
        return _rtl_safe(str(value))
    return _ascii(value)


# Zero-width non-joiner and right-to-left mark; see _rtl_safe.
_ZWNJ, _RLM = "\u200c", "\u200f"
# Narrow no-break space: the half-space ZWNJ is drawn as in Farsi type.
_NNBSP = "\u202f"


def _rtl_safe(text: str) -> str:
    """Farsi text as fpdf2 lays it out correctly.

    Two faults scrambled word order in every Farsi PDF since they could be
    drawn (0.7.15), found by reading a rendered page rather than by a test:

    * **A paragraph's direction comes from its first strong letter**, as the
      Unicode bidi algorithm says. A Farsi sentence that opens with a run
      name or a metric — "{a} و {b} …", "{metric} در دوره …" — therefore
      became a left-to-right paragraph, and every run of Farsi after a
      number came out in reverse. A right-to-left mark in front makes the
      paragraph what it is.
    * **fpdf2 misplaces text around a zero-width non-joiner.** Written
      Farsi uses one in almost every sentence (می\u200cشود, آن\u200cها), and
      the pieces it joined were drawn in the wrong place, even on one line.
      A narrow no-break space does the ZWNJ's job — the letters either side
      stay unjoined — draws as the half-space Farsi typesetting shows, and
      cannot break a line inside the word.

    Text with no Arabic-script letter is returned unchanged.
    """
    if not any(_is_arabic_script(ch) for ch in text):
        return text
    lines = text.replace(_ZWNJ, _NNBSP).split("\n")
    return "\n".join(_RLM + line if _first_strong_is_ltr(line) else line for line in lines)


def _is_arabic_script(ch: str) -> bool:
    return unicodedata.bidirectional(ch) in ("R", "AL")


def _first_strong_is_ltr(line: str) -> bool:
    """Whether the bidi algorithm would lay this line out left to right."""
    for ch in line:
        kind = unicodedata.bidirectional(ch)
        if kind == "L":
            return True
        if kind in ("R", "AL"):
            return False
    return False


def _lead(locale: str) -> str:
    """Alignment for full-width text: a right-to-left language starts at the right."""
    return "R" if is_rtl(locale) else "L"


def _ascii(value: object) -> str:
    """Make text safe for fpdf2's Latin-1 core fonts.

    `transliterate` first, because it maps rather than blanks: the
    narratives are full of em dashes and curly quotes, and a bare Latin-1
    encode turned every one of them into "?" — "only one direction from here"
    read as "?  only one direction from here". Same table the CLI already uses
    for Windows consoles, so both surfaces degrade the same way.

    The replace() is the backstop for anything the table does not know. Losing
    one glyph beats losing the document, and run names come from log files, so
    genuinely arbitrary characters do arrive here.
    """
    from epochix.console import transliterate

    return transliterate(str(value)).encode("latin-1", "replace").decode("latin-1")


# Series colours, in the order they are assigned. Training and validation of
# the same family sit next to each other so a reader can tell the pair apart at
# a glance without reading the legend.
_SERIES_RGB: tuple[tuple[int, int, int], ...] = (
    (86, 156, 214),  # blue   - first series (usually train)
    (214, 108, 46),  # orange - second series (usually validation)
    (34, 160, 96),  # green
    (146, 108, 214),  # purple
)

_GRID = (232, 236, 245)

# Which canonical keys belong on which chart. A loss and an accuracy share no
# scale, so drawing them on one axis would make the smaller one a flat line
# along the bottom and imply it never moved.
_LOSS_KEYS = ("train_loss", "val_loss", "log_loss", "val_log_loss", "MSE", "val_MSE")
_QUALITY_KEYS = (
    "accuracy",
    "val_accuracy",
    "f1",
    "val_f1",
    "AUC",
    "val_AUC",
    "mAP",
    "mAP50",
    "IoU",
    "mIoU",
    "Dice",
    "R2",
    "val_R2",
)
_ERROR_KEYS = ("MAE", "val_MAE", "RMSE", "val_RMSE", "MAPE", "val_MAPE")

# A search or a boosting run whose objective we do not recognise reports it
# under "custom". It is still a real series with a real shape, and it was the
# only thing a GridSearchCV run produced — charted on its own axis, since it
# shares a scale with nothing else.
_MAX_UNRECOGNISED_SERIES = 4


def _unrecognised_keys(events: Sequence[MetricEvent]) -> list[str]:
    """The run's metrics we do not know by name, in the order they first appear.

    They used to arrive merged under one key, "custom"; each now keeps its own
    name, so each is its own series. Capped so a log full of them stays legible.
    """
    keys: list[str] = []
    for event in events:
        key = event.canonical_key
        if key not in keys and not is_recognised(key):
            keys.append(key)
    return keys[:_MAX_UNRECOGNISED_SERIES]


def _series(
    events: Sequence[MetricEvent], keys: Sequence[str]
) -> list[tuple[str, list[tuple[float, float]]]]:
    """Collect (label, [(x, y)]) for the requested keys, in the given order.

    The x axis is the epoch when the run has one and the event index when it
    does not — a boosting round or a bare `iter` counter is still a real
    ordering, whereas inventing epoch numbers would not be.
    """
    grouped: dict[str, list[tuple[float, float]]] = {}
    for i, event in enumerate(events):
        if event.value is None or event.canonical_key not in keys:
            continue
        x = event.epoch if event.epoch is not None else float(i)
        grouped.setdefault(event.canonical_key, []).append((x, float(event.value)))
    out: list[tuple[str, list[tuple[float, float]]]] = []
    for key in keys:
        points = grouped.get(key)
        if points:
            out.append((key, sorted(points)))
    return out


def _line_chart(
    doc: Any,  # noqa: ANN401
    x: float,
    y: float,
    w: float,
    h: float,
    series: list[tuple[str, list[tuple[float, float]]]],
    title: str,
) -> None:
    """Draw one line chart. Nothing is drawn for an empty or flat-x series.

    The whole point of this product is the shape of a curve, and the PDF had
    none: a 20-epoch run exported five pages of four text lines each and not a
    single graphic. Every number needed was already loaded.
    """
    if not series:
        return

    xs = [px for _, pts in series for px, _ in pts]
    ys = [py for _, pts in series for _, py in pts]
    if not xs or not ys:
        return
    x_lo, x_hi = min(xs), max(xs)
    y_lo, y_hi = min(ys), max(ys)
    if y_hi - y_lo < 1e-12:
        # A perfectly flat series still deserves to be shown, but a zero-height
        # span would divide by zero and put the line at an arbitrary height.
        y_lo, y_hi = y_lo - 1.0, y_hi + 1.0
    x_span = (x_hi - x_lo) or 1.0
    y_span = y_hi - y_lo

    _text(doc, 11, _INK, "B")
    doc.set_xy(x, y)
    doc.cell(w, 6, _s(doc, title))

    top = y + 8.0
    plot_h = h - 8.0

    def px(vx: float) -> float:
        return x + (vx - x_lo) / x_span * w

    def py(vy: float) -> float:
        return top + plot_h - (vy - y_lo) / y_span * plot_h

    # Gridlines with their real values, so the axis is readable rather than
    # decorative.
    doc.set_line_width(0.15)
    _text(doc, 7, _MUTED)
    for i in range(4):
        gy = top + plot_h * i / 3.0
        doc.set_draw_color(*_GRID)
        doc.line(x, gy, x + w, gy)
        doc.set_xy(x + w + 1.0, gy - 2.0)
        doc.cell(16, 4, _s(doc, f"{y_hi - y_span * i / 3.0:.4g}"))

    legend_x = x
    for index, (label, points) in enumerate(series):
        colour = _SERIES_RGB[index % len(_SERIES_RGB)]
        doc.set_draw_color(*colour)
        doc.set_line_width(0.6)
        if len(points) == 1:
            # One reading is a point, not a line. Drawing a segment would
            # invent a trend the run never had.
            only_x, only_y = points[0]
            doc.set_fill_color(*colour)
            doc.circle(px(only_x) - 0.8, py(only_y) - 0.8, 1.6, style="F")
        else:
            for (ax, ay), (bx, by) in pairwise(points):
                doc.line(px(ax), py(ay), px(bx), py(by))

        # Legend swatch, on the line's own colour. Each entry is as wide as its
        # label: a fixed 42 mm slot ran a run name such as
        # "pytorch_lightning_30ep.log" into the next entry's swatch.
        ly = top + plot_h + 4.0
        doc.set_line_width(1.2)
        doc.line(legend_x, ly + 1.5, legend_x + 5.0, ly + 1.5)
        _text(doc, 8, _MUTED)
        text = _s(doc, label)
        width = doc.get_string_width(text) + 1.0
        doc.set_xy(legend_x + 6.5, ly - 0.5)
        doc.cell(width, 4, text)
        legend_x += 6.5 + width + 6.0

    # x axis extent, so "epoch 1 to 20" is stated rather than assumed.
    _text(doc, 7, _MUTED)
    doc.set_xy(x, top + plot_h + 0.5)
    doc.cell(20, 4, _s(doc, f"{x_lo:g}"))
    doc.set_xy(x + w - 20.0, top + plot_h + 0.5)
    doc.cell(20, 4, _s(doc, f"{x_hi:g}"), align="R")
    doc.set_line_width(0.2)


def _charts_page(
    doc: Any,  # noqa: ANN401
    events: Sequence[MetricEvent],
    locale: str = "en",
) -> None:
    """A page of curves — the thing a training report exists to show."""
    panels = [
        (t("pdf.chart.loss", locale), _series(events, _LOSS_KEYS)),
        (t("pdf.chart.quality", locale), _series(events, _QUALITY_KEYS)),
        (t("pdf.chart.error", locale), _series(events, _ERROR_KEYS)),
        (t("col.metric", locale), _series(events, _unrecognised_keys(events))),
    ]
    panels = [(t, s) for t, s in panels if s]
    if not panels:
        return

    doc.add_page()
    _text(doc, 22, _INK, "B")
    doc.cell(
        0, 12, _s(doc, t("pdf.charts", locale)), align=_lead(locale), new_x="LMARGIN", new_y="NEXT"
    )

    # Two panels per row, and the row height grows when there is only one row.
    # Fixed-height panels left two thirds of a landscape page blank, which is
    # the emptiness this whole change is about.
    # A single panel spans the width rather than sitting in a half-empty page;
    # a boosting run logs only a loss and was leaving the right half blank.
    per_row = 1 if len(panels) == 1 else 2
    chart_w = (_W - _MARGIN * 2 - 26.0) / per_row
    chart_h = 128.0 if len(panels) <= 2 else 62.0
    for i, (title, series) in enumerate(panels):
        col, row = i % per_row, i // per_row
        _line_chart(
            doc,
            _MARGIN + col * (chart_w + 20.0),
            32.0 + row * (chart_h + 18.0),
            chart_w,
            chart_h,
            series,
            title,
        )


def _fmt(value: float) -> str:
    """Four significant figures, without trailing noise on round numbers."""
    return f"{value:.4g}"


def _told_metric(run: Run, frames: Sequence[StoryFrame]) -> str:
    """The metric the run's story ended on, and so the one it was graded on."""
    return told_on(frames) or run.primary_metric or ""


def _best_and_final(
    frames: Sequence[StoryFrame], metric: str, lower_better: bool | None
) -> tuple[StoryFrame | None, StoryFrame | None]:
    """The best frame on *metric* and the last; no best when nothing says which way.

    Only frames on *metric*: a story that starts on a training loss and moves
    to a validation accuracy carries both, and the best of all of them put a
    loss of 1.925 on the cover as the run's best validation accuracy.
    """
    scored = [
        f
        for f in frames
        if f.primary_metric_value is not None and f.primary_metric in (metric, None)
    ]
    if not scored:
        return None, None
    if lower_better is None:
        return None, scored[-1]
    best = (min if lower_better else max)(scored, key=lambda f: f.primary_metric_value)
    return best, scored[-1]


def _cover_facts(
    doc: Any,  # noqa: ANN401
    run: Run,
    frames: Sequence[StoryFrame],
    events: Sequence[MetricEvent],
    locale: str = "en",
    config: GradeConfig | None = None,
) -> None:
    """The evidence behind the grade, on the page that states it.

    The cover used to carry a letter, an id, a task, a date and one sentence —
    nothing that showed why the letter was that letter. A grade is the loudest
    claim this product makes and it was the least supported thing on the page.
    """
    metric = _told_metric(run, frames)
    lower_better = metric_direction(metric, run.task_type, config)
    best, final = _best_and_final(frames, metric, lower_better)

    epochs = sorted({e.epoch for e in events if e.epoch is not None})
    rows: list[tuple[str, str]] = []

    if final is not None:
        rows.append((f"{t('cover.final', locale)} {metric}", _fmt(final.primary_metric_value)))
    if best is not None and final is not None:
        at = (
            f" ({t('cover.epoch_n', locale, best.counter)} {best.epoch:g})"
            if best.epoch is not None
            else ""
        )
        rows.append((f"{t('cover.best', locale)} {metric}", _fmt(best.primary_metric_value) + at))
        # The gap between best and final is the "should I have stopped
        # earlier?" answer, and it was nowhere in the document.
        if best.epoch is not None and final.epoch is not None and best.epoch != final.epoch:
            drift = final.primary_metric_value - best.primary_metric_value
            # Say which way. The sign alone is ambiguous: +0.002 on a log-loss
            # is the model getting WORSE, and a reader should not have to know
            # the metric's direction to read its own report.
            worse = (drift > 0) if lower_better else (drift < 0)
            direction = t("cover.worse" if worse else "cover.better", locale)
            rows.append((t("cover.since_best", locale), f"{_fmt(abs(drift))} {direction}"))
    if epochs:
        counted = t("cover.epochs", locale, frames_counter(frames))
        rows.append((counted, f"{epochs[0]:g} - {epochs[-1]:g} ({len(epochs)})"))
    if run.parser_used:
        rows.append((t("cover.read_by", locale), run.parser_used))

    # How the letter above was reached, and why it deserves less weight than
    # it looks, if it does. The dashboard and the Markdown report said the
    # first; the PDF a reader is handed did not.
    last_basis = frames[-1].grade_basis if frames else None
    last_note = frames[-1].grade_note if frames else None
    if not rows and last_note is None and last_basis is None:
        return

    doc.ln(4)
    width = 92.0
    left = (_W - width) / 2.0
    for label, value in rows:
        doc.set_x(left)
        _text(doc, 10, _MUTED)
        doc.cell(38, 6, _s(doc, label))
        _text(doc, 10, _INK, "B")
        doc.cell(54, 6, _s(doc, value), new_x="LMARGIN", new_y="NEXT")
    sentences = []
    if last_basis is not None:
        sentences.append(t(f"grade_basis.{last_basis}", locale))
    if last_note is not None:
        sentences.append(t(f"grade_note.{last_note}", locale))
    if sentences:
        doc.ln(2)
        doc.set_x(left)
        _text(doc, 10, _MUTED)
        doc.multi_cell(width, 5, _s(doc, " ".join(sentences)), align="C")


def _epoch_table(
    doc: Any,  # noqa: ANN401
    frames: Sequence[StoryFrame],
    run: Run,
    locale: str = "en",
    config: GradeConfig | None = None,
) -> None:
    """Every epoch, not only the three that changed phase.

    One page per phase rendered 3 pages for an 11-frame run: eight readings
    were simply absent from the report, including whichever one was the best.
    """
    rows = [f for f in frames if f.primary_metric_value is not None]
    if len(rows) < 2:
        return

    metric = _told_metric(run, rows)
    best, _ = _best_and_final(rows, metric, metric_direction(metric, run.task_type, config))

    # A step or a boosting round is not an epoch, and a row is a reading.
    counter = frames_counter(rows)
    columns = (
        (t("col.epoch", locale, counter), 22.0),
        (metric or t("col.value", locale), 34.0),
        (t("col.change", locale), 26.0),
        (t("col.phase", locale), 34.0),
    )

    def start_page(*, first: bool) -> None:
        """Title and column headers. Repeated on every continuation page.

        A 40-round run overflows one page, and the second page used to open on
        a bare data row: five unlabelled columns of numbers with no title and
        no header anywhere on the sheet.
        """
        doc.add_page()
        _text(doc, 22, _INK, "B")
        doc.cell(
            0,
            12,
            _s(doc, t("pdf.epochs" if first else "pdf.epochs_continued", locale, counter)),
            align=_lead(locale),
            new_x="LMARGIN",
            new_y="NEXT",
        )
        doc.ln(2)
        _text(doc, 9, _MUTED)
        for header, width in columns:
            doc.cell(width, 6, _s(doc, header))
        doc.cell(0, 6, _s(doc, t("col.grade", locale)), new_x="LMARGIN", new_y="NEXT")
        doc.set_draw_color(*_RULE)
        doc.line(_MARGIN, doc.get_y(), _W - _MARGIN, doc.get_y())
        doc.ln(1)

    start_page(first=True)

    row_h = 5.5
    previous: float | None = None
    previous_metric: str | None = None
    for frame in rows:
        if doc.get_y() + row_h > _H - _MARGIN:
            start_page(first=False)
        value = frame.primary_metric_value
        # A reading of another metric (the story's before it moved to this
        # one) is named, and no change is measured across the move.
        own = frame.primary_metric
        other = own is not None and own != metric
        delta = "" if previous is None or own != previous_metric else f"{value - previous:+.4g}"
        previous, previous_metric = value, own
        is_best = best is not None and frame is best

        _text(doc, 9, _INK, "B" if is_best else "")
        doc.cell(22.0, 5.5, _s(doc, f"{frame.epoch:g}" if frame.epoch is not None else "-"))
        doc.cell(34.0, 5.5, _s(doc, f"{_fmt(value)} ({own})" if other else _fmt(value)))
        doc.cell(26.0, 5.5, _s(doc, delta))
        doc.cell(34.0, 5.5, _s(doc, phase_name(frame.phase.value, locale) if frame.phase else ""))
        label = frame.grade.value if frame.grade else ""
        doc.cell(
            0,
            5.5,
            # The marker was an English literal in every locale.
            _s(doc, f"{label}   ({t('col.best', locale)})" if is_best else label),
            new_x="LMARGIN",
            new_y="NEXT",
        )


def _cv_page(doc: Any, run: Run, locale: str = "en") -> None:  # noqa: ANN401
    """Every setting a search tried, or a plain cross-validation's folds.

    The chart carries one number per metric — the chosen setting's mean —
    and the rest of what the folds said was not in the report at all.
    """
    cv = (run.config or {}).get("cross_validation")
    if not isinstance(cv, dict):
        return
    rows = cross_validation.summarise(cv)
    if not rows:
        return
    search = cross_validation.is_search(cv)

    doc.add_page()
    _text(doc, 22, _INK, "B")
    title = t("cv.search_title" if search else "cv.title", locale)
    doc.cell(0, 12, _s(doc, title), align=_lead(locale), new_x="LMARGIN", new_y="NEXT")
    doc.ln(2)

    head = [t("cv.metric", locale), t("cv.mean", locale), t("cv.spread", locale)]
    head += [t("cv.range", locale), t("cv.folds", locale)]
    widths: list[float] = [28.0, 20.0, 22.0, 34.0, 14.0]
    if search:
        head.insert(0, t("cv.setting", locale))
        widths.insert(0, _W - 2 * _MARGIN - sum(widths))
    _text(doc, 9, _INK)
    # A table, not cells: a setting such as "criterion=gini, max_depth=8,
    # min_samples_leaf=4" is longer than any fixed column, and wraps here.
    with doc.table(
        col_widths=tuple(widths),
        width=sum(widths),
        first_row_as_headings=True,
        borders_layout="HORIZONTAL_LINES",
        line_height=5.5,
    ) as table:
        header = table.row()
        for h in head:
            header.cell(_s(doc, h))
        for r in rows:
            cells = [
                r.metric,
                f"{r.mean:.4g}",
                "" if r.std is None else f"{r.std:.4g}",
                f"{r.lowest:.4g} - {r.highest:.4g}",
                str(r.folds),
            ]
            if search:
                mark = f"  ({t('cv.chosen', locale)})" if r.chosen else ""
                cells.insert(0, r.setting + mark)
            row = table.row()
            for c in cells:
                row.cell(_s(doc, c))
    doc.ln(4)
    _text(doc, 9, _MUTED)
    note = t("cv.search_note" if search else "cv.note", locale)
    doc.multi_cell(0, 5, _s(doc, note), align=_lead(locale))


def _drawable_locale(locale: str) -> bool:
    """Whether a locale's own words survive Latin-1.

    English and French do. Farsi does not: every heading, label and narrative
    came out as a row of question marks, so localising the PDF made a Farsi
    report *less* readable than an English one — the structure stopped being
    navigable too.
    """
    probe = t("pdf.epochs", locale) + t("cover.best", locale)
    return _ascii(probe).count("?") == probe.count("?")


_UNRENDERABLE_NOTE = (
    "This report is in English: drawing this run's language needs the PDF "
    'extra (pip install "epochix[pdf]"). The HTML and Markdown exports carry it '
    "already."
)


def _display_title(run: Run, doc: Any = None) -> str:  # noqa: ANN401
    """A cover title that is readable, even when the name is not renderable.

    fpdf2's core fonts are Latin-1, so a Farsi or CJK name comes back from
    `_ascii` as a row of question marks: "??????" told a reader nothing and
    looked like corruption rather than a limitation. Whatever survives is kept
    ("آزمایش mixed 実験" keeps "mixed", "café" keeps itself); when nothing
    legible survives the run id is used, which is at least a real identifier.

    The untouched name still reaches the document metadata, which is UTF-16 and
    needs no font — so the viewer's title bar and the file properties show it
    correctly whatever the page can draw.
    """
    name = run.name or run.id
    if getattr(doc, "epx_unicode", False):
        return _rtl_safe(name if len(name) <= 56 else name[:55] + "\u2026")
    rendered = _ascii(name).replace("?", " ").strip()
    rendered = " ".join(rendered.split())
    if sum(ch.isalnum() for ch in rendered) < 2:
        return run.id
    if len(rendered) > 56:
        # ASCII dots, not U+2026. This function exists to hand the core fonts
        # something they can encode, and an ellipsis is outside Latin-1 — it
        # raised FPDFUnicodeEncodingException on every over-long name.
        rendered = rendered[:53] + "..."
    return rendered


def _final_metrics_table(
    doc: Any,  # noqa: ANN401
    events: Sequence[MetricEvent],
    locale: str,
    counter: str | None = None,
    task: TaskType | None = None,
    config: GradeConfig | None = None,
) -> None:
    """Every series with its final value, its best, and how far it moved.

    A series whose direction nothing gives has no best: its largest reading
    was shown as one, so a learning rate's and an epoch time's highest
    values were each the run's "best".

    This was a bare list of numbers with nothing to compare them against — no
    best, no direction, no sense of whether 0.6012 was where the run started or
    where it got to.
    """
    series: dict[str, list[tuple[float | None, float]]] = {}
    for event in events:
        if event.value is not None:
            series.setdefault(event.canonical_key, []).append((event.epoch, float(event.value)))
    if not series:
        return

    doc.add_page()
    _text(doc, 22, _INK, "B")
    doc.cell(
        0,
        14,
        _s(doc, t("pdf.final_metrics", locale)),
        align=_lead(locale),
        new_x="LMARGIN",
        new_y="NEXT",
    )
    doc.ln(2)

    widths = (52.0, 32.0, 46.0, 32.0)
    _text(doc, 9, _MUTED)
    for header, width in zip(
        (
            t("col.metric", locale),
            t("col.final", locale),
            t("cover.best", locale),
            t("col.change", locale),
        ),
        widths,
        strict=True,
    ):
        doc.cell(width, 6, _s(doc, header))
    doc.ln(6)
    doc.set_draw_color(*_RULE)
    doc.line(_MARGIN, doc.get_y(), _W - _MARGIN, doc.get_y())
    doc.ln(1)

    for key in sorted(series):
        points = series[key]
        first, final = points[0][1], points[-1][1]
        lower_better = metric_direction(key, task, config)
        if lower_better is None:
            best_text = "—"
        else:
            best_epoch, best = (min if lower_better else max)(points, key=lambda pt: pt[1])
            at = (
                f" ({t('cover.epoch_n', locale, counter)} {best_epoch:g})"
                if best_epoch is not None
                else ""
            )
            best_text = _fmt(best) + at

        _text(doc, 9, _INK)
        doc.cell(widths[0], 5.5, _s(doc, key))
        doc.cell(widths[1], 5.5, _s(doc, _fmt(final)))
        doc.cell(widths[2], 5.5, _s(doc, best_text))
        # Signed, and only when there is more than one reading: a single
        # measurement has not changed by zero, it has not changed at all.
        doc.cell(
            widths[3],
            5.5,
            _s(doc, f"{final - first:+.4g}" if len(points) > 1 else ""),
            new_x="LMARGIN",
            new_y="NEXT",
        )


# What each kind of milestone says, by its message key. "first_above_N" is
# "ms_crossed" with N as the percentage.
_MILESTONE_MESSAGES = {
    "best_so_far": "ms_best",
    "biggest_jump": "ms_biggest_jump",
    "training_complete": "ms_complete",
}

# The error a crashed run stopped on is not a field of the milestone; it ends
# the stored sentence in every language (": {error}."), and is read from there.
_STOPPED_ON = re.compile(r": ([A-Za-z_][\w.]{0,120}?)\.$")


def milestone_in_english(m: Milestone, counter: Counter | None) -> str | None:
    """A milestone's sentence in English, from what it holds.

    For a report that falls back to English: the stored sentence is in the
    run's language, which the page cannot draw. Built the way the engine
    builds it (story_engine/milestones.py), from the kind and the value;
    ``None`` for a kind it does not know.
    """
    value = "" if m.value is None else f"{m.value:.4f}"
    if m.kind.startswith("first_above_"):
        pct = m.kind.removeprefix("first_above_")
        return message("ms_crossed", "en", pct=pct, value=value)
    if m.kind == "training_stopped":
        named = _STOPPED_ON.search(m.message)
        if named is None:
            return message("ms_stopped_unnamed", "en")
        return message("ms_stopped", "en", error=named.group(1))
    key = _MILESTONE_MESSAGES.get(m.kind)
    return None if key is None else message(key, "en", counter, value=value)


def _milestones_page(
    doc: Any,  # noqa: ANN401
    milestones: Sequence[Milestone],
    locale: str,
    counter: Counter | None,
    *,
    in_own_language: bool,
) -> None:
    """Every milestone the run reached, each under when it was reached.

    The HTML and Markdown reports listed them; the PDF had no page for them.
    In the order they were reached, which is the order they are stored in.
    """
    rows: list[tuple[str, str]] = []
    for m in milestones:
        said = m.message if in_own_language else milestone_in_english(m, counter)
        if not said:
            continue
        when = f"{t('cover.epoch_n', locale, counter)} {m.epoch:g}" if m.epoch is not None else ""
        rows.append((when, said))
    if not rows:
        return

    doc.add_page()
    _text(doc, 22, _INK, "B")
    doc.cell(
        0,
        14,
        _s(doc, t("md.milestones", locale)),
        align=_lead(locale),
        new_x="LMARGIN",
        new_y="NEXT",
    )
    doc.ln(2)
    for when, said in rows:
        if when:
            _text(doc, 10, _MUTED)
            doc.cell(0, 5, _s(doc, when), align=_lead(locale), new_x="LMARGIN", new_y="NEXT")
        _text(doc, 13, _INK)
        doc.multi_cell(0, 7, _s(doc, said), align=_lead(locale))
        doc.ln(3)


def _skills_and_model(
    doc: Any,  # noqa: ANN401
    run: Run,
    frames: Sequence[StoryFrame],
    locale: str,
) -> None:
    """The skill bars and the architecture, both already on the dashboard.

    The engine scores four dimensions for every frame and the log's model
    summary is parsed into real layers; neither had ever reached the document.
    """
    skills = frames[-1].skill_dimensions if frames else {}
    layers = (run.config or {}).get("architecture")
    layers = layers if isinstance(layers, list) else []
    if not skills and not layers:
        return

    doc.add_page()

    if skills:
        _text(doc, 22, _INK, "B")
        doc.cell(
            0,
            14,
            _s(doc, t("pdf.skills", locale)),
            align=_lead(locale),
            new_x="LMARGIN",
            new_y="NEXT",
        )
        doc.ln(1)
        bar_w = 96.0
        for name, value in skills.items():
            share = max(0.0, min(1.0, float(value)))
            y = doc.get_y()
            _text(doc, 10, _MUTED)
            doc.cell(46.0, 7, _s(doc, str(name)))
            doc.set_fill_color(*_RULE)
            doc.rect(_MARGIN + 46.0, y + 1.6, bar_w, 3.6, style="F")
            doc.set_fill_color(86, 156, 214)
            doc.rect(_MARGIN + 46.0, y + 1.6, bar_w * share, 3.6, style="F")
            doc.set_xy(_MARGIN + 46.0 + bar_w + 3.0, y)
            _text(doc, 10, _INK, "B")
            doc.cell(20.0, 7, _s(doc, f"{share:.2f}"), new_x="LMARGIN", new_y="NEXT")
        doc.ln(4)

    if layers:
        _text(doc, 16, _INK, "B")
        doc.cell(
            0,
            10,
            _s(doc, t("pdf.architecture", locale)),
            align=_lead(locale),
            new_x="LMARGIN",
            new_y="NEXT",
        )
        _text(doc, 9, _MUTED)
        for header, width in zip(
            (
                t("col.layer", locale),
                t("col.type", locale),
                t("col.params", locale),
                t("col.does", locale),
            ),
            (44.0, 34.0, 30.0, 60.0),
            strict=True,
        ):
            doc.cell(width, 6, _s(doc, header))
        doc.ln(6)
        doc.set_draw_color(*_RULE)
        doc.line(_MARGIN, doc.get_y(), _W - _MARGIN, doc.get_y())
        doc.ln(1)

        # Total over every layer, counted before drawing: a model longer than
        # the page stops being *listed* at the break, and a total that stopped
        # there with it would understate the model it claims to describe.
        total = sum(
            int(layer["params"])
            for layer in layers
            if isinstance(layer, dict) and isinstance(layer.get("params"), (int, float))
        )

        def layer_header() -> None:
            _text(doc, 9, _MUTED)
            for header, width in zip(
                (
                    t("col.layer", locale),
                    t("col.type", locale),
                    t("col.params", locale),
                    t("col.does", locale),
                ),
                (44.0, 34.0, 30.0, 60.0),
                strict=True,
            ):
                doc.cell(width, 6, _s(doc, header))
            doc.ln(6)
            doc.set_draw_color(*_RULE)
            doc.line(_MARGIN, doc.get_y(), _W - _MARGIN, doc.get_y())
            doc.ln(1)

        shown = 0
        for layer in layers:
            if not isinstance(layer, dict):
                continue
            # Continue onto another page rather than truncating. A deep model
            # was listed down to the page edge and simply stopped, with the
            # rows that did not fit reported only as a count.
            if doc.get_y() + 5.5 > _H - _MARGIN:
                doc.add_page()
                _text(doc, 16, _INK, "B")
                doc.cell(
                    0,
                    10,
                    _s(doc, f"{t('pdf.architecture', locale)} ({t('pdf.continued', locale)})"),
                    new_x="LMARGIN",
                    new_y="NEXT",
                )
                layer_header()
            shown += 1
            params = layer.get("params")
            _text(doc, 9, _INK)
            doc.cell(44.0, 5.5, _s(doc, str(layer.get("name", ""))[:24]))
            doc.cell(34.0, 5.5, _s(doc, str(layer.get("layer_type", ""))[:18]))
            doc.cell(30.0, 5.5, _s(doc, str(layer.get("params_str", params or ""))))
            doc.cell(
                60.0,
                5.5,
                _s(doc, str(layer.get("plain_label", ""))[:34]),
                new_x="LMARGIN",
                new_y="NEXT",
            )
        doc.ln(1)
        _text(doc, 10, _MUTED)
        omitted = len(layers) - shown
        suffix = f"  (+{omitted} more)" if omitted > 0 else ""
        doc.cell(0, 6, _s(doc, f"{total:,} {t('pdf.total_params', locale)}{suffix}"))


def render_pdf(
    run: Run,
    frames: Sequence[StoryFrame],
    events: Sequence[MetricEvent],
    locale: str = "en",
    milestones: Sequence[Milestone] = (),
) -> bytes:
    """The run as a PDF: cover, one page per phase, milestones, metrics."""
    # Decide once how this locale is drawn: the core fonts when Latin-1 is
    # enough, the embedded Persian font when it is not and the shaper is
    # installed. Otherwise the chrome falls back to English so the document
    # stays navigable, and the cover says why and how to fix it.
    unicode = not _drawable_locale(locale) and can_draw_persian()
    doc = _pdf(unicode=unicode)
    drawable = unicode or _drawable_locale(locale)
    note = "" if drawable else _UNRENDERABLE_NOTE
    if not drawable:
        locale = "en"

    # PDF metadata is UTF-16 and needs no embedded font, so the true name
    # survives here even when the page can only draw Latin-1.
    doc.set_title(run.name or run.id)
    doc.set_subject(f"epochix training report - {run.task_type.value if run.task_type else 'run'}")

    grade = run.final_grade.value if run.final_grade else "—"
    grade_rgb = _GRADE_RGB.get(grade, (122, 132, 160))

    # ── Cover ────────────────────────────────────────────────────────────
    doc.add_page()
    doc.set_y(_H * 0.28)
    _text(doc, 72, grade_rgb, "B")
    doc.cell(0, 26, _s(doc, grade), align="C", new_x="LMARGIN", new_y="NEXT")
    _text(doc, 26, _INK, "B")
    doc.cell(0, 14, _display_title(run, doc), align="C", new_x="LMARGIN", new_y="NEXT")
    _text(doc, 13, _MUTED)
    task = run.task_type.value if run.task_type else "custom"
    when = run.finished_at.strftime("%Y-%m-%d") if run.finished_at else ""
    doc.cell(
        0,
        8,
        _s(doc, " · ".join(x for x in (task, when) if x)),
        align="C",
        new_x="LMARGIN",
        new_y="NEXT",
    )
    summary = run.story_summary if drawable else note
    if summary:
        doc.ln(6)
        doc.set_x(_MARGIN * 2)
        _text(doc, 13, _INK if drawable else _MUTED)
        doc.multi_cell(_W - _MARGIN * 4, 7, _s(doc, summary), align="C")

    # Which way a metric runs, where its name does not say, as its grade read it.
    config = active_grade_config()
    _cover_facts(doc, run, frames, events, locale, config)

    _charts_page(doc, events, locale)
    _epoch_table(doc, frames, run, locale, config)
    _cv_page(doc, run, locale)

    # ── One page per phase, in the order the run moved through them ──────
    #
    # A phase page used to show the FIRST frame of the phase and nothing else:
    # four lines on a landscape sheet, and no indication that "learning" lasted
    # four epochs while "understanding" lasted six. The phase is a span, so the
    # page now says which epochs it covered and what the metric did across it.
    ordered: list[str] = []
    grouped: dict[str, list[StoryFrame]] = {}
    for frame in frames:
        phase = frame.phase.value if frame.phase else ""
        if not phase:
            continue
        if phase not in grouped:
            grouped[phase] = []
            ordered.append(phase)
        grouped[phase].append(frame)

    for phase in ordered:
        block = grouped[phase]
        first, last = block[0], block[-1]
        doc.add_page()

        epochs = [f.epoch for f in block if f.epoch is not None]
        _text(doc, 11, _MUTED)
        if epochs:
            span = (
                f"{t('cover.epoch_n', locale, first.counter)} {epochs[0]:g}"
                if epochs[0] == epochs[-1]
                else f"{t('phase.covers', locale, first.counter)} {epochs[0]:g} - {epochs[-1]:g}"
            )
        else:
            span = ""
        doc.cell(0, 6, _s(doc, span), align=_lead(locale), new_x="LMARGIN", new_y="NEXT")

        _text(doc, 30, _INK, "B")
        doc.cell(
            0,
            16,
            _s(doc, phase_name(phase, locale)),
            align=_lead(locale),
            new_x="LMARGIN",
            new_y="NEXT",
        )

        value = last.primary_metric_value
        if value is not None:
            _text(doc, 20, grade_rgb, "B")
            metric = last.primary_metric or run.primary_metric or ""
            doc.cell(
                0,
                12,
                _s(doc, f"{metric}  {value:.4f}"),
                align=_lead(locale),
                new_x="LMARGIN",
                new_y="NEXT",
            )
            # What the phase actually did, rather than a single snapshot of it.
            if first.primary_metric_value is not None and len(block) > 1:
                moved = value - first.primary_metric_value
                _text(doc, 11, _MUTED)
                doc.cell(
                    0,
                    6,
                    _s(doc, f"{first.primary_metric_value:.4f} -> {value:.4f}  ({moved:+.4g})"),
                    align=_lead(locale),
                    new_x="LMARGIN",
                    new_y="NEXT",
                )

        if last.narrative and drawable:
            doc.ln(4)
            _text(doc, 14, _INK)
            width = _W - _MARGIN * 2
            if is_rtl(locale):
                # Right-aligned text ends where the headings above it end.
                doc.set_x(doc.w - doc.r_margin - width)
            doc.multi_cell(width, 8, _s(doc, last.narrative), align=_lead(locale))

    counter = frames_counter(frames)
    _milestones_page(doc, milestones, locale, counter, in_own_language=drawable)
    _final_metrics_table(doc, events, locale, counter, run.task_type, config)
    _skills_and_model(doc, run, frames, locale)

    return bytes(doc.output())


def pdf_can_draw(locale: str) -> bool:
    """Whether a PDF can be drawn in *locale* here, rather than falling back to English."""
    return _drawable_locale(locale) or can_draw_persian()


def render_comparison_pdf(cmp: Comparison, *, fell_back: bool = False) -> bytes:
    """Several runs side by side: the narrative, their curves overlaid, the table.

    The comparison view's content, which could not leave the browser: the race
    GIF carried the curves and nothing carried the explanation or the numbers.
    Curves are overlaid only for runs measured on one metric — the narrative
    already refuses to rank runs that are not, and a chart would rank them
    anyway, by eye.
    """
    locale = cmp.locale
    unicode = not _drawable_locale(locale)
    doc = _pdf(unicode=unicode)
    doc.set_title(t("cmp.title", locale) + ": " + ", ".join(r.label for r in cmp.rows))
    doc.set_subject("epochix run comparison")

    doc.add_page()
    _text(doc, 22, _INK, "B")
    doc.cell(
        0, 12, _s(doc, t("cmp.title", locale)), align=_lead(locale), new_x="LMARGIN", new_y="NEXT"
    )
    if fell_back:
        _text(doc, 10, _MUTED)
        doc.multi_cell(0, 5, _s(doc, _UNRENDERABLE_NOTE), align=_lead(locale))
    doc.ln(2)
    _text(doc, 12, _INK)
    doc.multi_cell(0, 6.5, _s(doc, cmp.narrative), align=_lead(locale))

    metrics = {tr.primary_metric for tr in cmp.trajectories}
    if len(cmp.trajectories) >= 2 and len(metrics) == 1:
        top = doc.get_y() + 6.0
        height = min(_H - _MARGIN - top - 10.0, 105.0)
        if height >= 50.0:
            _line_chart(
                doc,
                _MARGIN,
                top,
                _W - 2 * _MARGIN - 18.0,
                height,
                [(tr.name, list(tr.values)) for tr in cmp.trajectories],
                metrics.pop(),
            )

    doc.add_page()
    _text(doc, 9, _INK)
    head = cmp.headers()
    # The label and note columns take what the numbers leave; a note is a
    # sentence and wraps inside its cell.
    widths = [52.0, 18.0, 34.0, 22.0, 38.0, 18.0]
    if cmp.has_notes:
        widths.append(_W - 2 * _MARGIN - sum(widths))
    else:
        widths[0] += _W - 2 * _MARGIN - sum(widths)
    with doc.table(
        col_widths=tuple(widths),
        width=sum(widths),
        first_row_as_headings=True,
        borders_layout="HORIZONTAL_LINES",
        line_height=5.5,
    ) as table:
        header = table.row()
        for h in head:
            header.cell(_s(doc, h))
        for r in cmp.rows:
            row = table.row()
            cells = [r.label, r.grade, r.metric, r.final, r.best, r.epochs]
            if cmp.has_notes:
                cells.append(r.note)
            for c in cells:
                row.cell(_s(doc, c))

    doc.ln(4)
    _text(doc, 8, _MUTED)
    ids = ", ".join(run.id for run in cmp.runs)
    doc.multi_cell(0, 4.5, _s(doc, f"epochix · {ids}"), align=_lead(locale))
    return bytes(doc.output())
