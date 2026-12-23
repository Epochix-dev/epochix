"""MkDocs hook: the landing page's replay of a real run, told while the site builds.

epochix.dev opens on a training log being told: the lines Keras printed on one
side, the grade, phase and sentence Epochix gives them on the other. None of it
is written by hand. This hook runs ``demo/keras_image_classifier.log`` (a
recording, see demo/README.md) through the installed package and hands the
frames to ``overrides/home.html``, so the page cannot say anything the release
it was built from would not.

A run that told nothing, or told a different number of epochs than the log
holds, fails the build: the page must never fall back to an example.
"""

from __future__ import annotations

import functools
import json
import os
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "demo" / "keras_image_classifier.log"
STRINGS = ROOT / "frontend" / "src" / "i18n" / "en.json"

# The wording of a story is chosen by run id, so a fixed one keeps the page the
# same from build to build.
RUN_ID = "epochix-dev-home"
METRIC = "val_accuracy"
METRIC_LABEL = "validation accuracy"

_ANSI = re.compile(r"\x1b\[[0-9;]{0,16}m")
_EPOCH = re.compile(r"^Epoch (\d{1,4})/(\d{1,4})$")
_READING = re.compile(rf"\b{METRIC}: \d\.\d{{1,8}}")

# The curve's drawing area, in the units of its viewBox.
CURVE = {"width": 600, "height": 150, "left": 40, "right": 8, "top": 8, "bottom": 8}


def printed_epochs(text: str) -> list[dict[str, str]]:
    """Each epoch's header and last line, as Keras printed them, colours removed.

    The progress bar is redrawn many times an epoch; the line kept is the one
    that carries the validation reading, split around that reading so the page
    can mark it.
    """
    epochs: list[dict[str, str]] = []
    header = ""
    for raw in re.split(r"[\r\n]+", _ANSI.sub("", text)):
        line = raw.strip()
        if _EPOCH.match(line):
            header = line
            continue
        reading = _READING.search(line)
        if reading and header:
            epochs.append(
                {
                    "header": header,
                    "before": line[: reading.start()],
                    "reading": reading.group(),
                    "after": line[reading.end() :],
                }
            )
            header = ""
    return epochs


def curve_point(index: int, count: int, value: float) -> tuple[float, float]:
    """Where a reading sits on the curve, on a fixed 0-100% axis."""
    across = CURVE["width"] - CURVE["left"] - CURVE["right"]
    down = CURVE["height"] - CURVE["top"] - CURVE["bottom"]
    x = CURVE["left"] + across * index / (count - 1)
    y = CURVE["top"] + down * (1 - value)
    return round(x, 1), round(y, 1)


@functools.lru_cache(maxsize=1)
def replay() -> dict[str, Any]:
    """The demo run as the page shows it: one step per epoch."""
    from epochix import parse
    from epochix.sdk._stores import store_holding

    # The builder's own .epochix.yaml must not grade the public page.
    before = os.environ.get("EPOCHIX_GRADE_CONFIG")
    os.environ["EPOCHIX_GRADE_CONFIG"] = "off"
    try:
        run = parse(LOG, run_id=RUN_ID)
    finally:
        if before is None:
            del os.environ["EPOCHIX_GRADE_CONFIG"]
        else:
            os.environ["EPOCHIX_GRADE_CONFIG"] = before
    frames = store_holding(run, None).get_story_frames(run.id)
    printed = printed_epochs(LOG.read_text(encoding="utf-8"))

    if len(frames) < 2 or len(frames) != len(printed):
        msg = f"{LOG.name}: {len(frames)} frames told, {len(printed)} epochs printed"
        raise RuntimeError(msg)

    strings = json.loads(STRINGS.read_text(encoding="utf-8"))
    notes = strings["ui"]["gradeNotes"]
    steps = []
    for i, (frame, line) in enumerate(zip(frames, printed, strict=True)):
        if frame.primary_metric != METRIC or frame.epoch != i + 1:
            msg = f"{LOG.name}: frame {i} is {frame.primary_metric} at epoch {frame.epoch}"
            raise RuntimeError(msg)
        x, y = curve_point(i, len(frames), frame.primary_metric_value)
        steps.append(
            {
                "epoch": i + 1,
                "grade": frame.grade.value,
                "phase": strings["phases"][frame.phase.value],
                "value": f"{frame.primary_metric_value:.1%}",
                "story": frame.narrative,
                "note": notes[frame.grade_note] if frame.grade_note else "",
                "x": x,
                "y": y,
                **line,
            }
        )
    return {
        "steps": steps,
        "last": steps[-1],
        "metric": METRIC_LABEL,
        "curve": CURVE,
        "gridlines": [{"label": f"{v:.0%}", "y": curve_point(0, 2, v)[1]} for v in (1.0, 0.5, 0.0)],
    }


def on_page_context(context: dict[str, Any], page: Any, **_: Any) -> dict[str, Any]:  # noqa: ANN401 — MkDocs' own types
    if page.is_homepage:
        context["replay"] = replay()
    return context
