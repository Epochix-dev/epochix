"""What `epochix check` says when a log tells no story — in one place.

The try-it page on epochix.dev (docs/try/) shows the same explanation when a
pasted log gives nothing, so it is generated into the extension's tables by
scripts/gen_ts_engine_tables.py rather than written twice. The page must never
fill the gap with an example story; this is what it says instead.

Each entry is a tuple of lines. The CLI indents the lines after the first and
then the example; the page shows them as paragraphs and the example as code.
"""

from __future__ import annotations

EMPTY_FILE = "The file is empty - nothing to parse."

EXAMPLE = 'print(f"Epoch {epoch}/{total} train_loss={loss:.4f} val_accuracy={acc:.4f}")'

NOTHING_RECOGNISED: tuple[str, ...] = (
    "No metrics were recognised at all.",
    "Print one line per epoch containing key=value pairs, e.g.",
)

# {names} is the metrics found, comma-separated; {verb} is "is" or "are".
NOT_A_SCORE: tuple[str, ...] = (
    "Nothing in this log can carry a story: {names} {verb} not a score.",
    "Log a loss or a metric once per epoch, e.g.",
)


def for_cli(lines: tuple[str, ...], **fields: str) -> str:
    """The advice as `epochix check` prints it under "to improve this run"."""
    text = "\n      ".join(lines) + "\n        " + EXAMPLE
    for name, value in fields.items():
        text = text.replace("{" + name + "}", value)
    return text
