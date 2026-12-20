"""Whether a log ends in an uncaught Python exception.

Every run used to end on a "Training completed." milestone, because the
milestone was added wherever the stream ended. A run that crashed ended on it
too: tests/fixtures/logs/detectron2_gpu_real.log stops on Python's traceback
for `FloatingPointError`, and interrupted.log on `KeyboardInterrupt`.

Python prints an uncaught exception as `Traceback (most recent call last):`
at the start of a line, the frames indented under it, then the exception's
name at the start of a line, with its message after a colon or alone. That
name is the error the run stopped on, unless a reading comes after it: a
library that logs a caught traceback and carries on (Detectron2 prints one for
the same `FloatingPointError` before its last row) did not stop there.

Only the end of the stream reads it, and a live stream has no end (AGENTS.md):
nothing here is told while a run is live.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_TRACEBACK = "Traceback (most recent call last):"
# The exception's name, dotted when it is qualified (torch.OutOfMemoryError),
# then its message after a colon, or nothing. Bounded: a name is not a line.
_RAISED = re.compile(r"([A-Za-z_][\w.]{0,120})(?::|$)")


@dataclass
class CrashWatch:
    """The exception the log's last traceback ended on, if nothing followed it."""

    _open: bool = False
    error: str | None = None

    def feed(self, line: str, *, read: bool) -> None:
        """One line of the log; *read* is whether any reading came from it."""
        if read:
            self._open = False
            self.error = None
            return
        text = line.rstrip()
        if text == _TRACEBACK:
            self._open = True
            return
        if not self._open or not text or text[0] in " \t":
            return
        # The first line under a traceback that is not one of its frames.
        self._open = False
        raised = _RAISED.match(text)
        if raised is not None:
            self.error = raised.group(1)
