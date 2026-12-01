"""The real `run_pipeline`, with no server stack: an in-memory store and a hub
that drops its messages stand in for SQLAlchemy and the WebSocket hub.

Measurement code for design/one-engine-spike.md, not a supported entry point:
`run_pipeline` takes a store and a hub, so running it anywhere else needs these
stand-ins. Runs under CPython and under Pyodide alike:

    python -c "import asyncio, pyodide_driver as d; print(asyncio.run(d.tell(open(LOG).read())))"
"""

from __future__ import annotations

import asyncio
import os
import time
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from typing import Any

os.environ.setdefault("EPOCHIX_GRADE_CONFIG", "off")

from epochix import pipeline  # noqa: E402
from epochix.models import RawLogLine  # noqa: E402


class MemStore:
    """What the pipeline calls on a store, held in memory."""

    def __init__(self) -> None:
        self.runs: dict[str, Any] = {}
        self.events: list[Any] = []
        self.frames: list[Any] = []
        self.first_frame_at: float | None = None

    def create_run(self, run: Any) -> None:  # noqa: ANN401
        self.runs[run.id] = run

    def get_run(self, run_id: str) -> Any:  # noqa: ANN401
        return self.runs.get(run_id)

    def update_run_config(self, run_id: str, config: dict[str, Any]) -> None:
        self.runs[run_id] = self.runs[run_id].model_copy(update={"config": config})

    def update_run_identity(self, run_id: str, **kw: object) -> None:
        self.runs[run_id] = self.runs[run_id].model_copy(update=kw)

    def finish_run(self, run_id: str, **kw: object) -> None:
        kw = {k: v for k, v in kw.items() if v is not None}
        kw["finished_at"] = datetime.now(tz=timezone.utc)
        self.runs[run_id] = self.runs[run_id].model_copy(update=kw)

    def append_metric_event(self, event: Any) -> None:  # noqa: ANN401
        self.events.append(event)

    def get_metric_events(self, run_id: str) -> list[Any]:
        return list(self.events)

    def append_story_frame(self, frame: Any) -> None:  # noqa: ANN401
        if self.first_frame_at is None:
            self.first_frame_at = time.perf_counter()
        self.frames.append(frame)

    def get_story_frames(self, run_id: str) -> list[Any]:
        return sorted(self.frames, key=lambda f: f.seq)

    def append_raw_line(self, **kw: object) -> None:
        pass

    def append_milestones(self, milestones: Any) -> None:  # noqa: ANN401
        pass


class NullHub:
    def make_message(self, **kw: object) -> dict[str, object]:
        return kw

    def publish(self, run_id: str, msg: Any) -> None:  # noqa: ANN401
        pass

    def close_run(self, run_id: str) -> None:
        pass


class TextIngester:
    """A log's text, one line per newline, as FileBatchIngester splits it."""

    def __init__(self, text: str) -> None:
        rows = text.split("\n")
        self.rows = rows[:-1] if rows and rows[-1] == "" else rows

    async def lines(self) -> AsyncIterator[RawLogLine]:
        for i, text in enumerate(self.rows):
            yield RawLogLine(
                seq=i, timestamp=datetime.now(tz=timezone.utc), source="file", text=text
            )


async def tell(text: str) -> dict[str, Any] | None:
    """The story's end, and how long the first and last frame took."""
    store = MemStore()
    t0 = time.perf_counter()
    run = await pipeline.run_pipeline(
        ingester=TextIngester(text),  # type: ignore[arg-type]
        run_id="r",
        store=store,  # type: ignore[arg-type]
        hub=NullHub(),  # type: ignore[arg-type]
    )
    t1 = time.perf_counter()
    frames = store.get_story_frames("r")
    if not frames:
        return None
    last = frames[-1]
    first_at = store.first_frame_at if store.first_frame_at is not None else t1
    return {
        "frames": len(frames),
        "parser": run.parser_used,
        "task": run.task_type.value,
        "metric": last.primary_metric,
        "last_value": round(last.primary_metric_value, 4),
        "grade": last.grade.value,
        "phase": last.phase.value,
        "first_frame_ms": round((first_at - t0) * 1000, 1),
        "run_ms": round((t1 - t0) * 1000, 1),
    }


if __name__ == "__main__":
    import json
    import sys

    with open(sys.argv[1], encoding="utf-8", newline="") as fh:
        print(json.dumps(asyncio.run(tell(fh.read()))))
