"""Every log in corpus_truth.json, gone quiet after each of its first lines in
turn, through the real Python pipeline. Measurement code for
design/one-engine-spike.md.

    python gen_pauses.py <repo> <out.json> [workers]

For each log: the story told without a pause (the parser, and every frame as
[epoch, metric, value, grade, phase]); then, for every k below the sniff
window, the stream goes quiet once after line k. A row says what the idle
sniff chose (or null), the frames told by then (a count when they are the
first frames of the story told at the end), and - only when it differs from
the unpaused run - the parser and frames at the end. Consecutive k with the
same answer share a row: [first k, last k, chosen, told, (end parser, end)].

No clock is involved. The pipeline's `asyncio` is replaced by one whose
`wait_for` times out exactly once, when k lines have arrived; the read it
guards goes on, as after a real timeout. The parser chosen is read off the
`Run(parser_used=...)` the pipeline builds when it chooses.

<repo> may be any checkout: its src/ goes first on sys.path (the run asserts
it), so an old commit can be recorded with today's environment.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(REPO / "src"))
os.environ["EPOCHIX_GRADE_CONFIG"] = "off"

import epochix  # noqa: E402

assert Path(epochix.__file__).resolve().is_relative_to(REPO), epochix.__file__

from epochix import pipeline  # noqa: E402
from epochix.models import RawLogLine  # noqa: E402
from epochix.parsers.registry import SNIFF_SAMPLE_LINES  # noqa: E402
from epochix.server.hub import Hub  # noqa: E402
from epochix.store.sqlite_store import RunStore  # noqa: E402

Frame = list[Any]


class _Rows:
    def __init__(self, rows: list[str]) -> None:
        self.rows = rows

    async def lines(self) -> AsyncIterator[RawLogLine]:
        for i, text in enumerate(self.rows):
            yield RawLogLine(
                seq=i, timestamp=datetime.now(tz=timezone.utc), source="file", text=text
            )


class _QuietOnce:
    """The pipeline's `asyncio`, except that its wait for the next line times
    out once: when `after` lines have arrived."""

    def __init__(self, after: int | None, on_quiet: Callable[[], None]) -> None:
        self.after, self.on_quiet, self.waits, self.state = after, on_quiet, 0, 0

    def __getattr__(self, name: str) -> Any:  # noqa: ANN401
        return getattr(asyncio, name)

    async def wait_for(self, aw: Any, timeout: float) -> Any:  # noqa: ANN401
        self.waits += 1
        if self.state == 0 and self.after is not None and self.waits == self.after + 1:
            self.state = 1
            aw.cancel()  # the shield; the read it guards goes on
            raise asyncio.TimeoutError
        if self.state == 1:  # the idle sniff has run
            self.state = 2
            self.on_quiet()
        return await aw


# One store for every run, each under its own id (and deleted after).
_STORE = RunStore(":memory:")
_RUNS = iter(range(10**9))


def _frames(run_id: str) -> list[Frame]:
    return [
        [f.epoch, f.primary_metric, f.primary_metric_value, f.grade.value, f.phase.value]
        for f in _STORE.get_story_frames(run_id)
    ]


def tell(
    rows: list[str], after: int | None
) -> tuple[str | None, list[Frame], str | None, list[Frame]]:
    """(parser the pause chose, frames told by then, parser at the end, frames at the end)."""
    run_id = f"p{next(_RUNS)}"
    chosen: list[str] = []
    at_pause: list[Any] = [None, []]
    real_run, real_asyncio = pipeline.Run, pipeline.asyncio

    def spy_run(**kw: Any) -> Any:  # noqa: ANN401
        if kw.get("parser_used") not in (None, "unknown"):
            chosen.append(kw["parser_used"])
        return real_run(**kw)

    def on_quiet() -> None:
        at_pause[0] = chosen[0] if chosen else None
        at_pause[1] = _frames(run_id)

    pipeline.Run = spy_run  # type: ignore[assignment,misc]
    pipeline.asyncio = _QuietOnce(after, on_quiet)  # type: ignore[assignment]
    try:
        run = asyncio.run(
            pipeline.run_pipeline(ingester=_Rows(rows), run_id=run_id, store=_STORE, hub=Hub())  # type: ignore[arg-type]
        )
    finally:
        pipeline.Run, pipeline.asyncio = real_run, real_asyncio  # type: ignore[misc]
    end = _frames(run_id)
    _STORE.delete_run(run_id)
    parser = None if run.parser_used == "unknown" else run.parser_used
    return at_pause[0], at_pause[1], parser, end


def rows_of(path: Path) -> list[str]:
    rows = path.read_bytes().decode("utf-8", errors="replace").split("\n")
    return rows[:-1] if rows and rows[-1] == "" else rows


def _truth() -> dict[str, Any]:
    return json.loads((REPO / "tests/fixtures/corpus_truth.json").read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def _job(job: tuple[str, int | None]) -> tuple[str, int | None, Any]:
    name, k = job
    return name, k, tell(rows_of(REPO / _truth()[name]["path"]), k)


def main() -> None:
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    truth = _truth()
    jobs: list[tuple[str, int | None]] = []
    for name in sorted(truth):
        n = len(rows_of(REPO / truth[name]["path"]))
        jobs += [(name, None)] + [(name, k) for k in range(1, min(n, SNIFF_SAMPLE_LINES - 1) + 1)]
    t0 = time.perf_counter()
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            done = list(pool.map(_job, jobs, chunksize=16))
    else:
        done = [_job(j) for j in jobs]
    results = {(n, k): r for n, k, r in done}

    out: dict[str, Any] = {}
    for name in sorted(truth):
        _, _, parser, story = results[(name, None)]
        pauses: list[list[Any]] = []
        k = 1
        while (name, k) in results:
            chosen, told, end_parser, end = results[(name, k)]
            row: list[Any] = [chosen, len(told) if told == end[: len(told)] else told]
            if (end_parser, end) != (parser, story):
                row += [end_parser, end]
            if pauses and pauses[-1][2:] == row:
                pauses[-1][1] = k
            else:
                pauses.append([k, k, *row])
            k += 1
        out[name] = {"parser": parser, "story": story, "pauses": pauses}
    seconds = time.perf_counter() - t0
    text = json.dumps(out, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    Path(sys.argv[2]).write_text(text, encoding="utf-8")
    print(
        json.dumps(
            {
                "logs": len(out),
                "pipeline_runs": len(jobs),
                "workers": workers,
                "seconds": round(seconds, 1),
                "bytes": len(text),
                "rows": sum(len(v["pauses"]) for v in out.values()),
            }
        )
    )


if __name__ == "__main__":
    main()
