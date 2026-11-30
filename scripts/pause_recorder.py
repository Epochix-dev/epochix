"""Record what the pipeline tells when a live stream goes quiet, for the extension.

The pipeline itself is ported by hand to the extension's StandaloneEngine.ts.
Parsers, tables, thresholds and sentences are generated or replayed from
goldens; the decisions around them were not: when a parser is chosen, what the
fallbacks read, when a frame is told. #150 and #152 were each a change to the
idle sniff and a hand port, checked by a mirror test someone wrote. #150's port
told one frame fewer than its Python on a paused Lightning preamble, and
shipped (design/one-engine-spike.md).

For every log in corpus_truth.json this records the story told without a
pause, and then, for every line k inside the sniff window, the stream going
quiet once after line k: the parser the idle sniff chose (or none), the frames
told by then, and the story at the end where it differs from the one without
a pause. The extension replays every pause (pausesGolden.test.ts) as its panel
drives a quiet terminal: feed k lines, settle(), feed the rest, flush().

No clock is involved. The pipeline's `asyncio` is replaced by one whose
`wait_for` times out exactly once, when k lines have arrived; the read it
guards goes on, as after a real timeout. The parser chosen is read off the
`Run(parser_used=...)` the pipeline builds when it chooses. The run is the
real `run_pipeline`, with the real store and hub.

It is 3,841 pipeline runs (about 20 s on 16 processes, a minute on 4), too
slow for every pytest run, so `--check` runs in a CI step of its own.

    python scripts/pause_recorder.py          # rewrite pauses.golden.json
    python scripts/pause_recorder.py --check  # exit 1 if it is stale
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from epochix import pipeline  # noqa: E402
from epochix.models import RawLogLine  # noqa: E402
from epochix.parsers.registry import SNIFF_SAMPLE_LINES  # noqa: E402
from epochix.server.hub import Hub  # noqa: E402
from epochix.store.sqlite_store import RunStore  # noqa: E402

GOLDEN = REPO / "epochix-vscode" / "src" / "test" / "fixtures" / "pauses.golden.json"
TRUTH = REPO / "tests" / "fixtures" / "corpus_truth.json"

# [epoch, story metric, value, grade, phase]
Frame = list[Any]


class _Rows:
    """A log's lines, numbered from 0 as FileBatchIngester numbers them."""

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
        self.after = after
        self.on_quiet = on_quiet
        self.waits = 0
        self.state = 0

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


# One store for every run in a process, each under its own id, deleted after.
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
            pipeline.run_pipeline(
                ingester=_Rows(rows),  # type: ignore[arg-type]
                run_id=run_id,
                store=_STORE,
                hub=Hub(),
            )
        )
    finally:
        pipeline.Run, pipeline.asyncio = real_run, real_asyncio  # type: ignore[misc]
    end = _frames(run_id)
    _STORE.delete_run(run_id)
    parser = None if run.parser_used == "unknown" else run.parser_used
    return at_pause[0], at_pause[1], parser, end


def rows_of(path: Path) -> list[str]:
    """A log's lines as the ingester yields them: split on newlines only."""
    rows = path.read_bytes().decode("utf-8", errors="replace").split("\n")
    return rows[:-1] if rows and rows[-1] == "" else rows


def _truth() -> dict[str, Any]:
    return json.loads(TRUTH.read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def _job(job: tuple[str, int | None]) -> tuple[str, int | None, Any]:
    name, k = job
    return name, k, tell(rows_of(REPO / _truth()[name]["path"]), k)


def record(workers: int | None = None) -> dict[str, Any]:
    """Every log's story without a pause, and every pause in its sniff window."""
    # A developer's own .epochix.yaml must not change what is recorded; the
    # workers inherit this.
    os.environ["EPOCHIX_GRADE_CONFIG"] = "off"
    truth = _truth()
    jobs: list[tuple[str, int | None]] = []
    for name in sorted(truth):
        last = min(len(rows_of(REPO / truth[name]["path"])), SNIFF_SAMPLE_LINES - 1)
        jobs += [(name, None)] + [(name, k) for k in range(1, last + 1)]
    workers = workers or os.cpu_count() or 1
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            done = list(pool.map(_job, jobs, chunksize=16))
    else:
        done = [_job(j) for j in jobs]
    results = {(name, k): told for name, k, told in done}

    golden: dict[str, Any] = {}
    for name in sorted(truth):
        _, _, parser, story = results[(name, None)]
        pauses: list[list[Any]] = []
        k = 1
        while (name, k) in results:
            chosen, told, end_parser, end = results[(name, k)]
            # Frames told by the pause are a count where they begin the story
            # told at the end, which they almost always do.
            row: list[Any] = [chosen, len(told) if told == end[: len(told)] else told]
            if (end_parser, end) != (parser, story):
                row += [end_parser, end]
            if pauses and pauses[-1][2:] == row:
                pauses[-1][1] = k
            else:
                pauses.append([k, k, *row])
            k += 1
        golden[name] = {"parser": parser, "story": story, "pauses": pauses}
    return golden


def _compact(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def render(golden: dict[str, Any]) -> str:
    """One frame or pause row per line: a changed answer shows in a diff as
    the line it is."""
    logs = []
    for name in sorted(golden):
        entry = golden[name]
        story = ",\n".join(_compact(f) for f in entry["story"])
        pauses = ",\n".join(_compact(p) for p in entry["pauses"])
        logs.append(
            f'{_compact(name)}:{{"parser":{_compact(entry["parser"])},'
            f'"story":[\n{story}\n],"pauses":[\n{pauses}\n]}}'
        )
    return "{\n" + ",\n".join(logs) + "\n}\n"


def main() -> int:
    text = render(record())
    if "--check" in sys.argv:
        committed = GOLDEN.read_text(encoding="utf-8") if GOLDEN.exists() else ""
        if committed.replace("\r\n", "\n") != text:
            print(f"{GOLDEN.relative_to(REPO)} is stale: run make gen-ts-tables")
            return 1
        return 0
    GOLDEN.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {GOLDEN.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
