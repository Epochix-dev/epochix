"""Processing pipeline: ingestion → parse → normalize → story → store → broadcast.

This module owns the hot path for live and batch runs.  The CLI and server
both call :func:`run_pipeline` to drive the full loop.

Architecture (§6.2)::

    BaseIngester.lines()
        → parser.parse_line(line, ctx)     # RawMetric list
        → normalizer.normalize(raw)        # MetricEvent
        → story_engine.process_line(events) # StoryFrames, once the line is in
        → store.append_*(…)               # durable write
        → hub.publish(run_id, msg)         # fan-out to WS/SSE clients
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import logging
import math
import re
from datetime import UTC, datetime
from typing import TYPE_CHECKING, cast

from epochix import cross_validation
from epochix.enums import TaskType
from epochix.models import RawMetric, Run
from epochix.normalizer import normalize
from epochix.normalizer.canonical_keys import canonicalize_key, is_recognised
from epochix.parsers.base import COUNTED_BY, LINE_CLAIMED, ParserContext, counter_after
from epochix.parsers.pytorch_lightning import done_bar_redraws
from epochix.parsers.registry import SNIFF_SAMPLE_LINES, detect_parser, get_registry
from epochix.parsers.step_bar import step_bar_redraws
from epochix.scrub import scrub_secrets
from epochix.story_engine import StoryEngine
from epochix.story_engine.config_loader import active_grade_config

# ANSI escape sequences (color codes + "erase line" \x1b[K, used by every
# modern "rich" CLI: ultralytics, lightning, tqdm). They land in the log
# when stdout is redirected to a file/pipe and break our regex-based parsers,
# so strip them before any downstream sees the text.
_ANSI_RE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")
# A colour code whose ESC byte was lost on the way to a file — common in
# saved CI output: "[1mloss: 1.234[0m" produced a metric named `1mloss`.
_ORPHAN_SGR_RE = re.compile(r"\[(?:\d{1,3}(?:;\d{1,3}){0,8})?m")


# A real metric log line is short; anything vastly longer is a tensor/array dump
# or binary noise. Cap before regex work so a pathological line can't dominate.
_MAX_LINE_LEN = 65536


def _clean_line(text: str) -> str:
    """Strip ANSI escapes and unify carriage-return progress updates into the
    final state of the line (most progress bars emit ``\\rstep1\\rstep2``;
    we only care about the last update before the actual newline)."""
    if len(text) > _MAX_LINE_LEN:
        text = text[:_MAX_LINE_LEN]
    cleaned = _ORPHAN_SGR_RE.sub("", _ANSI_RE.sub("", text))
    # A trailing \r is a CRLF line ending, not a progress redraw. Collapsing on
    # it would return the empty string after it and wipe every line of a
    # Windows-encoded log.
    if cleaned.endswith("\r"):
        cleaned = cleaned[:-1]
    if "\r" in cleaned:
        cleaned = cleaned.rsplit("\r", 1)[-1]
    return cleaned


def _line_states(text: str) -> list[str]:
    """What to read from one line: its final state, and with two exceptions
    nothing before it.

    The first is a bar that runs for the whole training and counts its
    steps. A LoRA trainer draws one and prints nothing else, so in a file the
    run is a handful of lines, each holding hundreds of redraws; read in its
    final state, a recorded 120-step run was four readings. That bar's redraws
    are returned in order, the line's final state last. The length cap is then
    applied to each redraw: a real run's bar line is far longer than any line
    of text, and capping the line would cut its later steps off.

    The second is Lightning's bar at the end of an epoch, redrawn after
    validation and again once the epoch's training metrics are logged: a line
    can end between the two (`done_bar_redraws`). Its drawings are returned
    in order, the line's final state last.
    """
    if "\r" in text and ("teps:" in text or "TEPS:" in text):
        whole = _ORPHAN_SGR_RE.sub("", _ANSI_RE.sub("", text))
        redraws = step_bar_redraws(whole[:-1] if whole.endswith("\r") else whole)
        if redraws is not None:
            return [_clean_line(redraw) for redraw in redraws]
    if "\r" in text and "Epoch" in text:
        # Lightning's finished epoch bar: each drawing, for the state a line
        # ends on can be half way through an epoch's end (done_bar_redraws).
        whole = _ORPHAN_SGR_RE.sub("", _ANSI_RE.sub("", text))
        redraws = done_bar_redraws(whole[:-1] if whole.endswith("\r") else whole)
        if redraws is not None:
            return [_clean_line(redraw) for redraw in redraws]
    return [_clean_line(text)]


if TYPE_CHECKING:
    from epochix.ingester import BaseIngester
    from epochix.parsers.base import BaseParser
    from epochix.server.hub import Hub
    from epochix.store.sqlite_store import RunStore

logger = logging.getLogger(__name__)

# Live mode: if the stream is still buffering for the sniff window when the
# producer pauses (between epochs) for this many seconds, sniff on what we have
# and start emitting — so a run shorter than SNIFF_SAMPLE_LINES doesn't sit
# blank until it finishes. Batch file reads never pause, so they are unaffected.
IDLE_SNIFF_SECS = 1.5

# LLM fallback: how many (non-blank) lines to keep for the end-of-stream pass.
# Each 20-line block costs one LLM round-trip, so 400 lines = at most 20 calls.
# The fallback targets short exotic logs the regex parsers can't read at all;
# anything bigger gets truncated with a warning rather than an hour of calls.
_LLM_MAX_LINES = 400

# A metric explicitly assigned a non-numeric value: `loss: nan`, `val_loss=inf`.
#
# Deliberately NOT folded into the parsers' shared `_NUM` pattern. That one is
# used by half a dozen patterns, several of which match bare `key value` pairs,
# so teaching it to accept `nan`/`inf` would start reading words out of ordinary
# prose ("Namespace(...)", "info", "Training on inf batches") and invent metrics
# that were never logged. This requires an explicit `:` or `=`, which prose does
# not have.
#
# It exists because a diverged reading cannot travel as a MetricEvent at all:
# `MetricEvent.value` is a FiniteFloat, which is what keeps `--json` and the
# embedded HTML run data valid JSON. Without this the parser never matched the
# line, `normalize()` never saw it, and a run whose loss went to NaN at epoch 4
# was reported as "Grade: B+, the model makes steady progress".
#
# A printed dict quotes its names, and NumPy wraps its numbers: Detectron2
# stops a diverged run with `loss_dict = {'loss_cls': np.float64(nan), ...}`
# (tests/fixtures/logs/detectron2_gpu_real.log). Read as `name: nan` only, the
# recorded run was told as finished, graded B+.
_NON_FINITE_ASSIGNMENT = re.compile(
    r"\b([A-Za-z_]\w{0,63})['\"]?\s*[:=]\s*(?:[A-Za-z_][\w.]{0,30}\()?"
    r"[-+]?(?:nan|inf(?:inity)?)\b",
    re.IGNORECASE,
)


def _is_builtin(parser: BaseParser) -> bool:
    return parser.name != "llm_fallback" and type(parser).__module__.startswith("epochix.parsers.")


def _fallback_parsers(chosen: BaseParser) -> list[BaseParser]:
    """Fresh instances of every other built-in line parser, best first.

    Built-in only: the LLM parser calls out to a model, and a third-party
    plugin's behaviour on lines of a format it never claimed is unknown. Fresh
    instances, because some parsers keep state between lines (fastai's column
    headers) that must not be shared with the run's own parser.
    """
    return [type(p)() for p in get_registry() if type(p) is not type(chosen) and _is_builtin(p)]


def _fallback_metrics(
    fallbacks: list[BaseParser], text: str, ctx: ParserContext
) -> list[RawMetric]:
    """Recognised metrics the run's own parser could not read on this line.

    One parser is chosen per run, and a log is not always one format: the
    fingerprint demo prints `Epoch 15/50` (so the Keras parser wins) and its
    metrics as `train_loss=… EER=…` on the next line, which Keras cannot read —
    50 epochs became one reading; a Lightning progress line inside a Keras log
    was dropped whole, because the universal parser skips progress bars by
    design. The other parsers get a look, best first, each on a scratch context
    so prose ("Total optimization steps = 500") cannot move the run's step
    axis, and only names we recognise are kept: "Dataset | Train: 4200" is a
    size, not a result.
    """
    for fallback in fallbacks:
        scratch = dataclasses.replace(ctx, extra={})
        metrics = [m for m in fallback.parse_line(text, scratch) if is_recognised(m.key)]
        if metrics:
            # A line that carried real metrics also carried their epoch ({'epoch':
            # 3.0}, "Epoch 4/10: …"); later lines without one belong to it. The
            # step stays put — that is the counter prose can move.
            ctx.current_epoch = scratch.current_epoch
            ctx.total_epochs = scratch.total_epochs
            # ... and what that number counts, if it is not an epoch.
            if COUNTED_BY in scratch.extra:
                ctx.extra[COUNTED_BY] = scratch.extra[COUNTED_BY]
            return metrics
    return []


def _counted_on_the_line(candidate: BaseParser, text: str) -> bool:
    """Whether the line itself prints an epoch or a step.

    Read alone, by a fresh parser on an empty context, so a counter an earlier
    line set does not count. It did, and a pause chose the universal parser on
    setup lines. kohya prints "epoch 1/10" and then log lines ending in their
    source location, so "… train_util.py:693" read as `py` 693 at epoch 1. A
    diffusers script's "Num batches each epoch = 12" set epoch 12, and its
    "Total optimization steps = 120" then read as `steps` at that epoch. A
    hand-written loop's `epoch=2 widget_score=0.7` still counts.
    """
    alone = ParserContext(run_id="")
    type(candidate)().parse_line(text, alone)
    return alone.current_epoch is not None or alone.current_step is not None


def _would_tell(candidate: BaseParser, lines: list[str]) -> bool:
    """Whether a run read by `candidate` would tell anything from these lines.

    Read as the run would read them — the candidate first, then the fallbacks —
    on fresh instances and a scratch context, so nothing a parser keeps between
    lines reaches the run.

    A framework parser was chosen because it recognised the format, so what it
    and the fallbacks read counts. The universal parser is chosen when nothing
    did, so only what it reads itself counts, and only a known name or a
    reading printed with its epoch or step (_counted_on_the_line): Lightning's
    "IPU available: False, using: 0 IPU cores" read as `using`, and
    Ultralytics' "Fast image access (ping: 0.1 ms …" as `ping`. A framework's
    own rows, read by a fallback, mean its sniff has not seen enough of them
    yet: YOLO's first epoch reads as `box_loss` before its parser is chosen.
    """
    framework = candidate.name != "universal"
    reader = type(candidate)()
    fallbacks = _fallback_parsers(candidate) if framework else []
    scratch = ParserContext(run_id="")
    for text in lines:
        own = reader.parse_line(text, scratch)
        claimed = bool(scratch.extra.pop(LINE_CLAIMED, False))
        if own:
            if (
                framework
                or any(is_recognised(m.key) for m in own)
                or _counted_on_the_line(candidate, text)
            ):
                return True
        elif fallbacks and not claimed and _fallback_metrics(fallbacks, text, scratch):
            return True
    return False


def _emit_line(
    *,
    text: str,
    timestamp: datetime,
    parser: BaseParser,
    fallback: list[BaseParser] | None = None,
    ctx: ParserContext,
    run_id: str,
    engine: StoryEngine,
    store: RunStore,
    hub: Hub,
) -> float | None:
    """Parse one log line and push any resulting frames into the store + hub.

    Returns the epoch from the last frame emitted (or None if no frame).
    """
    slot = ctx.current_epoch
    raw_metrics = parser.parse_line(text, ctx)
    # A parser that recognises a line as its own and reads no result from it —
    # a progress bar caught mid-epoch, the reprint of a round already told —
    # says so (LINE_CLAIMED). Without that the line went on to the fallback
    # parsers, and the universal one read the very numbers the run's own parser
    # had just declined: Keras 3's partial bars came back as readings.
    claimed = bool(ctx.extra.pop(LINE_CLAIMED, False))
    if not raw_metrics and fallback and not claimed:
        raw_metrics = _fallback_metrics(fallback, text, ctx)
    # What the number these readings are stamped with counts: the story names
    # a step a step and a boosting round a round, not an epoch.
    engine.counter = counter_after(ctx, slot, engine.counter)
    engine.note_line(text, read=bool(raw_metrics))

    # No parser can return this as a metric, so look for it on the raw line.
    non_finite = _NON_FINITE_ASSIGNMENT.search(text)
    if non_finite is not None:
        name = non_finite.group(1)
        key = canonicalize_key(name)
        # Only a metric can diverge. LightGBM routinely warns "No further
        # splits with positive gain, best gain: -inf"; `gain: -inf` was taken
        # for one, and a healthy run got a divergence warning and an F frame at
        # its first round. It has to be a name we recognise or one this run has
        # already reported.
        if is_recognised(key) or engine.has_logged(name):
            # A name we do not know is told under its own name, as normalize()
            # stores it: Detectron2's `loss_cls` broke as "custom".
            engine.note_non_finite(name if key == "custom" else key, ctx.current_epoch)
        else:
            non_finite = None

    # Keep the story engine's total-epochs hint in sync with whatever the
    # parser has discovered (e.g. "Epoch 30/30" → total_epochs=30). Without
    # this, progress estimation falls back to a constant 0.05 ("5% done").
    if ctx.total_epochs is not None and engine.total_epochs != ctx.total_epochs:
        engine.total_epochs = ctx.total_epochs

    last_epoch = _emit_metrics(
        raw_metrics,
        timestamp=timestamp,
        run_id=run_id,
        engine=engine,
        store=store,
        hub=hub,
    )

    # Report the divergence NOW. Waiting for the end of the stream meant a live
    # run — which never ends, and a diverged one can print `nan` for hours —
    # showed no divergence until the process exited (AGENTS.md: streaming has no
    # end). The frame takes THIS line's seq, which no other frame can hold
    # because each line's seq is unique and this line produced none; any other
    # seq could collide with the (run_id, seq) primary key, where
    # on_conflict_do_nothing would silently drop the frame. A line that did emit
    # a frame of its own leaves the report to the end-of-stream call.
    if non_finite is not None and last_epoch is None:
        diverged = engine.flush_divergence(ctx.seq - 1)
        if diverged is not None:
            store.append_story_frame(diverged)
            hub.publish(
                run_id,
                hub.make_message(
                    msg_type="story_frame",
                    run_id=run_id,
                    seq=diverged.seq,
                    payload=diverged.model_dump(mode="json"),
                ),
            )
    return last_epoch


def _emit_metrics(
    raw_metrics: list[RawMetric],
    *,
    timestamp: datetime,
    run_id: str,
    engine: StoryEngine,
    store: RunStore,
    hub: Hub,
) -> float | None:
    """Normalize → story → store → broadcast a batch of raw metrics.

    Shared by the per-line path and the end-of-stream LLM fallback (whose
    metrics arrive as a batch rather than from a parse_line call).
    """
    last_epoch: float | None = None
    events = []
    for raw in raw_metrics:
        try:
            events.append(normalize(raw, run_id=run_id, timestamp=timestamp))
        except ValueError:
            continue
    for event in events:
        store.append_metric_event(event)

    # The whole batch is one line: the engine sees every name and value on it
    # before building a frame, so a metric printed after the story's metric
    # belongs to this frame, not the next (see StoryEngine.process_line). Every
    # frame is persisted, including a warmup backfill that replays the first
    # epochs at once.
    for frame in engine.process_line(events):
        last_epoch = frame.epoch
        store.append_story_frame(frame)

        msg = hub.make_message(
            msg_type="story_frame",
            run_id=run_id,
            seq=frame.seq,
            payload=frame.model_dump(mode="json"),
        )
        hub.publish(run_id, msg)

        for ms in frame.milestones:
            ms_msg = hub.make_message(
                msg_type="milestone",
                run_id=run_id,
                seq=ms.seq,
                payload=ms.model_dump(mode="json"),
            )
            hub.publish(run_id, ms_msg)

    return last_epoch


async def _llm_fallback_pass(
    lines: list[tuple[int, str]],
    *,
    run_id: str,
    engine: StoryEngine,
    store: RunStore,
    hub: Hub,
) -> float | None:
    """End-of-stream LLM extraction for logs the regex parsers couldn't read.

    The LLM calls are blocking HTTP requests (up to 30s each), so the whole
    extraction runs in a worker thread — the event loop, and every other live
    run's dashboard, stays responsive.
    """
    from epochix.parsers.llm_fallback import LLMFallbackParser

    llm_parser = LLMFallbackParser()
    if not llm_parser.is_available():
        logger.warning(
            "llm_enabled is set but no LLM backend is configured — set "
            "EPOCHIX_OLLAMA_URL / EPOCHIX_LLM_KEY (or EPOCHIX_LLM_URL). "
            "Skipping the fallback."
        )
        return None

    logger.info(
        "Regex parsers extracted no metrics — trying the LLM fallback on %d lines",
        len(lines),
    )

    def _extract() -> list[RawMetric]:
        lctx = ParserContext(run_id=run_id)
        out: list[RawMetric] = []
        for seq, text in lines:
            lctx.seq = seq
            out.extend(llm_parser.parse_line(text, lctx))
        out.extend(llm_parser.flush_remaining(lctx))
        return out

    try:
        raw_metrics = await asyncio.to_thread(_extract)
    except Exception as exc:  # noqa: BLE001 — the fallback must never sink a run
        logger.warning("LLM fallback failed: %s", exc)
        return None

    if not raw_metrics:
        logger.info("LLM fallback found no metrics either")
        return None

    logger.info("LLM fallback extracted %d metrics", len(raw_metrics))
    return _emit_metrics(
        raw_metrics,
        timestamp=datetime.now(tz=UTC),
        run_id=run_id,
        engine=engine,
        store=store,
        hub=hub,
    )


async def run_pipeline(
    *,
    ingester: BaseIngester,
    run_id: str,
    store: RunStore,
    hub: Hub,
    run_name: str | None = None,
    task: TaskType | None = None,
    primary_metric: str | None = None,
    total_epochs: int | None = None,
    locale: str = "en",
    keep_raw_lines: bool = False,
    architecture: list[dict[str, object]] | None = None,
    llm_enabled: bool | None = None,
) -> Run:
    """Drive the full ingestion pipeline for one run.

    Parameters
    ----------
    ingester:
        Source of :class:`~epochix.models.RawLogLine` objects.
    run_id:
        Pre-generated ULID for this run.
    store:
        Durable SQLite store.
    hub:
        Broadcast hub for live WS/SSE clients.
    run_name:
        Human-readable run name (optional).
    task:
        Force a specific :class:`~epochix.enums.TaskType`.
        ``None`` → auto-detect after 3 metric events.
    primary_metric:
        Override the primary metric key.
    total_epochs:
        Hint for progress estimation.
    locale:
        Language code for narrative templates (default ``"en"``).
    keep_raw_lines:
        Whether to persist raw log lines to the store.
    llm_enabled:
        Whether the LLM fallback may read this run. ``None`` → the
        ``EPOCHIX_LLM_ENABLED`` setting.

    Returns
    -------
    Run
        The completed :class:`~epochix.models.Run` object.
    """
    from epochix.config import get_settings

    settings = get_settings()
    # `--no-llm` once changed a Settings object only the CLI held. This one is
    # read afresh, so the flag did nothing and the lines were still sent.
    use_llm = settings.llm_enabled if llm_enabled is None else llm_enabled

    # --- Parser auto-detection (sniff first N lines) -------------------
    sample_lines: list[str] = []
    parser: BaseParser | None = None
    # Reads what a framework parser cannot on a mixed-format line; see
    # _fallback_metrics: every other built-in parser, best first.
    fallback: list[BaseParser] = []
    ctx = ParserContext(run_id=run_id)
    engine = StoryEngine(
        run_id=run_id,
        task=task,
        primary_metric=primary_metric,
        total_epochs=total_epochs,
        locale=locale,
        # The project's .epochix.yaml, if there is one. Documented for a long
        # time and passed by nothing: every run used the built-in thresholds.
        grade_config=active_grade_config(),
    )

    effective_keep = keep_raw_lines or settings.keep_raw_lines

    # Only filled when the opt-in LLM fallback is on; consumed at end-of-stream
    # if the regex parsers extracted nothing (see _llm_fallback_pass).
    llm_lines: list[tuple[int, str]] = []

    # Create run record
    started_at = datetime.now(tz=UTC)
    run = Run(
        id=run_id,
        name=run_name,
        task_type=task or TaskType.CUSTOM,
        started_at=started_at,
        primary_metric=primary_metric or "val_loss",
        parser_used="unknown",
        # Recorded so an export can be written in the language the run was
        # narrated in. Without it the story came out in Farsi and every heading
        # around it in English, because nothing downstream knew.
        config={"locale": locale},
    )
    store.create_run(run)

    # Caller-supplied *real* architecture (e.g. LiveReporter(model=…)) — store
    # it and broadcast so the Network State panel shows the actual model
    # immediately, without needing a model summary in the log stream.
    if architecture:
        existing = store.get_run(run_id)
        cfg = existing.config if existing else {}
        store.update_run_config(run_id, {**cfg, "architecture": architecture})
        hub.publish(
            run_id,
            hub.make_message(
                msg_type="architecture",
                run_id=run_id,
                seq=-1,
                payload={"architecture": architecture},
            ),
        )

    last_seq = 0
    last_epoch: float | None = None
    # A line read as several states (_line_states) needs a seq for each: a
    # frame's seq is its key in the store. Every later line moves up by as many.
    seq_shift = 0

    # Buffer lines received before the parser is detected so we can replay
    # them.  This is critical for short log files (< SNIFF_SAMPLE_LINES lines)
    # where the sniff window never fills while streaming.
    sniff_buffer: list[tuple[int, datetime, str]] = []  # (seq, timestamp, text)

    # Collect the first 200 lines for architecture detection (model summary
    # tables always appear in the header, before training starts).
    _ARCH_SCAN_LIMIT = 200
    arch_scan_lines: list[str] = []
    arch_detected = False

    def _try_detect_architecture(*, broadcast: bool) -> bool:
        """Run architecture detection on collected header lines.

        Returns True if architecture was detected and stored. Called once
        during ingestion (as soon as enough lines have accumulated so the
        dashboard can show layers LIVE while training is still running)
        and again at end as a safety net.
        """
        try:
            from epochix.parsers.architecture_parser import parse_architecture

            arch_layers = parse_architecture(arch_scan_lines)
        except Exception:  # noqa: BLE001
            logger.debug("Architecture detection failed (non-fatal)", exc_info=True)
            return False
        if not arch_layers:
            return False
        arch_data = [layer.to_dict() for layer in arch_layers]
        existing = store.get_run(run_id)
        current_cfg = existing.config if existing else {}
        new_config = {**current_cfg, "architecture": arch_data}
        store.update_run_config(run_id, new_config)
        if broadcast:
            arch_msg = hub.make_message(
                msg_type="architecture",
                run_id=run_id,
                seq=-1,
                payload={"architecture": arch_data},
            )
            hub.publish(run_id, arch_msg)
        logger.debug(
            "Architecture detected: %d layers",
            len(arch_layers),
        )
        return True

    # Sniff on the buffered sample and replay it (idempotent once a parser is
    # set). Called when the sniff window fills, when the live stream goes idle
    # between epochs, or at end-of-stream.
    #
    # An idle sniff chooses only once the parser it would choose has something
    # to tell (_would_tell). CatBoost prints "Learning rate set to 0.108196"
    # and then trains; when its first round took longer than the idle wait, the
    # parser was chosen on that one line — the universal parser, for good — and
    # every round was told without its iteration, under the name "test". A
    # pause in Lightning's or Ultralytics' preamble did the same once a setup
    # line read as a number. A plugin's format is its own: its sniff is trusted.
    def _flush_sniff(*, idle: bool = False) -> None:
        nonlocal parser, fallback, run, sniff_buffer, last_epoch
        if parser is not None or not sample_lines:
            return
        candidate = detect_parser(sample_lines)
        if idle and _is_builtin(candidate) and not _would_tell(candidate, sample_lines):
            return
        parser = candidate
        fallback = _fallback_parsers(parser)
        run = Run(**{**run.model_dump(), "parser_used": parser.name})
        logger.debug("Detected parser (%d lines): %s", len(sample_lines), parser.name)
        for buf_seq, buf_ts, buf_text in sniff_buffer:
            ctx.seq = buf_seq
            ep = _emit_line(
                text=buf_text,
                timestamp=buf_ts,
                parser=parser,
                fallback=fallback,
                ctx=ctx,
                run_id=run_id,
                engine=engine,
                store=store,
                hub=hub,
            )
            if ep is not None:
                last_epoch = ep
        sniff_buffer = []
        _sync_run()

    # What the run turned out to be — task, parser, the story's metric — written
    # to its record as soon as a frame exists and again whenever it changes.
    # The record is created holding placeholders (`val_loss`, parser
    # `unknown`), and finish_run alone used to correct them: a live run never
    # finishes, so its learning curve drew validation accuracy as an inverted
    # "val loss" for as long as it ran, and the run list called it CUSTOM.
    written: tuple[TaskType, str, str] | None = None
    # The grade bands the latest letter was measured against, as written to
    # the run's config. The dashboard drew a typed copy of classification's
    # for every percentage metric — mAP and AUC included — and the copy did
    # not match: a run graded A+ at 0.95 sat below the chart's A+ line at 0.97.
    bands_written: object = None

    def _sync_run() -> None:
        nonlocal written, bands_written
        if parser is None or last_epoch is None:
            return
        now = (engine._effective_task(), parser.name, engine._effective_primary_key())
        if now != written:
            store.update_run_identity(
                run_id, task_type=now[0], parser_used=now[1], primary_metric=now[2]
            )
            written = now
        used = engine.grade_bands_used
        bands = None
        if used is not None:
            thresholds, lower_better = used
            bands = {
                "lower_better": lower_better,
                # An open-ended F band is not a line on any chart, and JSON has
                # no infinity.
                "bands": [
                    {"grade": grade.value, "value": value}
                    for grade, value in thresholds
                    if math.isfinite(value)
                ],
            }
        if bands != bands_written:
            current = store.get_run(run_id)
            config = dict(current.config) if current and current.config else {}
            if bands is None:
                config.pop("grade_bands", None)
            else:
                config["grade_bands"] = bands
            store.update_run_config(run_id, config)
            bands_written = bands

    def _process_line(raw_line: object) -> None:
        nonlocal last_seq, arch_detected, last_epoch, seq_shift

        # Strip ANSI escapes + carriage-return progress-bar updates so the
        # downstream parsers see clean text. Almost always one state: the line
        # as the terminal would show it.
        states = _line_states(raw_line.text)  # type: ignore[attr-defined]
        first_seq: int = raw_line.seq + seq_shift  # type: ignore[attr-defined]
        seq_shift += len(states) - 1
        final_seq = first_seq + len(states) - 1
        clean_text = states[-1]

        # Stored and transmitted copies are scrubbed; the parsers below still
        # read the line as printed, so no metric can change.
        outbound = scrub_secrets(clean_text) if settings.scrub_secrets else clean_text

        if use_llm and clean_text.strip() and len(llm_lines) < _LLM_MAX_LINES:
            llm_lines.append((final_seq, outbound))

        if len(arch_scan_lines) < _ARCH_SCAN_LIMIT:
            arch_scan_lines.append(clean_text)
            if len(arch_scan_lines) >= _ARCH_SCAN_LIMIT and not arch_detected:
                arch_detected = _try_detect_architecture(broadcast=True)

        if effective_keep:
            store.append_raw_line(
                run_id=run_id,
                seq=final_seq,
                ts=raw_line.timestamp,  # type: ignore[attr-defined]
                text=outbound,
            )

        for seq, state in enumerate(states, start=first_seq):
            ctx.seq = seq
            last_seq = seq

            if parser is None:
                sample_lines.append(state)
                sniff_buffer.append((seq, raw_line.timestamp, state))  # type: ignore[attr-defined]
                if len(sample_lines) >= SNIFF_SAMPLE_LINES:
                    _flush_sniff()
                continue

            ep = _emit_line(
                text=state,
                timestamp=raw_line.timestamp,  # type: ignore[attr-defined]
                parser=parser,
                fallback=fallback,
                ctx=ctx,
                run_id=run_id,
                engine=engine,
                store=store,
                hub=hub,
            )
            if ep is not None:
                last_epoch = ep
                _sync_run()

    # Consume the ingester with an idle timeout (see IDLE_SNIFF_SECS).
    _line_iter = ingester.lines().__aiter__()
    _done = object()

    async def _next_or_done() -> object:
        try:
            return await _line_iter.__anext__()
        except StopAsyncIteration:
            return _done

    _pending: asyncio.Future[object] | None = None
    try:
        while True:
            if _pending is None:
                _pending = asyncio.ensure_future(_next_or_done())
            try:
                item = await asyncio.wait_for(asyncio.shield(_pending), IDLE_SNIFF_SECS)
            except TimeoutError:
                _flush_sniff(idle=True)  # live stream idle → emit what we have
                continue
            _pending = None
            if item is _done:
                break
            _process_line(item)
    finally:
        # Deterministically close the async generator so ingesters that own a
        # resource release it now — not at GC time. The SSHIngester's finally
        # runs here to terminate the `ssh` subprocess (and the remote tail -F);
        # without this an interrupted or cancelled run orphans the connection.
        #
        # The in-flight __anext__ is asyncio.shield-ed, so on cancellation it is
        # still running — aclose() on a running generator raises. Settle that
        # task first (its cancellation drives the generator's own finally), then
        # aclose() is a safe no-op on the now-finished generator.
        if _pending is not None and not _pending.done():
            _pending.cancel()
            with contextlib.suppress(BaseException):
                await _pending
        # BaseIngester.lines() is typed as a plain AsyncIterator; the concrete
        # ingesters are async generators (so they have aclose), but a custom one
        # need not be — only close what can be closed.
        _aclose = getattr(_line_iter, "aclose", None)
        if _aclose is not None:
            with contextlib.suppress(RuntimeError):
                await _aclose()

    # Source ended before the sniff window filled — detect + replay now.
    _flush_sniff()

    # --- Architecture detection (end-of-stream fallback) ----------------
    # If the scan limit was never reached (short logs) we get one more shot
    # here. Idempotent — already-detected runs no-op.
    if not arch_detected and arch_scan_lines:
        _try_detect_architecture(broadcast=False)

    # --- LLM fallback (opt-in) -------------------------------------------
    # Only when llm_enabled, only at end-of-stream, and only when the regex
    # parsers extracted NOTHING — so it never touches a normal run, and its
    # blocking HTTP calls run in a worker thread, never on the event loop.
    if llm_lines and not store.get_metric_events(run_id):
        ep = await _llm_fallback_pass(
            llm_lines,
            run_id=run_id,
            engine=engine,
            store=store,
            hub=hub,
        )
        if ep is not None:
            last_epoch = ep

    # --- Finalise -------------------------------------------------------
    # Give the parser a chance to emit what it could only decide at the end.
    # Cross-validation folds are collected rather than charted (their order
    # carries no meaning) and reduced to a mean here.
    flush = getattr(parser, "flush", None)
    if flush is not None:
        pending = flush(ctx)
        if pending:
            ep = _emit_metrics(
                pending,
                timestamp=datetime.now(tz=UTC),
                run_id=run_id,
                engine=engine,
                store=store,
                hub=hub,
            )
            if ep is not None:
                last_epoch = ep

    # Keep what the folds said. Only their mean (or the chosen setting's) was
    # charted; every setting a search tried was read and then thrown away,
    # so no export could show how they compared.
    cv = cross_validation.record(
        cast("dict[str, list[float]]", ctx.extra.get("cv_folds") or {}),
        cast("dict[str, dict[str, list[float]]]", ctx.extra.get("cv_candidates") or {}),
    )
    if cv is not None:
        current = store.get_run(run_id)
        current_cfg = dict(current.config) if current and current.config else {}
        store.update_run_config(run_id, {**current_cfg, "cross_validation": cv})

    # A run that ended before the engine's 3-event warmup completed still has
    # its events buffered. Without this they are simply dropped, and a log with
    # one or two scores — an ordinary "fit once, print the result" script —
    # produced no frames, no grade and no summary at all.
    for frame in engine.flush_warmup():
        last_epoch = frame.epoch
        store.append_story_frame(frame)
        hub.publish(
            run_id,
            hub.make_message(
                msg_type="story_frame",
                run_id=run_id,
                seq=frame.seq,
                payload=frame.model_dump(mode="json"),
            ),
        )
        last_seq = max(last_seq, frame.seq)

    # A run that ended with a NaN metric has, until here, a story that simply
    # stops at the last finite epoch and keeps the grade it earned before it blew
    # up. `final_grade` and `story_summary` are read from the LAST frame below, so
    # the correction has to be a frame.
    diverged = engine.flush_divergence(last_seq)
    if diverged is not None:
        store.append_story_frame(diverged)
        hub.publish(
            run_id,
            hub.make_message(
                msg_type="story_frame",
                run_id=run_id,
                seq=diverged.seq,
                payload=diverged.model_dump(mode="json"),
            ),
        )
        last_seq = max(last_seq, diverged.seq)

    final_milestones = engine.finalize(last_seq, last_epoch)
    store.append_milestones(final_milestones)
    for ms in final_milestones:
        ms_msg = hub.make_message(
            msg_type="milestone",
            run_id=run_id,
            seq=ms.seq,
            payload=ms.model_dump(mode="json"),
        )
        hub.publish(run_id, ms_msg)

    # Determine final grade from the most recent story frame
    frames = store.get_story_frames(run_id)
    last_frame = frames[-1] if frames else None
    final_grade = last_frame.grade if last_frame else None
    story_summary = last_frame.narrative if last_frame else None

    # Persist the auto-detected values the engine / parser locked in during
    # the run — they were placeholders at run creation time and must be
    # written back so the dashboard, exports and listings all show the truth.
    store.finish_run(
        run_id=run_id,
        final_grade=final_grade,
        story_summary=story_summary,
        task_type=engine.task,
        parser_used=parser.name if parser is not None else None,
        # Unconditionally: `engine.task` stays None whenever detection settles
        # on CUSTOM, so this used to leave the placeholder written at run
        # creation in place — a run driven by an unnamed score reported its
        # primary metric as `val_loss`, which it never logged. The engine
        # returns the same default when it has nothing better, so there is no
        # case where skipping the write is the more truthful answer.
        primary_metric=engine._effective_primary_key(),
    )

    # Signal end-of-run to all live subscribers
    complete_msg = hub.make_message(
        msg_type="complete",
        run_id=run_id,
        seq=last_seq,
        payload={
            "final_grade": final_grade.value if final_grade else None,
            # What the "Training complete" card shows. A page watching live
            # holds the run record from before it finished.
            "story_summary": story_summary,
            # A page watching live loaded run.config before the folds were
            # stored; this is how it learns of them.
            "cross_validation": cv,
        },
    )
    hub.publish(run_id, complete_msg)
    hub.close_run(run_id)

    # Return the final Run record from the store
    finished_run = store.get_run(run_id)
    assert finished_run is not None
    return finished_run
