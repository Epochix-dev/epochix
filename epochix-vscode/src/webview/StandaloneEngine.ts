/**
 * StandaloneEngine
 *
 * Orchestrates the TypeScript parser → story pipeline for standalone mode
 * (no Python sidecar).  Mirrors the high-level logic of pipeline.py.
 */
import type { Parser, ParserContext, RawMetric } from "../parsers/base";
import { counterAfter, makeContext, type Counter } from "../parsers/base";
import { doneBarRedraws, PytorchLightningParser } from "../parsers/pytorchLightning";
import { KerasParser } from "../parsers/keras";
import { HuggingFaceParser } from "../parsers/huggingface";
import { YoloParser } from "../parsers/yolo";
import { UniversalParser } from "../parsers/universal";
import { BoostingParser } from "../parsers/boosting";
import type { Phase } from "../story/phases";
import {
  computePhase,
  estimateProgress,
  relativeImprovement,
} from "../story/phases";
import type { Grade, TaskType } from "../story/grader";
import type { GradeBasis } from "../story/grading.generated";
import {
  bandRows,
  bandsFor,
  bandsLowerBetter,
  gradeWithBands,
  type GradeConfig,
} from "../story/gradeConfig";
import {
  computeGrade,
  gradeBands,
  gradeByTrajectory,
  gradeNote,
  hasAbsoluteScale,
  hasNoIdeal,
  metricLowerBetter,
} from "../story/grader";
// Pathology, stall and past-peak thresholds, generated from the Python
// engine (story_engine/warnings.py and __init__.py) — no longer copied.
import {
  DIVERGE_GROWTH,
  LR_DROP_RATIO,
  OVERFIT_WINDOW,
  SPIKE_GROWTH,
  SPIKE_WINDOW,
  PAST_PEAK_READINGS,
  PAST_PEAK_REL_DROP,
  PLATEAU_DELTA,
  PLATEAU_WINDOW,
  STALL_MIN_EPOCHS,
  STALL_REL_IMPROVEMENT,
  UNSTEADY_MIN_READINGS,
  UNSTEADY_WINDOW,
} from "../story/grading.generated";
import {
  narrate,
  narrateDiverged,
  narrateBelowBest,
  narratePastPeak,
  narrateSingleReading,
  narrateStalled,
  narrateRunningMean,
  narrateUndirected,
  narrateUnsteady,
  message,
  displayMetric,
  lossText,
  resolveLocale,
  type Locale,
} from "../story/narrator";
import { sci } from "../story/pyFormat";
import type {
  CrossValidation, GradeBandsMsg, StoryFrameMsg, MilestoneMsg, WarningMsg, RunSummaryMsg,
} from "./messages";
import { parseArchitecture, type ArchLayer } from "../story/architecture";
import { MilestoneTracker } from "../story/milestones";
import { CrashWatch } from "../story/crash";
import {
  ON_SCALE,
  PREFERRED_KEYS,
  SNIFF_SAMPLE_LINES,
  SNIFF_THRESHOLD,
  TASK_SIGNALS,
} from "../story/engineTables.generated";
import { canonicalise, isRecognised, storedValue } from "../story/canonical";
import { runningMean, stepText, unsteady } from "../story/steadiness";
import { FastAIParser } from "../parsers/fastai";
import { AccelerateParser } from "../parsers/accelerate";
import { ProgressMeterParser } from "../parsers/progressMeter";
import { StableBaselines3Parser } from "../parsers/stableBaselines3";
import { MetricsFileParser } from "../parsers/metricsFile";
import { TrainerStateParser } from "../parsers/trainerState";
import { Detectron2Parser } from "../parsers/detectron2";
import { MLXLMParser } from "../parsers/mlxLm";
import { MMEngineParser } from "../parsers/mmengine";
import { isStepBar, StepBarParser, stepBarRedraws } from "../parsers/stepBar";

// Metric names are canonicalised by story/canonical.ts — Python's
// canonicalize_key over tables generated from it.

// ── Task detection ────────────────────────────────────────────────────────────

// Nothing distinguishes a gaze model from any other regression except its
// names. Mirrors refine_gaze: classifying every MAE run as gaze graded a
// house-price MAE against bands built for angles in degrees.
const GAZE_HINT = /gaze|angular|pitch|yaw|eye_|_eye\b|fixation/i;

function detectTask(keys: ReadonlySet<string>, rawKeys: ReadonlySet<string>): TaskType {
  // First match wins, a run matching nothing is CUSTOM — as in Python.
  for (const [task, signals] of TASK_SIGNALS) {
    if ([...signals].some((s) => keys.has(s))) {
      if (task === "regression" && [...rawKeys].some((k) => GAZE_HINT.test(k))) {
        return "gaze";
      }
      return task;
    }
  }
  return "custom";
}

// A metric explicitly assigned a non-number: `loss: nan`, `val_loss=inf`,
// `'loss_cls': np.float64(nan)` (a printed dict, Detectron2's on divergence).
// Mirrors _NON_FINITE_ASSIGNMENT in pipeline.py. Bounded quantifier: an
// unbounded `\w+` before a delimiter is O(n^2) on a long line.
const NON_FINITE_ASSIGNMENT =
  /\b([A-Za-z_]\w{0,63})['"]?\s*[:=]\s*(?:[A-Za-z_][\w.]{0,30}\()?[-+]?(?:nan|inf(?:inity)?)\b/i;


/**
 * The key this run is narrated by — Python's _effective_primary_key: the
 * task's first preferred key that has been logged; for a CUSTOM run with none
 * of them, the first metric we do not recognise, under its own name, then the
 * first recognised score no task lists; else the task's default. `seen` is in the order keys were first logged.
 */
function primaryMetricFrom(task: TaskType, seen: ReadonlyArray<string>): string {
  const logged = new Set(seen);
  for (const key of PREFERRED_KEYS[task]) if (logged.has(key)) return key;
  if (task === "custom") {
    const unknown = seen.find((k) => !isRecognised(k));
    if (unknown !== undefined) return unknown;
    // A score we recognise but no task lists (recall, specificity, NDCG) is a
    // story too; a name whose direction is unknown (a learning rate) is not.
    const score = seen.find((k) => metricLowerBetter(k) !== undefined);
    if (score !== undefined) return score;
  }
  return PREFERRED_KEYS[task][0] ?? "val_loss";
}

// Python's _clean_line: ANSI escapes and colour codes whose ESC byte was lost
// go, and a carriage-return redraw collapses to its final state.
// eslint-disable-next-line no-control-regex -- matching ESC is the point
const ANSI = /\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])/g;
const ORPHAN_SGR = /\[(?:\d{1,3}(?:;\d{1,3}){0,8})?m/g;
const MAX_LINE_LEN = 65536;

function cleanLine(text: string): string {
  let t = text.length > MAX_LINE_LEN ? text.slice(0, MAX_LINE_LEN) : text;
  t = t.replace(ANSI, "").replace(ORPHAN_SGR, "");
  if (t.endsWith("\r")) t = t.slice(0, -1);
  const cr = t.lastIndexOf("\r");
  return cr >= 0 ? t.slice(cr + 1) : t;
}

/**
 * What to read from one line — Python's _line_states: its final state, and
 * with two exceptions nothing before it. One is a bar that runs for the whole
 * training and counts its steps (a LoRA trainer's): its redraws are the run's
 * only readings, so they are returned in order, the line's final state last.
 * The length cap then applies to each redraw, not to the line. The other is
 * Lightning's finished epoch bar, whose drawings are returned the same way
 * (doneBarRedraws).
 */
function lineStates(text: string): string[] {
  if (text.includes("\r") && (text.includes("teps:") || text.includes("TEPS:"))) {
    let whole = text.replace(ANSI, "").replace(ORPHAN_SGR, "");
    if (whole.endsWith("\r")) whole = whole.slice(0, -1);
    const redraws = stepBarRedraws(whole);
    if (redraws !== null) return redraws.map(cleanLine);
  }
  if (text.includes("\r") && text.includes("Epoch")) {
    // Lightning's finished epoch bar: each drawing, for the state a line ends
    // on can be half way through an epoch's end (doneBarRedraws).
    let whole = text.replace(ANSI, "").replace(ORPHAN_SGR, "");
    if (whole.endsWith("\r")) whole = whole.slice(0, -1);
    const redraws = doneBarRedraws(whole);
    if (redraws !== null) return redraws.map(cleanLine);
  }
  return [cleanLine(text)];
}

/** The bands a letter was graded on, as the dashboard draws them (an
 *  open-ended F band is not a line, and JSON has no infinity). Mirrors the
 *  run config Python's pipeline writes (`grade_bands`). */
function bandsMsg(rows: ReadonlyArray<readonly [Grade, number]>, lowerBetter: boolean): GradeBandsMsg {
  return {
    lower_better: lowerBetter,
    bands: rows.filter(([, v]) => Number.isFinite(v)).map(([grade, value]) => ({ grade, value })),
  };
}

/** detect_parser: the highest score in priority order, universal below the threshold. */
function detectParser(parsers: readonly Parser[], sampleLines: readonly string[]): Parser {
  let best: Parser | null = null;
  let bestScore = -1;
  for (const p of parsers) {
    let score: number;
    try {
      score = p.sniff(sampleLines);
    } catch {
      score = 0;
    }
    if (score > bestScore) {
      bestScore = score;
      best = p;
    }
  }
  const universal = parsers.find((p) => p.name === "universal")!;
  return best === null || bestScore < SNIFF_THRESHOLD ? universal : best;
}

/**
 * Recognised metrics the chosen parser could not read on this line —
 * Python's _fallback_metrics. Every other parser gets a look, best first,
 * each on a scratch context so prose cannot move the step axis: a
 * Lightning progress line inside a Keras log is read by the Lightning
 * parser (the universal one skips progress bars by design). A line that
 * carried real metrics also carried their epoch.
 */
function fallbackMetrics(
  fallbacks: readonly Parser[],
  line: string,
  ctx: ParserContext,
): RawMetric[] {
  for (const fallback of fallbacks) {
    const scratch: ParserContext = {
      ...ctx,
      axis: null,
      heldUnrecognised: new Map(),
      emittedKeys: new Set(),
      cvFolds: new Map(),
      cvCandidates: new Map(),
      plPrinted: null,
      plValues: null,
      plOnScreen: null,
      plValidating: null,
      plSawValidation: false,
      plTold: new Map(),
      plShown: new Map(),
      yoloFinalValidation: false,
      boostingReprintNext: false,
      kerasTold: new Map(),
      kerasToldEpoch: null,
      meterEpoch: null,
      meterTrainAccuracy: null,
      stepBarValues: null,
      metricsFileHeader: null,
      trainerStateInHistory: false,
      trainerStateEntry: null,
      countedBy: null,
      pytestReport: false,
      lineClaimed: false,
    };
    const metrics = fallback.parseLine(line, scratch).filter((m) => isRecognised(m.key));
    if (metrics.length > 0) {
      ctx.currentEpoch = scratch.currentEpoch;
      ctx.totalEpochs = scratch.totalEpochs;
      // ... and what that number counts, if it is not an epoch.
      if (scratch.countedBy !== null) ctx.countedBy = scratch.countedBy;
      return metrics;
    }
  }
  return [];
}

/**
 * Whether the line itself prints an epoch or a step — Python's
 * _counted_on_the_line. Read alone, by a fresh parser on an empty context, so
 * a counter an earlier line set does not count. It did, and a pause chose the
 * universal parser on setup lines: kohya's "epoch 1/10", then "…
 * train_util.py:693" read as `py` 693 at epoch 1; a diffusers script's "Num
 * batches each epoch = 12", then "Total optimization steps = 120" read as
 * `steps` at that epoch. A hand-written loop's `epoch=2 widget_score=0.7`
 * still counts.
 */
function countedOnTheLine(candidate: Parser, line: string): boolean {
  const alone = makeContext();
  makeParsers().find((p) => p.name === candidate.name)!.parseLine(line, alone);
  return alone.currentEpoch !== null || alone.currentStep !== null;
}

/**
 * Whether a run read by `candidate` would tell anything from these lines —
 * Python's _would_tell. Read as the run reads them, the candidate first and
 * then the fallbacks, on fresh instances and a scratch context.
 *
 * A framework parser was chosen because it recognised the format, so what it
 * and the fallbacks read counts. The universal parser is chosen when nothing
 * did, so only what it reads itself counts, and only a known name or a
 * reading printed with its epoch or step (countedOnTheLine): Lightning's "IPU
 * available: False, using: 0 IPU cores" read as `using`, and Ultralytics'
 * "Fast image access (ping: 0.1 ms …" as `ping`. A framework's own rows, read
 * by a fallback, mean its sniff has not seen enough of them yet.
 */
function wouldTell(candidate: Parser, lines: readonly string[]): boolean {
  const framework = candidate.name !== "universal";
  const fresh = makeParsers();
  const reader = fresh.find((p) => p.name === candidate.name)!;
  const fallbacks = framework ? fresh.filter((p) => p !== reader) : [];
  const scratch = makeContext();
  for (const line of lines) {
    const own = reader.parseLine(line, scratch);
    const claimed = scratch.lineClaimed;
    scratch.lineClaimed = false;
    if (own.length > 0) {
      if (
        framework ||
        own.some((m) => isRecognised(m.key)) ||
        countedOnTheLine(candidate, line)
      ) {
        return true;
      }
    } else if (fallbacks.length > 0 && !claimed && fallbackMetrics(fallbacks, line, scratch).length > 0) {
      return true;
    }
  }
  return false;
}

/** Every built-in parser, best first — fresh instances. */
function makeParsers(): Parser[] {
  return [
    new PytorchLightningParser(),
    new KerasParser(),
    new HuggingFaceParser(),
    new YoloParser(),
    new BoostingParser(),
    new FastAIParser(),
    new AccelerateParser(),
    new ProgressMeterParser(),
    new StableBaselines3Parser(),
    new MetricsFileParser(),
    new TrainerStateParser(),
    new MMEngineParser(),
    new MLXLMParser(),
    new Detectron2Parser(),
    new StepBarParser(),
    new UniversalParser(),
  ].sort((a, b) => b.priority - a.priority);
}

// ── Engine ────────────────────────────────────────────────────────────────────

// As the Python pipeline: sample SNIFF_SAMPLE_LINES lines (or everything, at
// flush()/settle()) before choosing ONE parser. Deciding after six lines chose
// on a preamble — a Lightning banner, a YOLO model summary — and the old
// "best parser plus universal on every line" then read that banner's
// "using: 0" and every tqdm "[00:12" as metrics.
//
// Events before the task can first be classified; banked and replayed so no
// epoch is lost (Python: `_events_count >= 3`).
const WARMUP_EVENTS = 3;

interface WarmupLine {
  metrics: RawMetric[];
  epoch: number | null;
  totalEpochs: number | null;
  /** What the epoch slot counted when the line arrived: nanoGPT's first
   *  `step` row is built into a frame after the `iter` row that follows it. */
  counter: Counter;
}

// A model summary is printed once at the top of a run; scanning further is
// wasted work and unbounded memory.
const _ARCH_SCAN_LINES = 200;

export class StandaloneEngine {
  private readonly _parsers: Parser[];
  private _activeParsers: Parser[] | null = null;
  // Read recognised metrics off a line the chosen parser could not: every
  // other parser, best first (Python's _fallback_parsers).
  private _fallbacks: Parser[] = [];
  // Canonical keys in the order first logged, their raw names, and how many
  // readings of each — Python's _metric_history, _seen_raw_keys.
  private _seenKeys: string[] = [];
  private _rawKeys = new Set<string>();
  private _keyCounts = new Map<string, number>();
  // Every reading of every metric, in order — Python's _metric_history.
  private _history = new Map<string, number[]>();
  private _eventsCount = 0;
  private _taskLocked = false;
  private _primaryKeyUsed: string | null = null;
  private _pending: string[] = [];
  private _warmup: WarmupLine[] = [];
  private _taskDetected = false;
  private _ctx: ParserContext = makeContext();
  // What the number in the context's epoch slot counts, kept line by line
  // (counterAfter) — Python's StoryEngine.counter.
  private _counter: Counter = "epoch";

  private _runId = generateId();
  private _task: TaskType = "custom";
  private _primaryMetric = "val_loss";
  private _baseline: number | null = null;
  private _primaryReadings = 0;
  private _best: number | null = null;
  private _bestEpoch: number | null = null;
  /** Readings in a row more than PAST_PEAK_REL_DROP below the best. */
  private _belowBestRun = 0;
  // Set once, at the first `key: nan`. A MetricEvent-style value cannot carry
  // NaN (the parsers will not read it), so the raw line is checked instead.
  private _diverged = false;
  // Whether the log ends in an uncaught exception: the last milestone says so.
  private readonly _crash = new CrashWatch();
  // Inputs to the pathology checks, mirroring story_engine/warnings.py.
  private _trainLosses: number[] = [];
  private _valLosses: number[] = [];
  /** The learning rate at the last frame, for lr_drop. */
  private _lrPrev: number | null = null;
  private _bestTrainLoss: number | null = null;
  private _trainSeen = 0;
  private _bestValLoss: number | null = null;
  private _valSeen = 0;
  /** Best validation loss when the overfit warning fired; beating it withdraws the warning. */
  private _overfitMark: number | null = null;
  /** Best training loss when the divergence warning fired; beating it withdraws the warning. */
  private _divergenceMark: number | null = null;
  /** The highest training loss before the reading being checked. */
  private _highTrainLoss: number | null = null;
  /** The reading a standing divergence warning was raised on and the highest
   *  before it, while the warning rests on one reading's jump. */
  private _divergenceAt: [number, number | null] | null = null;
  /** The loss a standing spike warning is about, and the highest of the readings
   *  before the jump: back at it, the jump did not last. */
  private _spikeMark: [string, number] | null = null;
  /** How many readings of each loss have been looked at for a spike. */
  private _spikeSeen = new Map<string, number>();
  private _allMetrics: RawMetric[] = [];
  private _frames: StoryFrameMsg[] = [];
  private _milestones: MilestoneMsg[] = [];
  // Python's MilestoneTracker, ported; and the story metric's reading
  // before this one (null at the start and after the metric changes).
  private readonly _tracker: MilestoneTracker;
  private _prevPrimary: number | null = null;
  private _finalized = false;
  private _warnings: WarningMsg[] = [];
  /** Whether nothing says which way the latest frame's metric runs — the
   *  plateau warning then states its measurement and no advice. */
  private _directionUnknown = false;
  private _seenMilestones = new Set<string>();
  private _buffer = "";
  // Lines kept only long enough to look for a model summary. A summary is
  // printed once, at the top, so a bounded window is enough and a long run
  // cannot grow this without limit.
  private _archScan: string[] = [];
  private _architecture: ArchLayer[] = [];

  // The language the story is told in (`epochix.locale`). The engine used to
  // have English templates only, whatever the setting said.
  private readonly _locale: Locale;

  // The project's .epochix.yaml, or null for the built-in thresholds.
  private readonly _gradeConfig: GradeConfig | null;

  /**
   * `runId` picks each sentence's variant, as the Python engine's run id does;
   * a run told under the same id reads the same in both (stories.golden.json).
   * Left out, the run gets an id of its own.
   */
  constructor(
    taskHint?: TaskType,
    locale?: string,
    gradeConfig?: GradeConfig | null,
    runId?: string,
  ) {
    if (runId !== undefined) this._runId = runId;
    this._locale = resolveLocale(locale);
    this._gradeConfig = gradeConfig ?? null;
    this._tracker = new MilestoneTracker(this._locale);
    this._parsers = makeParsers();

    // A task the user pinned (`epochix.taskHint`) is locked in, so detection
    // cannot overwrite it — it once did, and the setting did nothing.
    if (taskHint) {
      this._task = taskHint;
      this._taskLocked = true;
      this._primaryMetric = primaryMetricFrom(taskHint, []);
    }
  }

  /** Feed a chunk of text (may contain multiple lines). Returns new frames. */
  feed(text: string): StoryFrameMsg[] {
    this._buffer += text;
    const newFrames: StoryFrameMsg[] = [];

    // Process complete lines
    const parts = this._buffer.split(/\r?\n/);
    this._buffer = parts.pop() ?? "";
    const states = parts.map(lineStates);
    const lines = states.flat();
    // A bar that runs for the whole training ends no line until the training
    // does (AGENTS.md: streaming has no end). Its finished redraws are read
    // as they arrive; the one still being drawn stays in the buffer.
    lines.push(...this._finishedRedraws());

    // A model summary is printed once, at the top. Scan a bounded window for
    // one and stop as soon as it is found.
    if (this._archScan.length < _ARCH_SCAN_LINES) {
      for (const group of states) {
        if (this._archScan.length >= _ARCH_SCAN_LINES) break;
        this._archScan.push(group[group.length - 1]);
      }
      // Keep the LONGEST parse rather than latching on the first success. A
      // summary arrives one line at a time, so the first successful parse sees
      // exactly one layer — latching there reported a single-layer model for an
      // eight-layer network.
      const found = parseArchitecture(this._archScan);
      if (found.length > this._architecture.length) this._architecture = found;
      if (this._archScan.length >= _ARCH_SCAN_LINES) this._archScan = [];
    }

    for (const line of lines) {
      if (this._activeParsers === null) {
        // Hold the line while we work out the format. It used to be DISCARDED
        // (`if (seq < 50) return []`), so a run shorter than 50 lines rendered
        // an empty dashboard, and the sniff then ran on an empty sample — which
        // meant only the universal parser was ever selected.
        this._pending.push(line);
        if (!this._trySelectParsers()) continue;

        const backlog = this._pending;
        this._pending = [];
        for (const held of backlog) newFrames.push(...this._processLine(held));
        continue;
      }
      newFrames.push(...this._processLine(line));
    }
    return newFrames;
  }

  /**
   * Commit whatever is still held: a run can end before we ever reached a
   * confident sniff (a short, format-ambiguous log). Without this its lines
   * would sit in _pending forever and the dashboard would stay empty.
   */
  flush(): StoryFrameMsg[] {
    const newFrames: StoryFrameMsg[] = [];

    if (this._buffer.length > 0) {
      const last = lineStates(this._buffer);
      this._buffer = "";
      if (this._activeParsers === null) this._pending.push(...last);
      else for (const state of last) newFrames.push(...this._processLine(state));
    }

    newFrames.push(...this._commitPending());

    // Metrics that only exist once the stream ends: a cross-validation's mean.
    const parser = this._activeParsers?.[0];
    const tail = parser?.flush ? parser.flush(this._ctx) : [];
    if (tail.length > 0) newFrames.push(...this._handleRounds(tail));

    newFrames.push(...this._drainWarmup(true));
    return newFrames;
  }

  /**
   * Choose the parser now, on whatever has been sampled — Python's idle
   * flush. A live run shorter than the sniff window would otherwise draw
   * nothing until it ended; callers invoke this when output goes quiet.
   *
   * It chooses only once the parser it would choose has something to tell
   * (wouldTell). CatBoost prints "Learning rate set to 0.108196" and then
   * trains; when its first round took longer than the quiet wait, the parser
   * was chosen on that one line — the universal parser, for good — and every
   * round was told without its iteration. A pause in Lightning's or
   * Ultralytics' preamble did the same once a setup line read as a number.
   */
  settle(): StoryFrameMsg[] {
    if (this._activeParsers !== null || this._pending.length === 0) return [];
    if (!wouldTell(detectParser(this._parsers, this._pending), this._pending)) return [];
    return this._commitPending();
  }

  /** Choose the parser on what is held, whatever it is, and replay it. */
  private _commitPending(): StoryFrameMsg[] {
    if (this._activeParsers !== null || this._pending.length === 0) return [];
    this._activeParsers = this._selectParsers(this._pending);
    const backlog = this._pending;
    this._pending = [];
    const out: StoryFrameMsg[] = [];
    for (const held of backlog) out.push(...this._processLine(held));
    return out;
  }

  /**
   * The finished redraws of a run-long step bar still waiting for its line to
   * end. Everything before the buffer's last carriage return is complete; what
   * follows it may be half written, and stays.
   */
  private _finishedRedraws(): string[] {
    const buffer = this._buffer;
    const cut = buffer.lastIndexOf("\r");
    if (cut < 0 || !(buffer.includes("teps:") || buffer.includes("TEPS:"))) return [];
    const bars = buffer.slice(0, cut).split("\r").map(cleanLine).filter(isStepBar);
    if (bars.length === 0) return [];
    this._buffer = buffer.slice(cut + 1);
    return bars;
  }

  /** Finish the run; returns a summary. */
  finish(): RunSummaryMsg | null {
    if (this._frames.length === 0) return null;
    const last = this._frames[this._frames.length - 1];
    // The milestones a run ends with, once: the biggest jump, at the reading
    // it happened, and training_complete (training_stopped after a crash).
    // Python's pipeline calls finalize
    // with the last seq and the epoch of the last frame that had one.
    if (!this._finalized) {
      this._finalized = true;
      const last = this._frames[this._frames.length - 1];
      this._milestones.push(
        ...this._tracker.finalize(
          this._ctx.seq, this._lastEpoch(), last?.counter ?? null, this._crash.error,
        ),
      );
    }
    return {
      id: this._runId,
      name: null,
      taskType: this._task,
      finalGrade: last.grade,
      storySummary: last.narrative,
      crossValidation: this.crossValidation(),
    };
  }

  /**
   * The epoch the run was last told at: an interrupted epoch that printed
   * only a training loss is not one (interrupted.log ends "Epoch 4/100: 45%").
   */
  private _lastEpoch(): number | null {
    for (let i = this._frames.length - 1; i >= 0; i--) {
      const epoch = this._frames[i].epoch;
      if (epoch !== null) return epoch;
    }
    return null;
  }

  /**
   * The cross-validation folds the parser collected, or null — mirrors
   * cross_validation.record in the Python package. Only one number per
   * metric reaches the chart; the dashboard's Parameter search panel ranks
   * the rest, and without this the extension had nothing to give it.
   */
  crossValidation(): CrossValidation | null {
    const folds: Record<string, number[]> = {};
    for (const [key, values] of this._ctx.cvFolds) {
      if (values.length >= 2) folds[key] = [...values];
    }
    if (Object.keys(folds).length === 0) return null;
    const candidates: Record<string, Record<string, number[]>> = {};
    for (const [setting, byKey] of this._ctx.cvCandidates) {
      candidates[setting] = Object.fromEntries(
        [...byKey].map(([key, values]) => [key, [...values]]),
      );
    }
    return { folds, candidates };
  }

  /** Layers detected from a model summary, or an empty list. */
  architecture(): ArchLayer[] {
    return this._architecture;
  }

  /**
   * Raw metric events, shaped like the server's `/api/metrics` payload.
   *
   * The dashboard's diagnostics, metric-spread, histogram and learning-rate
   * panels all read `store.metrics`, and the extension never sent any — so
   * without the Python package those panels read "Diagnostics appear once
   * metrics arrive…" forever, including on the bundled demo.
   */
  /**
   * The metric the frames actually measure.
   *
   * The server must be told this at run creation: its default is `val_loss`,
   * and a run whose frames carry accuracy but whose `primary_metric` says
   * loss makes the learning curve invert the line — a rising model drawn as
   * a falling one.
   */
  primaryMetricKey(): string {
    return this._primaryMetric;
  }

  /** The parser this run is read with, or null while it is still undecided. */
  parserName(): string | null {
    return this._activeParsers?.[0]?.name ?? null;
  }

  metrics(): { canonical_key: string; epoch: number | null; value: number }[] {
    return this._allMetrics.map((m) => ({
      canonical_key: canonicalise(m.key),
      epoch: m.epoch,
      value: m.value,
    }));
  }

  snapshot(): StoryFrameMsg[] {
    return [...this._frames];
  }

  /**
   * In the order the run reached them, as the Python store lists them: the
   * biggest jump is known only at the end but sits at the reading it was.
   */
  milestones(): MilestoneMsg[] {
    return [...this._milestones].sort((a, b) => a.seq - b.seq);
  }

  warnings(): WarningMsg[] {
    return [...this._warnings];
  }

  /** Scrub to a specific sequence number (no-op in standalone; UI handles it). */
  scrubTo(_seq: number): void {
    // UI-only operation
  }

  // ── Private ──────────────────────────────────────────────────────────────────

  /** Choose once the sniff window is full, as the Python pipeline does. */
  private _trySelectParsers(): boolean {
    if (this._pending.length < SNIFF_SAMPLE_LINES) return false;
    this._activeParsers = this._selectParsers(this._pending);
    return true;
  }

  /** Parse one line and turn it into a frame (or bank it during warmup). */
  private _processLine(line: string): StoryFrameMsg[] {
    this._ctx.seq++;
    const slot = this._ctx.currentEpoch;
    let metrics = this._activeParsers![0].parseLine(line, this._ctx);
    // A parser that recognised the line and read no result from it says so;
    // the fallbacks must not read what it declined (as in pipeline.py).
    const claimed = this._ctx.lineClaimed;
    this._ctx.lineClaimed = false;
    if (metrics.length === 0 && !claimed && this._fallbacks.length > 0) {
      metrics = this._fallbackMetrics(line);
    }
    // What the number these readings are stamped with counts: the story names
    // a step a step and a boosting round a round, not an epoch.
    this._counter = counterAfter(this._ctx, slot, this._counter);
    this._crash.feed(line, metrics.length > 0);

    // `loss: nan` never reaches the parsers — none of them reads a non-number.
    // Checked on the raw line, requiring `:` or `=` so prose cannot trip it.
    // Only a metric can diverge: LightGBM's routine "best gain: -inf" warning
    // is not one. The name must be recognised or already reported by this run
    // (checked before this line's own metrics are recorded, as in Python).
    const assigned = NON_FINITE_ASSIGNMENT.exec(line);
    const nonFinite =
      assigned !== null &&
      (isRecognised(canonicalise(assigned[1])) ||
        this._rawKeys.has(assigned[1]) ||
        this._keyCounts.has(assigned[1]))
        ? assigned
        : null;
    const frames = this._handleRounds(metrics);
    if (nonFinite !== null && !this._diverged) {
      if (!this._taskDetected) frames.push(...this._drainWarmup(true));
      // A name we do not know is told under its own name, as Python stores it.
      const known = canonicalise(nonFinite[1]);
      const frame = this._divergenceFrame(
        known === "custom" ? nonFinite[1] : known,
        this._ctx.currentEpoch,
      );
      if (frame !== null) frames.push(this._emit(frame));
    }
    return frames;
  }

  /** Recognised metrics the chosen parser could not read (fallbackMetrics). */
  private _fallbackMetrics(line: string): RawMetric[] {
    return fallbackMetrics(this._fallbacks, line, this._ctx);
  }

  /**
   * One line's metrics, a frame per round. A parser can return rounds it held
   * back with the current one (CatBoost's, until its metric's direction
   * shows); built as one frame, two rounds became one reading. Python's
   * events each carry their own epoch.
   */
  private _handleRounds(read: RawMetric[]): StoryFrameMsg[] {
    // Stored as Python's normalizer stores them, before anything reads them.
    const metrics = read.map((m) => ({ ...m, value: storedValue(m.key, m.value) }));
    const rounds: RawMetric[][] = [];
    for (const m of metrics) {
      const last = rounds[rounds.length - 1];
      if (last !== undefined && last[0].epoch === m.epoch) last.push(m);
      else rounds.push([m]);
    }
    if (rounds.length <= 1) return this._handleMetrics(metrics, this._ctx.currentEpoch);
    return rounds.flatMap((r) => this._handleMetrics(r, r[0].epoch ?? this._ctx.currentEpoch));
  }

  /** Metrics of one round: record them, then warm up or build a frame. */
  private _handleMetrics(metrics: RawMetric[], epoch: number | null): StoryFrameMsg[] {
    this._allMetrics.push(...metrics);
    for (const m of metrics) {
      const key = canonicalise(m.key);
      if (!this._keyCounts.has(key)) this._seenKeys.push(key);
      this._keyCounts.set(key, (this._keyCounts.get(key) ?? 0) + 1);
      const readings = this._history.get(key);
      if (readings === undefined) this._history.set(key, [m.value]);
      else readings.push(m.value);
      this._rawKeys.add(m.key);
      if (key === "train_loss") this._trainLosses.push(m.value);
      else if (key === "val_loss") this._valLosses.push(m.value);
    }
    this._eventsCount += metrics.length;
    this._classify();

    if (!this._taskDetected) {
      if (metrics.length > 0) {
        // Snapshot the epoch: these frames are built later, by which time the
        // parser context has moved on.
        this._warmup.push({
          metrics,
          epoch,
          totalEpochs: this._ctx.totalEpochs,
          counter: this._counter,
        });
      }
      return this._eventsCount >= WARMUP_EVENTS ? this._drainWarmup(false) : [];
    }

    if (metrics.length === 0) return [];
    this._primaryMetric = primaryMetricFrom(this._task, this._seenKeys);
    return this._framesFor(metrics, epoch, this._ctx.totalEpochs, this._counter);
  }

  /**
   * Classify while the answer is still CUSTOM, locking only on a definite
   * task — Python's process_all. Locking after the first few metrics
   * classified a Hugging Face log on `loss` and `learning_rate` alone.
   */
  private _classify(force = false): void {
    if (this._taskLocked || (!force && this._eventsCount < WARMUP_EVENTS)) return;
    const detected = detectTask(new Set(this._seenKeys), this._rawKeys);
    if (detected !== "custom") {
      this._task = detected;
      this._taskLocked = true;
    }
  }

  /**
   * Detect the task from what we've seen, then replay every banked warmup line
   * so the epochs that arrived *before* detection still reach the dashboard.
   */
  private _drainWarmup(force: boolean): StoryFrameMsg[] {
    if (this._taskDetected) return [];
    if (this._allMetrics.length === 0) return [];
    if (!force && this._eventsCount < WARMUP_EVENTS) return [];

    // Flushed early (a log with fewer than three readings) the task is still
    // classified, as Python's flush_warmup does — otherwise a one-line result
    // stayed CUSTOM and found no metric to tell.
    if (force) this._classify(true);
    // Every banked line's keys count: Python replays its buffered events
    // with the whole buffer already in history.
    this._primaryMetric = primaryMetricFrom(this._task, this._seenKeys);
    this._taskDetected = true;

    const out: StoryFrameMsg[] = [];
    for (const held of this._warmup) {
      out.push(...this._framesFor(held.metrics, held.epoch, held.totalEpochs, held.counter));
    }
    this._warmup = [];
    return out;
  }

  private _emit(frame: StoryFrameMsg): StoryFrameMsg {
    this._frames.push(frame);
    this._checkWarnings();
    return frame;
  }

  /** detect_parser: the highest score in priority order, universal below the threshold. */
  private _selectParsers(sampleLines: readonly string[]): Parser[] {
    const chosen = detectParser(this._parsers, sampleLines);
    // Fresh instances: some parsers keep state between lines (fastai's headers).
    this._fallbacks = makeParsers().filter((p) => p.name !== chosen.name);
    return [chosen];
  }

  /**
   * A frame for every reading of the story's metric in these metrics, in
   * order — Python's _advance, which builds one per event. A line can carry
   * two: the universal parser holds a name it does not know until it is seen
   * again, then returns the held reading with the current one. Lightning's
   * "IPU available: False, using: 0 IPU cores" twice gives `using` twice on
   * the second line, the first from the line before. Built as one frame from
   * the last reading, a loop that printed its own score without an epoch lost
   * its first reading, and its baseline was the second.
   */
  private _framesFor(
    metrics: RawMetric[],
    epoch: number | null,
    totalEpochs: number | null,
    countedBy: Counter,
  ): StoryFrameMsg[] {
    const out: StoryFrameMsg[] = [];
    for (const primary of metrics) {
      if (canonicalise(primary.key) !== this._primaryMetric) continue;
      out.push(this._emit(this._buildFrame(primary, epoch, totalEpochs, countedBy)));
    }
    return out;
  }

  private _buildFrame(
    primary: RawMetric,
    epoch: number | null,
    totalEpochs: number | null,
    countedBy: Counter,
  ): StoryFrameMsg {
    // Nothing in the slot, nothing counted: a script that fits once and
    // prints a score has no counter to name.
    const counter: Counter | null = epoch !== null ? countedBy : null;
    const value = primary.value;
    const key = this._primaryMetric;

    // The story's metric can change once the task is known (a run whose first
    // lines were only losses starts on the CUSTOM fallback). Restart the
    // baseline and best, so trajectory maths never mixes a loss with an
    // accuracy — as Python does.
    if (this._primaryKeyUsed !== null && this._primaryKeyUsed !== key) {
      this._baseline = null;
      this._best = null;
      this._bestEpoch = null;
      this._belowBestRun = 0;
      this._prevPrimary = null;
      this._primaryReadings = 0;
    }
    this._primaryKeyUsed = key;

    if (this._baseline === null) this._baseline = value;
    // Null with no reading before to measure from, as in Python: measured
    // from 0 it was "+7.8 points" at a run's first epoch. narrate then picks
    // a variant that states no change.
    const delta = this._prevPrimary !== null ? value - this._prevPrimary : null;
    this._primaryReadings++;

    // Direction from the metric's own name first. Where the name says
    // nothing, the project's thresholds file may; the task's default never
    // does, since it is right for the task's headline metric and silently
    // inverts every other one.
    const nameSays = metricLowerBetter(key);
    const ownBands = this._gradeConfig ? bandsFor(this._gradeConfig, this._task, key) : null;
    // Bands the file sets for this metric say it too, by their order.
    const fileSays =
      this._gradeConfig?.lowerBetter[this._task] ??
      (ownBands ? (bandsLowerBetter(ownBands) ?? undefined) : undefined);
    const lowerBetter = nameSays ?? fileSays ?? false;
    // With neither, the direction above is a default, not a reading of the
    // log, so the run cannot be graded on improvement (as in the Python
    // engine).
    const directionUnknown = nameSays === undefined && fileSays === undefined;
    this._directionUnknown = directionUnknown;

    // Best so far, updated BEFORE the past-peak check, as in the Python engine.
    // With no direction, no reading is a best (nor below one).
    const newBest =
      !directionUnknown &&
      (this._best === null || (lowerBetter ? value < this._best : value > this._best));
    if (newBest) {
      this._best = value;
      this._bestEpoch = epoch;
    }

    // The clock when the run's length is known, else null — as in the Python
    // engine, whose phase then advances on real improvement alone.
    const clock = estimateProgress(epoch, totalEpochs);
    // With one reading, improvement is zero by construction and every run —
    // however good — was placed in AWAKENING. For a bounded higher-is-better
    // metric, where the value sits on its own scale is the honest reading
    // until there is movement to measure. Python's phase_baseline; this
    // engine never had it.
    // Everything below sets this reading against another: the first, the
    // best, the one before. A metric whose readings rise and fall from one to
    // the next by more than any trend in them supports none of that
    // (steadiness.ts): no improvement is claimed, no letter is given, and the
    // story says what the readings are. As in the Python engine.
    const swing = unsteady(this._history.get(key) ?? []);
    // A running average over overlapping batches supports none of it either,
    // whatever its readings look like (steadiness.ts runningMean).
    const averaged = runningMean(primary.key);
    const incomparable = swing !== null || averaged;
    // A metric with no ideal (PSNR, the inception score) has no scale of its
    // own to sit on: its improvement is read from its first reading, as
    // gradeByTrajectory reads it. Measured against 1 it was negative, and a
    // PSNR that climbed 20 to 32 was told it had made no progress.
    const noIdeal = hasNoIdeal(key);
    // With no direction, a reading can be told, never set against another as
    // better or worse: no improvement, phase, best or stall is read from it.
    const phaseBaseline =
      incomparable || directionUnknown
        ? value
        : this._primaryReadings < 2 && !lowerBetter && !noIdeal && value >= 0 && value <= 1
          ? 0.0
          : this._baseline;
    const phase: Phase = computePhase(clock, value, phaseBaseline, lowerBetter, null, noIdeal);
    const rel = incomparable || directionUnknown
      ? null
      : relativeImprovement(value, this._baseline, lowerBetter, null, noIdeal);
    // Honest advancement: the clock when the length is known, otherwise the
    // fraction of achievable improvement realised. Not a made-up constant,
    // which pinned runs without a length in their first phase for life.
    let progress = clock !== null ? clock : rel !== null ? rel : 0.0;
    if (!Number.isFinite(progress)) progress = 0.0;
    progress = Math.max(0.0, Math.min(1.0, progress));
    const [grade, gradeBasis, gradeBands]: [Grade, GradeBasis | null, GradeBandsMsg | null] =
      incomparable ? ["I", null, null] : this._grade(value, lowerBetter, directionUnknown);

    // As StoryEngine._emit: every reading of the story's metric, before the
    // frame is built; not the frame that closes a run on NaN.
    this._milestones.push(
      ...this._tracker.check(
        epoch, this._ctx.seq, value, this._prevPrimary, key, lowerBetter, directionUnknown,
      ),
    );
    this._prevPrimary = value;

    let belowBest = false;
    if (this._best !== null && Math.abs(this._best) > 1e-9) {
      const drop = (lowerBetter ? value - this._best : this._best - value) / Math.abs(this._best);
      // Not for an unsteady metric: its best is its luckiest batch. Nor for a
      // running average: its best is its luckiest window.
      belowBest = drop > PAST_PEAK_REL_DROP && !incomparable;
    }
    // Told it is past its best once that many readings in a row have been, as
    // in the Python engine; a new best starts the count again.
    this._belowBestRun = belowBest ? this._belowBestRun + 1 : 0;
    const pastPeak = this._belowBestRun >= PAST_PEAK_READINGS;
    // Stalled means FLAT. A run that got worse clears "less than 3% improvement"
    // exactly as a flat one does, and was told it was "not learning yet".
    const stalled =
      this._primaryReadings >= STALL_MIN_EPOCHS &&
      rel !== null &&
      rel < STALL_REL_IMPROVEMENT &&
      !belowBest;

    let narrative: string;
    // A result, not a stage of training: one reading and no epoch is a script
    // that fit once and printed a score. Mirrors narrate_single_reading.
    if (epoch === null && this._primaryReadings <= 1) {
      narrative = narrateSingleReading({
        value, metric: key, runId: this._runId, locale: this._locale,
      });
    } else if (averaged) {
      narrative = narrateRunningMean({
        epoch, value, metric: key, runId: this._runId, locale: this._locale, counter,
      });
    } else if (directionUnknown) {
      narrative = narrateUndirected({
        epoch, value, delta, metric: key, runId: this._runId, locale: this._locale, counter,
      });
    } else if (swing !== null) {
      narrative = narrateUnsteady({
        epoch, value, metric: key, turns: swing.turns, readings: swing.readings,
        step: stepText(swing), runId: this._runId, locale: this._locale, counter,
      });
    } else if (stalled) {
      narrative = narrateStalled({
        epoch, value, baseline: this._baseline,
        epochsSeen: this._primaryReadings, runId: this._runId, locale: this._locale, counter,
        task: this._task,
      });
    } else if (pastPeak && this._best !== null) {
      narrative = narratePastPeak({
        epoch, value, best: this._best, bestEpoch: this._bestEpoch, runId: this._runId,
        locale: this._locale, counter,
      });
    } else if (belowBest && this._best !== null) {
      narrative = narrateBelowBest({
        epoch, value, best: this._best, bestEpoch: this._bestEpoch, runId: this._runId,
        locale: this._locale, counter,
      });
    } else {
      narrative = narrate({
        task: this._task,
        phase,
        epoch,
        primaryValue: value,
        delta,
        runId: this._runId,
        metric: key,
        locale: this._locale,
        counter,
      });
    }

    return {
      runId: this._runId,
      // The reading's own line, as Python's frame takes its event's: a held
      // reading, or a warm-up line built into a frame later, was given the
      // line being read, and frames sharing a seq are dropped by the
      // dashboard's store as repeats.
      seq: primary.seq,
      epoch,
      counter,
      progress,
      phase,
      grade,
      primaryMetricValue: value,
      primaryMetric: key,
      // The run's advancement, as in the Python engine — not the parser's
      // confidence in the line, which this carried and nothing displayed.
      confidence: progress,
      gradeNote: gradeNote(grade, this._primaryReadings, {
        hasEpoch: epoch !== null, newBest, unsteady: swing !== null, runningMean: averaged,
      }),
      gradeBasis,
      gradeBands,
      narrative,
      taskType: this._task,
    };
  }

  /**
   * Mirrors the grading branch of StoryEngine._emit: a task's absolute bands
   * apply only to its on-scale metric; anything else is graded on how far it
   * improved, and with a single reading there is nothing to measure against.
   */
  private _grade(
    value: number,
    lowerBetter: boolean,
    directionUnknown: boolean,
  ): [Grade, GradeBasis | null, GradeBandsMsg | null] {
    const key = this._primaryMetric;
    // A project's own thresholds come first, and only for the metric they
    // were written for. The bands' own order says whether lower is better.
    const own = this._gradeConfig ? bandsFor(this._gradeConfig, this._task, key) : null;
    if (own !== null) {
      const ownLower = bandsLowerBetter(own) ?? lowerBetter;
      return [
        gradeWithBands(own, value, ownLower),
        "thresholds",
        bandsMsg(bandRows(own, ownLower), ownLower),
      ];
    }
    const onScale = [...ON_SCALE[this._task]].some((k) => k.toLowerCase() === key.toLowerCase());
    if (onScale || hasAbsoluteScale(key)) {
      const [rows, rowsLower] = gradeBands(this._task, key);
      return [computeGrade(this._task, value, key), "thresholds", bandsMsg(rows, rowsLower)];
    }
    if (!directionUnknown && this._baseline !== null && this._primaryReadings >= 2) {
      return [gradeByTrajectory(this._baseline, value, lowerBetter), "improvement", null];
    }
    // One reading of a metric with no known scale, or one nothing says which
    // way is better: anything else is a guess dressed as a verdict.
    return ["I", null, null];
  }

  /**
   * The frame that closes a run whose metric became NaN: grade F, a divergence
   * warning, and the LAST REAL epoch and value — dating it to the NaN epoch
   * would assert a measurement that does not exist. Null when nothing finite
   * was ever read, since there is then no honest number to show.
   */
  private _divergenceFrame(metric: string, epoch: number | null): StoryFrameMsg | null {
    this._diverged = true;
    const prev = this._frames[this._frames.length - 1];
    if (prev === undefined) return null;
    this._warnings.push({
      kind: "divergence",
      epoch,
      message: message("warn_nan", this._locale, {
        metric: displayMetric(metric, this._locale),
      }),
    });
    // No later reading can withdraw this: a metric stopped being a number.
    this._seenMilestones.add("divergence_warning");
    this._divergenceMark = null;
    this._divergenceAt = null;
    return {
      ...prev,
      seq: this._ctx.seq,
      grade: "F",
      // A divergence is certain, not provisional — as in the Python engine.
      gradeNote: null,
      gradeBasis: null,
      narrative: narrateDiverged({
        epoch, metric, lastValue: prev.primaryMetricValue,
        lastEpoch: prev.epoch, runId: this._runId, locale: this._locale,
        counter: prev.counter,
      }),
    };
  }

  /**
   * Mirrors story_engine/warnings.py. The only check here used to be "no value
   * went UP in the last five steps" — so a steadily FALLING loss, i.e. a
   * healthy run, was reported as a plateau.
   */
  private _checkWarnings(): void {
    const epoch = this._frames.length ? this._frames[this._frames.length - 1].epoch : null;
    const counter = this._frames.length ? this._frames[this._frames.length - 1].counter : null;
    const warn = (seen: string, kind: string, message: string): void => {
      if (this._seenMilestones.has(seen)) return;
      this._seenMilestones.add(seen);
      this._warnings.push({ kind, epoch, message });
    };

    // In Python's order (story_engine/warnings.py): divergence, overfitting,
    // plateau, learning rate. Two raised on one frame were listed the other
    // way round, and a CatBoost run's plateau came before its overfit.
    const t = this._trainLosses;
    const v = this._valLosses;
    // Divergence: a single 10x jump, or a climb to 10x the best loss seen. The
    // gradual case is the common one — 3.59 -> 2881 over eight epochs never
    // takes a single 10x step. The ratios need a positive loss to mean anything.
    // A loss that later beats its best from before the rise was not diverging:
    // withdraw the warning, and let it fire again if it recurs. Each reading
    // once, in order: rescanning the whole series on every frame is quadratic
    // over a long run. Mirrors story_engine/warnings.py.
    for (; this._trainSeen < t.length; this._trainSeen++) {
      const x = t[this._trainSeen];
      const prev = this._trainSeen > 0 ? t[this._trainSeen - 1] : null;
      const best = this._bestTrainLoss;
      const high = this._highTrainLoss;
      // "The reading before" and "its best" are references only when one
      // reading can be set against another. For a loss that cannot be read
      // that way the reference is the highest reading there has been, and a
      // warning already raised on one reading's jump is withdrawn unless it
      // clears that bar too. Mirrors story_engine/warnings.py.
      const at0 = Math.max(0, this._trainSeen + 1 - UNSTEADY_WINDOW);
      const trainSwing =
        this._trainSeen + 1 >= UNSTEADY_MIN_READINGS
          ? unsteady(t.slice(at0, this._trainSeen + 1))
          : null;
      if (this._seenMilestones.has("divergence_warning")) {
        const at = this._divergenceAt;
        if (
          trainSwing !== null &&
          at !== null &&
          !(at[1] !== null && at[1] > 0 && at[0] > at[1] * DIVERGE_GROWTH)
        ) {
          this._seenMilestones.delete("divergence_warning");
          this._divergenceMark = null;
          this._divergenceAt = null;
          this._warnings.push({
            kind: "divergence_cleared",
            epoch,
            message: message("warn_divergence_unsteady", this._locale, {
              turns: String(trainSwing.turns),
              readings: String(trainSwing.readings),
              step: stepText(trainSwing),
            }),
          });
        }
      } else {
        let said: string | null = null;
        let markAt = best;
        if (trainSwing !== null) {
          if (high !== null && high > 0 && x > high * DIVERGE_GROWTH) {
            said = message("warn_above", this._locale, { new: lossText(x), high: lossText(high) });
            markAt = high;
          }
        } else if (prev !== null && prev > 0 && x > prev * DIVERGE_GROWTH) {
          said = message("warn_spike", this._locale, { old: lossText(prev), new: lossText(x) });
        } else if (best !== null && best > 0 && x > best * DIVERGE_GROWTH) {
          said = message("warn_climb", this._locale, { new: lossText(x), best: lossText(best) });
        }
        if (said !== null) {
          this._divergenceMark = markAt;
          this._divergenceAt = [x, high];
          warn("divergence_warning", "divergence", said);
        }
      }
      const mark = this._divergenceMark;
      if (mark !== null && x < mark) {
        this._seenMilestones.delete("divergence_warning");
        this._divergenceMark = null;
        this._divergenceAt = null;
        this._warnings.push({
          kind: "divergence_cleared",
          epoch,
          message: message("warn_divergence_cleared", this._locale, {
            new: lossText(x),
            best: lossText(mark),
          }),
        });
      }
      if (Number.isFinite(x) && (this._bestTrainLoss === null || x < this._bestTrainLoss)) {
        this._bestTrainLoss = x;
      }
      if (Number.isFinite(x) && (this._highTrainLoss === null || x > this._highTrainLoss)) {
        this._highTrainLoss = x;
      }
    }

    // A jump short of a divergence: training loss first, as in Python.
    this._checkSpikes("train_loss", t, epoch);
    this._checkSpikes("val_loss", v, epoch);

    // Overfitting: validation loss rising while training loss falls.
    if (t.length >= OVERFIT_WINDOW && v.length >= OVERFIT_WINDOW) {
      const tw = t.slice(-OVERFIT_WINDOW);
      const vw = v.slice(-OVERFIT_WINDOW);
      const valRising = vw.every((x, i) => i === 0 || x > vw[i - 1]);
      const trainFalling = tw.every((x, i) => i === 0 || x < tw[i - 1]);
      if (valRising && trainFalling && !this._seenMilestones.has("overfit_warning")) {
        this._overfitMark = this._bestValLoss;
        warn("overfit_warning", "overfit", message("warn_overfit", this._locale, {}, counter));
      }
    }

    // A validation loss that later beats its best from before the rise was a
    // blip, not memorising: withdraw the warning, and let it fire again if it
    // recurs. Mirrors story_engine/warnings.py.
    for (; this._valSeen < v.length; this._valSeen++) {
      const x = v[this._valSeen];
      if (
        this._overfitMark !== null &&
        this._seenMilestones.has("overfit_warning") &&
        x < this._overfitMark
      ) {
        this._seenMilestones.delete("overfit_warning");
        this._overfitMark = null;
        this._warnings.push({
          kind: "overfit_cleared",
          epoch,
          message: message("warn_overfit_cleared", this._locale),
        });
      }
      if (Number.isFinite(x) && (this._bestValLoss === null || x < this._bestValLoss)) {
        this._bestValLoss = x;
      }
    }

    // Plateau: the primary metric's span over the window is under 1% of where
    // the window began. Direction-free, which is what makes it correct. The
    // warning describes those readings, so it is withdrawn once the window is
    // no longer flat, and may fire again. Mirrors story_engine/warnings.py.
    if (this._frames.length >= PLATEAU_WINDOW) {
      const w = this._frames.slice(-PLATEAU_WINDOW).map((f) => f.primaryMetricValue);
      const span = Math.max(...w) - Math.min(...w);
      const flat = span / (Math.abs(w[0]) + 1e-9) < PLATEAU_DELTA;
      if (flat) {
        // "Progress has slowed … may restart progress" presupposes progress:
        // not of a metric that has not moved since its first reading, nor of
        // one nothing says the direction of. Mirrors _plateau_message.
        const all = this._frames.map((f) => f.primaryMetricValue).filter(Number.isFinite);
        const unmoved =
          all.length > 0 &&
          (Math.max(...all) - Math.min(...all)) / (Math.abs(all[0]) + 1e-9) < PLATEAU_DELTA;
        const key = !this._directionUnknown && !unmoved ? "warn_plateau" : "warn_plateau_measured";
        warn("plateau_warning", "plateau", message(key, this._locale, {}, counter));
      } else if (this._seenMilestones.has("plateau_warning")) {
        this._seenMilestones.delete("plateau_warning");
        this._warnings.push({
          kind: "plateau_cleared",
          epoch,
          message: message("warn_plateau_cleared", this._locale),
        });
      }
    }

    // Learning rate: one below LR_DROP_RATIO of the reading before was cut by a
    // schedule. Not a problem (the dashboard does not raise it as one), but a
    // moment of the run worth marking. The extension never raised it: VS Code
    // showed none of the 69 a corpus run raises in Python. Mirrors
    // story_engine/warnings.py, which reads the last learning rate recorded.
    const lrs = this._history.get("lr");
    const lr = lrs !== undefined && lrs.length > 0 ? lrs[lrs.length - 1] : null;
    if (lr !== null) {
      if (this._lrPrev !== null && lr < this._lrPrev * LR_DROP_RATIO) {
        this._warnings.push({
          kind: "lr_drop",
          epoch,
          message: message("warn_lr_drop", this._locale, {
            old: sci(this._lrPrev, 2),
            new: sci(lr, 2),
          }),
        });
      }
      this._lrPrev = lr;
    }
  }

  /**
   * A loss that jumped, and one that came back from its jump. Mirrors
   * WarningDetector._spikes in story_engine/warnings.py, where the reasons and
   * the measurement behind the threshold are written down.
   */
  private _checkSpikes(name: string, readings: number[], epoch: number | null): void {
    for (let i = this._spikeSeen.get(name) ?? 0; i < readings.length; i++) {
      const x = readings[i];
      if (this._spikeMark !== null) {
        const [marked, before] = this._spikeMark;
        if (marked === name && x <= before) {
          this._spikeMark = null;
          this._warnings.push({
            kind: "loss_spike_cleared",
            epoch,
            message: message(`warn_${name}_spike_cleared`, this._locale, {
              new: lossText(x), high: lossText(before),
            }),
          });
        }
        continue;
      }
      if (i < SPIKE_WINDOW || this._seenMilestones.has("divergence_warning")) continue;
      const high = Math.max(...readings.slice(i - SPIKE_WINDOW, i));
      if (high <= 0 || x <= high * SPIKE_GROWTH) continue;
      if (unsteady(readings.slice(Math.max(0, i + 1 - UNSTEADY_WINDOW), i + 1)) !== null) continue;
      this._spikeMark = [name, high];
      this._warnings.push({
        kind: "loss_spike",
        epoch,
        message: message(`warn_${name}_spike`, this._locale, {
          old: lossText(readings[i - 1]), new: lossText(x), high: lossText(high),
        }),
      });
    }
    this._spikeSeen.set(name, readings.length);
  }
}

function generateId(): string {
  return Date.now().toString(36) + Math.random().toString(36).slice(2, 7);
}

/** Exposed for tests. */
export const _internals = { canonicalise, detectTask, primaryMetricFrom };
