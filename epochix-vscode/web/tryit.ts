/**
 * The try-it page on epochix.dev (docs/try/index.html).
 *
 * A pasted log is told by the extension's own engine — StandaloneEngine and
 * the parsers and story modules it imports, bundled from epochix-vscode/src by
 * esbuild.try.mjs. Nothing here parses, grades or narrates: an earlier
 * hand-written engine for a page like this drifted from the real one (ROADMAP,
 * "Decided — not doing"). The words around the result come from the
 * dashboard's own catalogue (frontend/src/i18n/en.json), the value format
 * from its viz-util.js, and the explanation for a log that tells nothing from
 * `epochix check` (src/epochix/check_advice.py, generated into CHECK_ADVICE).
 *
 * The log never leaves the browser. The page's Content-Security-Policy allows
 * no connections at all, the demos are compiled into this script, and
 * tests/browser/test_try_page.py fails on any request made after load.
 */
import { StandaloneEngine } from "../src/webview/StandaloneEngine";
import type { CrossValidation, StoryFrameMsg } from "../src/webview/messages";
import { CHECK_ADVICE } from "../src/story/engineTables.generated";
import en from "../../frontend/src/i18n/en.json";
import { formatPrimaryMetric, metricDisplayLabel } from "../../frontend/src/viz-util.js";
import kerasLog from "../../demo/keras_image_classifier.log";
import seq2seqLog from "../../demo/seq2seq_attention.log";
import yoloLog from "../../demo/yolov8_detection.log";

export interface Told {
  frames: StoryFrameMsg[];
  metrics: { canonical_key: string; epoch: number | null; value: number }[];
  crossValidation: CrossValidation | null;
}

/** A whole log through the engine, exactly as the extension opens a file. */
export function tell(text: string): Told {
  // No task hint, English, built-in thresholds: the reading corpus_truth.json
  // pins, so the parity test can hold the page to it.
  const engine = new StandaloneEngine();
  const frames = [...engine.feed(text)];
  frames.push(...engine.flush());
  return { frames, metrics: engine.metrics(), crossValidation: engine.crossValidation() };
}

/** Only recordings of real runs (demo/README.md), never a format sample. */
export const DEMOS: ReadonlyArray<{ id: string; label: string; text: string }> = [
  { id: "keras", label: "Keras: handwritten digits, 20 epochs", text: kerasLog },
  { id: "seq2seq", label: "Lightning: translation, 20 epochs", text: seq2seqLog },
  { id: "yolo", label: "YOLOv8n: COCO128, 30 epochs", text: yoloLog },
];

export { CHECK_ADVICE };

// ── Page ─────────────────────────────────────────────────────────────────────

const ui = en.ui as Record<string, unknown>;
const caveats = ui.gradeCaveats as Record<string, string>;
const notes = ui.gradeNotes as Record<string, string>;
const phases = en.phases as Record<string, string>;

/** As the dashboard's gradeCaveatText (panels/JourneyPanel.js). */
function caveatFor(frame: StoryFrameMsg): string {
  if (frame.grade === "I") return caveats.ungraded;
  if (frame.gradeBasis === "thresholds") return caveats.thresholds;
  if (frame.gradeBasis === "improvement") return caveats.improvement;
  return ui.gradeCaveat as string;
}

function el<K extends keyof HTMLElementTagNameMap>(
  tag: K, className?: string, text?: string,
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

const SVG = "http://www.w3.org/2000/svg";

function svg(tag: string, attrs: Record<string, string | number>): SVGElement {
  const node = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
  return node;
}

/**
 * The story metric's readings, in the order they were logged. Nothing is
 * smoothed, interpolated or extended: a point is a reading.
 */
function curve(told: Told, key: string): { box: HTMLElement; mark: (epoch: number | null, value: number) => void } {
  const readings = told.metrics.filter((m) => m.canonical_key === key && Number.isFinite(m.value));
  const box = el("figure", "curve");
  if (readings.length < 2) {
    box.append(el("figcaption", "", `${readings.length} reading of ${metricDisplayLabel(key)} — no curve to draw.`));
    return { box, mark: () => {} };
  }
  const W = 640, H = 220, L = 56, R = 12, T = 12, B = 28;
  const values = readings.map((r) => r.value);
  let lo = Math.min(...values), hi = Math.max(...values);
  if (hi === lo) { lo -= 0.5; hi += 0.5; }
  const x = (i: number): number => L + (i * (W - L - R)) / (readings.length - 1);
  const y = (v: number): number => T + ((hi - v) * (H - T - B)) / (hi - lo);

  const chart = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", class: "curve-svg" });
  chart.setAttribute("aria-label", `${metricDisplayLabel(key)}, ${readings.length} readings`);
  for (const v of [hi, (hi + lo) / 2, lo]) {
    chart.append(svg("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), class: "grid" }));
    const label = svg("text", { x: L - 6, y: y(v) + 4, "text-anchor": "end", class: "tick" });
    label.textContent = formatPrimaryMetric(key, v).text;
    chart.append(label);
  }
  const d = readings.map((r, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(r.value).toFixed(1)}`).join(" ");
  chart.append(svg("path", { d, class: "line" }));
  const dots = readings.map((r, i) => {
    const dot = svg("circle", { cx: x(i), cy: y(r.value), r: 2.5, class: "dot" });
    const name = svg("title", {});
    name.textContent = `${r.epoch !== null ? `epoch ${r.epoch}: ` : ""}${formatPrimaryMetric(key, r.value).text}`;
    dot.append(name);
    return dot;
  });
  chart.append(...dots);

  const epochs = readings.map((r) => r.epoch).filter((e): e is number => e !== null);
  const span = epochs.length
    ? `, epoch ${Math.min(...epochs)} to ${Math.max(...epochs)}`
    : "";
  box.append(chart, el("figcaption", "", `${metricDisplayLabel(key)}: ${readings.length} readings in the order logged${span}.`));

  // Which reading the story is on. Matched on the epoch and the value the
  // frame itself carries; with no such reading, nothing is marked.
  const mark = (epoch: number | null, value: number): void => {
    let at = -1;
    readings.forEach((r, i) => { if (r.epoch === epoch && r.value === value) at = i; });
    dots.forEach((dot, i) => {
      dot.classList.toggle("now", i === at);
      dot.setAttribute("r", i === at ? "5" : "2.5");
    });
  };
  return { box, mark };
}

function gradeClass(grade: string): string {
  return `grade grade-${grade.toLowerCase().replace(/-$/, "-minus").replace("+", "-plus")}`;
}

/**
 * The story at its last reading, and a slider back through the ones before it.
 * Every step is a frame the engine told as the log was read.
 */
function showStory(out: HTMLElement, told: Told): void {
  const count = told.frames.length;
  const last = told.frames[count - 1];
  const card = el("div", "card");
  const grade = el("div");
  grade.dataset.testid = "grade";
  const facts = el("div", "facts");
  const phase = el("p", "phase");
  phase.dataset.testid = "phase";
  const metric = el("p", "metric");
  facts.append(phase, metric);
  card.append(grade, facts);

  const story = el("p", "story");
  story.dataset.testid = "story";
  const small = el("div", "caveats");
  const { box, mark } = curve(told, last.primaryMetric);

  const steps = el("div", "steps");
  const where = el("label");
  where.htmlFor = "step";
  const range = el("input");
  range.id = "step";
  range.type = "range";
  range.min = "1";
  range.max = String(count);
  range.value = String(count);
  steps.append(where, range);
  steps.hidden = count < 2;

  const show = (i: number): void => {
    const frame = told.frames[i];
    grade.className = gradeClass(frame.grade);
    grade.textContent = frame.grade;
    phase.textContent = phases[frame.phase] ?? frame.phase;
    const value = formatPrimaryMetric(frame.primaryMetric, frame.primaryMetricValue);
    const epoch = frame.epoch !== null ? ` at epoch ${frame.epoch}` : "";
    metric.textContent = `${value.label} ${value.text}${epoch}`;
    story.textContent = frame.narrative;
    small.replaceChildren(el("p", "", caveatFor(frame)));
    if (frame.gradeNote) small.append(el("p", "", notes[frame.gradeNote] ?? ""));
    // The curve is of the metric the story ended on; an early frame can be
    // about another one, and then it has no point here.
    if (frame.primaryMetric === last.primaryMetric) mark(frame.epoch, frame.primaryMetricValue);
    else mark(null, NaN);
    where.textContent = `Step ${i + 1} of ${count} in the story`;
    range.setAttribute("aria-valuetext", `Step ${i + 1}: grade ${frame.grade}, ${metric.textContent}`);
  };
  range.addEventListener("input", () => show(Number(range.value) - 1));
  show(count - 1);
  out.append(card, story, box, steps, small);
}

/** No frame: say why, as `epochix check` does — never an example story. */
function showNothing(out: HTMLElement, text: string, told: Told): void {
  const box = el("div", "nothing");
  box.dataset.testid = "nothing";
  if (text.trim() === "") {
    box.append(el("p", "", CHECK_ADVICE.emptyFile));
  } else {
    const names = [...new Set(told.metrics.map((m) => m.canonical_key))].sort();
    const lines: readonly string[] = names.length === 0
      ? CHECK_ADVICE.nothingRecognised
      : CHECK_ADVICE.notAScore.map((l) =>
          l.replace("{names}", names.join(", ")).replace("{verb}", names.length === 1 ? "is" : "are"));
    for (const line of lines) box.append(el("p", "", line));
    box.append(el("pre", "", CHECK_ADVICE.example));
  }
  out.append(box);
}

function render(out: HTMLElement, text: string): void {
  out.replaceChildren();
  const told = tell(text);
  if (told.frames.length > 0) showStory(out, told);
  else showNothing(out, text, told);
  out.hidden = false;
  const waiting = document.getElementById("waiting");
  if (waiting) waiting.hidden = true;
  // Where the two halves are stacked, the answer is below the fold.
  if (out.getBoundingClientRect().top > window.innerHeight * 0.6) {
    const calm = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    out.scrollIntoView({ behavior: calm ? "auto" : "smooth", block: "start" });
  }
}

function mount(): void {
  const input = document.getElementById("log") as HTMLTextAreaElement | null;
  const out = document.getElementById("result");
  const go = document.getElementById("tell");
  const demos = document.getElementById("demos");
  const file = document.getElementById("file") as HTMLInputElement | null;
  if (!input || !out || !go || !demos || !file) return;

  /** Marks which recorded run is being told, or none for the visitor's own. */
  const picked = (id: string | null): void => {
    demos.querySelectorAll<HTMLButtonElement>("button").forEach((b) => {
      b.setAttribute("aria-pressed", String(b.dataset.demo === id));
    });
  };
  const read = (chosen: File): void => {
    // FileReader reads the file in the page; nothing is uploaded.
    const reader = new FileReader();
    reader.onload = () => {
      input.value = String(reader.result ?? "");
      picked(null);
      render(out, input.value);
    };
    reader.readAsText(chosen);
  };

  go.addEventListener("click", () => render(out, input.value));
  input.addEventListener("input", () => picked(null));
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
      e.preventDefault();
      render(out, input.value);
    }
  });
  input.addEventListener("dragover", (e) => {
    if (!e.dataTransfer?.types.includes("Files")) return;
    e.preventDefault();
    input.classList.add("dropping");
  });
  input.addEventListener("dragleave", () => input.classList.remove("dropping"));
  input.addEventListener("drop", (e) => {
    input.classList.remove("dropping");
    const dropped = e.dataTransfer?.files[0];
    if (!dropped) return;
    e.preventDefault();
    read(dropped);
  });
  for (const demo of DEMOS) {
    const button = el("button", "demo", demo.label);
    button.type = "button";
    button.dataset.demo = demo.id;
    button.setAttribute("aria-pressed", "false");
    button.addEventListener("click", () => {
      input.value = demo.text;
      picked(demo.id);
      render(out, demo.text);
    });
    demos.append(button);
  }
  file.addEventListener("change", () => {
    const chosen = file.files?.[0];
    if (chosen) read(chosen);
    file.value = ""; // so opening the same file again reads it again
  });
}

(globalThis as Record<string, unknown>).epochixTry = { tell, DEMOS, CHECK_ADVICE };
if (typeof document !== "undefined") {
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", mount);
  else mount();
}
