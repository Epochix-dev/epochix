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
  { id: "keras", label: "Keras CNN on handwritten digits, 20 epochs", text: kerasLog },
  { id: "seq2seq", label: "PyTorch Lightning seq2seq translation, 20 epochs", text: seq2seqLog },
  { id: "yolo", label: "Ultralytics YOLOv8n on COCO128, 30 epochs", text: yoloLog },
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
function curve(told: Told, key: string): HTMLElement {
  const readings = told.metrics.filter((m) => m.canonical_key === key && Number.isFinite(m.value));
  const box = el("figure", "curve");
  if (readings.length < 2) {
    box.append(el("figcaption", "", `${readings.length} reading of ${metricDisplayLabel(key)} — no curve to draw.`));
    return box;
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
  readings.forEach((r, i) => chart.append(svg("circle", { cx: x(i), cy: y(r.value), r: 2.5, class: "dot" })));

  const epochs = readings.map((r) => r.epoch).filter((e): e is number => e !== null);
  const span = epochs.length
    ? `, epoch ${Math.min(...epochs)} to ${Math.max(...epochs)}`
    : "";
  box.append(chart, el("figcaption", "", `${metricDisplayLabel(key)}: ${readings.length} readings in the order logged${span}.`));
  return box;
}

function showStory(out: HTMLElement, told: Told): void {
  const last = told.frames[told.frames.length - 1];
  const card = el("div", "card");
  const gradeClass = last.grade.toLowerCase().replace(/-$/, "-minus").replace("+", "-plus");
  const grade = el("div", `grade grade-${gradeClass}`, last.grade);
  grade.dataset.testid = "grade";
  const facts = el("div", "facts");
  const phase = el("p", "phase", phases[last.phase] ?? last.phase);
  phase.dataset.testid = "phase";
  const value = formatPrimaryMetric(last.primaryMetric, last.primaryMetricValue);
  const epoch = last.epoch !== null ? ` at epoch ${last.epoch}` : "";
  facts.append(phase, el("p", "metric", `${value.label} ${value.text}${epoch}`));
  card.append(grade, facts);

  const story = el("p", "story", last.narrative);
  story.dataset.testid = "story";
  const small = el("div", "caveats");
  small.append(el("p", "", caveatFor(last)));
  if (last.gradeNote) small.append(el("p", "", notes[last.gradeNote] ?? ""));
  out.append(card, story, curve(told, last.primaryMetric), small);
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
}

function mount(): void {
  const input = document.getElementById("log") as HTMLTextAreaElement | null;
  const out = document.getElementById("result");
  const go = document.getElementById("tell");
  const demos = document.getElementById("demos");
  const file = document.getElementById("file") as HTMLInputElement | null;
  if (!input || !out || !go || !demos || !file) return;

  go.addEventListener("click", () => render(out, input.value));
  for (const demo of DEMOS) {
    const button = el("button", "demo", demo.label);
    button.type = "button";
    button.dataset.demo = demo.id;
    button.addEventListener("click", () => {
      input.value = demo.text;
      render(out, demo.text);
    });
    demos.append(button);
  }
  // FileReader reads the file in the page; nothing is uploaded.
  file.addEventListener("change", () => {
    const chosen = file.files?.[0];
    if (!chosen) return;
    const reader = new FileReader();
    reader.onload = () => {
      input.value = String(reader.result ?? "");
      render(out, input.value);
    };
    reader.readAsText(chosen);
  });
}

(globalThis as Record<string, unknown>).epochixTry = { tell, DEMOS, CHECK_ADVICE };
if (typeof document !== "undefined") {
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", mount);
  else mount();
}
