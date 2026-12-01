/**
 * The try-it page's bundle tells every log in the corpus as
 * tests/fixtures/corpus_truth.json says — the same expectations the Python
 * pipeline (test_log_corpus_truth.py) and the extension (corpusParity.test.ts)
 * are held to. The page cannot drift from either.
 *
 * It runs the BUILT script, not the TypeScript: by default docs/try/try.js;
 * docs.yml points TRY_BUNDLE at site/try/try.js, the file it deploys.
 */
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");
const BUNDLE = path.resolve(REPO, process.env.TRY_BUNDLE ?? "docs/try/try.js");

function loadBundle() {
  // A missing bundle must fail, not skip: a run that checked nothing passes.
  assert.ok(fs.existsSync(BUNDLE), `${BUNDLE} not built — run \`npm run build:try\``);
  // No document in this context, so the page does not mount; the engine is
  // published on globalThis exactly as the page's script publishes it.
  const sandbox = {};
  vm.runInNewContext(fs.readFileSync(BUNDLE, "utf-8"), sandbox, { filename: BUNDLE });
  assert.ok(sandbox.epochixTry, "the bundle did not publish epochixTry");
  return sandbox.epochixTry;
}

function summarise(told) {
  // As corpusParity.test.ts's run().
  const { frames } = told;
  const last = frames[frames.length - 1];
  const keys = [...new Set(told.metrics.map((m) => m.canonical_key))];
  const starts = frames
    .filter((f) => last !== undefined && f.primaryMetric === last.primaryMetric)
    .map((f) => f.epoch)
    .filter((e) => e !== null);
  return {
    task: last ? last.taskType : "custom",
    metric: last ? last.primaryMetric : null,
    frames: frames.length,
    last_value: last ? Math.round(last.primaryMetricValue * 1e4) / 1e4 : null,
    keys: keys.sort((a, b) => (a < b ? -1 : a > b ? 1 : 0)),
    metric_from_epoch: starts.length ? Math.min(...starts) : null,
    grade_note: last ? last.gradeNote : null,
    cross_validation: told.crossValidation,
    final_grade: last ? last.grade : null,
    final_grade_basis: last ? last.gradeBasis : null,
    final_phase: last ? last.phase : null,
  };
}

const truth = JSON.parse(
  fs.readFileSync(path.join(REPO, "tests", "fixtures", "corpus_truth.json"), "utf-8"),
);
const engine = loadBundle();

test("the corpus is all there", () => {
  assert.ok(Object.keys(truth).length >= 39, "corpus_truth.json lost its entries");
});

for (const name of Object.keys(truth).sort()) {
  test(name, () => {
    const want = truth[name];
    const text = fs.readFileSync(path.join(REPO, want.path), "utf-8");
    // JSON round trip: values made in the bundle's context compare by shape.
    const got = JSON.parse(JSON.stringify(summarise(engine.tell(text))));
    assert.deepEqual(got.keys, want.keys, "metrics stored");
    assert.deepEqual([got.task, got.metric], [want.task, want.metric], "task / story metric");
    assert.equal(got.frames, want.frames, "frames");
    assert.equal(got.last_value, want.last_value, "last value");
    assert.equal(got.metric_from_epoch, want.metric_from_epoch, "story metric starts at");
    assert.equal(got.grade_note, want.grade_note, "grade note");
    assert.deepEqual(got.cross_validation, want.cross_validation, "folds");
    assert.equal(got.final_grade, want.final_grade, "final grade");
    assert.equal(got.final_grade_basis, want.final_grade_basis, "how it was graded");
    assert.equal(got.final_phase, want.final_phase, "final phase");
  });
}

test("the page's demos are the recordings in demo/, byte for byte", () => {
  const files = {
    keras: "keras_image_classifier.log",
    seq2seq: "seq2seq_attention.log",
    yolo: "yolov8_detection.log",
  };
  assert.deepEqual([...engine.DEMOS].map((d) => d.id).join(","), Object.keys(files).join(","));
  for (const demo of engine.DEMOS) {
    const recorded = fs.readFileSync(path.join(REPO, "demo", files[demo.id]), "utf-8");
    assert.equal(demo.text, recorded, `${demo.id} differs from demo/${files[demo.id]}`);
  }
});
