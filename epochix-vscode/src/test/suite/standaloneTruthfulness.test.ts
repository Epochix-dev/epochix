/**
 * The extension's own engine must tell the same truth as the Python one.
 *
 * AGENTS.md: "Parsers exist twice… a fix to one must be ported to the other."
 * The standalone engine — what everyone without the Python package gets — had
 * drifted far behind. Driven through the log shapes that exposed Python bugs
 * in 0.7.7 and 0.7.8, it produced:
 *
 *   * NO STORY AT ALL for a plain `loss` / `val_loss` log, a YOLO loss log, an
 *     XGBoost log, a ROUGE log and a run that went to NaN — six of nine shapes.
 *     Unrecognised metrics defaulted to "classification", which then waited
 *     for a val_accuracy that was never logged.
 *   * "Patterns are starting to click" for a validation accuracy FALLING from
 *     0.79 to 0.60.
 *   * A plateau warning on a steadily FALLING loss, and "Grade improved to F".
 *   * XGBoost graded on its TRAINING loss: the universal parser collapsed
 *     `train-logloss` and `valid-logloss` into one key and kept the first.
 *
 * These drive the real StandaloneEngine end to end. Its run id — and so its
 * narrative variant — is random, so assertions hold for every variant.
 */
import * as assert from "assert";

import { StandaloneEngine } from "../../webview/StandaloneEngine";
import { BoostingParser } from "../../parsers/boosting";
import { makeContext } from "../../parsers/base";
import { _VARIANTS } from "../../story/narrator";
import { SPECIAL_TEMPLATES } from "../../story/narratives.generated";
import type { StoryFrameMsg } from "../../webview/messages";

interface Run {
  frames: StoryFrameMsg[];
  engine: StandaloneEngine;
  last: StoryFrameMsg;
  text: string;
}

function drive(lines: string[], opts: { flush?: boolean; settleAfter?: number } = {}): Run {
  const engine = new StandaloneEngine();
  const frames: StoryFrameMsg[] = [];
  lines.forEach((line, i) => {
    frames.push(...engine.feed(line + "\n"));
    // What the panel does when a live terminal goes quiet between epochs.
    if (opts.settleAfter === i + 1) frames.push(...engine.settle());
  });
  if (opts.flush !== false) frames.push(...engine.flush());
  assert.ok(frames.length > 0, `no story at all for:\n${lines.slice(0, 3).join("\n")}`);
  return {
    frames,
    engine,
    last: frames[frames.length - 1],
    text: frames.map((f) => f.narrative).join(" \n "),
  };
}

const range = (n: number, f: (e: number) => string): string[] =>
  Array.from({ length: n }, (_, i) => f(i + 1));

const kerasLoss = (vals: number[]): string[] =>
  vals.map((v, i) => `Epoch ${i + 1}/${vals.length} - loss: ${(v * 0.9).toFixed(4)} - val_loss: ${v.toFixed(4)}`);

const GRADE_ORDER = ["F", "D", "C-", "C", "C+", "B-", "B", "B+", "A-", "A", "A+"];
const rank = (g: string): number => GRADE_ORDER.indexOf(g);

suite("Standalone engine — every common log shape tells a story", () => {
  test("a plain loss / val_loss log", () => {
    const r = drive(kerasLoss([0.9, 0.7, 0.55, 0.45, 0.38, 0.33, 0.3, 0.28]));
    assert.strictEqual(r.engine.primaryMetricKey(), "val_loss");
    assert.ok(rank(r.last.grade) >= rank("B"), `a falling loss graded ${r.last.grade}`);
  });

  test("a YOLO log of box_loss / cls_loss, before mAP exists", () => {
    const r = drive(range(10, (e) =>
      `Epoch ${e}/10 box_loss=${(1.8 * 0.87 ** e).toFixed(4)} cls_loss=${(1.2 * 0.85 ** e).toFixed(4)}`));
    assert.strictEqual(r.last.taskType, "detection");
    assert.ok(!/\bmAP\b/.test(r.text), `a loss was narrated as mAP: ${r.last.narrative}`);
  });

  test("an unnamed-but-real metric is narrated by its real name", () => {
    const r = drive(range(8, (e) => `step ${e} score=${(0.5 + 0.04 * e).toFixed(4)}`));
    assert.ok(r.text.includes("score"), r.last.narrative);
  });
});

suite("Standalone engine — boosting logs", () => {
  const xgb = Array.from({ length: 12 }, (_, k) => {
    const i = k * 5;
    return `[${i}]\ttrain-logloss:${(0.68 * 0.94 ** (i / 5)).toFixed(5)}\tvalid-logloss:${(0.7 * 0.95 ** (i / 5) + 0.02).toFixed(5)}`;
  });

  test("XGBoost is graded on VALIDATION log loss, not training", () => {
    const r = drive(xgb);
    assert.strictEqual(r.engine.primaryMetricKey(), "val_log_loss");
    // The last row's validation value, not its training value (0.34428).
    assert.strictEqual(r.last.primaryMetricValue, 0.41816);
  });

  test("a log loss is never narrated as accuracy", () => {
    const r = drive(xgb);
    assert.ok(!/accuracy|\d%/i.test(r.text), `log loss told as accuracy: ${r.last.narrative}`);
  });

  test("the boosting round is the x-axis, so a finished run is not 'just beginning'", () => {
    const r = drive(xgb);
    assert.strictEqual(r.last.epoch, 55);
    assert.ok(!/first examples|has begun/i.test(r.last.narrative), r.last.narrative);
  });

  test("positional eval sets resolve to train then validation", () => {
    const p = new BoostingParser();
    const got = p.parseLine("[3]\tvalidation_0-logloss:0.40000\tvalidation_1-logloss:0.50000", makeContext());
    const byKey = Object.fromEntries(got.map((m) => [m.key, m.value]));
    assert.deepStrictEqual(byKey, { train_logloss: 0.4, val_logloss: 0.5 });
  });

  test("LightGBM's l2 is an error: a falling l2 grades well", () => {
    const r = drive(Array.from({ length: 12 }, (_, k) => `[${k + 1}]\tvalid_0's l2: ${(30000 * 0.85 ** k).toFixed(1)}`));
    assert.ok(rank(r.last.grade) >= rank("B"), `falling l2 graded ${r.last.grade}`);
  });

  test("CatBoost's derived `best` column is not a metric, and no row is read twice", () => {
    const r = drive(Array.from({ length: 12 }, (_, k) =>
      `${k}:\tlearn: ${(0.68 * 0.93 ** k).toFixed(7)}\ttest: ${(0.69 * 0.95 ** k).toFixed(7)}\tbest: ${(0.69 * 0.95 ** k).toFixed(7)} (${k})`));
    const keys = new Set(r.engine.metrics().map((m) => m.canonical_key));
    assert.deepStrictEqual([...keys].sort(), ["train_loss", "val_loss"]);
  });

  test("a CatBoost metric whose best follows the maximum is a score, not a loss", () => {
    // Real CatBoost output with eval_metric="AUC": nothing names the metric.
    // Read as a loss, an AUC climbing to 0.99 was told "past its best".
    const r = drive([
      "0:\ttest: 0.9790356\tbest: 0.9790356 (0)\ttotal: 137ms\tremaining: 8.11s",
      "1:\ttest: 0.9854298\tbest: 0.9854298 (1)\ttotal: 139ms\tremaining: 4.02s",
      "2:\ttest: 0.9842767\tbest: 0.9854298 (1)\ttotal: 140ms\tremaining: 2.66s",
      "3:\ttest: 0.9864780\tbest: 0.9864780 (3)\ttotal: 141ms\tremaining: 1.97s",
    ]);
    const keys = new Set(r.engine.metrics().map((m) => m.canonical_key));
    assert.deepStrictEqual([...keys], ["val_score"], "the timing tail or a loss name leaked in");
    assert.deepStrictEqual(r.engine.metrics().map((m) => m.epoch), [0, 1, 2, 3]);
    assert.ok(!/past its best/i.test(r.text), r.last.narrative);
  });

  test("CatBoost rows that never say their direction are told at the end, claiming none", () => {
    const p = new BoostingParser();
    const ctx = makeContext();
    for (let k = 0; k < 3; k++) {
      assert.deepStrictEqual(p.parseLine(`${k}:\ttest: 1.0000000\tbest: 1.0000000 (0)`, ctx), []);
      assert.ok(ctx.lineClaimed, "a held row was offered to the fallback parsers");
      ctx.lineClaimed = false;
    }
    assert.deepStrictEqual(p.flush(ctx).map((m) => [m.key, m.epoch]), [
      ["val_metric", 0], ["val_metric", 1], ["val_metric", 2],
    ]);
  });

  test("a live CatBoost run is never held for good", () => {
    const p = new BoostingParser();
    const ctx = makeContext();
    const out = Array.from({ length: 10 }, (_, k) => p.parseLine(`${k}:\ttest: 0.5\tbest: 0.5 (0)`, ctx)).flat();
    assert.deepStrictEqual(out.map((m) => m.epoch), Array.from({ length: 10 }, (_, k) => k));
    assert.deepStrictEqual(p.flush(ctx), []);
  });

  test("CatBoost's closing summary is claimed, not read", () => {
    for (const line of ["bestTest = 0.9926624738", "bestIteration = 50"]) {
      const ctx = makeContext();
      assert.deepStrictEqual(new BoostingParser().parseLine(line, ctx), []);
      assert.ok(ctx.lineClaimed, line);
    }
  });
});

suite("Standalone engine — metric direction and prose", () => {
  test("a rising ROUGE is not graded as a decline, nor called perplexity", () => {
    const r = drive(range(10, (e) =>
      `Epoch ${e}/10 train_loss=${(4.2 * 0.88 ** e).toFixed(4)} rouge=${(0.2 + 0.03 * e).toFixed(4)}`));
    assert.notStrictEqual(r.last.grade, "F");
    assert.ok(!/perplexity|below its best|past its best|slipped/i.test(r.text), r.last.narrative);
  });

  test("Dice is not narrated as IoU", () => {
    const r = drive(range(10, (e) =>
      `Epoch ${e}/10 loss=${(1.5 * 0.86 ** e).toFixed(4)} val_Dice=${Math.min(0.93, 0.35 + 0.06 * e).toFixed(4)}`));
    assert.ok(!/\bIoU\b/.test(r.text), r.last.narrative);
  });

  test("a rising R² is never described as an error dropping", () => {
    const r = drive(range(10, (e) =>
      `Epoch ${e}/10 train_loss=${(2 * 0.8 ** e).toFixed(4)} val_r2=${(0.3 + 0.06 * e).toFixed(4)}`));
    assert.ok(!/\berror\b/i.test(r.text), r.last.narrative);
  });

  test("FID: an improving and a worsening run do not share a grade", () => {
    const run = (vals: number[]): Run =>
      drive(vals.map((v, i) => `Epoch ${i + 1}/${vals.length} g_loss=1.0 fid=${v}`));
    const up = run([120, 90, 70, 55, 45, 38, 33, 30]);
    const down = run([30, 33, 38, 45, 55, 70, 90, 120]);
    assert.ok(rank(up.last.grade) > rank(down.last.grade),
      `improving FID ${up.last.grade}, worsening FID ${down.last.grade}`);
  });
});

suite("Standalone engine — runs that are not progressing", () => {
  test("a FALLING validation accuracy is reported as past its peak, not progress", () => {
    const r = drive(range(25, (e) =>
      `Epoch ${e}/25 - loss: ${Math.max(0.05, 2.0 * 0.86 ** e).toFixed(4)} - val_accuracy: ${Math.max(0.55, 0.8 - 0.008 * e).toFixed(4)}`));
    assert.ok(!/starting to click|diligent|progress/i.test(r.last.narrative), r.last.narrative);
    assert.ok(/peak|best|slipped/i.test(r.last.narrative), r.last.narrative);
  });

  // Python: tests/integration/test_past_best.py. One reading more than 1% off
  // the best was told "slipped … use early stopping": a plateau's wobble.
  test("past its best only after three readings in a row off it", () => {
    const told = (accs: number[]): string[] => {
      const engine = new StandaloneEngine();
      const lines = accs.map((a, i) => `Epoch ${i + 1}/${accs.length} - loss: 0.5000 - val_accuracy: ${a.toFixed(4)}\n`);
      const frames = [...engine.feed(lines.join("")), ...engine.flush()];
      return frames.map((f) => f.narrative);
    };
    const past = (s: string): boolean => /slipped|Past its best|below its best/.test(s);
    const off = (s: string): boolean => s.includes("off the best");

    const dip = told([0.6, 0.7, 0.8, 0.78, 0.81]);
    assert.ok(off(dip[3]) && !past(dip[3]) && !dip[3].includes("early stopping"), dip[3]);
    assert.ok(!off(dip[4]) && !past(dip[4]), dip[4]);

    const slip = told([0.6, 0.7, 0.8, 0.78, 0.77, 0.76, 0.75]);
    assert.deepStrictEqual(slip.slice(3).map(off), [true, true, false, false]);
    assert.deepStrictEqual(slip.slice(3).map(past), [false, false, true, true]);
    assert.ok(slip[6].includes("early stopping") && slip[6].includes("0.8000"), slip[6]);

    const reset = told([0.6, 0.8, 0.78, 0.77, 0.82, 0.8, 0.79]);
    assert.ok(!reset.some(past), reset.join("\n"));
    assert.deepStrictEqual(reset.map(off), [false, false, true, true, false, true, true]);
  });

  test("a flat run is reported as stalled, with advice", () => {
    const r = drive(range(8, (e) =>
      `Epoch ${e}/8 train_loss=2.3010 val_accuracy=${(0.101 + 0.0005 * e).toFixed(4)}`));
    assert.ok(/barely moved|essentially where it started|no meaningful progress/i.test(r.last.narrative),
      r.last.narrative);
  });

  test("no past-peak or stalled variant makes a false claim", () => {
    // Wording checks read the English; the placeholder checks below cover every locale.
    for (const v of SPECIAL_TEMPLATES.en.pastPeak) {
      assert.ok(!/below the best/i.test(v), `"below" is false for a loss: ${v}`);
      assert.ok(!/overfitting/i.test(v), `past-peak cannot know the cause: ${v}`);
    }
    // Stalled advice is a fixed next step after every variant: nextStep.test.ts.
  });
});

suite("Standalone engine — divergence", () => {
  const nanLog = [
    "Epoch 1/6 - loss: 0.9000 - val_loss: 0.9500",
    "Epoch 2/6 - loss: 0.7000 - val_loss: 0.7600",
    "Epoch 3/6 - loss: 0.5000 - val_loss: 0.5900",
    "Epoch 4/6 - loss: nan - val_loss: nan",
    "Epoch 5/6 - loss: nan - val_loss: nan",
  ];

  test("a loss that becomes NaN ends the story as F, with a warning", () => {
    const r = drive(nanLog);
    assert.strictEqual(r.last.grade, "F");
    assert.ok(r.engine.warnings().some((w) => w.kind === "divergence"));
    assert.ok(r.last.narrative.includes("0.5900"), `no real last value: ${r.last.narrative}`);
  });

  test("it is reported WITHOUT an end of stream — a live run never ends", () => {
    // Three real epochs, then the quiet between epochs (where the panel settles
    // on a parser), then NaN — and never flush(): a live run has no end.
    const r = drive(nanLog, { flush: false, settleAfter: 3 });
    assert.strictEqual(r.last.grade, "F", "divergence waited for flush()");
    assert.strictEqual(r.frames.filter((f) => f.grade === "F").length, 1, "reported once");
  });

  test("no frame is dated past the last real reading", () => {
    const r = drive(nanLog);
    const epochs = r.frames.map((f) => f.epoch).filter((e): e is number => e !== null);
    assert.ok(Math.max(...epochs) <= 3, `invented a reading after epoch 3: ${JSON.stringify(epochs)}`);
  });

  test("every divergence variant quotes the last real value", () => {
    for (const v of _VARIANTS.DIVERGED) assert.ok(v.includes("{value}"), v);
  });

  test("prose containing inf / nan is not mistaken for divergence", () => {
    const r = drive([
      "Namespace(lr=0.001, infer=True, nan_policy='omit')",
      "Loaded 512 inference batches; info: starting run",
      ...kerasLoss([0.9, 0.7, 0.55, 0.45, 0.38]),
    ]);
    assert.notStrictEqual(r.last.grade, "F");
    assert.ok(!r.engine.warnings().some((w) => w.kind === "divergence"));
  });

  test("a gradually exploding loss is warned about", () => {
    const r = drive(range(8, (e) => {
      const v = 1.2 * 2.6 ** e;
      return `Epoch ${e}/8 - loss: ${v.toFixed(4)} - val_loss: ${(v * 1.15).toFixed(4)}`;
    }));
    assert.ok(r.engine.warnings().some((w) => w.kind === "divergence"));
  });
});

suite("Standalone engine — warnings and milestones do not lie", () => {
  test("a steadily FALLING loss is not a plateau", () => {
    const r = drive(kerasLoss([0.9, 0.7, 0.55, 0.45, 0.38, 0.33, 0.3, 0.28, 0.26, 0.25]));
    assert.ok(!r.engine.warnings().some((w) => w.kind === "plateau"),
      JSON.stringify(r.engine.warnings()));
  });

  test("validation loss rising while training loss falls is overfitting", () => {
    const r = drive(range(10, (e) =>
      `Epoch ${e}/10 - loss: ${(2 * 0.8 ** e).toFixed(4)} - val_loss: ${(0.5 + 0.1 * e).toFixed(4)}`));
    assert.ok(r.engine.warnings().some((w) => w.kind === "overfit"));
  });

  // Python's tests/unit/test_milestone_truthfulness.py, through this engine.
  test("a loss crosses no percentage", () => {
    const r = drive(kerasLoss([1.2, 0.9, 0.7, 0.55, 0.5, 0.48]));
    r.engine.finish();
    const crossed = r.engine.milestones().filter((m) => m.kind.startsWith("first_above"));
    assert.deepStrictEqual(crossed, [], `${r.last.primaryMetric} announced thresholds`);
  });

  test("an accuracy logged as a percentage crosses each threshold at the epoch it did", () => {
    // Stored as a fraction, as Python's normalizer stores it (30.0 is 0.30),
    // so 55.0 is not "above 90%" and 91.0 is. Python's own test of this
    // drives its story engine past the normalizer, with the 0-100 values;
    // its whole pipeline crosses these thresholds at these epochs.
    const r = drive([30, 55, 70, 80, 86, 91].map((a, i) =>
      `Epoch ${i + 1}/6 - loss: ${(1.2 - i * 0.1).toFixed(4)} - val_accuracy: ${a.toFixed(1)}`));
    assert.strictEqual(r.last.primaryMetric, "val_accuracy");
    const crossed = Object.fromEntries(r.engine.milestones()
      .filter((m) => m.kind.startsWith("first_above")).map((m) => [m.kind, m.epoch]));
    assert.deepStrictEqual(crossed, {
      first_above_25: 1, first_above_50: 2, first_above_75: 4, first_above_90: 6,
    });
  });

  test("an accuracy crosses each threshold at the epoch it did", () => {
    const r = drive([0.3, 0.55, 0.7, 0.8, 0.86, 0.91].map((a, i) =>
      `Epoch ${i + 1}/6 - loss: ${(1.2 - i * 0.1).toFixed(4)} - val_accuracy: ${a.toFixed(4)}`));
    const crossed = Object.fromEntries(r.engine.milestones()
      .filter((m) => m.kind.startsWith("first_above")).map((m) => [m.kind, m.epoch]));
    assert.deepStrictEqual(crossed, {
      first_above_25: 1, first_above_50: 2, first_above_75: 4, first_above_90: 6,
    });
  });

  test("the biggest jump is the largest improvement, at the epoch it happened", () => {
    // The largest MOVE is the 0.50 -> 1.40 blow-up at epoch 4; the largest
    // improvement is 1.20 -> 0.80 at epoch 2.
    const r = drive(kerasLoss([1.2, 0.8, 0.5, 1.4, 1.3, 1.25]));
    assert.strictEqual(r.last.primaryMetric, "val_loss");
    r.engine.finish();
    const jumps = r.engine.milestones().filter((m) => m.kind === "biggest_jump");
    assert.strictEqual(jumps.length, 1, JSON.stringify(r.engine.milestones()));
    assert.ok(Math.abs((jumps[0].value ?? 0) - 0.4) < 1e-9, String(jumps[0].value));
    assert.strictEqual(jumps[0].epoch, 2);
  });

  test("a run that never improved claims no biggest improvement", () => {
    const r = drive(kerasLoss([0.5, 0.6, 0.75, 0.9, 1.1, 1.3]));
    r.engine.finish();
    const kinds = r.engine.milestones().map((m) => m.kind);
    assert.ok(!kinds.includes("biggest_jump"), JSON.stringify(kinds));
    assert.strictEqual(kinds.filter((k) => k === "training_complete").length, 1);
  });

  test("finishing twice ends the run once", () => {
    const r = drive(kerasLoss([1.2, 0.8, 0.5]));
    r.engine.finish();
    r.engine.finish();
    assert.strictEqual(
      r.engine.milestones().filter((m) => m.kind === "training_complete").length, 1);
  });

  test("a healthy run trips no warning at all", () => {
    const r = drive(range(15, (e) =>
      `Epoch ${e}/15 - loss: ${(2.3 * 0.8 ** e).toFixed(4)} - val_loss: ${(2.3 * 0.82 ** e + 0.05).toFixed(4)} - val_accuracy: ${Math.min(0.97, 0.35 + 0.045 * e).toFixed(4)}`));
    assert.deepStrictEqual(r.engine.warnings(), []);
  });
});

suite("Standalone engine — the grade bands a letter was measured against", () => {
  test("a classification run sends the engine's bands, not the chart's old copy", () => {
    const r = drive(range(10, (e) =>
      `Epoch ${e}/10 - loss: ${(2 * 0.8 ** e).toFixed(4)} - val_loss: ${(2 * 0.82 ** e).toFixed(4)} - val_accuracy: ${Math.min(0.96, 0.5 + 0.05 * e).toFixed(4)}`));
    assert.strictEqual(r.last.primaryMetric, "val_accuracy");
    const bands = r.last.gradeBands;
    assert.ok(bands, "a letter graded on bands sent none");
    assert.strictEqual(bands.lower_better, false);
    // The dashboard's typed copy put A+ at 0.97 and A at 0.93.
    assert.deepStrictEqual(bands.bands.slice(0, 2), [
      { grade: "A+", value: 0.95 },
      { grade: "A", value: 0.9 },
    ]);
    assert.ok(bands.bands.every((b) => Number.isFinite(b.value)));
  });

  test("a run graded on improvement sends none", () => {
    const r = drive([
      "0:\ttest: 0.9790356\tbest: 0.9790356 (0)\ttotal: 137ms\tremaining: 8.11s",
      "1:\ttest: 0.9854298\tbest: 0.9854298 (1)\ttotal: 139ms\tremaining: 4.02s",
      "2:\ttest: 0.9842767\tbest: 0.9854298 (1)\ttotal: 140ms\tremaining: 2.66s",
      "3:\ttest: 0.9864780\tbest: 0.9864780 (3)\ttotal: 141ms\tremaining: 1.97s",
    ]);
    assert.strictEqual(r.last.gradeBasis, "improvement");
    assert.strictEqual(r.last.gradeBands, null);
  });
});

suite("Standalone engine — a divergence warning stands only while it is true", () => {
  const run = (losses: number[]): ReturnType<typeof drive> => drive(losses.map((v, k) =>
    `Epoch ${k + 1}/${losses.length} - loss: ${v.toFixed(4)} - val_loss: ${(0.9 - k * 0.01).toFixed(4)}`));
  const kinds = (r: ReturnType<typeof drive>): string[] =>
    r.engine.warnings().map((w) => w.kind).filter((k) => k.startsWith("divergence"));

  test("a climb states its numbers and is withdrawn by a new best", () => {
    const r = run([2, 1, 0.5, 0.1, 0.3, 0.6, 1.2, 0.5, 0.2, 0.09]);
    assert.deepStrictEqual(kinds(r), ["divergence", "divergence_cleared"]);
    const said = r.engine.warnings()[0].message;
    assert.ok(said.includes("1.2") && said.includes("0.1"), said);
    assert.ok(!said.includes("where it started"), said);
  });

  test("a spike quotes both readings and is withdrawn by a new best", () => {
    const r = run([2, 1, 0.5, 0.05, 0.6, 0.04]);
    assert.deepStrictEqual(kinds(r), ["divergence", "divergence_cleared"]);
    const said = r.engine.warnings()[0].message;
    assert.ok(said.includes("0.05") && said.includes("0.6"), said);
  });

  test("it fires again if the run diverges later", () => {
    const r = run([2, 0.05, 0.6, 0.04, 0.5]);
    assert.deepStrictEqual(kinds(r), ["divergence", "divergence_cleared", "divergence"]);
  });

  test("a loss that never comes back keeps its warning", () => {
    assert.deepStrictEqual(kinds(run([0.5, 500, 400, 300])), ["divergence"]);
  });

  test("a falling negative loss is not a spike", () => {
    assert.deepStrictEqual(kinds(run([-5, -6, -7, -8])), []);
  });

  test("a NaN is not withdrawn by a later reading", () => {
    const r = drive([
      "Epoch 1/5 - loss: 2.0000 - val_loss: 0.9000",
      "Epoch 2/5 - loss: 0.0500 - val_loss: 0.8000",
      "Epoch 3/5 - loss: 0.6000 - val_loss: 0.7000",
      "Epoch 4/5 - loss: nan - val_loss: nan",
      "Epoch 5/5 - loss: 0.0100 - val_loss: 0.6000",
    ]);
    assert.ok(!kinds(r).includes("divergence_cleared"), JSON.stringify(r.engine.warnings()));
  });
});

suite("Standalone engine — the plateau warning says only what it measured", () => {
  test("a metric flat since its first reading is not told to restart progress", () => {
    // A CatBoost eval metric at AUC 1.0 every round: no progress, and no
    // direction to make movement progress.
    const r = drive(Array.from({ length: 12 }, (_, k) =>
      `${k}:\ttest: 1.0000000\tbest: 1.0000000 (0)\ttotal: ${100 + k}ms\tremaining: 1s`));
    const plateau = r.engine.warnings().filter((w) => w.kind === "plateau");
    assert.strictEqual(plateau.length, 1, JSON.stringify(r.engine.warnings()));
    assert.ok(!/progress|learning rate/i.test(plateau[0].message), plateau[0].message);
  });

  test("a run that improved and then flattened keeps the advice", () => {
    const values = [0.4, 0.55, 0.7, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8];
    const r = drive(values.map((v, i) =>
      `Epoch ${i + 1}/9 - loss: ${(1 - v).toFixed(4)} - val_loss: ${(1.05 - v).toFixed(4)} - val_accuracy: ${v.toFixed(4)}`));
    const plateau = r.engine.warnings().filter((w) => w.kind === "plateau");
    assert.strictEqual(plateau.length, 1, JSON.stringify(r.engine.warnings()));
    assert.ok(/learning rate/i.test(plateau[0].message), plateau[0].message);
  });
});
