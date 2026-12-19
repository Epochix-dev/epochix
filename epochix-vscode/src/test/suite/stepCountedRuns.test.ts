/**
 * Runs that count steps, through the extension's own engine.
 *
 * Python: tests/integration/test_step_counted_runs.py. The four recordings
 * are held to corpus_truth.json by corpusParity.test.ts; this pins what that
 * cannot — which reading sits at which step, and that a bar still being drawn
 * is read as it arrives.
 *
 * A LoRA trainer draws ONE tqdm bar for the whole run and ends no line until
 * the training does. An engine that reads complete lines shows such a run
 * nothing for hours (AGENTS.md: streaming has no end).
 */
import * as assert from "assert";
import * as fs from "fs";
import * as path from "path";

import * as vscode from "vscode";

import { stepBarRedraws } from "../../parsers/stepBar";
import { COUNTER_FORMS, LOCALES, type Counter } from "../../story/narratives.generated";
import { TerminalFeed } from "../../terminal/TerminalFeed";
import { isTraining, stripAnsi } from "../../terminal/TrainingDetector";
import { StandaloneEngine } from "../../webview/StandaloneEngine";
import type { StoryFrameMsg } from "../../webview/messages";

function fixture(name: string): string {
  const ext = vscode.extensions.getExtension("epochix.epochix");
  assert.ok(ext, "extension epochix.epochix not found");
  const file = path.resolve(ext.extensionPath, "..", "tests", "fixtures", "logs", name);
  const text = fs.readFileSync(file, "utf-8");
  assert.ok(text.length > 2000, `${name} is empty`);
  return text;
}

function told(text: string): { engine: StandaloneEngine; frames: StoryFrameMsg[] } {
  const engine = new StandaloneEngine();
  const frames = [...engine.feed(text), ...engine.flush()];
  return { engine, frames };
}

const range = (from: number, to: number, by = 1): number[] =>
  Array.from({ length: Math.floor((to - from) / by) + 1 }, (_, i) => from + i * by);

const escaped = (s: string): string => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

// The word for an epoch in each language the story is told in. Farsi's is not
// the plural of "دور" (round), "دورها", which begins with the same letters.
const EPOCH_WORD: Record<string, RegExp> = { en: /epoch/i, fr: /[ée]poque/i, fa: /دوره(?!ا)/ };

suite("A run without epochs is told by its own counter", () => {
  // "Epoch 2000: validation loss 1.8857" was told of nanoGPT's step 2000,
  // "Epoch 59" of CatBoost's round 59, and "at epoch 120" of a LoRA's step 120.
  const runs: Array<[string, Counter, number]> = [
    ["nanogpt_real.log", "step", 2000],
    ["catboost_real_classifier.log", "round", 59],
    ["diffusers_lora_real.log", "step", 120],
  ];
  for (const [name, kind, last] of runs) {
    for (const locale of LOCALES) {
      test(`${name} in ${locale}`, () => {
        const text = fixture(name);
        const forms = Object.values(COUNTER_FORMS[locale][kind]);
        // Which sentence a run draws depends on its id, which is new each
        // time: every reading must name its counter in one of the forms the
        // language has for it, whichever sentence it drew.
        for (let i = 0; i < 3; i++) {
          const engine = new StandaloneEngine(undefined, locale);
          const frames = [...engine.feed(text), ...engine.flush()];
          assert.ok(frames.length >= 9, `${frames.length} frames`);
          const final = frames[frames.length - 1];
          assert.deepStrictEqual([final.epoch, final.counter], [last, kind]);
          assert.deepStrictEqual([...new Set(frames.map((f) => f.counter))], [kind]);
          for (const f of frames) {
            assert.ok(
              forms.some((form) => new RegExp(`${escaped(form)} \\d`).test(f.narrative)),
              f.narrative,
            );
          }
          assert.ok(forms.some((form) => final.narrative.includes(`${form} ${last}`)), final.narrative);
          const told = [
            ...frames.map((f) => f.narrative),
            ...engine.warnings().map((w) => w.message),
            ...engine.milestones().map((m) => m.message),
          ];
          // None of these runs has an epoch, in any sentence of its story.
          assert.deepStrictEqual(told.filter((t) => EPOCH_WORD[locale].test(t)), []);
        }
      });
    }
  }

  test("a run that prints epochs is still told by them", () => {
    const engine = new StandaloneEngine();
    const frames = [...engine.feed(fixture("pytorch_imagenet_real.log")), ...engine.flush()];
    assert.deepStrictEqual([...new Set(frames.map((f) => f.counter))], ["epoch"]);
    assert.ok(/epoch \d/i.test(frames[frames.length - 1].narrative));
  });
});

suite("Runs that count steps", () => {
  test("nanoGPT is told by its validation loss, step by step", () => {
    const { engine, frames } = told(fixture("nanogpt_real.log"));
    assert.deepStrictEqual([...new Set(frames.map((f) => f.primaryMetric))], ["val_loss"]);
    assert.deepStrictEqual(frames.map((f) => f.epoch), range(0, 2000, 250));
    assert.deepStrictEqual(frames.slice(0, 2).map((f) => f.primaryMetricValue), [4.1649, 2.4447]);
    const metrics = engine.metrics();
    assert.strictEqual(metrics.filter((m) => m.canonical_key === "val_loss").length, 9);
    // Nine estimates on the `step` lines and the loss of every tenth iteration.
    assert.strictEqual(metrics.filter((m) => m.canonical_key === "train_loss").length, 9 + 201);
    // The config file nanoGPT echoes first is not a metric.
    assert.deepStrictEqual([...new Set(metrics.map((m) => m.canonical_key))].sort(), ["train_loss", "val_loss"]);
  });

  test("the ImageNet example is told by its validation accuracy", () => {
    const { engine, frames } = told(fixture("pytorch_imagenet_real.log"));
    const results = frames.filter((f) => f.primaryMetric === "val_accuracy");
    assert.deepStrictEqual(results.map((f) => f.epoch), range(1, 8));
    assert.strictEqual(results[results.length - 1].primaryMetricValue, 0.89);
    // Before the first validation the run has printed a loss and nothing else.
    const before = frames.filter((f) => f.primaryMetric !== "val_accuracy");
    assert.deepStrictEqual([...new Set(before.map((f) => f.primaryMetric))], ["train_loss"]);
    assert.ok(before.every((f) => f.epoch !== null && f.epoch < 1));
    // `Acc@1 10.333` is 10.333%, a fraction here.
    const accuracies = engine.metrics().filter((m) => m.canonical_key.endsWith("accuracy"));
    assert.strictEqual(accuracies.length, 24);
    assert.ok(accuracies.every((m) => m.value >= 0 && m.value <= 1));
  });

  test("timm is told by its validation accuracy, epoch by epoch", () => {
    const { engine, frames } = told(fixture("timm_real.log"));
    const results = frames.filter((f) => f.primaryMetric === "val_accuracy");
    assert.deepStrictEqual(results.map((f) => f.epoch), range(1, 4));
    assert.deepStrictEqual(
      results.map((f) => Math.round(f.primaryMetricValue * 1e6) / 1e6),
      [0.1, 0.336667, 0.703333, 0.733333],
    );
    assert.ok(frames.every((f) => !f.narrative.includes("epoch ?")));
    // `loss: 1.8044` on the result line is the validation loss.
    const losses = engine.metrics().filter((m) => m.canonical_key === "val_loss");
    assert.deepStrictEqual(losses.map((m) => [m.epoch, m.value]), [
      [1, 3.0771], [2, 1.8044], [3, 1.0758], [4, 0.9261],
    ]);
  });

  test("MLX-LM's table and Detectron2's row each open the dashboard", () => {
    // One line at a time: a terminal's tail may hold no header, and none of
    // the configuration Detectron2 prints first.
    const line = (name: string, has: string) => {
      const found = fixture(name).split("\n").find((l) => stripAnsi(l).includes(has));
      assert.ok(found, `${name} has no line with ${has}`);
      return found;
    };
    for (const text of [
      line("mlx_lm_real.log", "tok/s"),
      line("mlx_lm_real.log", "▼"),
      line("detectron2_real.log", "iter: 19 "),
    ]) {
      assert.strictEqual(isTraining(text), true, text);
    }
  });

  test("timm's training row opens the dashboard", () => {
    const row = "Train: 0 [  10/31 ( 35%)]  Loss: 2.52 (2.55)  Time: 0.052s,  615.58/s  (2.209s,   14.49/s)  LR: 5.000e-02";
    assert.ok(isTraining(row));
    assert.ok(!isTraining("Train: 0 [  10/31 ( 35%)]  Time: 0.052s"));
  });

  test("an accuracy printed as a percentage is stored as a fraction, as Python stores it", () => {
    // Read by the universal parser, as a log is before its own parser is
    // chosen: `top1: 10.0000` is 10%, not 10 (graded A+ when it was).
    const { engine, frames } = told(
      ["Epoch 1/2 - loss: 1.2 - val_accuracy: 10.0", "Epoch 2/2 - loss: 0.9 - val_accuracy: 33.5"].join("\n") + "\n",
    );
    assert.deepStrictEqual(
      engine.metrics().filter((m) => m.canonical_key === "val_accuracy").map((m) => m.value),
      [0.1, 0.335],
    );
    assert.ok(frames.every((f) => f.grade !== "A+"), frames.map((f) => f.grade).join(" "));
  });

  test("a LoRA run is told step by step from the redraws of its one bar", () => {
    const text = fixture("diffusers_lora_real.log");
    // Read in their final state, as every other line is, five readings.
    assert.strictEqual(text.split("\n").filter((l) => l.includes("Steps:")).length, 5);
    const { engine, frames } = told(text);
    assert.deepStrictEqual(frames.map((f) => f.epoch), range(1, 120));
    assert.deepStrictEqual(frames.slice(0, 3).map((f) => f.primaryMetricValue), [0.00856, 0.0162, 0.025]);
    assert.strictEqual(frames[frames.length - 1].primaryMetricValue, 0.00357);
    assert.strictEqual(frames[frames.length - 1].progress, 1);
    assert.strictEqual(engine.metrics().filter((m) => m.canonical_key === "lr").length, 120);
  });

  // Python: tests/integration/test_unsteady_readings.py. The loss on the bar
  // is one batch's, and moves tenfold between neighbours with nothing wrong:
  // it was told "past its best … use early stopping" from its second step,
  // graded F to A+ and back, and warned of divergence four times.
  test("a loss printed per batch is not graded, told to stop early, or called diverging", () => {
    const { engine, frames } = told(fixture("diffusers_lora_real.log"));
    const judged = frames.slice(5); // from the sixth reading on
    assert.strictEqual(judged.length, 115);
    assert.deepStrictEqual(
      [...new Set(judged.map((f) => `${f.grade} ${f.gradeBasis} ${f.gradeNote}`))],
      ["I null unsteady"],
    );
    for (const f of judged) {
      assert.ok(!/early stopping|ast its best|since the previous reading/.test(f.narrative), f.narrative);
      assert.ok(f.narrative.includes(f.primaryMetricValue.toFixed(4)), f.narrative);
    }
    const last = frames[frames.length - 1].narrative;
    for (const phrase of ["changed direction 34 times", "the last 50", "differ by 66%", "Next step:"]) {
      assert.ok(last.includes(phrase), last);
    }
    assert.deepStrictEqual(engine.warnings(), []);
    assert.deepStrictEqual(
      judged.map((f) => f.phase),
      [...Array<string>(6).fill("awakening"), ...Array<string>(109).fill("learning")],
    );
    // The readings are untouched: charted as logged.
    assert.strictEqual(frames[frames.length - 1].primaryMetricValue, 0.00357);
  });

  test("the unsteady story is told in the run's language", () => {
    const text = fixture("diffusers_lora_real.log");
    const wants: Record<string, string[]> = {
      fr: ["changé de sens 34 fois", "50 dernières", "de 66%", "Étape suivante"],
      fa: ["34 بار تغییر جهت", "50 خوانش اخیر", "66%", "گام بعدی"],
    };
    for (const [locale, phrases] of Object.entries(wants)) {
      const engine = new StandaloneEngine(undefined, locale);
      const frames = [...engine.feed(text), ...engine.flush()];
      const last = frames[frames.length - 1].narrative;
      for (const phrase of phrases) assert.ok(last.includes(phrase), `${locale}: ${last}`);
    }
  });

  test("the other step-counted runs are graded as before", () => {
    for (const [name, grade, basis] of [
      ["nanogpt_real.log", "A-", "improvement"],
      ["pytorch_imagenet_real.log", "A-", "thresholds"],
    ]) {
      const { frames } = told(fixture(name));
      const last = frames[frames.length - 1];
      assert.deepStrictEqual([last.grade, last.gradeBasis], [grade, basis], name);
      assert.ok(frames.every((f) => f.gradeNote !== "unsteady"), name);
    }
  });

  test("a bar still being drawn is read as it arrives", () => {
    const engine = new StandaloneEngine();
    const bar = (n: number, post: string): string =>
      `\rSteps: ${String(n).padStart(3)}%|##        | ${n}/100 [00:26<00:43,  1.85it/s${post}]`;
    // No newline is ever written: each step moves the counter, then sets the loss.
    for (let n = 1; n <= 100; n++) {
      const previous = n === 1 ? "" : `, loss=${(1 / (n - 1)).toFixed(4)}, lr=0.0001`;
      engine.feed(bar(n, previous));
      engine.feed(bar(n, `, loss=${(1 / n).toFixed(4)}, lr=0.0001`));
    }
    // The terminal goes quiet for a moment, as the panel notices (settle): the
    // parser is chosen on the redraws that have arrived, with no line ended.
    engine.settle();
    const snapshot = engine.snapshot();
    // Only the redraw still in the buffer is unread.
    assert.deepStrictEqual(snapshot.map((f) => f.epoch), range(1, 99));
    assert.strictEqual(snapshot[98].primaryMetricValue, 0.0101);
    // From then on each redraw is read as the next one arrives.
    const next = engine.feed(bar(101, ", loss=0.0100, lr=0.0001"));
    assert.deepStrictEqual(next.map((f) => [f.epoch, f.primaryMetricValue]), [[100, 0.01]]);
    assert.deepStrictEqual(engine.feed(bar(101, ", loss=0.0099, lr=0.0001")), []);
    // The end of the run brings the last one.
    const last = engine.flush();
    assert.deepStrictEqual(last.map((f) => [f.epoch, f.primaryMetricValue]), [[101, 0.0099]]);
  });

  test("a redraw split across two chunks is read once, whole", () => {
    const engine = new StandaloneEngine();
    const redraws: string[] = [];
    for (let n = 1; n <= 150; n++) {
      redraws.push(`\rSteps:   1%|          | ${n}/150 [00:26<00:43,  1.85it/s, loss=${(2 / n).toFixed(4)}, lr=0.0001]`);
    }
    const text = redraws.join("");
    // Cut in the middle of a redraw, wherever that falls.
    for (let at = 0; at < text.length; at += 37) engine.feed(text.slice(at, at + 37));
    engine.flush();
    const frames = engine.snapshot();
    assert.deepStrictEqual(frames.map((f) => f.epoch), range(1, 150));
    assert.strictEqual(frames[149].primaryMetricValue, 0.0133);
  });

  test("a kohya run in a terminal opens the dashboard and is told from its first step", () => {
    // Python: test_a_kohya_run_is_told_by_its_averaged_loss_step_by_step.
    // Nothing else kohya prints was a training signal, so the feed held the
    // whole run back and the dashboard never opened.
    const text = fixture("kohya_lora_real.log");
    const feed = new TerminalFeed();
    const engine = new StandaloneEngine();
    const frames: StoryFrameMsg[] = [];
    let opened: number | null = null;
    // Terminals do not respect line endings: chunks that cut redraws in two.
    for (let at = 0; at < text.length; at += 997) {
      const feedable = feed.push(text.slice(at, at + 997));
      if (feedable === null) continue;
      opened ??= at;
      frames.push(...engine.feed(feedable));
    }
    frames.push(...engine.flush());
    assert.ok(feed.detected, "the dashboard never opened");
    // It opens on the bar, not at the end of the run.
    assert.ok(opened !== null && opened < text.indexOf("avr_loss=") + 997, `opened at ${opened}`);
    assert.deepStrictEqual([...new Set(frames.map((f) => f.primaryMetric))], ["train_loss"]);
    const steps = frames.map((f) => f.epoch);
    assert.strictEqual(steps.length, 113);
    assert.deepStrictEqual([steps[0], steps[steps.length - 1]], [1, 120]);
    assert.deepStrictEqual(frames.slice(0, 3).map((f) => f.primaryMetricValue), [0.0304, 0.0173, 0.0146]);
    assert.strictEqual(frames[frames.length - 1].primaryMetricValue, 0.0123);
    // A running average over overlapping batches: graded A on its first
    // reading being averaged away, and told it had slipped from its luckiest
    // window, before. Python: test_a_kohya_run_is_not_given_a_letter_or_told_it_slipped.
    assert.deepStrictEqual(
      [...new Set(frames.map((f) => `${f.grade} ${f.gradeBasis} ${f.gradeNote}`))],
      ["I null running_mean"],
    );
    for (const f of frames) {
      assert.ok(!f.narrative.includes("slipped") && !f.narrative.includes("early stopping"), f.narrative);
      assert.ok(f.narrative.includes(f.primaryMetricValue.toFixed(4)), f.narrative);
    }
  });

  test("a step bar is a training signal only while it carries a value", () => {
    assert.ok(isTraining("\rsteps:  33%|███▎      | 40/120 [00:28<00:57,  1.39it/s, avr_loss=0.0112]"));
    assert.ok(isTraining("\rSteps:  32%|###2      | 39/120 [00:26<00:43,  1.85it/s, loss=0.0129, lr=0.0001]"));
    // A bar with nothing on it is any download or loop.
    assert.ok(!isTraining("\rsteps:   0%|          | 0/120 [00:00<?, ?it/s]"));
    assert.ok(!isTraining("Loading pipeline components...:  50%|█████     | 3/6 [00:00<00:00,  9.56it/s]"));
  });

  test("only a bar that counts steps is read redraw by redraw", () => {
    const epoch =
      "\rEpoch 1/12:  12%|#1  | 5/43 [00:00<00:00, loss=2.3010]\rEpoch 1/12: 100%|####| 43/43 [00:01<00:00, loss=1.2]";
    assert.strictEqual(stepBarRedraws(epoch), null);
    assert.strictEqual(stepBarRedraws("no carriage return"), null);
    const steps = "\rSteps:   1%|  | 1/120 [00:06<12:07, loss=0.5, lr=0.1]\rSteps:   2%|  | 2/120 [00:07<09:00, loss=0.4, lr=0.1]";
    assert.deepStrictEqual(stepBarRedraws(steps), [
      "Steps:   1%|  | 1/120 [00:06<12:07, loss=0.5, lr=0.1]",
      "Steps:   2%|  | 2/120 [00:07<09:00, loss=0.4, lr=0.1]",
    ]);
    // An epoch's bar, fed without its newline, stays in the buffer whole.
    const engine = new StandaloneEngine();
    assert.deepStrictEqual(engine.feed(epoch), []);
  });
});
