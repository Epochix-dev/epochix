/**
 * TypeScript port of src/epochix/parsers/detectron2.py — Detectron2's logger:
 *
 *   [12/19 22:46:20 d2.utils.events]:  eta: 0:13:44  iter: 19  total_loss: 2.039  loss_cls: 1.154  …  lr: 0.00047703
 *   [12/19 22:51:34 d2.evaluation.testing]: copypaste: AP,AP50,AP75,APs,APm,APl
 *   [12/19 22:51:34 d2.evaluation.testing]: copypaste: 0.0138,0.0359,0.0050,…
 *
 * and the same records in output/log.txt (`[12/19 22:46:20] d2.utils.events
 * INFO: `). An `iter:` row gives the losses and the learning rate, counted in
 * iterations; the timers, `max_mem` and `eta` are not read. An evaluation's
 * `copypaste` rows give its task, its names and its values, percentages told
 * as fractions, at the last iteration the log stated; `nan` is no reading.
 * Every other stamped line, the block under one that ends in ":" or "...",
 * and the COCO evaluator's unstamped summary are claimed. A diverged run's
 * `FloatingPointError: … at iteration=992!` sets the count it broke at. The rationale is in the Python file.
 */
import { claim, countBy, type Parser, type ParserContext, type RawMetric } from "./base";

const STAMP =
  /^(?:[A-Z]{4,8} )?\[\d{2}\/\d{2} \d{2}:\d{2}:\d{2}(?: ([\w.]{1,80})\]:|\] ([\w.]{1,80}) [A-Z]{4,8}:) ?/;
const OURS = /^(?:detectron2|d2|fvcore|iopath)(?:\.|$)/;
const ITER = /(?:^|\s)iter: (\d{1,9})(?=\s|$)/;
const PAIR = /(?<=\s)([A-Za-z][\w/.@-]{0,63}): ([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d{1,4})?)(?=\s|$)/g;
const COCO = /^ Average (?:Precision|Recall) {1,8}\((?:AP|AR)\) @\[/;
const COPYPASTE = "copypaste: ";
const DIVERGED = /^FloatingPointError: Loss became infinite or NaN at iteration=(\d{1,9})!/;
const TASK = /^Task: ([\w-]{1,40})$/;
const NUMBER = /^-?\d+\.\d+$/;
const TIMERS = new Set(["iter", "time", "last_time", "data_time", "last_data_time"]);
const BOX = new Map([
  ["AP", "mAP"],
  ["AP50", "mAP50"],
]);

export class Detectron2Parser implements Parser {
  readonly name = "detectron2";
  readonly priority = 85;

  sniff(sampleLines: readonly string[]): number {
    let stamped = 0;
    for (const line of sampleLines) {
      const stamp = STAMP.exec(line);
      if (stamp === null) continue;
      const logger = stamp[1] ?? stamp[2];
      if (logger === "detectron2" || logger.startsWith("d2.") || logger.startsWith("detectron2.")) {
        stamped++;
      }
    }
    return stamped >= 2 ? 0.95 : 0.0;
  }

  parseLine(line: string, ctx: ParserContext): RawMetric[] {
    const stamp = STAMP.exec(line);
    if (stamp === null) {
      // A diverged run's error names the iteration it broke at, and Detectron2
      // prints it before the row of the last iterations.
      const diverged = DIVERGED.exec(line);
      if (diverged !== null) {
        ctx.currentStep = parseInt(diverged[1], 10);
        countBy(ctx, "iteration", parseInt(diverged[1], 10));
        return claim(ctx);
      }
      // The rest of a record that opened a block: configuration, tables.
      return ctx.detectron2Block || COCO.test(line) ? claim(ctx) : [];
    }
    const message = line.slice(stamp[0].length).trimEnd();
    ctx.detectron2Block = message.endsWith(":") || message.endsWith("...");
    if (!OURS.test(stamp[1] ?? stamp[2])) return []; // somebody's own logger
    if (message.startsWith(COPYPASTE)) return this.evaluation(message.slice(COPYPASTE.length), ctx);
    const row = ITER.exec(message);
    if (row === null) return claim(ctx);
    ctx.currentStep = parseInt(row[1], 10);
    countBy(ctx, "iteration", parseInt(row[1], 10));
    const readings: Array<[string, number]> = [];
    for (const m of ` ${message}`.matchAll(PAIR)) {
      if (!TIMERS.has(m[1])) {
        readings.push([m[1] === "total_loss" ? "train_loss" : m[1], parseFloat(m[2])]);
      }
    }
    return this.told(readings, ctx);
  }

  private evaluation(row: string, ctx: ParserContext): RawMetric[] {
    const task = TASK.exec(row);
    if (task !== null) {
      ctx.detectron2Task = task[1];
      ctx.detectron2Names = null;
      return claim(ctx);
    }
    const names = ctx.detectron2Names;
    ctx.detectron2Names = null;
    if (names === null) {
      ctx.detectron2Names = row;
      return claim(ctx);
    }
    const of = ctx.detectron2Task ?? "";
    const values = row.split(",");
    const readings: Array<[string, number]> = [];
    names.split(",").forEach((key, i) => {
      const value = values[i];
      if (value === undefined || !NUMBER.test(value)) return; // nan
      const name = of === "bbox" ? BOX.get(key) : undefined;
      // The decimal point moved in the text: 88.33 is 0.8833 exactly.
      readings.push([name ?? `${of}/${key}`, parseFloat(`${value}e-2`)]);
    });
    return this.told(readings, ctx);
  }

  private told(readings: ReadonlyArray<[string, number]>, ctx: ParserContext): RawMetric[] {
    if (readings.length === 0) return claim(ctx);
    return readings.map(([key, value]) => ({
      seq: ctx.seq,
      epoch: ctx.currentEpoch,
      step: ctx.currentStep,
      key,
      value,
      parserName: this.name,
      confidence: 0.9,
    }));
  }
}
