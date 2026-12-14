/**
 * TypeScript port of src/epochix/parsers/mmengine.py — MMEngine's logger:
 *
 *   12/14 12:39:56 - mmengine - INFO - Epoch(train) [1][10/32]  lr: 1.0000e-03  eta: 0:00:26  time: 0.1757  …  loss: 2.1723
 *   12/14 12:39:58 - mmengine - INFO - Epoch(val) [1][10/10]    accuracy: 88.3333  data_time: 0.0179  time: 0.0374
 *
 * A training row gives its loss and learning rate at `E - 1 + i/N` epochs; a
 * validation row with a metric is the pass's result, told as validation at
 * the number of epochs finished; one with only timers is claimed. `time`,
 * `data_time` and `memory` are never read, and `eta` is no number.
 *
 * An iteration-counted loop (`Iter(train) [ 60/320]`) is counted in
 * iterations; its validation result is told at the last count the log
 * stated (a `Saving checkpoint at 64 iterations` line, or the last training
 * row). A test loop's rows, `Iter(test)` and `Epoch(test)`, the finished
 * model evaluated, are claimed unread. Every other stamped line is claimed,
 * but an `Iter(…)` row of another kind, unrecorded, is left to the other
 * parsers. The rationale is in the Python file.
 */
import { claim, countBy, type Parser, type ParserContext, type RawMetric } from "./base";

const STAMP = /^\d{2}\/\d{2} \d{2}:\d{2}:\d{2} - mmengine - [A-Z]{4,8} - /;
const ROW = /^Epoch\((train|val)\) {1,4}\[(\d{1,7})\]\[\s{0,9}(\d{1,9})\/(\d{1,9})\]/;
// An iteration-counted loop's rows, and the count a checkpoint states.
const ITER = /^Iter\((train|val|test)\) {1,4}\[\s{0,9}(\d{1,9})\/(\d{1,9})\]/;
const SAVED_AT = /^Saving checkpoint at (\d{1,9}) iterations$/;
const EPOCH_TEST = /^Epoch\(test\) {1,4}\[/;
const UNRECORDED = /^Iter\(\w{1,8}\) {1,4}\[/;
const PAIR = /(?<=\s)([A-Za-z][\w/.@-]{0,63}):\s{1,8}([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d{1,4})?)(?=\s|$)/g;
const TIMERS = new Set(["time", "data_time", "memory"]);

export class MMEngineParser implements Parser {
  readonly name = "mmengine";
  readonly priority = 85;

  sniff(sampleLines: readonly string[]): number {
    const stamped = sampleLines.filter((l) => STAMP.test(l)).length;
    return stamped >= 2 ? 0.95 : 0.0;
  }

  parseLine(line: string, ctx: ParserContext): RawMetric[] {
    const stamp = STAMP.exec(line);
    if (stamp === null) return [];
    const message = line.slice(stamp[0].length);
    const it = ITER.exec(message);
    if (it !== null) return this.iterationRow(it, message, ctx);
    const saved = SAVED_AT.exec(message);
    if (saved !== null) {
      ctx.currentStep = parseInt(saved[1], 10);
      countBy(ctx, "iteration", parseInt(saved[1], 10));
      return claim(ctx);
    }
    if (EPOCH_TEST.test(message)) return claim(ctx); // the finished model evaluated, after training
    const row = ROW.exec(message);
    if (row === null) {
      if (UNRECORDED.test(message)) return [];
      return claim(ctx); // the run describing itself
    }
    const split = row[1];
    const epoch = parseInt(row[2], 10);
    const done = parseInt(row[3], 10);
    const of = parseInt(row[4], 10);
    const pairs: Array<[string, number]> = [];
    for (const m of message.slice(row[0].length).matchAll(PAIR)) {
      if (!TIMERS.has(m[1])) pairs.push([m[1], parseFloat(m[2])]);
    }
    let readings: Array<[string, number]>;
    if (split === "train") {
      if (of > 0) {
        ctx.currentEpoch = epoch - 1 + done / of;
        ctx.currentStep = (epoch - 1) * of + done;
      }
      readings = pairs;
    } else {
      if (pairs.length === 0) return claim(ctx); // a validation pass caught part-way through
      ctx.currentEpoch = epoch;
      readings = pairs.map(([key, value]) => [`val_${key}`, value]);
    }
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

  /** An iteration-counted loop's row (parsers/mmengine.py). */
  private iterationRow(it: RegExpExecArray, message: string, ctx: ParserContext): RawMetric[] {
    const split = it[1];
    if (split === "test") return claim(ctx); // the finished model evaluated, after training
    const pairs: Array<[string, number]> = [];
    for (const m of message.slice(it[0].length).matchAll(PAIR)) {
      if (!TIMERS.has(m[1])) pairs.push([m[1], parseFloat(m[2])]);
    }
    let readings: Array<[string, number]>;
    if (split === "train") {
      ctx.currentStep = parseInt(it[2], 10);
      countBy(ctx, "iteration", parseInt(it[2], 10));
      readings = pairs;
    } else {
      if (pairs.length === 0) return claim(ctx); // a validation pass caught part-way through
      readings = pairs.map(([key, value]) => [`val_${key}`, value]);
    }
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
