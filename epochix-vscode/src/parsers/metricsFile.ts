/**
 * TypeScript port of src/epochix/parsers/metrics_file.py — a metrics file: a
 * header row naming the columns, then one row per reading, as Ultralytics'
 * `results.csv`:
 *
 *   epoch,time,train/box_loss,...,metrics/mAP50(B),...,lr/pg0
 *   1,0.327301,1.13497,...,0.61957,...,0
 *
 * A header names an `epoch` column and nothing that is a number, and must be
 * the file's first line. A row has as many cells as the header has names and
 * a number in the epoch's cell; each other cell is a reading under its
 * column's name, and a `step` column, where there is one, is the reading's
 * step. An empty cell is no reading, not a zero. The epoch, step and `time`
 * columns are not readings. The rationale for each choice is in the Python
 * file.
 */
import { claim, type Parser, type ParserContext, type RawMetric } from "./base";
import { NEVER_METRICS } from "./neverMetrics";

const NAME = /^[A-Za-z_][^\s,]{0,79}$/;
const MAX_COLUMNS = 400;
// Python's float() is not used there either: this pattern decides.
const NUMBER = /^[-+]?(?:\d{1,40}(?:\.\d{0,40})?|\.\d{1,40})(?:[eE][-+]?\d{1,4})?$/;
const NOT_READINGS = new Set(["epoch", "step", "time"]);

/** Python's str.split(sep, maxsplit): the remainder stays in the last part. */
function pySplit(line: string, sep: string, maxsplit: number): string[] {
  const out: string[] = [];
  let rest = line;
  while (out.length < maxsplit) {
    const at = rest.indexOf(sep);
    if (at < 0) break;
    out.push(rest.slice(0, at));
    rest = rest.slice(at + sep.length);
  }
  out.push(rest);
  return out;
}

/** The cell's number, or null; "1e999" overflows and is no reading. */
function toNumber(cell: string): number | null {
  if (!NUMBER.test(cell)) return null;
  const value = parseFloat(cell);
  return Number.isFinite(value) ? value : null;
}

/** The column names if `line` is a metrics file's header, else null. */
export function headerOf(line: string): string[] | null {
  if (!line.includes(",")) return null;
  const names = pySplit(line, ",", MAX_COLUMNS).map((cell) => cell.trim());
  if (names.length < 2 || names.length > MAX_COLUMNS) return null;
  if (!names.every((name) => NAME.test(name) && toNumber(name) === null)) return null;
  if (!names.map((name) => name.toLowerCase()).includes("epoch")) return null;
  return names;
}

function cellsOf(line: string, width: number): string[] | null {
  const cells = pySplit(line, ",", width).map((cell) => cell.trim());
  return cells.length === width ? cells : null;
}

export class MetricsFileParser implements Parser {
  readonly name = "metrics_file";
  readonly priority = 96;

  sniff(sampleLines: readonly string[]): number {
    const lines = sampleLines.filter((line) => line.trim() !== "");
    if (lines.length === 0) return 0.0;
    const names = headerOf(lines[0]);
    if (names === null) return 0.0;
    const epoch = names.map((name) => name.toLowerCase()).indexOf("epoch");
    for (const line of lines.slice(1)) {
      const cells = cellsOf(line, names.length);
      if (cells !== null && toNumber(cells[epoch]) !== null) return 0.97;
    }
    return 0.0;
  }

  parseLine(line: string, ctx: ParserContext): RawMetric[] {
    const names = ctx.metricsFileHeader;
    if (names === null) {
      const found = headerOf(line);
      if (found === null) return [];
      ctx.metricsFileHeader = found;
      return claim(ctx);
    }

    const cells = cellsOf(line, names.length);
    if (cells === null) return [];
    const lowered = names.map((name) => name.toLowerCase());
    const epoch = toNumber(cells[lowered.indexOf("epoch")]);
    if (epoch === null) return [];
    ctx.currentEpoch = epoch;
    if (lowered.includes("step")) {
      const step = toNumber(cells[lowered.indexOf("step")]);
      if (step !== null) ctx.currentStep = Math.trunc(step);
    }

    const readings: RawMetric[] = [];
    names.forEach((name, i) => {
      const low = lowered[i];
      const cell = cells[i];
      if (NOT_READINGS.has(low) || NEVER_METRICS.has(low) || cell === "") return;
      const value = toNumber(cell);
      if (value === null) return;
      readings.push({
        seq: ctx.seq,
        epoch: ctx.currentEpoch,
        step: ctx.currentStep,
        key: name,
        value,
        parserName: this.name,
        confidence: 0.95,
      });
    });
    return readings.length > 0 ? readings : claim(ctx);
  }
}
