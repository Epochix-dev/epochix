/**
 * TypeScript port of src/epochix/parsers/pytorch_lightning.py
 *
 * Two shapes of progress line.
 *
 * What Lightning itself prints (its tqdm bar; epochs count from 0, no total):
 *   Epoch 3: 100%|####| 148/148 [00:03<00:00, 38.67it/s, v_num=0, val_loss=1.660, val_acc=0.704]
 *
 * What a hand-written tqdm loop usually prints, and all this parser used to
 * accept — so a real Lightning log matched nothing, and the universal parser
 * skips progress bars by design: no metric, no frame, no story.
 *   Epoch 3/10: 100%|████| 250/250 [00:12<00:00, loss=0.432, acc=0.867]
 */
import { canonicalise } from "../story/canonical";
import { claim, type Parser, type ParserContext, type RawMetric } from "./base";

const EPOCH_HEADER = /Epoch\s+(\d{1,7})(?:\/(\d{1,7})|(?=:))/;
const PROGRESS_LINE = /Epoch\s+\d{1,7}(?:\/\d{1,7})?:.{0,400}\|/;
// "100%|#####| 148/148" — percent, done, total.
const BAR = /(\d{1,3})%\|[^|]{0,400}\|\s*(\d{1,12})\/(\d{1,12})/;
// The bar's own bracket: "[00:03<00:00, 38.67it/s, val_loss=1.660, ...]".
const POSTFIX = /\|\s*\d{1,12}\/\d{1,12}\s*\[([^\]]{0,2000})\]/;
const KV_PAIR = /(\w{1,64})\s*=\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)/g;
// Lines only Lightning prints. Its preamble and the validation bars between
// epochs outnumber the epoch lines, so counting epoch lines alone left a real
// log under the detection threshold.
const LIGHTNING_SIGN =
  /^GPU available: |^LOCAL_RANK: \d|\|\s*Name\s*\|\s*Type\s*\|\s*Params|^Validation DataLoader \d|`Trainer\.fit` stopped/;
const MAX_EPOCHS = /`max_epochs=(\d{1,7})` reached/;
// A drawing of Lightning's own bar at the end of an epoch: "Epoch 3: 100%|".
const DONE_BAR_START = /^Epoch\s{1,8}\d{1,7}:\s{1,8}100%\|/;
// Any drawing of it: "Epoch 3:  97%|".
const EPOCH_BAR_START = /^Epoch\s{1,8}\d{1,7}:\s{1,8}\d{1,3}%\|/;
// Lightning's validation bar: "Validation DataLoader 0:  50%|", "Validation: 100%|".
const VALIDATION_BAR = /^Validation(?: DataLoader \d{1,3})?:\s{0,8}\d{1,3}%\|/;
// A name logged in the validation loop, by the name as printed: a canonical
// name says nothing of a metric it does not know.
const VALIDATION_NAME = /^(?:val|valid|validation|eval)_/i;

/**
 * Python's done_bar_redraws: the drawings of Lightning's bars held in one
 * line — its finished epoch bar's, its validation bar's, and the epoch bar's
 * drawing before each validation bar (whose epoch the validation is) — in
 * order, the line's final state last, and Lightning's stop notice first when
 * the line ends on it. Null when the line holds no finished epoch bar before
 * its end. A line's final state can be the drawing between validation and the
 * epoch's training metrics being logged, holding the epoch before's.
 */
export function doneBarRedraws(text: string): string[] | null {
  if (!text.includes("\r")) return null;
  const segments = text.split("\r");
  const before = segments.slice(0, -1);
  if (!before.some((s) => DONE_BAR_START.test(s))) return null;
  const bars = before.filter(
    (s, i) =>
      DONE_BAR_START.test(s) ||
      VALIDATION_BAR.test(s) ||
      (EPOCH_BAR_START.test(s) && VALIDATION_BAR.test(segments[i + 1])),
  );
  const last = segments[segments.length - 1];
  const stopped = MAX_EPOCHS.exec(last);
  return [...(stopped ? [stopped[0]] : []), ...bars, last];
}

function sameReadings(a: Map<string, string>, b: Map<string, string> | undefined): boolean {
  if (b === undefined || a.size !== b.size) return false;
  for (const [k, v] of a) if (b.get(k) !== v) return false;
  return true;
}

/**
 * Python's _fresh: what a drawing of Lightning's bar says that it has not
 * said, and of which epoch. Validation and the training metrics are logged at
 * different times and the bar keeps every value until it is logged again, so
 * each set is told once, when it is new. The validation readings are the
 * results of the validation run under the bar of the epoch before them, told
 * on the first drawing after that validation bar that shows them: one whose
 * validation changed, or any but an epoch's first drawing, which can be drawn
 * after the validation bar and still show the epoch before's. The others are
 * told when they change, and on an epoch's first drawing. A run whose
 * validation bar is hidden has its validation readings told as the others are.
 */
function fresh(
  pairs: Array<[string, string]>,
  epoch: number,
  firstDrawing: boolean,
  ctx: ParserContext,
): Array<[string, string, number]> {
  const shown = ctx.plShown;
  const validation = new Map<string, string>();
  const rest = new Map<string, string>();
  for (const [k, v] of pairs) if (VALIDATION_NAME.test(k)) validation.set(k, v);
  for (const [k, v] of pairs) if (!validation.has(k)) rest.set(k, v);
  const sets = new Map<string, Map<string, string>>([
    ["validation", validation],
    ["rest", rest],
  ]);
  ctx.plShown = sets;
  const when = new Map<string, number>();
  if (validation.size > 0) {
    const changed = !sameReadings(validation, shown.get("validation"));
    const validated = ctx.plValidating;
    if (validated !== null) {
      if (changed || !firstDrawing) {
        ctx.plValidating = null;
        when.set("validation", validated + 1);
      }
    } else if (!ctx.plSawValidation && (changed || firstDrawing)) {
      when.set("validation", epoch);
    }
  }
  if (rest.size > 0 && (firstDrawing || !sameReadings(rest, shown.get("rest")))) {
    when.set("rest", epoch);
  }
  const at = new Map<string, number>();
  for (const [name, toldAt] of when) {
    if (ctx.plTold.get(name) !== toldAt) {
      ctx.plTold.set(name, toldAt);
      for (const k of sets.get(name)?.keys() ?? []) at.set(k, toldAt);
    }
  }
  return pairs.filter(([k]) => at.has(k)).map(([k, v]) => [k, v, at.get(k) as number]);
}

// Not metrics: counters, tqdm's rate, the logger's version number, and the
// stopping condition Lightning appends to the last line.
const SKIP_KEYS = new Set(["epoch", "step", "it", "v_num", "max_epochs", "max_steps"]);

export class PytorchLightningParser implements Parser {
  readonly name = "pytorch_lightning";
  readonly priority = 90;

  sniff(sampleLines: readonly string[]): number {
    if (
      sampleLines.some((l) => LIGHTNING_SIGN.test(l)) &&
      sampleLines.some((l) => PROGRESS_LINE.test(l))
    ) {
      return 0.92;
    }
    const matches = sampleLines.filter((l) => PROGRESS_LINE.test(l)).length;
    return Math.min((matches / Math.max(sampleLines.length, 1)) * 3, 0.95);
  }

  parseLine(line: string, ctx: ParserContext): RawMetric[] {
    if (VALIDATION_BAR.test(line)) {
      // A validation of the epoch whose bar is on screen (see fresh).
      ctx.plSawValidation = true;
      if (ctx.plOnScreen !== null) ctx.plValidating = ctx.plOnScreen;
      return [];
    }
    const header = EPOCH_HEADER.exec(line);
    const stopped = MAX_EPOCHS.exec(line);
    if (stopped && !(header && header[2] !== undefined)) ctx.totalEpochs = parseInt(stopped[1], 10);
    if (!header) {
      if (stopped) return claim(ctx); // the run's length, and nothing else
      // No epoch header: not a training-progress line. Config and trailer
      // lines are not metrics. As in Python.
      return [];
    }

    const printed = parseInt(header[1], 10);
    const handWritten = header[2] !== undefined;
    if (handWritten) ctx.totalEpochs = parseInt(header[2], 10);

    const bar = BAR.exec(line);
    const postfix = POSTFIX.exec(line);
    // Metrics live in the bar's bracket; anything after it is other output
    // that landed on the same line.
    const text = postfix ? postfix[1] : line;
    let pairs: Array<[string, string]> = [];
    KV_PAIR.lastIndex = 0;
    let kv: RegExpExecArray | null;
    while ((kv = KV_PAIR.exec(text)) !== null) {
      if (!SKIP_KEYS.has(kv[1].toLowerCase())) pairs.push([kv[1], kv[2]]);
    }

    let epoch: number;
    let told: Array<[string, string, number]>;
    if (handWritten) {
      epoch = printed;
      told = pairs.map(([k, v]) => [k, v, printed]);
    } else {
      ctx.plOnScreen = printed;
      if (bar !== null && bar[2] !== bar[3]) return claim(ctx); // caught mid-epoch
      // Lightning's bar for epoch N carries the values logged at the end of
      // the epoch before it: validation runs after the bar reaches 100%. So
      // counted from 0 as printed, "Epoch N" shows epoch N-1's results —
      // which, counted from 1, is simply epoch N. The last epoch has no next
      // bar; Lightning redraws its own line once validation is done, so a
      // second complete "Epoch N" with different values is N+1.
      const values = JSON.stringify(pairs);
      const firstDrawing = ctx.plPrinted !== printed;
      if (!firstDrawing) {
        if (ctx.plValues === values) return claim(ctx); // the same line, drawn again
        epoch = printed + 1;
      } else {
        epoch = printed;
      }
      ctx.plPrinted = printed;
      ctx.plValues = values;
      // Lightning 1.x puts its own `loss=` on the bar: a running mean of the
      // last batches' losses, which nobody logged. Beside a logged training
      // loss (`train_loss=`) it is not the training loss. With nothing else
      // naming the training loss it is the only one.
      if (pairs.some(([k]) => k !== "loss" && canonicalise(k) === "train_loss")) {
        pairs = pairs.filter(([k]) => k !== "loss");
      }
      told = fresh(pairs, epoch, firstDrawing, ctx);
      if (told.length === 0) {
        ctx.currentEpoch = epoch;
        return claim(ctx); // nothing the bar had not shown
      }
    }
    ctx.currentEpoch = epoch;

    const metrics: RawMetric[] = [];
    for (const [key, rawVal, at] of told) {
      const value = parseFloat(rawVal);
      if (!isNaN(value)) {
        metrics.push({
          seq: ctx.seq,
          epoch: at,
          step: ctx.currentStep,
          key,
          value,
          parserName: this.name,
          confidence: 0.9,
        });
      }
    }
    return metrics;
  }
}
