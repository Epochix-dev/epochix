/**
 * TypeScript port of src/epochix/parsers/mlx_lm.py — MLX-LM's training table:
 *
 *     iter   train_loss     tok/s     tokens
 *        1    val 3.146    26.84s
 *       10    2.695 ▼       25      0.9k
 *
 * A row is the mean training loss since the last report, or the validation
 * loss, at that iteration. The speeds and token counts are not read; the
 * `Test loss` after training, the box above the table, the bar and the saved
 * adapters are claimed. The rationale is in the Python file.
 */
import { claim, countBy, type Parser, type ParserContext, type RawMetric } from "./base";

const HEADER = /^\s{0,8}iter\s{1,8}train_loss\s{1,8}tok\/s\s{1,8}tokens\s{0,8}$/;
const TRAIN =
  /^\s{0,12}(\d{1,9})\s{1,8}(\d{1,9}\.\d{3}) [▼▲]\s{1,12}[\d,]{1,12}\s{1,12}[\d,.]{1,14}k\s{0,8}$/;
const VAL = /^\s{0,12}(\d{1,9})\s{1,8}val\s{1,8}(\d{1,9}\.\d{3})\s{1,8}\d{1,9}\.\d{2}s\s{0,8}$/;
const OTHER =
  /^\s{0,8}(?:Test loss |save\s{1,8}\S|[│╭╰]|Trainable parameters: |(?:train|val)\s{1,8}[█▏▎▍▌▋▊▉░])/;

export class MLXLMParser implements Parser {
  readonly name = "mlx_lm";
  readonly priority = 85;

  sniff(sampleLines: readonly string[]): number {
    return sampleLines.some((l) => HEADER.test(l)) ? 0.95 : 0.0;
  }

  parseLine(line: string, ctx: ParserContext): RawMetric[] {
    let row = TRAIN.exec(line);
    let key = "train_loss";
    if (row === null) {
      row = VAL.exec(line);
      key = "val_loss";
    }
    if (row === null) return OTHER.test(line) || HEADER.test(line) ? claim(ctx) : [];
    ctx.currentStep = parseInt(row[1], 10);
    countBy(ctx, "iteration", parseInt(row[1], 10));
    return [
      {
        seq: ctx.seq,
        epoch: ctx.currentEpoch,
        step: ctx.currentStep,
        key,
        value: parseFloat(row[2]),
        parserName: this.name,
        confidence: 0.9,
      },
    ];
  }
}
