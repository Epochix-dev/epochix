/**
 * TypeScript port of src/epochix/parsers/trainer_state.py
 *
 * The Hugging Face Trainer's trainer_state.json, indented as Python's
 * `json.dumps(..., indent=2, sort_keys=True)` writes it. Its log_history holds
 * the dicts the console prints, one key a line; each entry is read when it
 * closes, by the Hugging Face parser's own reading of a logged dict
 * (readLogged). The file's other keys say how the run was set up, not how it
 * went: claimed, not read. NaN, which Python's json writes for a diverged
 * loss, is no reading (JSON.parse refuses it).
 */
import { claim, type Parser, type ParserContext, type RawMetric } from "./base";
import { readLogged } from "./huggingface";

const HISTORY_OPENS = /^\s{0,40}"log_history":\s{0,8}\[\s*$/;
// One key of an entry: '      "eval_loss": 1.3678773641586304,'.
const KEY_VALUE = /^\s{0,40}"([^"\\]{1,80})":\s{0,8}(.{0,200}?),?\s*$/;

/** A scalar as JSON writes it; null for anything else, NaN included. */
function valueOf(text: string): unknown {
  try {
    return JSON.parse(text) as unknown;
  } catch {
    return null;
  }
}

export class TrainerStateParser implements Parser {
  readonly name = "trainer_state";
  readonly priority = 95;

  sniff(sampleLines: readonly string[]): number {
    const lines = sampleLines.filter((l) => l.trim().length > 0);
    if (lines.length > 0 && lines[0].trim() === "{" && lines.some((l) => HISTORY_OPENS.test(l))) {
      return 0.97;
    }
    return 0.0;
  }

  parseLine(line: string, ctx: ParserContext): RawMetric[] {
    const stripped = line.trim();
    if (stripped.length === 0) return [];
    if (!ctx.trainerStateInHistory) {
      if (HISTORY_OPENS.test(line)) ctx.trainerStateInHistory = true;
      return claim(ctx); // how the run was set up, not how it went
    }
    const entry = ctx.trainerStateEntry;
    if (entry === null) {
      if (stripped === "{") ctx.trainerStateEntry = {};
      else if (stripped === "]" || stripped === "],") ctx.trainerStateInHistory = false;
      return claim(ctx);
    }
    if (stripped === "}" || stripped === "},") {
      ctx.trainerStateEntry = null;
      const read = readLogged(entry, ctx, this.name);
      return read.length > 0 ? read : claim(ctx);
    }
    const pair = KEY_VALUE.exec(line);
    if (pair) entry[pair[1]] = valueOf(pair[2]);
    return claim(ctx);
  }
}
