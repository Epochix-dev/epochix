// Replay a pauses golden (gen_pauses.py) through the extension's engine, as a
// quiet terminal drives it: feed the first k lines, settle(), read what was
// chosen and told, feed the rest, flush(). Measurement code for
// design/one-engine-spike.md.
//
//   npx --prefix epochix-vscode esbuild design/one-engine-spike/replay_pauses.ts \
//     --bundle --platform=node --outfile=<out.js>
//   node <out.js> <repo> <golden.json>
//
// The import is relative, so copying this file into another checkout's
// design/one-engine-spike/ replays that checkout's engine.
import * as fs from "fs";
import * as path from "path";

import { StandaloneEngine } from "../../epochix-vscode/src/webview/StandaloneEngine";

type Frame = [number | null, string | null, number, string, string];
type Row = [number, number, string | null, number | Frame[], ...unknown[]];
interface Golden {
  [log: string]: { parser: string | null; story: Frame[]; pauses: Row[] };
}
interface Inner {
  _activeParsers: { name: string }[] | null;
}

const [, , repo, goldenPath] = process.argv;
const golden = JSON.parse(fs.readFileSync(goldenPath, "utf-8")) as Golden;
const truth = JSON.parse(
  fs.readFileSync(path.join(repo, "tests", "fixtures", "corpus_truth.json"), "utf-8"),
) as Record<string, { path: string }>;

const framesOf = (e: StandaloneEngine): Frame[] =>
  e.snapshot().map((f) => [f.epoch, f.primaryMetric ?? null, f.primaryMetricValue, f.grade, f.phase] as Frame);
const parserOf = (e: StandaloneEngine): string | null =>
  (e as unknown as Inner)._activeParsers?.[0]?.name ?? null;

function tell(text: string, after: number | null): [string | null, Frame[], string | null, Frame[]] {
  const rows = text.split("\n");
  const endsInNewline = rows.length > 0 && rows[rows.length - 1] === "";
  if (endsInNewline) rows.pop();
  const engine = new StandaloneEngine(undefined, "en", null);
  let chosen: string | null = null;
  let told: Frame[] = [];
  if (after === null) {
    engine.feed(text);
  } else {
    engine.feed(rows.slice(0, after).join("\n") + "\n");
    engine.settle();
    chosen = parserOf(engine);
    told = framesOf(engine);
    const rest = rows.slice(after);
    if (rest.length > 0) engine.feed(rest.join("\n") + (endsInNewline ? "\n" : ""));
  }
  engine.flush();
  return [chosen, told, parserOf(engine), framesOf(engine)];
}

const same = (a: unknown, b: unknown): boolean => JSON.stringify(a) === JSON.stringify(b);
const t0 = performance.now();
let checked = 0;
const wrong: string[] = [];
const wrongLogs = new Set<string>();
for (const [name, want] of Object.entries(golden)) {
  const text = fs.readFileSync(path.join(repo, truth[name].path), "utf-8");
  const [, , parser, story] = tell(text, null);
  if (!same([parser, story], [want.parser, want.story])) {
    wrongLogs.add(name);
    wrong.push(`${name} unpaused: ${parser}/${story.length} frames, want ${want.parser}/${want.story.length}`);
  }
  for (const [from, to, wantChosen, wantTold, ...wantEnd] of want.pauses) {
    const end = (wantEnd.length > 0 ? wantEnd : [want.parser, want.story]) as [string | null, Frame[]];
    const expectTold = typeof wantTold === "number" ? end[1].slice(0, wantTold) : wantTold;
    for (let k = from; k <= to; k++) {
      checked++;
      const [chosen, told, endParser, endFrames] = tell(text, k);
      if (!same([chosen, told, endParser, endFrames], [wantChosen, expectTold, ...end])) {
        wrongLogs.add(name);
        wrong.push(
          `${name} quiet after line ${k}: chose ${chosen} (want ${wantChosen}), ` +
            `told ${told.length} (want ${expectTold.length}), ` +
            `end ${endParser}/${endFrames.length} frames (want ${end[0]}/${end[1].length})`,
        );
      }
    }
  }
}
console.log(
  JSON.stringify({
    logs: Object.keys(golden).length,
    pauses_checked: checked,
    wrong: wrong.length,
    logs_wrong: [...wrongLogs].sort(),
    replay_ms: Math.round(performance.now() - t0),
  }),
);
for (const line of wrong.slice(0, 40)) console.log("  " + line);
process.exitCode = wrong.length > 0 ? 1 : 0;
