/**
 * When a terminal goes quiet, the extension chooses and tells what the Python
 * pipeline does, at every line of every corpus log's sniff window.
 *
 * The pipeline is ported by hand. #150 and #152 each changed the idle sniff in
 * both engines and were checked by a mirror test someone wrote; #150's port
 * told one frame fewer than its Python on a paused Lightning preamble, and
 * shipped in 0.7.40. src/test/fixtures/pauses.golden.json is the real Python
 * pipeline gone quiet once after each line k below the sniff window
 * (scripts/pause_recorder.py): the parser the idle sniff chose, the frames
 * told by then, and the story at the end where it differs from the one told
 * without a pause. Each is replayed here as DashboardPanel drives a quiet
 * terminal: feed the first k lines, settle(), feed the rest, flush().
 * Recorded from #150's and #152's Python, this failed the extension before
 * either was ported (428 and 62 pauses) and failed #150's own port
 * (design/one-engine-spike.md).
 */
import * as assert from "assert";
import * as fs from "fs";
import * as path from "path";

import * as vscode from "vscode";

import { StandaloneEngine } from "../../webview/StandaloneEngine";

const EXT_ID = "epochix.epochix";

/** [epoch, story metric, value, grade, phase] */
type Frame = [number | null, string | null, number, string, string];
/** [first k, last k, parser chosen, frames told (a count of the story's first frames, or the frames), end parser?, end frames?] */
type Row = [number, number, string | null, number | Frame[], ...unknown[]];
type Golden = Record<string, { parser: string | null; story: Frame[]; pauses: Row[] }>;

interface Inner {
  _activeParsers: { name: string }[] | null;
}

function repoRoot(): string {
  const ext = vscode.extensions.getExtension(EXT_ID);
  assert.ok(ext, `extension ${EXT_ID} not found`);
  return path.resolve(ext.extensionPath, "..");
}

function read<T>(...parts: string[]): T {
  return JSON.parse(fs.readFileSync(path.join(repoRoot(), ...parts), "utf-8")) as T;
}

const framesOf = (e: StandaloneEngine): Frame[] =>
  e.snapshot().map((f) => [f.epoch, f.primaryMetric ?? null, f.primaryMetricValue, f.grade, f.phase]);

const parserOf = (e: StandaloneEngine): string | null =>
  (e as unknown as Inner)._activeParsers?.[0]?.name ?? null;

/** [parser chosen by the pause, frames told by then, parser at the end, frames at the end] */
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

suite("Pauses golden — a quiet terminal is told as Python tells it", () => {
  const golden = read<Golden>("epochix-vscode", "src", "test", "fixtures", "pauses.golden.json");
  const truth = read<Record<string, { path: string }>>("tests", "fixtures", "corpus_truth.json");

  test("the golden covers the whole corpus", () => {
    assert.deepStrictEqual(Object.keys(golden).sort(), Object.keys(truth).sort());
    let pauses = 0;
    let changed = 0;
    for (const entry of Object.values(golden)) {
      for (const [first, last, , , ...end] of entry.pauses) {
        pauses += last - first + 1;
        if (end.length > 0) changed++;
      }
    }
    // Guards: an emptied golden would pass every log below, and one with no
    // pause that changes the story would never exercise that comparison.
    assert.ok(pauses > 3500, `only ${pauses} pauses in the golden`);
    assert.ok(changed > 0, "no pause in the golden changes the story");
  });

  for (const name of Object.keys(golden).sort()) {
    test(name, () => {
      const want = golden[name];
      const text = fs.readFileSync(path.join(repoRoot(), truth[name].path), "utf-8");
      const [, , parser, story] = tell(text, null);
      assert.deepStrictEqual([parser, story], [want.parser, want.story], "without a pause");
      for (const [first, last, wantChosen, wantTold, ...wantEnd] of want.pauses) {
        const end = (wantEnd.length > 0 ? wantEnd : [want.parser, want.story]) as [string | null, Frame[]];
        const expectTold = typeof wantTold === "number" ? end[1].slice(0, wantTold) : wantTold;
        for (let k = first; k <= last; k++) {
          const [chosen, told, endParser, endFrames] = tell(text, k);
          assert.deepStrictEqual(
            { chosen, told, endParser, endFrames },
            { chosen: wantChosen, told: expectTold, endParser: end[0], endFrames: end[1] },
            `quiet after line ${k}`,
          );
        }
      }
    });
  }
});
