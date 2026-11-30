/**
 * Every reading of the story's metric is a frame, numbered with its own line —
 * mirrors test_a_held_reading_is_a_frame_of_its_own_line in
 * tests/integration/test_line_is_one_moment.py.
 *
 * The universal parser holds a name it does not know until it is seen again,
 * then returns the held reading with the current one: Lightning's "IPU
 * available: False, using: 0 IPU cores" three times reads nothing, then `using`
 * twice (lines 1 and 2), then once. Python told three frames. This engine told
 * the second line as one frame, from its last reading, and gave every frame
 * the seq of the line being read: a loop printing its own score with no epoch
 * lost its first reading and started its baseline from the second, and frames
 * replayed after warm-up shared one seq, which the dashboard's store drops as
 * repeats. Found by the paused-prefix golden (pauses.golden.json).
 */
import * as assert from "assert";
import * as fs from "fs";
import * as path from "path";

import { StandaloneEngine } from "../../webview/StandaloneEngine";

const REPO = path.resolve(__dirname, "../../../..");

suite("A held reading is a frame of its own line", () => {
  test("three IPU lines tell three frames, one per line", () => {
    const demo = fs.readFileSync(path.join(REPO, "demo", "pytorch_lightning.log"), "utf-8");
    const line = demo.split("\n").find((l) => l.startsWith("IPU available"));
    assert.ok(line, "the recorded line is gone from the demo");

    const engine = new StandaloneEngine(undefined, "en", null);
    const frames = [...engine.feed(`${line}\n${line}\n${line}\n`), ...engine.flush()];

    assert.deepStrictEqual(
      frames.map((f) => [f.seq, f.primaryMetric]),
      [
        [1, "using"],
        [2, "using"],
        [3, "using"],
      ],
    );
  });
});
