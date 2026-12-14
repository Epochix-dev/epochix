/**
 * The tests that need a folder open, run in a second extension host that
 * runTest.ts launches on a fresh temporary folder.
 *
 * The main suite's window has no folder, so a thresholds file is looked for
 * only in `~/.epochix`, and a test would have to write into the home folder
 * of whoever runs it. Here the folder is the test's own.
 */
import { runSuite } from "../mocha";

export function run(): Promise<void> {
  return runSuite(__dirname);
}
