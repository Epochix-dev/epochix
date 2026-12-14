/**
 * Run every `*.test.js` under a folder with Mocha, inside the extension host.
 *
 * Shared by the two launches runTest.ts makes: the main suite, in a window
 * with no folder open, and the workspace suite, in a window with one.
 */
import * as path from "path";

import { glob } from "glob";
import Mocha from "mocha";

export async function runSuite(testsRoot: string): Promise<void> {
  const mocha = new Mocha({ ui: "tdd", color: true, timeout: 60_000 });

  const files = await glob("**/*.test.js", { cwd: testsRoot });
  if (files.length === 0) {
    // A suite that finds nothing would pass by doing nothing.
    throw new Error(`no test files under ${testsRoot}`);
  }
  for (const f of files) {
    mocha.addFile(path.resolve(testsRoot, f));
  }

  await new Promise<void>((resolve, reject) => {
    mocha.run((failures) => {
      if (failures > 0) {
        reject(new Error(`${failures} test(s) failed.`));
      } else {
        resolve();
      }
    });
  });
}
