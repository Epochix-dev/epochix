/**
 * Integration-test entry point.
 *
 * Downloads a pinned VS Code build, launches it with the extension loaded from
 * the repo root, and runs the Mocha suite in `suite/index` inside that host.
 * Then launches it again on a fresh temporary folder for `workspace/index`,
 * the tests that need a folder open.
 */
import * as fs from "fs";
import * as os from "os";
import * as path from "path";

import { runTests } from "@vscode/test-electron";

async function main(): Promise<void> {
  try {
    // The folder containing package.json (extension manifest) — two levels up
    // from out/test/runTest.js.
    const extensionDevelopmentPath = path.resolve(__dirname, "../../");

    // Coverage is measured inside the extension host, a separate Electron
    // process that a wrapper around this launcher never sees. V8 writes it
    // where NODE_V8_COVERAGE points, if the host is told.
    const coverage = process.env.NODE_V8_COVERAGE;

    await runTests({
      extensionDevelopmentPath,
      extensionTestsPath: path.resolve(__dirname, "./suite/index"),
      // Empty workspace, no other extensions — isolate our activation path.
      launchArgs: ["--disable-extensions", "--disable-gpu"],
      extensionTestsEnv: coverage ? { NODE_V8_COVERAGE: coverage } : undefined,
    });

    // A folder of the test's own, so that what is written into the workspace
    // (a thresholds file) is written nowhere a person keeps anything.
    const folder = fs.mkdtempSync(path.join(os.tmpdir(), "epochix-workspace-"));
    try {
      await runTests({
        extensionDevelopmentPath,
        extensionTestsPath: path.resolve(__dirname, "./workspace/index"),
        launchArgs: [folder, "--disable-extensions", "--disable-gpu", "--disable-workspace-trust"],
        // Measured too: this host is where the panel's re-grade runs.
        extensionTestsEnv: coverage ? { NODE_V8_COVERAGE: coverage } : undefined,
      });
    } finally {
      fs.rmSync(folder, { recursive: true, force: true });
    }
  } catch (err) {
    console.error("Failed to run integration tests:", err);
    process.exit(1);
  }
}

void main();
