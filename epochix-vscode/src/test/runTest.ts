/**
 * Integration-test entry point.
 *
 * Downloads a pinned VS Code build, launches it with the extension loaded from
 * the repo root, and runs the Mocha suite in `suite/index` inside that host.
 */
import * as path from "path";

import { runTests } from "@vscode/test-electron";

async function main(): Promise<void> {
  try {
    // The folder containing package.json (extension manifest) — two levels up
    // from out/test/runTest.js.
    const extensionDevelopmentPath = path.resolve(__dirname, "../../");
    const extensionTestsPath = path.resolve(__dirname, "./suite/index");

    // Coverage is measured inside the extension host, a separate Electron
    // process that a wrapper around this launcher never sees. V8 writes it
    // where NODE_V8_COVERAGE points, if the host is told.
    const coverage = process.env.NODE_V8_COVERAGE;

    await runTests({
      extensionDevelopmentPath,
      extensionTestsPath,
      // Empty workspace, no other extensions — isolate our activation path.
      launchArgs: ["--disable-extensions", "--disable-gpu"],
      extensionTestsEnv: coverage ? { NODE_V8_COVERAGE: coverage } : undefined,
    });
  } catch (err) {
    console.error("Failed to run integration tests:", err);
    process.exit(1);
  }
}

void main();
