/**
 * Mocha runner executed *inside* the VS Code extension host.
 *
 * The `vscode` module is only importable from here (the host injects it), so
 * every real integration assertion lives in the `*.test.ts` files this loads.
 * This host has no folder open; the tests that need one are in ../workspace.
 */
import { runSuite } from "../mocha";

export function run(): Promise<void> {
  return runSuite(__dirname);
}
