// The extension's tests under coverage: `npm run coverage` (after `pretest`).
//
// The tests run inside the VS Code extension host, a separate Electron
// process, so a wrapper around the launcher (`c8 npm test`) measures only the
// launcher. runTest.ts hands NODE_V8_COVERAGE to the host instead, and V8
// writes there what the host ran. That code comes from two builds of the same
// sources: the tests import the engine and parsers from tsc's `out/`, and the
// extension itself runs from esbuild's bundle, `dist/extension.js`. c8 merges
// the two wrongly (it read `extension.ts`, which only the bundle runs, as
// every line covered where the bundle alone covers three in four), so each is
// reported on its own here, and scripts/coverage_summary.py at the repository
// root combines them by source line.
import { spawnSync } from "node:child_process";
import { rmSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const raw = resolve(root, "coverage", "v8");
rmSync(resolve(root, "coverage"), { recursive: true, force: true });

function run(command, args, env = process.env) {
  // shell: npx is a .cmd on Windows. Every argument here is a constant.
  const done = spawnSync(command, args, { cwd: root, env, stdio: "inherit", shell: true });
  if (done.status !== 0) {
    process.exit(done.status ?? 1);
  }
}

run("node", ["./out/test/runTest.js"], { ...process.env, NODE_V8_COVERAGE: raw });

const reports = {
  // What the tests import: out/, less the tests and the generated tables.
  out: ["--include", '"out/**"', "--exclude", '"out/test/**"', "--exclude", '"out/**/*.generated.js"'],
  // The extension as it runs. The bundle also holds js-yaml and the generated
  // tables; the summary keeps only src/ and leaves the tables out.
  bundle: ["--include", '"dist/**"'],
};
for (const [name, filter] of Object.entries(reports)) {
  run("npx", [
    "--no-install",
    "c8",
    "report",
    "--temp-directory",
    `"${raw}"`,
    "--reports-dir",
    `"${resolve(root, "coverage", name)}"`,
    "--reporter",
    "json",
    "--reporter",
    "text-summary",
    ...filter,
  ]);
}
