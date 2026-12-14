/**
 * How the extension finds an installed `epochix` to start its sidecar with.
 *
 * `resolveEpochix` tries the `epochix.sidecarPath` setting, then `epochix` on
 * PATH, then the interpreters the editor knows (a workspace virtualenv), then
 * `python`, `py` and `python3` on PATH with `-m epochix`. The extension's
 * coverage found only the first ever ran in a test: every other way a
 * `pip install epochix` is found had never been executed. These run each, on
 * the repository's own virtualenv, with PATH narrowed to what each case
 * needs and the system folder that holds `where` / `which`.
 */
import * as assert from "assert";
import * as fs from "fs";
import * as os from "os";
import * as path from "path";

import { resolveEpochix } from "../../sidecar/which";

const ROOT = path.resolve(__dirname, "../../../..");
const WINDOWS = process.platform === "win32";

/** A file of the repository's virtualenv (`uv sync` makes it; CI does). */
function venv(name: string): string {
  const file = WINDOWS
    ? path.join(ROOT, ".venv", "Scripts", `${name}.exe`)
    : path.join(ROOT, ".venv", "bin", name);
  // Not a skip: a suite that skips this passes having found nothing.
  assert.ok(fs.existsSync(file), `no ${file} — run \`uv sync\` in the repository first`);
  return file;
}

/** Where `where` (Windows) or `which` lives, and nothing of Python's. */
function systemFolders(): string[] {
  return WINDOWS ? [path.join(process.env.SystemRoot ?? "C:\\Windows", "System32")] : ["/usr/bin", "/bin"];
}

const same = (a: string | undefined, b: string): boolean =>
  a !== undefined && path.normalize(a).toLowerCase() === path.normalize(b).toLowerCase();

suite("Finding an installed epochix", () => {
  let saved: string | undefined;
  let scratch: string;

  setup(() => {
    saved = process.env.PATH;
    scratch = fs.mkdtempSync(path.join(os.tmpdir(), "epochix-find-"));
  });

  teardown(() => {
    process.env.PATH = saved;
    fs.rmSync(scratch, { recursive: true, force: true });
  });

  const onPath = (...folders: string[]): void => {
    process.env.PATH = [...folders, ...systemFolders()].join(path.delimiter);
  };

  test("with nothing to find, nothing is found", async function () {
    this.timeout(20_000);
    onPath();
    // Guard for the cases below: the system folders hold no epochix and no
    // Python that imports it, or each case would pass on what they hold.
    assert.strictEqual(await resolveEpochix(""), null);
  });

  test("the epochix command on PATH, as it is", async function () {
    this.timeout(20_000);
    const exe = venv("epochix");
    onPath(path.dirname(exe));
    const found = await resolveEpochix("");
    assert.ok(found, "an epochix on PATH was not found");
    assert.ok(same(found[0], exe), `${found[0]} is not ${exe}`);
    assert.deepStrictEqual(found[1], []);
  });

  test("a workspace interpreter that has it, run as python -m epochix", async function () {
    this.timeout(20_000);
    const python = venv("python");
    onPath();
    assert.deepStrictEqual(await resolveEpochix("", [python]), [python, ["-m", "epochix"]]);
  });

  test("a workspace interpreter without it is passed over", async function () {
    this.timeout(20_000);
    onPath();
    const missing = path.join(scratch, WINDOWS ? "python.exe" : "python");
    assert.strictEqual(await resolveEpochix("", [missing]), null);
  });

  test("a python on PATH that has it, when no epochix command is there", async function () {
    this.timeout(20_000);
    // A python on PATH that is the virtualenv's, in a folder with no
    // epochix command beside it, as when pip put the console script in a
    // Scripts folder that is not on PATH.
    const python = venv("python");
    let shim: string;
    if (WINDOWS) {
      shim = path.join(scratch, "python.cmd");
      fs.writeFileSync(shim, `@"${python}" %*\r\n`);
    } else {
      shim = path.join(scratch, "python");
      fs.writeFileSync(shim, `#!/bin/sh\nexec "${python}" "$@"\n`);
      fs.chmodSync(shim, 0o755);
    }
    onPath(scratch);
    const found = await resolveEpochix("");
    assert.ok(found, "a python on PATH that imports epochix was not found");
    assert.ok(same(found[0], shim), `${found[0]} is not ${shim}`);
    assert.deepStrictEqual(found[1], ["-m", "epochix"]);
  });

  test("the setting comes first, and is taken as it is", async () => {
    assert.deepStrictEqual(await resolveEpochix("/opt/epochix", [venv("python")]), ["/opt/epochix", []]);
  });
});
