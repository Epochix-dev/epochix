// Cold start of the Python pipeline under Pyodide in Node, the runtime of
// VS Code's extension host. Measurement code for design/one-engine-spike.md.
//
//   node pyodide_run.mjs <payload dir> <log> [<corpus_truth.json> <repo>]
//
// The payload dir holds Pyodide 314.0.7's runtime files, the wheels listed in
// the note, and epochix_closure.zip (the epochix modules the pipeline imports,
// with the story templates). Every fetch throws: a run that succeeds loaded
// nothing from the network. With corpus_truth.json, every log in it is told
// and compared with what the truth file records.
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const [, , payloadArg, logPath, truthPath, repo] = process.argv;
const payload = path.resolve(payloadArg) + path.sep;
const { loadPyodide } = await import(pathToFileURL(payload + "pyodide.mjs").href);
const driver = fs.readFileSync(new URL("./pyodide_driver.py", import.meta.url), "utf-8");

const fetched = [];
globalThis.fetch = async (u) => {
  fetched.push(String(u));
  throw new Error("offline: " + u);
};
const mb = () => Math.round(process.memoryUsage().rss / 1048576);
const bytes = (f) => new Uint8Array(fs.readFileSync(payload + f));

const rss0 = mb();
const t0 = performance.now();
const py = await loadPyodide({ indexURL: payload, packageCacheDir: payload });
const t1 = performance.now();
await py.loadPackage(["pydantic"], { messageCallback: () => {} });
const site = py.runPython("import site; site.getsitepackages()[0]");
// Not in Pyodide's distribution: pure-Python wheels from PyPI.
for (const w of fs.readdirSync(payload).filter((f) => /^(pydantic_settings|python_dotenv)-.*\.whl$/.test(f))) {
  py.unpackArchive(bytes(w), "wheel", { extractDir: site });
}
py.unpackArchive(bytes("epochix_closure.zip"), "zip", { extractDir: "/spike" });
py.FS.writeFile("/spike/pyodide_driver.py", driver);
const t2 = performance.now();
await py.runPythonAsync("import sys, json; sys.path.insert(0, '/spike'); import pyodide_driver");
const t3 = performance.now();

async function tell(text) {
  py.globals.set("log_text", text);
  return JSON.parse(await py.runPythonAsync("json.dumps(await pyodide_driver.tell(log_text))"));
}

const r = await tell(fs.readFileSync(logPath, "utf-8"));
const t4 = performance.now();
const out = {
  python: py.runPython("sys.version.split()[0]"),
  pydantic_core: py.runPython("import pydantic_core; pydantic_core.__version__"),
  load_runtime_ms: Math.round(t1 - t0),
  load_packages_ms: Math.round(t2 - t1),
  import_epochix_ms: Math.round(t3 - t2),
  pipeline_ms: Math.round(t4 - t3),
  cold_to_first_frame_ms: Math.round(t3 - t0 + (r?.first_frame_ms ?? t4 - t3)),
  rss_before_mb: rss0,
  rss_after_mb: mb(),
  wasm_heap_mb: Math.round(py._module.HEAP8.length / 1048576),
  result: r,
};

if (truthPath) {
  const truth = JSON.parse(fs.readFileSync(truthPath, "utf-8"));
  const differ = [];
  for (const [name, want] of Object.entries(truth)) {
    const got = await tell(fs.readFileSync(path.join(repo, want.path), "utf-8"));
    const same =
      got === null
        ? want.frames === 0
        : got.frames === want.frames && got.metric === want.metric && got.task === want.task &&
          got.last_value === want.last_value && got.grade === want.final_grade && got.phase === want.final_phase;
    if (!same) differ.push(name);
  }
  out.corpus = { logs: Object.keys(truth).length, differ };
}
out.network_attempts = fetched;
console.log(JSON.stringify(out, null, 1));
