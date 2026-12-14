// What the dashboard's code ran in Chromium, as Istanbul's coverage-final.json.
//
//   node scripts/browser_coverage.mjs <coverage folder> <out.json>
//
// The folder is what tests/browser/conftest.py writes with
// EPOCHIX_BROWSER_COVERAGE set: one file per page, V8's precise coverage of
// the dashboard's scripts, their URLs pointing at the built files. Each
// script's pages are merged as V8 coverage (@bcoe/v8-coverage), then mapped
// to frontend/src through the build's source map once (v8-to-istanbul).
// Merging after the mapping would be wrong: V8 does not report the same
// functions on every page, and Istanbul adds functions up by their index.
// `c8 report` over the same folder read every line as run and no function at
// all, so the libraries it uses are called directly; all three come with c8
// in epochix-vscode's dev dependencies.
//
// Only frontend/src is kept, without its tests and generated tables, as
// frontend/vitest.config.js measures it.

import { readdirSync, readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { join, relative, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = resolve(fileURLToPath(new URL("..", import.meta.url)));
const require = createRequire(join(ROOT, "epochix-vscode", "package.json"));
const v8ToIstanbul = require("v8-to-istanbul");
const { createCoverageMap } = require("istanbul-lib-coverage");
const { mergeProcessCovs } = require("@bcoe/v8-coverage");

const [folder, out] = process.argv.slice(2);
if (!folder || !out) {
  console.error("usage: node scripts/browser_coverage.mjs <coverage folder> <out.json>");
  process.exit(2);
}

const SRC = join(ROOT, "frontend", "src") + sep;
const kept = (file) => {
  if (!file.startsWith(SRC)) return false;
  const rel = relative(SRC, file).split(sep).join("/");
  return !rel.startsWith("tests/") && !rel.endsWith(".generated.js");
};

const pages = readdirSync(folder)
  .filter((f) => f.endsWith(".json"))
  .sort()
  .map((name) => JSON.parse(readFileSync(join(folder, name), "utf8")));
if (pages.length === 0) {
  // A run that measured nothing must not read as a measurement.
  console.error(`no page coverage in ${folder}`);
  process.exit(1);
}
// A function V8 counted without its blocks says it was called, not which of
// its lines ran: read as such, every line of it would count as run. A page
// running the bundle from Chromium's code cache reports that, and the
// conftest turns the cache off; a second page in one browser still reports
// it for some functions the first had compiled (a live run's animation loop,
// the export menu). Those functions are read as not run on that page: their
// lines then count only where another page counted them block by block. The
// rest of the page is kept. Leaving out a whole page instead dropped the
// only test that downloads an export, and the summary said nothing did.
// This can only understate what ran; it never counts a line no page counted.
let blindTotal = 0;
for (const [i, page] of pages.entries()) {
  for (const script of page.result) {
    const blind = script.functions.filter((f) => !f.isBlockCoverage && f.ranges[0].count > 0);
    if (blind.length === 0) continue;
    const which = page.test ? ` (${page.test})` : "";
    console.log(`page ${i}${which}: ${blind.length} functions counted without their blocks, read as not run`);
    blindTotal += blind.length;
    for (const f of blind) f.ranges = [{ ...f.ranges[0], count: 0 }];
  }
}
const merged = mergeProcessCovs(pages).result;

const map = createCoverageMap({});
for (const script of merged) {
  const converter = v8ToIstanbul(fileURLToPath(script.url));
  await converter.load();
  converter.applyCoverage(script.functions);
  for (const [file, data] of Object.entries(converter.toIstanbul())) {
    if (kept(file)) map.merge({ [file]: data });
  }
}
writeFileSync(out, JSON.stringify(map.toJSON()));
console.log(`${pages.length} pages (${blindTotal} functions read as not run), ${merged.length} scripts, ${map.files().length} source files -> ${out}`);
