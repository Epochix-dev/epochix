// The try-it page on epochix.dev (docs/try/index.html): the extension's own
// engine, bundled from src/ for the browser — never a copy of it.
//
// Everything the page runs is in this one file, the demo logs included, so it
// needs no request after it loads (its CSP allows none). docs.yml builds it
// before `mkdocs build`, and web/tryParity.test.mjs replays the corpus through
// the copy that lands in site/.
import * as esbuild from "esbuild";

await esbuild.build({
  entryPoints: ["web/tryit.ts"],
  bundle: true,
  outfile: "../docs/try/try.js",
  format: "iife",
  platform: "browser",
  target: "es2020",
  minify: true,
  legalComments: "eof",
  loader: { ".log": "text" },
  logLevel: "info",
});
