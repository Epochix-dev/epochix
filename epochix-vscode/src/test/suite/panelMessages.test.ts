/**
 * What the panel sends its dashboard, recorded for the dashboard's own test.
 *
 * The dashboard's side of this protocol (frontend/src/vscode-bridge.js,
 * `startVscodeBridge`) had never run in a test: Vitest covered its frame
 * mapping, the browser tests open the server's dashboard, and VS Code's
 * webview is out of reach of both. This drives the real panel and engine over
 * real logs and holds what they post to `panelMessages.golden.json`, which
 * `frontend/src/tests/vscode-bridge.test.js` replays through the bridge.
 *
 * A change to what the panel posts fails here until the golden is written
 * again:
 *
 *     EPOCHIX_WRITE_PANEL_GOLDEN=1 npm --prefix epochix-vscode test
 *
 * and the dashboard's test then says whether the dashboard still reads it.
 */
import * as assert from "assert";
import * as fs from "fs";
import * as path from "path";

import * as vscode from "vscode";

import { DashboardPanel } from "../../webview/DashboardPanel";
import { StandaloneEngine } from "../../webview/StandaloneEngine";
import type { ExtToWeb, WebToExt } from "../../webview/messages";

const EXT_ID = "epochix.epochix";
// A run id picks the variant of every sentence (stories.golden.json); a fixed
// one makes the narrative the same on every recording.
const RUN_ID = "panel-golden";

interface Inner {
  _handleWebMessage(msg: WebToExt): void;
  _post(msg: ExtToWeb): void;
  _engine: StandaloneEngine | null;
}

function repo(...parts: string[]): string {
  const ext = vscode.extensions.getExtension(EXT_ID);
  assert.ok(ext);
  return path.join(ext.extensionPath, "..", ...parts);
}

const GOLDEN = repo("epochix-vscode", "src", "test", "fixtures", "panelMessages.golden.json");

interface Opened {
  panel: DashboardPanel;
  /** The dashboard's ready handshake, sent when the recording says. */
  ready: () => void;
  sent: ExtToWeb[];
}

async function opened(): Promise<Opened> {
  const ext = vscode.extensions.getExtension(EXT_ID);
  assert.ok(ext);
  await ext.activate();
  DashboardPanel.current?.dispose();
  const panel = DashboardPanel.createOrShow(ext.extensionUri, null, "en");
  const inner = panel as unknown as Inner;
  assert.ok(inner._engine, "the panel opened without its built-in engine");
  inner._engine = new StandaloneEngine(undefined, "en", null, RUN_ID);
  const sent: ExtToWeb[] = [];
  inner._post = (m) => void sent.push(m);
  // The test host loads the real webview, whose own ready arrives whenever it
  // finishes loading: the recording would hold an init at a different place
  // on every run. Only the recording's handshakes reach the panel.
  const handle = inner._handleWebMessage.bind(panel);
  inner._handleWebMessage = () => undefined;
  return { panel, ready: () => handle({ type: "ready" }), sent };
}

// The panel reads what has come once a terminal goes quiet (IDLE_SETTLE_MS).
const quiet = (): Promise<void> => new Promise((r) => setTimeout(r, 2000));

function chunks(text: string, n: number): string[] {
  const out: string[] = [];
  for (let i = 0; i < text.length; i += n) out.push(text.slice(i, i + n));
  return out;
}

/** The host's colour theme is the machine's, not the run's: init's theme
 * follows VS Code's. A themeChange is recorded only from a pinned
 * `epochix.theme`, which is the same on every machine. */
function portable(sent: ExtToWeb[]): ExtToWeb[] {
  return sent.map((m) => (m.type === "init" ? { ...m, theme: "dark" } : m));
}

async function setTheme(value: "light" | "dark" | undefined): Promise<void> {
  await vscode.workspace
    .getConfiguration("epochix")
    .update("theme", value, vscode.ConfigurationTarget.Global);
}

/** Pin `epochix.theme` and wait for the open panel to post it. */
async function pinTheme(sent: ExtToWeb[], theme: "light" | "dark"): Promise<void> {
  const before = sent.length;
  await setTheme(theme);
  for (let waited = 0; waited < 5000; waited += 50) {
    if (sent.slice(before).some((m) => m.type === "themeChange" && m.theme === theme)) return;
    await new Promise((r) => setTimeout(r, 50));
  }
  assert.fail(`the open panel posted no themeChange to ${theme}`);
}

async function recordings(): Promise<Record<string, ExtToWeb[]>> {
  const out: Record<string, ExtToWeb[]> = {};

  // A terminal run watched from the start: the dashboard is ready before the
  // run prints anything, and everything after arrives as it is told.
  {
    const text = fs.readFileSync(repo("demo", "keras_image_classifier.log"), "utf-8");
    const { panel, ready, sent } = await opened();
    ready();
    const lines = text.split("\n");
    const half = lines.slice(0, 90).join("\n") + "\n";
    for (const c of chunks(half, 700)) panel.feedLines(c);
    await quiet();
    for (const c of chunks(lines.slice(90).join("\n"), 700)) panel.feedLines(c);
    panel.endOfStream();
    // The setting changed while the panel is open: the dashboard follows it
    // without being reopened. Light, then dark, so each is a change.
    try {
      await pinTheme(sent, "light");
      await pinTheme(sent, "dark");
    } finally {
      panel.dispose();
      await setTheme(undefined);
    }
    out.watched = portable(sent);
  }

  // A dashboard that loads after the run has ended: everything rides on init.
  {
    const text = fs.readFileSync(repo("tests", "fixtures", "logs", "plateau.log"), "utf-8");
    const { panel, ready, sent } = await opened();
    for (const c of chunks(text, 300)) panel.feedLines(c);
    panel.endOfStream();
    ready();
    out.reloaded = portable(sent);
    panel.dispose();
  }
  return out;
}

suite("What the panel sends its dashboard", () => {
  teardown(() => DashboardPanel.current?.dispose());

  test("is what panelMessages.golden.json holds", async function () {
    this.timeout(20000);
    const got = await recordings();

    // Each recording carries what the dashboard's test asserts on.
    const types = (k: string): Set<string> => new Set(got[k].map((m) => m.type));
    for (const t of [
      "init", "architecture", "metrics", "frame", "milestone", "complete", "themeChange",
    ]) {
      assert.ok(types("watched").has(t), `the watched run posted no ${t}`);
    }
    const themes = got.watched.flatMap((m) => (m.type === "themeChange" ? [m.theme] : []));
    assert.deepStrictEqual(themes, ["light", "dark"], "one themeChange per change of the setting");
    for (const k of Object.keys(got)) {
      assert.strictEqual(got[k].filter((m) => m.type === "init").length, 1, `${k}: one handshake`);
    }
    const reloadInit = got.reloaded.find((m) => m.type === "init");
    assert.ok(reloadInit && reloadInit.type === "init");
    assert.ok(reloadInit.snapshot.length > 0, "init carried no frames");
    assert.ok(reloadInit.warnings.length > 0, "init carried no warning");
    // The run had ended before the dashboard's handshake: its end follows
    // init, or the dashboard showed a finished run as live, with no grade.
    const order = got.reloaded.map((m) => m.type);
    assert.ok(order.lastIndexOf("complete") > order.indexOf("init"), order.join(","));

    const json = JSON.stringify(got, null, 1) + "\n";
    if (process.env.EPOCHIX_WRITE_PANEL_GOLDEN) {
      fs.writeFileSync(GOLDEN, json, "utf-8");
      return;
    }
    assert.ok(fs.existsSync(GOLDEN),
      "no panelMessages.golden.json: run with EPOCHIX_WRITE_PANEL_GOLDEN=1");
    const want = JSON.parse(fs.readFileSync(GOLDEN, "utf-8")) as unknown;
    assert.deepStrictEqual(JSON.parse(json), want,
      "the panel posts something new: write the golden again " +
      "(EPOCHIX_WRITE_PANEL_GOLDEN=1) and run the dashboard's vscode-bridge test");
  });
});
