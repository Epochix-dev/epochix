/**
 * An open panel re-grades its run when the workspace's `.epochix.yaml` is
 * written, edited or removed.
 *
 * `regrade()` was tested (liveThresholds.test.ts) and the watcher was tested,
 * but the panel's own reaction, `DashboardPanel._regrade`, had never run in a
 * test: coverage of the extension host found it never entered. These drive it
 * the way a person does: a run open in the panel, a file written into the
 * open folder, and what the panel posts to its webview afterwards.
 */
import * as assert from "assert";
import * as fs from "fs";
import * as path from "path";

import * as vscode from "vscode";

import { workspaceGradeConfigFile } from "../../gradeConfigFile";
import { DashboardPanel } from "../../webview/DashboardPanel";
import { ReplayBuffer } from "../../webview/replay";
import type { ExtToWeb, RunSummaryMsg, StoryFrameMsg, WebToExt } from "../../webview/messages";

const EXT_ID = "epochix.epochix";

// Anything under 99.5% accuracy is an F: nothing a real run reaches by accident.
const STRICT = [
  "version: 1",
  "grade_thresholds:",
  "  classification:",
  '    "A+": 0.999',
  "    A: 0.998",
  "    B: 0.997",
  "    C: 0.996",
  "    D: 0.995",
  "    F: 0.0",
  "",
].join("\n");

const LOG =
  [0.58, 0.66, 0.74, 0.82, 0.9]
    .map((v, i) => `Epoch ${i + 1}/5 train_loss=${(1 / (i + 1)).toFixed(3)} val_accuracy=${v}`)
    .join("\n") + "\n";

interface Inner {
  _handleWebMessage(msg: WebToExt): void;
  _post(msg: ExtToWeb): void;
  _replay: ReplayBuffer;
  _engine: { snapshot(): StoryFrameMsg[] } | null;
}

function folder(): string {
  const open = vscode.workspace.workspaceFolders?.[0]?.uri.fsPath;
  assert.ok(open, "the workspace suite runs with a folder open (runTest.ts)");
  return open;
}

function thresholdsFile(): string {
  return path.join(folder(), ".epochix.yaml");
}

/**
 * What happened, in order, with the time and whether the thresholds file was
 * there at that moment: the test's own writes and removals, each file event
 * VS Code delivered for it, and each init or complete the panel posted. It is
 * put in the failure message, which is how issue 280 was read.
 */
const timeline: string[] = [];
let t0 = Date.now();

function note(what: string): void {
  const there = fs.existsSync(thresholdsFile()) ? "file" : "none";
  timeline.push(`${String(Date.now() - t0).padStart(6)}ms ${there} ${what}`);
}

function gradeOf(m: ExtToWeb): string {
  if (m.type === "init") return ` [${m.snapshot.map((f) => f.grade).join(" ")}]`;
  if (m.type === "complete") return ` ${m.run.finalGrade}`;
  return "";
}

async function opened(): Promise<{ panel: DashboardPanel; inner: Inner; sent: ExtToWeb[] }> {
  const ext = vscode.extensions.getExtension(EXT_ID);
  assert.ok(ext);
  await ext.activate();
  DashboardPanel.current?.dispose();
  const panel = DashboardPanel.createOrShow(ext.extensionUri, null, "en");
  const inner = panel as unknown as Inner;
  const sent: ExtToWeb[] = [];
  inner._post = (m) => {
    sent.push(m);
    if (m.type === "init" || m.type === "complete") note(`panel posted ${m.type}${gradeOf(m)}`);
  };
  // The test host loads the real dashboard, whose own ready arrives whenever it
  // finishes loading, and on ready the panel sends the whole run again with its
  // grades as they stand. On a Mac it arrived after the test removed the file
  // and before that removal's re-grade, so the strict grades were read as the
  // answer (issue 280). Only the test's own handshake reaches the panel, as in
  // panelMessages.test.ts.
  const handle = inner._handleWebMessage.bind(panel);
  inner._handleWebMessage = () => undefined;
  handle({ type: "ready" });
  // VS Code's file watcher takes a moment to start: a file written in the
  // first instant after the panel opens is not seen (as in
  // liveThresholds.test.ts). A person's save comes later than that.
  await pause(1000);
  return { panel, inner, sent };
}

function feed(panel: DashboardPanel, text: string): void {
  // In pieces, as a terminal delivers it.
  for (let i = 0; i < text.length; i += 37) panel.feedLines(text.slice(i, i + 37));
}

const pause = (ms: number): Promise<void> => new Promise((r) => setTimeout(r, ms));

async function waitFor(predicate: () => boolean, ms: number): Promise<boolean> {
  const start = Date.now();
  while (!predicate()) {
    if (Date.now() - start > ms) return false;
    await pause(50);
  }
  return true;
}

/** The `init` and `complete` the panel posted after index `from`. */
function since(sent: ExtToWeb[], from: number): { init?: StoryFrameMsg[]; complete?: RunSummaryMsg } {
  const out: { init?: StoryFrameMsg[]; complete?: RunSummaryMsg } = {};
  for (const m of sent.slice(from)) {
    if (m.type === "init") out.init = m.snapshot;
    if (m.type === "complete") out.complete = m.run;
  }
  return out;
}

const grades = (frames: StoryFrameMsg[]): string[] => [...new Set(frames.map((f) => f.grade))];

suite("An open panel re-grades when .epochix.yaml changes", () => {
  let events: vscode.FileSystemWatcher | undefined;

  suiteSetup(() => {
    events = vscode.workspace.createFileSystemWatcher(
      new vscode.RelativePattern(vscode.Uri.file(folder()), ".epochix.yaml"),
    );
    events.onDidCreate(() => note("event: create"));
    events.onDidChange(() => note("event: change"));
    events.onDidDelete(() => note("event: delete"));
    // The file is looked for from the folder up, then in ~/.epochix. One
    // already there would grade these runs before the test writes its own.
    assert.strictEqual(
      workspaceGradeConfigFile(),
      null,
      "a .epochix.yaml above the test folder or in ~/.epochix would decide these grades",
    );
  });

  suiteTeardown(() => {
    events?.dispose();
  });

  teardown(async () => {
    DashboardPanel.current?.dispose();
    fs.rmSync(thresholdsFile(), { force: true });
    // Let the removal's events pass before the next panel watches.
    await pause(1000);
  });

  test("a finished run is told again, and its summary graded again", async function () {
    this.timeout(30_000);
    const { panel, sent } = await opened();
    t0 = Date.now();
    timeline.length = 0;
    feed(panel, LOG);
    panel.endOfStream();
    const first = sent.find((m) => m.type === "complete");
    assert.ok(first && first.type === "complete");
    assert.strictEqual(first.run.finalGrade, "A", "premise: 90% is an A built in");
    const frames = sent.flatMap((m) => (m.type === "frame" ? [m.frame] : []));
    assert.strictEqual(frames.length, 5);

    // Written into the open folder, as a person saves it.
    let mark = sent.length;
    fs.writeFileSync(thresholdsFile(), STRICT, "utf8");
    note("test wrote the file");
    assert.ok(
      await waitFor(() => since(sent, mark).complete !== undefined, 10_000),
      "the panel did not re-grade when the file was written",
    );
    const strict = since(sent, mark);
    assert.ok(strict.init, "a re-graded run is sent whole, as a fresh start");
    assert.deepStrictEqual(
      strict.init.map((f) => f.primaryMetricValue),
      frames.map((f) => f.primaryMetricValue),
      "the same readings, read again",
    );
    assert.deepStrictEqual(grades(strict.init), ["F"]);
    assert.strictEqual(strict.complete?.finalGrade, "F");

    // Removed: the built-in thresholds again.
    mark = sent.length;
    fs.rmSync(thresholdsFile());
    note("test removed the file");
    assert.ok(
      await waitFor(() => since(sent, mark).complete !== undefined, 10_000),
      "the panel did not re-grade when the file was removed",
    );
    const builtIn = since(sent, mark);
    assert.deepStrictEqual(
      builtIn.init?.map((f) => f.grade),
      frames.map((f) => f.grade),
      `back to the grades it was first told with\n${timeline.join("\n")}`,
    );
    assert.strictEqual(builtIn.complete?.finalGrade, "A");
  });

  test("a run still going is told again, and not finished", async function () {
    this.timeout(30_000);
    const { panel, sent } = await opened();
    feed(panel, LOG);
    // The terminal goes quiet; the panel reads what has come.
    assert.ok(
      await waitFor(() => sent.filter((m) => m.type === "frame").length === 5, 10_000),
      "the live run was not told",
    );

    const mark = sent.length;
    fs.writeFileSync(thresholdsFile(), STRICT, "utf8");
    assert.ok(
      await waitFor(() => since(sent, mark).init !== undefined, 10_000),
      "the panel did not re-grade the live run",
    );
    const after = since(sent, mark);
    assert.strictEqual(after.init?.length, 5);
    assert.deepStrictEqual(grades(after.init ?? []), ["F"]);
    // Still going: no summary, until the run itself ends.
    await pause(1000);
    assert.strictEqual(since(sent, mark).complete, undefined);
    panel.endOfStream();
    assert.strictEqual(since(sent, mark).complete?.finalGrade, "F");
  });

  test("a run too long to keep is left as it was told", async function () {
    this.timeout(30_000);
    const { panel, inner, sent } = await opened();
    // The panel keeps 32 MB of a run; a smaller limit stands in for a longer run.
    inner._replay = new ReplayBuffer(100);
    feed(panel, LOG);
    panel.endOfStream();
    assert.strictEqual(inner._replay.complete, false, "premise: the run was too long to keep");
    const before = inner._engine?.snapshot().map((f) => f.grade) ?? [];
    assert.strictEqual(before.length, 5);
    assert.strictEqual(before[4], "A", "premise: 90% is an A built in");

    // What the panel says instead, so that a watcher that never fired cannot
    // pass for a panel that chose not to re-read.
    const said: string[] = [];
    const window = vscode.window as unknown as { setStatusBarMessage: (text: string, ms: number) => unknown };
    const original = window.setStatusBarMessage;
    window.setStatusBarMessage = (text: string, ms: number) => {
      said.push(text);
      return original.call(vscode.window, text, ms);
    };
    try {
      const mark = sent.length;
      fs.writeFileSync(thresholdsFile(), STRICT, "utf8");
      assert.ok(
        await waitFor(() => said.length > 0, 10_000),
        "the panel did not react to the file",
      );
      assert.deepStrictEqual(said, [
        "Epochix: grade thresholds changed — they apply from the next run (this one is too long to re-read).",
      ]);
      assert.deepStrictEqual(since(sent, mark), {}, "part of a run was re-read");
      assert.deepStrictEqual(inner._engine?.snapshot().map((f) => f.grade), before);
    } finally {
      window.setStatusBarMessage = original;
    }
  });
});
