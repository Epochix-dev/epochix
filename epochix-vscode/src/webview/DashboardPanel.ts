/**
 * DashboardPanel — WebView panel manager for the Epochix dashboard.
 *
 * Lifecycle
 * ---------
 * - `createOrShow()` opens or focuses the panel.
 * - `openLog()` opens a specific log file and feeds lines to the standalone engine.
 * - `feedLines()` is called by TerminalWatcher with buffered terminal output.
 * - Panel disposes itself when closed; sets `DashboardPanel.current = undefined`.
 */
import * as vscode from "vscode";
import * as fs from "fs";

import { buildWebviewHtml } from "./webview.html";
import type { ExtToWeb, RunSummaryMsg, StoryFrameMsg, WebToExt } from "./messages";
import type { ServerManager } from "../sidecar/ServerManager";
import * as path from "path";
import { persistLogFile } from "../sidecar/persistLog";
import { StatusBar } from "../statusBar";
import type { StandaloneEngine } from "./StandaloneEngine";
import { panelEngine } from "./panelEngine";
import { resolvedTheme, taskHint } from "../config";
import { watchGradeConfig, workspaceGradeConfig } from "../gradeConfigFile";
import { ReplayBuffer, regrade } from "./replay";
import { buildUrl, openExternalUrl } from "../util/uri";


export class DashboardPanel {
  static current: DashboardPanel | undefined;

  private readonly _panel: vscode.WebviewPanel;
  private _engine: StandaloneEngine | null;
  /** Set once the sidecar has persisted this run — the id the export routes need. */
  private _runId: string | undefined;

  /** The run currently on screen, for deep-linking out to a browser. */
  get runId(): string | undefined {
    return this._runId;
  }

  /** Export the run on screen, as the webview's own export buttons do. */
  exportRun(format: "html" | "pdf" | "md" | "json" | "gif"): void {
    this._handleExport(format, this._runId);
  }
  private _architectureSent = false;
  // Whether a log file or a terminal feeds this panel. Opened bare, nothing
  // will ever arrive; the webview then explains how to load something
  // instead of "Waiting for training data…" forever (issue #35).
  private _attached = false;
  // Fires when a watched terminal goes quiet; see feedLines.
  private _idleTimer: ReturnType<typeof setTimeout> | undefined;
  private _metricsSent = 0;
  // Milestones and warnings already in the webview. They were sent only
  // with init, so a watched run showed none that arose after the panel
  // opened, and none of the milestones a run ends with. Milestones are known
  // by seq and kind: the list is in the order reached, and the biggest jump
  // joins it at the end, in the middle.
  private _milestonesSent = new Set<string>();
  private _warningsSent = 0;
  // The run's end, once it has come. init does not carry it, so a dashboard
  // whose ready arrived after the run ended (an opened log is read while the
  // webview is still loading, and its own complete goes to a page that is not
  // listening yet) showed a finished run as live, with no final grade.
  private _summary: RunSummaryMsg | null = null;

  private _disposables: vscode.Disposable[] = [];
  private _sidecar: ServerManager | null;
  // What this panel's run was read from, so it can be read again when the
  // thresholds file changes.
  private _replay = new ReplayBuffer();
  private readonly _locale: string;
  private readonly _theme: "light" | "dark";

  private constructor(
    panel: vscode.WebviewPanel,
    extensionUri: vscode.Uri,
    sidecar: ServerManager | null,
    locale: string,
    theme: "light" | "dark",
  ) {
    this._panel = panel;
    this._sidecar = sidecar;
    this._locale = locale;
    this._theme = theme;

    // Standalone engine is used when no sidecar is available
    this._engine = sidecar
      ? null
      : panelEngine(locale);

    this._panel.webview.html = buildWebviewHtml({
      extensionUri,
      webview: this._panel.webview,
      sidecarUrl: sidecar ? `http://127.0.0.1:${sidecar.port}` : undefined,
      theme,
      locale,
    });

    this._panel.webview.onDidReceiveMessage(
      (msg: WebToExt) => this._handleWebMessage(msg),
      null,
      this._disposables,
    );

    this._panel.onDidDispose(() => this.dispose(), null, this._disposables);

    // A .epochix.yaml added or edited while a run is open re-grades it.
    this._disposables.push(watchGradeConfig(() => this._regrade()));

    // `epochix.theme` pins light or dark; only "auto" follows VS Code. The
    // panel used to ignore the setting entirely and always follow VS Code.
    vscode.window.onDidChangeActiveColorTheme(
      () => this._post({ type: "themeChange", theme: resolveTheme() }),
      null,
      this._disposables,
    );
    vscode.workspace.onDidChangeConfiguration(
      (e) => {
        if (e.affectsConfiguration("epochix.theme")) {
          this._post({ type: "themeChange", theme: resolveTheme() });
        }
      },
      null,
      this._disposables,
    );
  }

  // ── Factory methods ──────────────────────────────────────────────────────────

  static createOrShow(
    extensionUri: vscode.Uri,
    sidecar: ServerManager | null,
    locale = "en",
  ): DashboardPanel {
    if (DashboardPanel.current) {
      DashboardPanel.current._panel.reveal(vscode.ViewColumn.Beside);
      return DashboardPanel.current;
    }

    const theme = resolveTheme();
    const panel = vscode.window.createWebviewPanel(
      "epochix.dashboard",
      "Epochix",
      { viewColumn: vscode.ViewColumn.Beside, preserveFocus: true },
      {
        enableScripts: true,
        retainContextWhenHidden: true,
        localResourceRoots: [vscode.Uri.joinPath(extensionUri, "webview-dist")],
      },
    );

    DashboardPanel.current = new DashboardPanel(
      panel, extensionUri, sidecar, locale, theme,
    );
    return DashboardPanel.current;
  }

  static openLog(
    extensionUri: vscode.Uri,
    fileUri: vscode.Uri,
    sidecar: ServerManager | null,
    locale = "en",
  ): void {
    const panel = DashboardPanel.createOrShow(extensionUri, sidecar, locale);
    panel._attached = true;

    if (sidecar) {
      // Parse locally, then persist through the sidecar's public API so the
      // run lands in saved history.
      persistLogFile(sidecar, fileUri.fsPath, path.basename(fileUri.fsPath), locale)
        .then((runId) => {
          panel._runId = runId;
          panel._panel.webview.html = buildWebviewHtml({
            extensionUri,
            webview: panel._panel.webview,
            sidecarUrl: `http://127.0.0.1:${sidecar.port}/v/${runId}`,
            theme: resolveTheme(),
            locale,
          });
        })
        .catch((err: unknown) => {
          // The sidecar is unreachable (it died, never bound, or the port was
          // taken). We ship a complete standalone engine, so there is no
          // reason to fail here — degrade instead of leaving a dead panel
          // showing a raw ECONNREFUSED, which is what "Try a Demo Run" and
          // "Open Log File" both did when epochix was not on PATH.
          panel._degradeToStandalone(extensionUri, locale);
          panel._parseLogFile(fileUri.fsPath);
          void vscode.window.showWarningMessage(
            `Epochix: could not reach the Python engine (${describeSidecarError(err)}). ` +
              "Showing the story with the built-in engine instead — " +
              "everything works except saved run history.",
          );
        });
    } else {
      // Standalone: parse the file and push frames
      panel._parseLogFile(fileUri.fsPath);
    }
  }

  // ── Public methods ───────────────────────────────────────────────────────────

  /**
   * Feed buffered terminal text through the standalone engine.
   * Called by TerminalWatcher; no-op in sidecar mode.
   */
  feedLines(buffer: string): void {
    this._attached = true;
    if (!this._engine) return;
    this._replay.add(buffer);
    this._postFrames(this._engine.feed(buffer));
    // The engine samples up to 200 lines before choosing a parser, as the
    // Python pipeline does, so a short live run would draw nothing until it
    // ended. When the terminal goes quiet — between epochs — choose on what
    // has arrived (Python's IDLE_SNIFF_SECS).
    if (this._idleTimer !== undefined) clearTimeout(this._idleTimer);
    this._idleTimer = setTimeout(() => {
      this._idleTimer = undefined;
      if (this._engine) this._postFrames(this._engine.settle());
    }, IDLE_SETTLE_MS);
  }

  private _postFrames(frames: StoryFrameMsg[]): void {
    this._postArchitecture();
    this._postMetrics();
    for (const frame of frames) {
      this._post({ type: "frame", frame });
      StatusBar.update(frame);
    }
    this._postNews();
  }

  /** The milestones and warnings the engine raised since the last post. */
  private _postNews(): void {
    if (!this._engine) return;
    for (const milestone of this._engine.milestones()) {
      const key = `${milestone.seq}|${milestone.kind}`;
      if (this._milestonesSent.has(key)) continue;
      this._milestonesSent.add(key);
      this._post({ type: "milestone", milestone });
    }
    const warnings = this._engine.warnings();
    for (const warning of warnings.slice(this._warningsSent)) {
      this._post({ type: "warning", warning });
    }
    this._warningsSent = warnings.length;
  }

  /**
   * The watched terminal command has ended — commit whatever the engine is
   * still holding (a short run can finish before the format sniff settles) and
   * publish the run summary.
   */
  endOfStream(): void {
    if (!this._engine) return;
    this._replay.end();
    for (const frame of this._engine.flush()) {
      this._post({ type: "frame", frame });
      StatusBar.update(frame);
    }
    const summary = this._engine.finish();
    this._postNews();
    this._complete(summary);
  }

  // ── Private ──────────────────────────────────────────────────────────────────

  private _post(msg: ExtToWeb): void {
    void this._panel.webview.postMessage(msg);
  }

  private _handleWebMessage(msg: WebToExt): void {
    switch (msg.type) {
      case "ready":
        this._sendInit();
        break;
      case "export":
        this._handleExport(msg.format, msg.runId ?? this._runId, msg.metric);
        break;
      case "openExternal":
        // Must stay a string all the way down: opening this as a `Uri` is what
        // sent testers a bug report reading "%23%23%23 What looks wrong%3F".
        // See openExternalUrl — the webview builds the query, so nothing here
        // may re-encode it. `window.open` in a browser never did, which is why
        // testing only that path missed it.
        void openExternalUrl(msg.url);
        break;
      case "runCommand":
        // A webview may only trigger the empty-state commands, never an
        // arbitrary one: its content is ours, but its messages are input.
        if (ALLOWED_WEBVIEW_COMMANDS.has(msg.command)) {
          void vscode.commands.executeCommand(msg.command);
        }
        break;
      case "installSidecar":
        void openExternalUrl("https://github.com/epochix-dev/epochix#install");
        break;
      case "scrub":
        // Standalone engine: seek to seq
        this._engine?.scrubTo(msg.seq);
        break;
    }
  }

  private _handleExport(
    format: "html" | "pdf" | "md" | "json" | "gif",
    runId?: string,
    metric?: string,
  ): void {
    if (!this._sidecar) {
      void vscode.window.showInformationMessage(
        "Epochix: export needs the Python engine — the built-in engine renders " +
          "the story but cannot write files. Install it with: pip install 'epochix[gif]'",
      );
      return;
    }
    if (!runId) {
      // Previously this passed the literal string "current", on the assumption
      // that the server tracked an active run. It does not, so every export
      // 404'd. The id has to come from the run actually on screen.
      void vscode.window.showWarningMessage(
        "Epochix: this run was not saved to the Python engine, so it cannot be exported.",
      );
      return;
    }
    // The chosen series has to survive the trip out. Without it the extension
    // always exported the run's primary metric, so the picker offered choices
    // that changed nothing.
    // Opened as a string, not a Uri: same defect as the bug-report link. Most
    // metric names come through either way, which is what makes it worth
    // guarding — a name containing `#` or `?` arrives double-encoded and one
    // containing `&` is truncated at it, so the export quietly returns a
    // series nobody asked for.
    const base =
      `http://127.0.0.1:${this._sidecar.port}/api/export/` +
      `${encodeURIComponent(runId)}/${format}`;
    void openExternalUrl(metric ? buildUrl(base, { metric }) : base);
  }

  private _sendInit(): void {
    const hasSidecar = this._sidecar !== null;
    const snapshot: StoryFrameMsg[] = this._engine?.snapshot() ?? [];
    // Everything up to now rides on init; what follows is posted as it comes.
    this._milestonesSent = new Set(
      (this._engine?.milestones() ?? []).map((m) => `${m.seq}|${m.kind}`),
    );
    this._warningsSent = this._engine?.warnings().length ?? 0;
    this._post({
      type: "init",
      theme: this._theme,
      locale: this._locale,
      snapshot,
      milestones: this._engine?.milestones() ?? [],
      warnings: this._engine?.warnings() ?? [],
      // Must ride along with init: a separate message posted before the
      // webview finishes its ready handshake is simply dropped, which is why
      // the Network State panel stayed empty even once detection worked.
      architecture: this._engine?.architecture() ?? [],
      metrics: this._engine?.metrics() ?? [],
      hasSidecar,
      attached: this._attached,
      crossValidation: this._engine?.crossValidation() ?? null,
    });

    if (!hasSidecar) {
      this._post({ type: "installBanner", visible: true });
    }
    if (this._summary) this._post({ type: "complete", run: this._summary });
  }

  /** The run has ended: tell the webview, and every webview that loads later. */
  private _complete(summary: RunSummaryMsg | null): void {
    this._summary = summary;
    if (summary) this._post({ type: "complete", run: summary });
  }

  /**
   * Drop the sidecar and switch this panel to the built-in engine.
   *
   * Rebuilds the webview without a sidecar URL so it renders locally rather
   * than pointing an iframe at a server that is not answering.
   */
  private _degradeToStandalone(extensionUri: vscode.Uri, locale: string): void {
    this._sidecar = null;
    this._engine = panelEngine(locale);
    this._summary = null;
    this._panel.webview.html = buildWebviewHtml({
      extensionUri,
      webview: this._panel.webview,
      sidecarUrl: undefined,
      theme: resolveTheme(),
      locale,
    });
  }

  /** Send the detected model layers once, when they first appear. */
  /** Send metric events parsed since the last call. */
  private _postMetrics(): void {
    const all = this._engine?.metrics() ?? [];
    if (all.length <= this._metricsSent) return;
    const fresh = all.slice(this._metricsSent);
    this._metricsSent = all.length;
    this._post({ type: "metrics", metrics: fresh });
  }

  private _postArchitecture(): void {
    const arch = this._engine?.architecture() ?? [];
    if (!arch.length || this._architectureSent) return;
    this._architectureSent = true;
    this._post({ type: "architecture", architecture: arch });
  }

  private _parseLogFile(filePath: string): void {
    if (!this._engine) return;

    // Raw chunks, not readline: readline ends a line at a lone \r too, so every
    // progress-bar redraw ("\r 1/3 ... 0%\r 1/3 ... 100%") became its own line
    // and a YOLO epoch was recorded once per redraw. The engine splits on \n
    // and collapses redraws to their final state, as the Python ingester does.
    const stream = fs.createReadStream(filePath, { encoding: "utf-8" });

    stream.on("data", (chunk) => {
      this._replay.add(String(chunk));
      const frames = this._engine!.feed(String(chunk));
      for (const frame of frames) {
        this._post({ type: "frame", frame });
        StatusBar.update(frame);
      }
      this._postNews();
    });

    stream.on("end", () => {
      this._replay.end();
      // Commit anything still held back by the format sniff — a short log can
      // end before the engine ever became confident, and those lines would
      // otherwise never be drawn.
      for (const frame of this._engine!.flush()) {
        this._post({ type: "frame", frame });
        StatusBar.update(frame);
      }
      const summary = this._engine!.finish();
      this._postNews();
      this._complete(summary);
    });
  }

  /**
   * Read the open run again with the thresholds file as it is now, and send
   * the panel the result as a fresh start. With the Python server attached
   * the run on screen is a stored one and keeps its grades; the server reads
   * the file again for the next run.
   */
  private _regrade(): void {
    if (!this._engine || this._replay.empty) return;
    const again = regrade(this._replay, workspaceGradeConfig(), taskHint(), this._locale);
    if (again === null) {
      void vscode.window.setStatusBarMessage(
        "Epochix: grade thresholds changed — they apply from the next run (this one is too long to re-read).",
        6000,
      );
      return;
    }
    this._engine = again.engine;
    this._metricsSent = 0;
    this._architectureSent = false;
    // init sends the re-graded run's end after it, as it does on any reload.
    this._summary = again.summary;
    this._sendInit();
    const frames = again.engine.snapshot();
    if (frames.length) StatusBar.update(frames[frames.length - 1]);
    void vscode.window.setStatusBarMessage("Epochix: grade thresholds changed — run re-graded.", 4000);
  }

  dispose(): void {
    if (this._idleTimer !== undefined) clearTimeout(this._idleTimer);
    DashboardPanel.current = undefined;
    // Its run is gone from the screen; so is its grade from the status bar.
    StatusBar.clear();
    this._panel.dispose();
    for (const d of this._disposables) d.dispose();
    this._disposables = [];
  }
}

// ── helpers ───────────────────────────────────────────────────────────────────

/** Quiet time after which a live terminal's sample is enough to choose a parser. */
const IDLE_SETTLE_MS = 1500;

/** The only commands a webview message may run (the empty dashboard's buttons). */
export const ALLOWED_WEBVIEW_COMMANDS: ReadonlySet<string> = new Set([
  "epochix.tryDemo",
  "epochix.openLogFile",
  "epochix.watchTerminal",
]);

/**
 * Turn a Node socket error into something a person can act on.
 *
 * A newcomer clicking "Try a Demo Run" should never be shown
 * "Error: connect ECONNREFUSED 127.0.0.1:7860".
 */
export function describeSidecarError(err: unknown): string {
  const msg = err instanceof Error ? err.message : String(err);
  if (msg.includes("ECONNREFUSED")) return "the local server is not responding";
  if (msg.includes("ETIMEDOUT")) return "the local server timed out";
  if (msg.includes("ECONNRESET")) return "the connection was reset";
  return msg;
}

function resolveTheme(): "light" | "dark" {
  return resolvedTheme();
}
