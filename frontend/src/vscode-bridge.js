/**
 * vscode-bridge.js — data path for the VS Code extension's *standalone* webview.
 *
 * When the extension has no Python sidecar it parses logs in-process
 * (StandaloneEngine) and pushes frames over `postMessage` instead of WebSocket.
 * The host injects `window.__EPOCHIX_VSCODE__ = acquireVsCodeApi()` before this runs.
 *
 * The host protocol is camelCase (see epochix-vscode/src/webview/messages.ts);
 * the store speaks the server's snake_case frame shape — so we translate here.
 * The engine's metric events and detected layers come as their own messages
 * (`metrics`, `architecture`), not on the frames.
 */
import { store, pushFrame, pushMilestone, pushWarning, scrubTo } from './store.js';

/** Map a host StoryFrameMsg (camelCase) → the store's frame shape (snake_case). */
export function mapFrame(f) {
  return {
    seq: f.seq,
    epoch: f.epoch,
    // What that number counts: an epoch, a step, an iteration, a round.
    counter: f.counter ?? null,
    progress: f.progress,
    phase: f.phase,
    grade: f.grade,
    primary_metric_value: f.primaryMetricValue,
    // The series this value belongs to. Dropped, the dashboard fell back to
    // the run's metric and formatted a box_loss frame as mAP50.
    primary_metric: f.primaryMetric,
    confidence: f.confidence,
    // Why the letter deserves less weight (few readings, still improving).
    grade_note: f.gradeNote ?? null,
    // How the letter was reached: fixed thresholds, or improvement.
    grade_basis: f.gradeBasis ?? null,
    narrative: f.narrative,
    task_type: f.taskType,
  };
}

/**
 * Wire up the postMessage data path. Returns true if running inside the
 * VS Code webview (and the bridge took over), false otherwise.
 * @param {(theme: string) => void} applyTheme
 */
/**
 * Keep the bands a frame's letter was graded on where the server's runs keep
 * them (run.config.grade_bands), for the learning curve's lines.
 *
 * Read from live frames only, a dashboard that loaded after the run had
 * frames (an opened log, a reload) drew the curve without them: init's
 * snapshot carries the same frames.
 */
function gradeBandsFrom(frame) {
  if (!('gradeBands' in frame)) return;
  const run = store.get().run ?? {};
  const bands = frame.gradeBands ?? undefined;
  if (JSON.stringify(run.config?.grade_bands) !== JSON.stringify(bands)) {
    store.set({ run: { ...run, config: { ...(run.config ?? {}), grade_bands: bands } } });
  }
}

export function startVscodeBridge(applyTheme) {
  const vscode = window.__EPOCHIX_VSCODE__;
  if (!vscode) return false;

  window.addEventListener('message', (ev) => {
    // Only the host that embedded us may drive the dashboard. Two senders are
    // legitimate: the extension host, whose webview.postMessage arrives with a
    // null source, and the webview page itself when we run in its iframe
    // (sidecar mode), which is window.parent.
    //
    // Deliberately a source check rather than an origin check: in a webview the
    // origin is an opaque vscode-webview://<uuid> that changes per session, so
    // an allow-list of origins would either be wrong or be `*`. What actually
    // needs excluding is a *different* frame — a nested iframe or an opener
    // posting messages in to forge run data — and identity catches that
    // regardless of scheme.
    if (ev.source && ev.source !== window.parent && ev.source !== window) return;

    const msg = ev.data;
    if (!msg || !msg.type) return;

    switch (msg.type) {
      case 'init':
        if (msg.theme) applyTheme(msg.theme);
        store.set({
          run: null,
          live: !msg.hasSidecar,
          host: 'vscode',
          crossValidation: msg.crossValidation ?? null,
          // Whether a log or terminal feeds this panel. Opened bare, nothing
          // will ever arrive, and the panel must say so rather than wait.
          attached: msg.attached !== false,
          connected: true,
          // init replays the WHOLE snapshot, so the stream must be cleared
          // first. Without this a second init (a reload, a theme change, any
          // repeated ready handshake) appended the run on top of itself — the
          // phase journey then drew every phase twice, with the same epoch
          // ranges repeated.
          frames: [],
          milestones: [],
          warnings: [],
          warningKinds: new Map(),
          warningLog: [],
          currentFrame: null,
          metrics: Array.isArray(msg.metrics) ? msg.metrics : [],
          architecture: Array.isArray(msg.architecture) && msg.architecture.length
            ? msg.architecture
            : null,
          activations: null,
        });
        for (const f of msg.snapshot ?? []) {
          gradeBandsFrom(f);
          pushFrame(mapFrame(f));
        }
        for (const m of msg.milestones ?? []) pushMilestone(m);
        for (const w of msg.warnings ?? []) {
          if (w) pushWarning(w);
        }
        break;

      case 'frame':
        if (msg.frame) {
          if (!store.get().attached) store.set({ attached: true });
          gradeBandsFrom(msg.frame);
          pushFrame(mapFrame(msg.frame));
        }
        break;

      // Raw metric events. Diagnostics, metric spread, histograms and the
      // learning-rate chart all read store.metrics, and standalone mode never
      // sent any — so those panels read "Diagnostics appear once metrics
      // arrive…" forever, including on the bundled demo.
      case 'metrics':
        if (Array.isArray(msg.metrics) && msg.metrics.length) {
          store.set({ metrics: [...store.get().metrics, ...msg.metrics] });
        }
        break;

      // Standalone mode detects the model summary itself; without this the
      // Network State panel stayed empty even for logs that carry one.
      case 'architecture':
        if (Array.isArray(msg.architecture) && msg.architecture.length) {
          store.set({ architecture: msg.architecture });
        }
        break;

      case 'milestone':
        if (msg.milestone) pushMilestone(msg.milestone);
        break;

      case 'warning':
        if (msg.warning) pushWarning(msg.warning);
        break;

      case 'complete': {
        const r = msg.run ?? {};
        store.set({
          run: {
            id: r.id,
            name: r.name,
            task_type: r.taskType,
            final_grade: r.finalGrade,
            story_summary: r.storySummary,
            finished_at: new Date().toISOString(),
            // The grade bands the frames brought (see 'frame' above).
            config: store.get().run?.config,
          },
          crossValidation: r.crossValidation ?? store.get().crossValidation ?? null,
          live: false,
          connected: false,
        });
        break;
      }

      case 'themeChange':
        if (msg.theme) applyTheme(msg.theme);
        break;

      default:
        break;
    }
  });

  // The empty panel's buttons: run one of the host's own commands.
  window.addEventListener('ms-run-command', (ev) => {
    const command = ev.detail?.command;
    if (typeof command === 'string') vscode.postMessage({ type: 'runCommand', command });
  });

  // Re-broadcast scrub requests from the UI back to the host engine.
  window.addEventListener('ms-scrub', (ev) => {
    const seq = ev.detail?.seq;
    if (typeof seq === 'number') {
      scrubTo(seq);
      vscode.postMessage({ type: 'scrub', seq });
    }
  });

  // Tell the host we're ready to receive the snapshot.
  vscode.postMessage({ type: 'ready' });
  return true;
}
