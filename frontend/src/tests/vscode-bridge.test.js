/**
 * A frame from the extension's engine keeps the name of the series it is from.
 *
 * The bridge dropped it, so the dashboard fell back to the run's metric: once
 * a story moved from one series to another (YOLO's box_loss until the first
 * validation row, then mAP50) both were drawn and formatted as one.
 */
import fs from 'node:fs';
import path from 'node:path';
import { describe, it, expect, beforeAll, afterAll } from 'vitest';
import { mapFrame, startVscodeBridge } from '../vscode-bridge.js';
import { store } from '../store.js';

const REPO = path.resolve(__dirname, '../../..');

describe('mapFrame', () => {
  it('carries the frame\'s own metric', () => {
    const frame = mapFrame({
      seq: 3, epoch: 5, progress: 0.05, phase: 'awakening', grade: 'F',
      primaryMetricValue: 0.049, primaryMetric: 'mAP50', confidence: 0.4,
      narrative: 'x', taskType: 'detection',
    });
    expect(frame.primary_metric).toBe('mAP50');
    expect(frame.primary_metric_value).toBe(0.049);
  });
});

/**
 * The dashboard's side of the extension's protocol, fed what the real panel
 * posts.
 *
 * `startVscodeBridge` had never run in a test: the browser tests open the
 * server's dashboard, and VS Code's webview is out of reach of them. The
 * extension's `panelMessages.test.ts` drives the real panel and engine over
 * two logs and holds what they post to this golden; here it is replayed, in
 * order, through the bridge into the store the panels read. Each expectation
 * is read off the messages themselves.
 */
const GOLDEN = JSON.parse(fs.readFileSync(
  path.join(REPO, 'epochix-vscode/src/test/fixtures/panelMessages.golden.json'), 'utf8'));

function replay(messages) {
  for (const data of messages) window.dispatchEvent(new MessageEvent('message', { data }));
}

const ofType = (messages, type) => messages.filter((m) => m.type === type);
const initOf = (messages) => ofType(messages, 'init')[0];

/** Every frame the panel posted, in order, once each. */
function framesOf(messages) {
  const seen = new Map();
  for (const f of [...initOf(messages).snapshot, ...ofType(messages, 'frame').map((m) => m.frame)]) {
    if (!seen.has(f.seq)) seen.set(f.seq, f);
  }
  return [...seen.values()];
}

describe("the dashboard reading what the extension's panel sends", () => {
  const posted = [];
  const themes = [];

  beforeAll(() => {
    window.__EPOCHIX_VSCODE__ = { postMessage: (m) => posted.push(m) };
    expect(startVscodeBridge((t) => themes.push(t))).toBe(true);
  });
  afterAll(() => { delete window.__EPOCHIX_VSCODE__; });

  it('holds both recordings, with every message the bridge reads', () => {
    const types = new Set(GOLDEN.watched.map((m) => m.type));
    for (const t of ['init', 'architecture', 'metrics', 'frame', 'milestone', 'warning', 'complete', 'themeChange']) {
      expect(types.has(t), t).toBe(true);
    }
    expect(initOf(GOLDEN.reloaded).snapshot.length).toBeGreaterThan(0);
  });

  it('tells the host it is ready, once started', () => {
    expect(posted[0]).toEqual({ type: 'ready' });
  });

  for (const name of ['watched', 'reloaded']) {
    it(`holds the ${name} run as the panel told it`, () => {
      const messages = GOLDEN[name];
      replay(messages);
      const s = store.get();
      const want = framesOf(messages);

      expect(s.frames.map((f) => f.seq)).toEqual(want.map((f) => f.seq));
      expect(s.frames.map((f) => f.grade)).toEqual(want.map((f) => f.grade));
      expect(s.frames.map((f) => f.narrative)).toEqual(want.map((f) => f.narrative));
      expect(s.frames.map((f) => f.primary_metric_value)).toEqual(want.map((f) => f.primaryMetricValue));
      expect(s.currentFrame.seq).toBe(want.at(-1).seq);

      const metrics = [
        ...(initOf(messages).metrics ?? []),
        ...ofType(messages, 'metrics').flatMap((m) => m.metrics),
      ];
      expect(s.metrics).toEqual(metrics);

      const arch = ofType(messages, 'architecture')[0]?.architecture ?? null;
      expect(s.architecture).toEqual(arch);

      const key = (m) => `${m.seq}|${m.kind}`;
      const milestones = new Set([
        ...initOf(messages).milestones.map(key),
        ...ofType(messages, 'milestone').map((m) => key(m.milestone)),
      ]);
      expect(new Set(s.milestones.map(key))).toEqual(milestones);

      // The finished run: its letter, its summary, and the bands the frames
      // were graded against, for the learning curve's lines.
      const done = ofType(messages, 'complete').at(-1).run;
      expect(s.run.final_grade).toBe(done.finalGrade);
      expect(s.run.story_summary).toBe(done.storySummary);
      expect(s.run.task_type).toBe(done.taskType);
      expect(typeof s.run.finished_at).toBe('string');
      expect(s.run.config.grade_bands).toEqual(want.at(-1).gradeBands);
      expect(s.live).toBe(false);
      expect(s.attached).toBe(true);
      expect(themes.at(-1)).toBe(initOf(messages).theme);
    });
  }

  it('withdraws a warning its _cleared withdraws, and shows the one raised after', () => {
    const messages = GOLDEN.watched;
    const warnings = ofType(messages, 'warning').map((m) => m.warning);
    // The recording raises a plateau, withdraws it, and raises it again.
    expect(warnings.map((w) => w.kind)).toEqual(['plateau', 'plateau_cleared', 'plateau']);
    replay(messages);
    expect(store.get().warnings).toEqual([warnings[2].message]);
  });

  it('starts over on a repeated init rather than drawing the run twice', () => {
    replay(GOLDEN.reloaded);
    replay(GOLDEN.reloaded);
    expect(store.get().frames.map((f) => f.seq)).toEqual(framesOf(GOLDEN.reloaded).map((f) => f.seq));
  });

  it('follows the theme the panel sends when the setting changes', () => {
    // The panel posts a themeChange when `epochix.theme` changes while it is
    // open; the recording pins it to light, then dark.
    const sent = ofType(GOLDEN.watched, 'themeChange').map((m) => m.theme);
    expect(sent).toEqual(['light', 'dark']);
    themes.length = 0;
    replay(GOLDEN.watched);
    expect(themes.slice(-sent.length)).toEqual(sent);
  });

  it('ignores a message from any other frame', () => {
    replay(GOLDEN.reloaded);
    const before = store.get().frames.length;
    const other = document.createElement('iframe');
    document.body.appendChild(other);
    const forged = { ...ofType(GOLDEN.watched, 'frame')[0].frame, seq: 9999 };
    window.dispatchEvent(new MessageEvent('message', {
      data: { type: 'frame', frame: forged }, source: other.contentWindow,
    }));
    expect(store.get().frames.length).toBe(before);
    other.remove();
  });

  it('sends a scrub and a command back to the host', () => {
    replay(GOLDEN.reloaded);
    posted.length = 0;
    window.dispatchEvent(new CustomEvent('ms-scrub', { detail: { seq: 2 } }));
    expect(store.get().scrubEpoch).toBe(2);
    expect(store.get().currentFrame).toBe(store.get().frames[2]);
    window.dispatchEvent(new CustomEvent('ms-run-command', { detail: { command: 'epochix.openLog' } }));
    expect(posted).toEqual([{ type: 'scrub', seq: 2 }, { type: 'runCommand', command: 'epochix.openLog' }]);
    window.dispatchEvent(new CustomEvent('ms-scrub', { detail: { seq: -1 } }));
  });
});
