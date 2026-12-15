/**
 * The Engineer panel's second chart is titled by the metric it draws — the
 * story's metric, as the frames name it — never "Accuracy" by default.
 *
 * It read "Accuracy" for every run, and labelled whatever it drew "primary
 * metric": a real CatBoost run's unnamed score (an AUC, story metric
 * `val_score`) and its flat eval metric (`val_metric`) were both charted as
 * accuracy. Its stats table also kept its own lower-is-better list, which
 * lacked EER, MSE and FID: their "best" was the worst reading. And a run with
 * no loss still showed "best val ★" in the empty loss chart's legend.
 */
import fs from 'node:fs';
import path from 'node:path';
import { Chart } from 'chart.js';
import { describe, it, expect, beforeEach, afterEach } from 'vitest';

import { TechPanel } from '../panels/TechPanel.js';

const REPO = path.resolve(__dirname, '../../..');

/** A real CatBoost log's eval rows: `N:<TAB>test: X<TAB>best: …`. */
function catboostScores(name) {
  const text = fs.readFileSync(path.join(REPO, 'tests/fixtures/logs', name), 'utf8');
  const rows = [...text.matchAll(/^(\d{1,4}):\ttest: ([\d.]{1,12})\t/gm)];
  return rows.map((m) => ({ epoch: Number(m[1]), value: Number(m[2]) }));
}

function stateOf(points, metric, extraMetrics = []) {
  return {
    run: { primary_metric: 'val_loss' },   // a live run's creation-time placeholder
    frames: points.map((p, i) => ({
      seq: i, epoch: p.epoch, primary_metric: metric, primary_metric_value: p.value,
      grade: 'C-', phase: 'understanding',
    })),
    metrics: [
      ...points.map((p) => ({ canonical_key: metric, epoch: p.epoch, value: p.value })),
      ...extraMetrics,
    ],
  };
}

/** A 2D context that accepts every call Chart.js makes and draws nothing. */
function inertContext(canvas) {
  const handler = {
    get(target, prop) {
      if (prop === 'canvas') return canvas;
      if (prop === 'measureText') return () => ({ width: 10 });
      if (prop in target) return target[prop];
      return () => new Proxy({}, handler);
    },
    set(target, prop, value) { target[prop] = value; return true; },
  };
  return new Proxy({}, handler);
}

async function mount(state) {
  const panel = new TechPanel({ get: () => state, subscribe: () => () => {} });
  await panel.mount();
  return panel;
}

function metricChart() {
  return Chart.getChart(document.getElementById('accuracy-chart'));
}

beforeEach(() => {
  globalThis.ResizeObserver = class { observe() {} unobserve() {} disconnect() {} };
  HTMLCanvasElement.prototype.getContext = function getContext() { return inertContext(this); };
  document.body.innerHTML = `
    <canvas id="loss-chart"></canvas>
    <canvas id="accuracy-chart"></canvas>
    <canvas id="gap-chart"></canvas>
    <div><canvas id="lr-chart"></canvas></div>
    <div id="tech-stats"></div>`;
});

afterEach(() => {
  for (const id of ['loss-chart', 'accuracy-chart', 'gap-chart', 'lr-chart']) {
    Chart.getChart(document.getElementById(id))?.destroy();
  }
});

describe("the Engineer panel's metric chart", () => {
  it('reads the real CatBoost runs', () => {
    expect(catboostScores('catboost_real_classifier.log')).toHaveLength(60);
    expect(catboostScores('catboost_real_flat_auc.log')).toHaveLength(30);
  });

  it("titles CatBoost's unnamed score by its name, not Accuracy", async () => {
    await mount(stateOf(catboostScores('catboost_real_classifier.log'), 'val_score'));
    const chart = metricChart();
    expect(chart.options.plugins.title.text).not.toMatch(/accuracy/i);
    expect(chart.options.plugins.title.text).toBe('Val score');
    const labels = chart.data.datasets.map((d) => d.label);
    expect(labels).toEqual(['val score', 'best val score ★']);
    // The series drawn is the run's own: 0.9790 → 0.9925.
    expect(chart.data.datasets[0].data[0]).toBeCloseTo(0.9790356, 6);
  });

  it('names no series the run did not report', async () => {
    await mount(stateOf(catboostScores('catboost_real_classifier.log'), 'val_score'));
    // No loss in a CatBoost AUC log: no "best val ★", no "val − train loss".
    for (const id of ['loss-chart', 'gap-chart']) {
      expect(Chart.getChart(document.getElementById(id)).data.datasets).toEqual([]);
    }
  });

  it("titles CatBoost's flat eval metric by its name, not Accuracy", async () => {
    await mount(stateOf(catboostScores('catboost_real_flat_auc.log'), 'val_metric'));
    const chart = metricChart();
    expect(chart.options.plugins.title.text).toBe('Val metric');
    expect(chart.data.datasets.map((d) => d.label).join(' ')).not.toMatch(/accuracy|primary/i);
  });

  it('marks no best reading where the name does not say which way is better', async () => {
    // `val_metric` says nothing about its direction: the highest reading was
    // starred "best" all the same.
    await mount(stateOf(catboostScores('catboost_real_flat_auc.log'), 'val_metric'));
    expect(metricChart().data.datasets.map((d) => d.label)).toEqual(['val metric']);
  });

  it('stars the best reading of a metric the engine pins (score: higher)', async () => {
    await mount(stateOf(catboostScores('catboost_real_classifier.log'), 'val_score'));
    const star = metricChart().data.datasets.find((d) => d.label === 'best val score ★');
    const at = star.data.findIndex((v) => v != null);
    const smoothed = metricChart().data.datasets[0].data;
    expect(star.data[at]).toBe(Math.max(...smoothed));
  });

  it('keeps Accuracy for a run told on validation accuracy', async () => {
    const points = [0.61, 0.7, 0.78].map((value, epoch) => ({ epoch, value }));
    const train = [0.65, 0.76, 0.85].map((value, epoch) => ({ canonical_key: 'accuracy', epoch, value }));
    await mount(stateOf(points, 'val_accuracy', train));
    const chart = metricChart();
    expect(chart.options.plugins.title.text).toBe('Accuracy');
    expect(chart.data.datasets.map((d) => d.label)).toEqual(['train acc', 'val acc', 'best val acc ★']);
  });

  it('draws the accuracy it was given beside a story told on val loss', async () => {
    const points = [0.9, 0.6, 0.5].map((value, epoch) => ({ epoch, value }));
    const acc = [0.6, 0.7, 0.8].map((value, epoch) => ({ canonical_key: 'val_accuracy', epoch, value }));
    await mount(stateOf(points, 'val_loss', acc));
    expect(metricChart().options.plugins.title.text).toBe('Accuracy');
  });

  it('marks the lowest reading best for a lower-is-better story metric', async () => {
    const points = [7.1, 5.2, 5.9].map((value, epoch) => ({ epoch, value }));
    await mount(stateOf(points, 'MAE'));
    const chart = metricChart();
    expect(chart.options.plugins.title.text).toBe('MAE');
    const star = chart.data.datasets.find((d) => d.label === 'best MAE ★');
    expect(star.data.findIndex((v) => v != null)).toBe(1);
  });
});

/**
 * A real Ultralytics run (coco8, 3 epochs): each epoch's training row
 * (`1/3  0G  box cls dfl …`, the first drawing of its bar) and the `all` row
 * of the validation after it (P, R, mAP50, mAP50-95).
 */
function ultralyticsRun() {
  const text = fs.readFileSync(path.join(REPO, 'tests/fixtures/logs/yolo_real_ultralytics.log'), 'utf8');
  const train = new Map();
  for (const m of text.matchAll(/ {2,12}(\d{1,3})\/3 {1,12}\S{1,8} {1,12}([\d.]{1,10}) {1,12}([\d.]{1,10}) {1,12}([\d.]{1,10}) /g)) {
    if (!train.has(Number(m[1]))) train.set(Number(m[1]), m.slice(2, 5).map(Number));
  }
  const val = [...text.matchAll(/^ {2,40}all {1,12}\d{1,6} {1,12}\d{1,6} {1,12}([\d.]{1,8}) {1,12}([\d.]{1,8}) {1,12}([\d.]{1,8}) {1,12}([\d.]{1,8})$/gm)]
    .map((m) => m.slice(1, 5).map(Number));
  const metrics = [];
  const points = [];
  for (const [epoch, [box, cls, dfl]] of train) {
    const [p, r, map50, map] = val[epoch - 1];
    metrics.push(
      { canonical_key: 'box_loss', epoch, value: box },
      { canonical_key: 'cls_loss', epoch, value: cls },
      { canonical_key: 'dfl_loss', epoch, value: dfl },
      { canonical_key: 'precision', epoch, value: p },
      { canonical_key: 'recall', epoch, value: r },
      { canonical_key: 'mAP50', epoch, value: map50 },
    );
    points.push({ epoch, value: map });
  }
  return { points, metrics };
}

describe("the Engineer panel on a detection run", () => {
  it('reads the real Ultralytics run', () => {
    const { points, metrics } = ultralyticsRun();
    expect(points.map((p) => p.value)).toEqual([0.448, 0.448, 0.432]);
    expect(metrics.filter((m) => m.canonical_key === 'box_loss').map((m) => m.value))
      .toEqual([1.135, 1.175, 0.9474]);
  });

  it('draws the loss components the log printed, and no total it did not', async () => {
    const { points, metrics } = ultralyticsRun();
    await mount(stateOf(points, 'mAP', metrics));
    const loss = Chart.getChart(document.getElementById('loss-chart'));
    // Their sum was drawn as "train loss": Ultralytics prints no total.
    expect(loss.data.datasets.map((d) => d.label)).toEqual(['box', 'cls', 'dfl']);
  });

  it('says the gap cannot be drawn rather than charting precision − recall', async () => {
    const { points, metrics } = ultralyticsRun();
    await mount(stateOf(points, 'mAP', metrics));
    const gap = Chart.getChart(document.getElementById('gap-chart'));
    expect(gap.data.datasets).toEqual([]);
    expect(gap.options.plugins.title.text).toBe('Overfitting gap: no train and val loss in this log');
  });

  it('draws the gap, under its own title, when the log has both losses', async () => {
    const points = [0.9, 0.6, 0.5].map((value, epoch) => ({ epoch, value }));
    const train = [0.8, 0.5, 0.3].map((value, epoch) => ({ canonical_key: 'train_loss', epoch, value }));
    await mount(stateOf(points, 'val_loss', train));
    const gap = Chart.getChart(document.getElementById('gap-chart'));
    expect(gap.options.plugins.title.text).toBe('Overfitting gap (val − train)');
    expect(gap.data.datasets.map((d) => d.label)).toEqual(['val − train loss']);
  });
});

describe("the Engineer panel's stats table", () => {
  it('takes lower-is-better from the shared list: the best EER is the lowest', async () => {
    const points = [0.3, 0.2, 0.25].map((value, epoch) => ({ epoch, value }));
    await mount(stateOf(points, 'EER'));
    const row = [...document.querySelectorAll('#tech-stats tbody tr')]
      .find((tr) => tr.querySelector('.ts-key').textContent === 'EER');
    expect(row.querySelector('.ts-best').textContent).toBe('0.2000');
    expect(row.querySelector('.ts-ep').textContent).toBe('ep 1');
  });

  it('names no best reading for a metric whose name does not say which way is better', async () => {
    const lr = [1e-3, 5e-4, 1e-4].map((value, epoch) => ({ canonical_key: 'lr', epoch, value }));
    await mount(stateOf(catboostScores('catboost_real_flat_auc.log'), 'val_metric', lr));
    const rows = Object.fromEntries([...document.querySelectorAll('#tech-stats tbody tr')]
      .map((tr) => [tr.querySelector('.ts-key').textContent, tr]));
    for (const name of ['val metric', 'learning rate']) {
      expect(rows[name].querySelector('.ts-best').textContent, name).toBe('—');
      expect(rows[name].querySelector('.ts-ep').textContent, name).toBe('—');
    }
    // The latest reading is a measurement, and stays.
    expect(rows['learning rate'].children[1].textContent).toBe('0.0001');
  });
});
