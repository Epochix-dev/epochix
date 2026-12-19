/**
 * Heuristic detector: does a block of terminal output look like an ML training run?
 *
 * Returns a 0.0–1.0 confidence score.  The extension opens the dashboard when
 * the score exceeds OPEN_THRESHOLD.
 */

import { withoutTestReport } from "../parsers/pytestReport";

const OPEN_THRESHOLD = 0.45;

// Strong signals — any one of these is probably ML training
const STRONG_PATTERNS: RegExp[] = [
  /Epoch\s+\d+\/\d+/,                           // PyTorch Lightning / Keras
  /\{'?loss'?\s*:/,                              // HuggingFace JSON row
  /^\s*\d+\/\d+\s+[\d.]+[GMK]?\s+[\d.]+/m,      // YOLO training row
  /train_loss\s+valid_loss/,                     // FastAI header
  /\bepoch\b.*\bloss\b/i,                        // generic "epoch … loss"
  /Training epoch/i,
  /Step\s+\d+.*loss=/i,
  // A run-long step bar carrying a value, as the step-bar parser reads it
  // (parsers/stepBar.ts): "steps:  33%|███▎ | 40/120 [00:28<00:57, avr_loss=0.0112]".
  // kohya-ss prints nothing else a signal here knew — its "epoch 1/10" is
  // lower-case and holds no loss — and scored 0.15: a LoRA run in the
  // terminal never opened the dashboard. Redraws are split by \r, not lines.
  /(?:^|\r)[ \t]{0,8}steps:[ \t]{1,8}\d{1,3}%\|[^|\r\n]{0,400}\|[ \t]{0,8}\d{1,12}\/\d{1,12}[ \t]{0,8}\[[^\]\r\n]{0,400}?[A-Za-z_]\w{0,63}=[-+]?\d/im,
  // Gradient boosting — XGBoost, LightGBM, CatBoost. A bracketed round number
  // followed by a "name:value" pair. Classical ML scored 0.15 here, below the
  // threshold, so an XGBoost run in the terminal never opened the dashboard
  // even though the Python side reads these logs fine.
  /^\s*\[\d+\]\s*\S+[-'\s]?\w*\s*:\s*[\d.]/m,
  /^\s*\d+:\s*learn:\s*[\d.]/m,                  // CatBoost
  // A counter and a named metric on the same line — "iter 18 rmse 12.26 r2
  // 0.99". Structurally the same claim as "epoch … loss", which is already
  // strong here; it was only regression and iteration-counted loops that had
  // no way to reach the threshold. Both halves are required, so an "iter 5"
  // in ordinary build output is not enough.
  /^\s*(?:iter|iteration|round)\s+\d+\b.*\b(?:loss|rmse|mae|mape|r2|acc|accuracy|auc|f1)\b/im,
  // Stable-Baselines3's table: an episode reward indented under its section,
  // "|    ep_rew_mean          | 25.8        |" (parsers/stableBaselines3.ts).
  // Its rows name no epoch and put no loss beside a colon, so a PPO run in a
  // terminal reached no signal here and never opened the dashboard.
  /^\| {4}ep_rew_mean {1,40}\| {0,4}[-+]?\d/m,
  // timm's train.py: "Train: 0 [  10/31 ( 35%)]  Loss: 2.52 (2.55)  …"
  // (parsers/progressMeter.ts). No "epoch" anywhere, and only a loss and a
  // learning rate to go on: a timm run scored 0.30 and never opened.
  /^Train: \d{1,7} \[[ \t]{0,9}\d{1,9}\/\d{1,9} \([ \t]{0,3}\d{1,3}%\)\][ \t]{1,8}Loss:[ \t]/m,
  // MLX-LM's table (parsers/mlxLm.ts): its header, or a row of it,
  // "    10    2.695 ▼       25      0.9k". No epoch, and a loss with no name
  // beside it: the recorded run never opened the dashboard.
  /^[ \t]{0,8}iter[ \t]{1,8}train_loss[ \t]{1,8}tok\/s[ \t]{1,8}tokens/m,
  /^[ \t]{0,12}\d{1,9}[ \t]{1,8}\d{1,9}\.\d{3} [▼▲][ \t]{1,12}[\d,]{1,12}[ \t]{1,12}[\d,.]{1,14}k/m,
  // Detectron2's row (parsers/detectron2.ts): a loss and a learning rate are
  // two signals of the three needed.
  /^\[\d{2}\/\d{2} \d{2}:\d{2}:\d{2} d2\.[\w.]{1,80}\]:[^\r\n]{0,80}? iter: \d{1,9} {1,4}total_loss: \d/m,
];

// Supporting signals — need several of these
const SOFT_PATTERNS: RegExp[] = [
  /loss\s*[=:]\s*[\d.e+-]+/i,
  /accuracy\s*[=:]\s*[\d.]+/i,
  /val_loss|val_acc|eval_loss/i,
  /learning_rate|lr\s*[=:]/i,
  /\d+\/\d+\s+\[=+/,                             // Keras progress bar
  /mAP|precision|recall/i,
  /perplexity/i,
  /EER|equal.error/i,
  // Regression, which had no signal here at all: a loop reporting RMSE and R²
  // scored zero and the dashboard never opened, though the parser reads it.
  /\b(rmse|mae|mape|r2|r_squared)\s*[=:\s]\s*[-\d.]/i,
  // An iteration counter, for code with no epochs (sklearn partial_fit loops,
  // hand-rolled solvers). Weak on its own — "iter 5" appears in plenty of
  // output — so it still needs two other signals to open anything.
  /^\s*(iter|iteration|round)\s+\d+\b/im,
];

/** Strip ANSI colour codes from terminal output. */
export function stripAnsi(text: string): string {
  // eslint-disable-next-line no-control-regex
  return text.replace(/\x1b\[[0-9;]*[mGKHFJ]/g, "");
}

/**
 * Sniff a tail of terminal output for ML training signals.
 *
 * @param text  Last N characters of terminal output (4096 bytes is fine).
 * @returns     0.0–1.0 confidence score.
 */
export function sniff(text: string): number {
  // pytest names metrics in its test ids and prints a failing test's source;
  // neither is a run (parsers/pytestReport.ts).
  const clean = withoutTestReport(stripAnsi(text));

  // Any strong signal → high confidence
  for (const pat of STRONG_PATTERNS) {
    if (pat.test(clean)) return 0.90;
  }

  // Count soft signals.
  //
  // Scored in integers and scaled at the end: `soft * 0.15` drifts in IEEE
  // (3 * 0.15 === 0.4499999999999999), so a log with exactly three soft signals
  // — loss=, accuracy=, val_loss, which is a completely ordinary key=value
  // training log — landed a hair UNDER the 0.45 threshold and the dashboard
  // never opened. It silently took four signals to trigger.
  const soft = SOFT_PATTERNS.filter((p) => p.test(clean)).length;
  return Math.min(soft * 15, 80) / 100;
}

/** Return true if the text looks like ML training (above threshold). */
export function isTraining(text: string): boolean {
  return sniff(text) >= OPEN_THRESHOLD;
}
