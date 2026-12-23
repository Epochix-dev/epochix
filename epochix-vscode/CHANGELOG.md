# Changelog — Epochix (VS Code Extension)

Notable changes to the extension. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project
follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

The extension version tracks the Python package; bug fixes in the shared
frontend ship to both at once.

**This file stopped being updated after 0.2.0.** Every release from 0.2.1 to
0.7.15 is recorded in the
[project changelog](https://github.com/epochix-dev/epochix/blob/main/CHANGELOG.md),
which covers the extension too; entries here resume with 0.7.16.

---

## [Unreleased]

### Added

- **A jump in the loss is warned about, even when it is not a divergence.** A
  training or validation loss more than 1.5 times the highest of the 5
  readings before it raises a warning with both values, withdrawn once the
  loss is back where it was. Until now only a tenfold jump was mentioned.

## [0.7.47] — 2026-12-20

### Fixed

- **A diverged Detectron2 run says so**, at the iteration it broke, instead
  of being told as finished. A printed dict's `'loss_cls': np.float64(nan)`
  is read as the NaN it is.
- **A run whose log ends in a crash ends on "Training stopped on an error"**,
  naming the exception, not on "Training completed.", and the timeline's last
  card says so.

## [0.7.46] — 2026-12-19

### Added

- **Detectron2's logs are read**, the console's and `output/log.txt`: the
  losses by iteration, and each evaluation's results (`mAP`, `mAP50`).
- **MLX-LM's training table is read**: the training and validation loss, by
  iteration. Both open the dashboard when run in a terminal: a Detectron2 row
  and MLX-LM's table name no epoch, and the detector looked for one.

## [0.7.45] — 2026-12-16

### Added

- **Ultralytics' `results.csv` is read**, and told as the console output of
  the same run is. A file named `results.csv` has **Open with Epochix** in the
  explorer, and the open dialog lists CSV files.
- **Keras's and PyTorch Lightning's `CSVLogger` files are read**, each
  recorded with the console output of the same run and told as it is (from
  Keras's file, one epoch lower: it counts from 0).
- **The Hugging Face Trainer's `trainer_state.json` is read**, and told as
  the console output of the same run is. A file of that name has **Open with
  Epochix** in the explorer, and the open dialog lists JSON files.

### Fixed

- **MMEngine's iteration-counted runs are read**, told by iteration; their
  `Iter(train)` rows were read by nothing.
- **Lightning's console is read for the logged `train_loss`**, not the
  running `loss=` Lightning 1.x puts on its progress bar beside it.
- **Lightning's console tells each epoch's validation and training metrics
  together.** Every drawing of a finished epoch's bar on a line is read, not
  only the last, which could show this epoch's validation beside the epoch
  before's training loss.
- **timm's `train.py` is told epoch by epoch**, its `Test:` result as the
  validation loss and accuracy; it was told with no epoch, and its
  validation loss as the training loss.
- **An accuracy printed as a percentage is stored as a fraction**, as the
  Python engine stores it: `top1: 10.0000` was graded A+.
- **MMEngine is told epoch by epoch**, by a parser of its own: its timers
  and memory are no longer metrics.
- **A held-out prefix keeps its split on any spelling of a metric**:
  `val_top1` is validation accuracy, `val_roc_auc` validation AUC.
- **A metric with no known direction is told, and no longer judged.** Where
  neither its name nor `.epochix.yaml` says whether higher or lower is
  better, each reading is told as its value and its change since the one
  before; no best, improvement or past peak is read from it.
- **A log opened without the Python engine is shown as finished.** The run's
  end was posted before the dashboard was ready, and it was held as live with
  no final grade; the panel now sends the end again after the dashboard
  loads, and after a reload.
- **The learning curve keeps its grade lines** when the dashboard loads after
  the run already has frames: an opened log, or a reload.
- **A detection run's Engineer charts draw only what its log printed**: the
  three Ultralytics loss components, not their sum as a "train loss", and no
  "overfitting gap" made of precision minus recall.
- **Closing the dashboard takes its run's grade out of the status bar.**
- **The page for a missing dashboard bundle gives commands that run** in
  Windows PowerShell 5.1, from the repository's root, installing the
  frontend's packages first.
- **A run too long to re-read says so when `.epochix.yaml` changes**, in the
  status bar, instead of doing nothing.

### Removed

- **Python 3.10.** The Python engine the extension starts now needs Python
  3.11 or newer; pip on 3.10 keeps installing 0.7.44.

## [0.7.44] — 2026-12-05

### Added

- **A Stable-Baselines3 run is told, as reinforcement learning,** by its mean
  episode reward, graded on its rise from the first reading. A PPO run in a
  watched terminal opens the dashboard at its first table.

### Fixed

- **The Engineer panel calls no reading best where the metric's name does not
  say which way is better.** The chart draws no star and the table's best
  reads "—" for a metric such as the learning rate or CatBoost's
  `val_metric`.
- **A live LoRA run that pauses in its setup is still told as LoRA
  training,** not as a metric named `py` read off a kohya log line.
- **Every reading of the story's metric is told, each under its own line.**
  A loop printing its own score with no epoch lost its first reading, and
  frames replayed after warm-up shared one seq.
- **A rising PSNR or inception score is no longer told it made no
  progress.** Its phase is measured from the first reading.
- **A run's first reading is not told how it changed** ("a change of 0
  points since the previous reading"), as in the dashboard and the reports.
- **A run reads in VS Code in the sentences the dashboard and the reports
  use.** Numbers are rounded as Python rounds them (73.25% is "73.2%"), a
  run's first reading no longer claims a change of "+7.8 points" from
  nothing, a learning rate cut by a schedule is marked as it is in the
  browser, and two warnings of one frame come in the same order.

## [0.7.43] — 2026-11-23

### Fixed

- **A plateau's wobble is no longer told as a slip.** One reading more than
  1% below the best was told "performance has slipped … use early stopping",
  even beside an A+. A run is now past its best once three readings in a row
  have been more than 1% worse, and one such reading is said as just that.

## [0.7.42] — 2026-11-23

### Added

- **A kohya-ss LoRA run opens the dashboard from a terminal.** Nothing
  sd-scripts prints counted as a training signal (its `epoch 1/10` is
  lower-case and carries no loss), so a watched terminal never opened the
  panel for one. A step bar carrying a value now counts, and the run is told
  by step.

### Fixed

- **A run without epochs is told in what it counts**: step, iteration or
  boosting round, in the story, the warnings, the milestones and the panel's
  axes, not epoch.
- **A running average over overlapping batches is not graded.** kohya's
  `avr_loss` averages the last epoch's batches. Read as any other loss, a
  LoRA run was graded A while its story said "performance has slipped … use
  early stopping", and neither was true. It is now graded I, with a sentence
  saying why, and every reading is still charted.

## [0.7.41] — 2026-11-22

### Added

- **A watched terminal says when a command looked like training and was not
  told.** A command whose output was never recognised gave no panel and no
  message. When such a command ends, goes quiet, or runs on unrecognised, a
  status-bar item beside the Epochix pill now says one of two things. It is
  never a notification. "Run not opened" means the dashboard would tell the
  run but the terminal feed never recognised it, as with two recorded CatBoost
  runs and four GridSearchCV runs; it offers to open the run. "Run not read"
  means the output looked like a training run and tells no story; it says how
  many lines were printed, what was read, and how to check the format with
  `epochix check`. It quotes no line of output and no path. Ordinary commands
  stay silent: recorded `dir`, `ls`, `git log`, `pip install`, `npm install`,
  `pytest` and a web server. Each command now has its own feed. Before, the
  first training run latched the watcher, and every later command was fed to
  its dashboard.
- **Runs that count steps are told**: nanoGPT, the PyTorch ImageNet example,
  and a diffusers LoRA bar, read redraw by redraw as it trains.

### Fixed

- **A token exported in your shell no longer breaks the extension's own
  server.** The extension started its server with your whole environment, so
  an `EPOCHIX_AUTH_TOKEN` meant for a remote `epochix serve` reached it.
  Nothing in the extension sends a token, so saving a run failed with
  `HTTP 401: Bearer token required` and the panel could read no run back. The
  server is now started with `EPOCHIX_AUTH_TOKEN` and `EPOCHIX_CORS_ORIGINS`
  emptied. It is always started on `127.0.0.1`, whatever `EPOCHIX_HOST` says.
- **A loss printed per batch is not graded as one measured per epoch.** A
  LoRA run's loss of the last batch is graded I as unsteady, not given a
  letter by the luck of its last batch.
- **A watched terminal that pauses in a framework's preamble is read in its
  own format.** Lightning's and Ultralytics' setup lines no longer choose the
  universal parser.
- **A pytest run of an ML project no longer opens the dashboard.** A failing
  test's source is not read as a metric, and test ids no longer count as
  training output.
- **"Epochix: Export Run" exports.** After a format was picked it did nothing,
  every time: it sent the panel a message that nothing handled. It now runs
  the panel's own export for the run on screen, and with the built-in engine
  it says why there is no file.
- **A run's milestones are the ones the browser and the reports show.** The
  extension raised milestones of its own (the first reading, each new grade,
  each new phase) and none of the Python engine's: a new best, crossing 25,
  50, 75 and 90%, the biggest jump and training complete. It now raises
  Python's, from the same thresholds, and its own three are gone. The
  learning curve, the phase ribbon and the grade card show grade and phase
  changes, in both engines.
- **A watched run's milestones and warnings arrive as it trains.** The panel
  sent them only when it opened, and a terminal run opens it early, so the
  timeline and the warning strip stayed as they were at that moment. The
  milestones a run ends with were never sent. Each is now sent once, as it
  is reached, and a panel reloaded mid-run is not sent them again.
- **The dashboard reads which way is better as the engine does.** A falling
  YOLO loss, `val_MAE` or `log_loss` was drawn as getting worse.

### Tests

- The extension's host tests now run on macOS after a change lands.
- Every command is run by a test, as the command palette runs it. Six of the
  eight had never been run.
- Every corpus log gives the same milestones through the extension's engine
  as through Python's.

---

## [0.7.40] — 2026-11-03

### Fixed

- **A watched terminal that pauses after its first line is read in its own
  format.** CatBoost prints its learning rate and then trains; a first round
  slower than the 1.5 s quiet wait had the parser chosen on that one line, and
  every round was told without its iteration. A parser is now chosen on a quiet
  terminal only once a line carries a metric.

---

## [0.7.39] — 2026-10-30

### Fixed

- **`GridSearchCV` with `return_train_score` reports the test score**, not the
  training score it printed first. A recorded search that printed 0.9538 was
  reported as 0.9913.
- **A real `transformers` 4 run keeps its evaluations.** The progress bar can
  share a line with the results, and a recorded run lost 9 of its 10.
- **A divergence warning states its readings and stands only while it is
  true.** It quotes the readings and the 10x threshold, and is withdrawn once
  the training loss beats its best from before the rise. A NaN is not withdrawn.

---

## [0.7.38] — 2026-10-30

### Fixed

- **The plateau warning gives its advice only where the log supports it.**
  Where the metric has moved less than 1% since its first reading, or nothing
  says which way it runs, it states its measurement alone instead of telling
  the run to "restart progress" it never made.
- **"Training complete" appears only when a run has finished**, not while it
  is still training.

---

## [0.7.37] — 2026-10-29

### Fixed

- **A metric nothing says the direction of is not graded.** A CatBoost run
  whose AUC is 1.0 every round was graded D on an assumed direction; it is now
  an "I", and the card says it was not graded and why.
- **Awakening no longer says the run has just begun**, in any language — it
  is also told of a run that stays near its first reading, at any epoch.
- **The learning curve's grade lines are the bands the letter was graded
  on.** They were a typed copy of classification's, which matched no task's
  bands, drawn for mAP and AUC too. The letters beside them no longer pile up.

---

## [0.7.36] — 2026-10-26

### Fixed

- **The Engineer panel's second chart is titled by the story's metric**
  ("Val score", "Val AUC", "mAP") instead of "Accuracy" for every run, and its
  best-value star follows that metric's direction. An empty chart no longer
  shows a legend.

---

## [0.7.35] — 2026-10-26

### Fixed

- **"In plain English" no longer calls any rising number between 0 and 1
  accuracy.** A CatBoost AUC read "97.9% to 99.2% accuracy… gets more than 9
  in 10 right on data it hasn't seen"; so did AUC, F1 and mAP50 runs. It now
  goes by the metric's name, and the "N in 10 right" meter appears only for
  validation accuracy.
- **The learning curve names the metric the story is told on**, taken from the
  frames rather than the run record.
- **Epochs counted from 0 are counted in full:** sixty CatBoost rounds no
  longer read "over 59 epochs".

---

## [0.7.34] — 2026-10-26

### Changed

- **The panel's charts are drawn by Chart.js 4.6.1** (was 4.4.4). A real run's
  charts were compared between the two versions and look the same.

---

## [0.7.33] — 2026-10-21

### Fixed

- **A CatBoost run with two eval sets is told on the one CatBoost tracks.**
  Its running best follows the last eval set; the extension compared it with
  the first, called a falling RMSE a score, and graded the run F on its
  training loss. The last set is now the validation curve, and the earlier
  ones are kept as `eval0_…`.

---

## [0.7.32] — 2026-10-20

### Fixed

- **A CatBoost AUC is no longer told as a loss.** CatBoost prints its eval
  metric without a name; the extension called every such value a loss, so a
  rising AUC was "past its best". Its direction now comes from CatBoost's own
  running best: a score when the best follows the maximum, a loss when it
  follows the minimum. CatBoost's `total: … remaining: …` timing is no longer
  charted as a metric, and rounds held back while the direction is unknown
  each get their own frame.

### Changed

- **The empty panel says what Epochix reads**: what a training run prints,
  not your source code.
- **The report button with nothing loaded offers the demo and opening a log
  file first**, and a report filed anyway asks what you were trying to do.

---

## [0.7.31] — 2026-10-07

### Fixed

- **Editing `.epochix.yaml` re-grades the open run.** The panel read the file
  once, when the run started; a file added or changed while the run was on
  screen applied from the next run only. It now watches the file and reads
  the run again with the new thresholds.
- **A thresholds file created after the extension started is found** by its
  Python server too, for the runs it stores.

## [0.7.30] — 2026-10-06

### Fixed

- **An empty `.epochix.yaml` sets nothing.** A blank file, or one whose every
  line is a comment, now leaves the built-in thresholds in place, as the
  `epochix` command line does. With the newer YAML reader this release ships,
  the panel would otherwise have called such a file "not valid YAML".

### Changed

- The YAML reader is js-yaml 5; development tooling is updated.

## [0.7.29] — 2026-10-02

### Added

- **Your own grade thresholds.** A `.epochix.yaml` in the workspace folder (or
  in `~/.epochix/`) now changes the grades in the panel, as it does for the
  `epochix` command line. The panel used the built-in thresholds whatever the
  file said. A file added while a panel is open applies from the next run.

### Changed

- **F1 is graded on accuracy's bands** instead of on how far it moved: a run
  going 0.90 → 0.91 was a C−.
- **The grade card says how this run was graded** — against fixed thresholds,
  or by improvement since the first reading — instead of naming both.

### Fixed

- This changelog is now included in the package, so the Changelog tab is no
  longer empty; a lint configuration file that was shipped by mistake is not.

## [0.7.28] — 2026-10-02

### Fixed

- **`precision` printed by a training loop is read.** It was dropped as run
  configuration (Lightning prints `precision=16`); a fraction is now read as
  the metric it is.
- **A log with only precision and recall is told**, on the first of them,
  instead of producing no story.

### Known limitation

- The panel grades with the built-in thresholds. A project's `.epochix.yaml`,
  which the command line now reads, is not read here.

## [0.7.27] — 2026-10-02

### Changed

- **A ROC AUC is graded on its own scale** instead of on how far it moved: a
  LightGBM classifier at 0.984 validation AUC was graded C−, and now grades
  A+. The letters follow the usual rule of thumb (0.7 acceptable, 0.8
  excellent, 0.9 outstanding); 0.5, a coin toss, is an F.

### Fixed

- **A run that reports only F1 is told.** F1 was not recognised as a
  classification metric, so such a log produced no story, and one with F1 and
  a loss was told on the loss.

## [0.7.26] — 2026-10-01

### Fixed

- **Real PyTorch Lightning output was not read at all**, and a real
  Ultralytics run was told as segmentation: the parsers had only met
  hand-written logs. Lightning's own progress bar (`Epoch 3:`, counted from 0)
  and its current model summaries are read; Ultralytics' one-line settings
  dump is no longer mistaken for metrics, and the validation of `best.pt`
  after training is not counted as another epoch.
- **The model is drawn for Lightning and Ultralytics runs.** The panel read
  Keras and `print(model)` summaries only.
- **Keras 3, Hugging Face and LightGBM output is read correctly.** Keras 3's
  per-update progress lines are no longer readings; the `Trainer`'s quoted
  numbers (`'loss': '1.925'`) are read and its timing fields are not metrics;
  a LightGBM run is told on its validation AUC, and its `best gain: -inf` and
  early-stopping summary are not misread.
- **Warnings say what was measured.** The plateau warning states that the
  metric moved less than 1% over the last 5 readings, is withdrawn when that
  stops being true, and no longer sits above epochs it does not describe when
  you scrub back through a run.

### Changed

- **"Try a Demo Run" plays Keras's own output**: a recorded Keras 3 run with a
  cosine learning-rate schedule, unedited.

## [0.7.25] — 2026-10-01

### Changed

- **Story sentences say only what the run's numbers support**, in English,
  French and Farsi. They used to add claims no log shows — "near-expert
  performance", "ready to ship", "the model handles glasses, makeup, and
  partial occlusion", and "the model sees faces but not people" on a
  fingerprint run. A sentence now states the reading, names the phase, and
  says how far the phase's own threshold puts the run from where it started.
  A change in a percentage metric is told in points ("+5.5 points").

### Fixed

- **The diagnostics card and the plain-English panel gave one run opposite
  verdicts** on its train/validation gap ("overfitting" against "a small gap,
  so it learned the real patterns"). Both now read the gap the same way, from
  its size and from whether validation is still improving, and say
  "overfitting" only when validation has passed its best.
- The student analogy names training and validation data; a model drawn as
  blocks is counted in modules, not layers.

## [0.7.24] — 2026-09-30

### Fixed

- **A warm-up blip in validation loss was reported as overfitting for the
  rest of the run.** The warning is withdrawn when validation loss reaches a
  new best, and fires again if the run really overfits later.
- **A `print(model)` architecture reads as the model is built** — a ResNet-18
  is a stem, eight residual blocks and a classifier, not its stages and their
  blocks mixed together — and layers are labelled from the Python engine's
  table, generated rather than hand-copied.
- A warning message from a log can no longer name an object key in the
  dashboard (a CodeQL finding on the release's pull request).
- The warning strip no longer lists planned learning-rate drops; the grade
  card no longer repeats the grade; the learning-curve legend no longer sits
  on the curve.

## [0.7.23] — 2026-09-30

No change to the extension itself; released in step with the Python package,
whose release fixes rough edges in its command line.

## [0.7.22] — 2026-09-29

No change to the extension itself; released in step with the Python package,
whose release fixes garbled piped output on Windows.

## [0.7.21] — 2026-09-29

No change to the extension itself; released in step with the Python package,
whose release withdraws a stale Claude artifact and fixes links and notes
around the project.

## [0.7.20] — 2026-09-29

### Fixed

- **The panel no longer contacts Google.** Its fonts were fetched from
  fonts.googleapis.com every time a dashboard opened; they ship inside the
  extension now, and the panel's Content-Security-Policy admits fonts only as
  inline data.

## [0.7.19] — 2026-09-29

### Fixed

- The skill radar cut axis names to ten characters ("Val Accura"); they are
  wrapped whole and fit the panel. The parameter share reads "<1%" for a real
  layer rather than "0%".
- The bundled LICENSE is the verbatim Apache 2.0 text; it was a paraphrase.

## [0.7.18] — 2026-09-28

### Fixed

- **A one-epoch run, or a fit-once result, ended its story in the wrong
  phase.** The extension's grading and phase logic was a hand copy of the
  Python engine's and had drifted; it now grades from tables generated from
  the Python engine and replays 2,800 of its answers in its tests, so the
  extension and the Python package tell every run the same way.

## [0.7.17] — 2026-09-28

### Added

- **The parameter search on the dashboard.** A GridSearchCV run shows every
  setting it tried — mean, spread, range and folds, with the one that was
  charted marked — in a *Parameter search* panel, and a plain
  cross-validation shows its folds. Works without the Python package: the
  extension's engine now hands on the folds it collects.
- **The comparison as a PDF**, beside the Markdown download in the comparison
  view: the explanation, the runs' curves overlaid, and each run's numbers.

## [0.7.16] — 2026-09-25

### Added

- **An empty dashboard explains itself.** A panel opened with no log and no
  terminal read "Waiting for training data…" forever. It now says nothing is
  loaded and offers *Try the demo*, *Open a log file* and *Watch the active
  terminal* as buttons. A log with no metrics says so instead of waiting.
- **A run that went wrong is told what to do next** — past its peak, stalled,
  diverged, overfitting, plateaued — in English, Farsi and French.
- **A grade says when it is provisional**: fewer than five readings, or a
  metric still setting new bests. Shown under the grade.
- **The comparison view can download a written comparison** (Markdown) beside
  the race GIF, and its labels are translated.

### Fixed

- Frames' `confidence` carried the parser's certainty about a line; it is the
  run's advancement, as in the Python engine.

## [0.2.0] — 2026-05-26

### Added

- **Reproducible webview build** — new `npm run build:webview` in the shared
  frontend emits a single flat `main.js` + `main.css` with all dynamic imports
  inlined (Chart.js bundled in) so the strict webview CSP can admit it. The
  build runs automatically during `vsce package` via `vscode:prepublish`.
- **Webview loader reads the built `index.html`** instead of stamping out a
  bare `<div id=app>` shell, so the full app markup (sidebar, panels,
  sections) is preserved.
- **VS Code postMessage bridge** in the shared frontend — gated on
  `window.__EPOCHIX_VSCODE__`. Standalone mode now receives `init` / `frame` /
  `milestone` / `warning` / `complete` / `themeChange` events from the
  extension's StoryEngine and renders the core story.
- **LICENSE** file copied into the extension directory so the packaged
  `.vsix` carries a license alongside the code.

### Changed

- `.vscodeignore` excludes `**/*.map` (was just `*.map`) and `*.vsix` so the
  packaged extension is leaner.
- `vsce package` is now hermetic — no stale source maps, no extra files.

### Inherits all 0.2.0 dashboard improvements

The webview renders the shared epochix dashboard, so every fix in the
Python package's 0.2.0 release reaches extension users immediately:
secure-by-default CORS / write-auth / docs gating, ANSI-stripping parser,
detection-aware skill radar, live architecture detection during streaming,
PhD-level engineer panel (LR chart, multi-loss decomposition, best-epoch
markers), `epochix demo` onboarding, real-YOLO end-to-end verification.

See the Python package CHANGELOG for full details.

---

## [0.1.0] — 2026-05-22

First public release.

### Added

- Webview dashboard panel — opens with `Ctrl+Alt+M` / `Cmd+Alt+M`
- Sidecar mode — auto-discovers the Python `epochix` package and
  streams metrics from the local server
- Standalone mode — built-in TypeScript engine parses logs in-process
- Open Log File command (right-click `.log` files)
- Watch Active Terminal command — streams a live training session
- Compare Runs view
- Status-bar grade + phase indicator
- Tree-view of stored runs in the Explorer sidebar
