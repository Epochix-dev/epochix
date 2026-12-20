# Roadmap

Open work, roughly in the order it is worth doing. Each item says what is
actually wrong and how it was measured, so nobody has to rediscover it.

Closed items live in [CHANGELOG.md](CHANGELOG.md). Rules that closed items
taught live in [AGENTS.md](AGENTS.md).

---

## Blocked — not on us

- **Verify activation capture on Apple MPS / AMD ROCm.** There is no
  vendor-specific code and no device gating; capture uses PyTorch and Keras
  forward hooks, and it has been proven to work with every accelerator hidden.
  So it *should* work — but it has only been run on CUDA and CPU, and untested
  is not the same as supported. `epochix doctor` prints the result on whatever
  device it finds and asks for that line on an unverified backend. Needs
  hardware we do not have: help wanted in #295 (MPS) and #296 (ROCm).
- **VS Code Marketplace verified publisher.** Eligibility opens around
  January 2027.

---

## Open

From an audit on 2026-11-10 (0.7.40 plus the idle-sniff fix that followed it).
The engine is sound on what it reads; the gap is what it does not read. Two of
the audit's items shipped in 0.7.41 (2026-11-22) and are not listed: runs that
count steps (nanoGPT, the PyTorch ImageNet example, a diffusers LoRA bar), and
a notice when a watched terminal's command is seen and not told. So did
everything the first coverage run found unexecuted (item 4). 0.7.42
(2026-11-23) shipped two of the three parts left in item 3: a kohya-ss run,
and a step bar read as it is drawn over a pipe or SSH. 0.7.43, the same day,
shipped one fix that was on no list here: a run is told it is past its best
only after three readings in a row more than 1% off it (#197). 0.7.44
(2026-12-05) shipped three more, which are not listed. Reinforcement
learning: Stable-Baselines3, with PPO and DQN runs recorded. The one-engine
spike: running the Python engine in the extension through Pyodide was
measured and rejected, and a golden of what a quiet live stream is told now
holds the two engines' pipelines together
([design/one-engine-spike.md](design/one-engine-spike.md)).
And a page that tells a pasted log's story in the browser
([docs/try/](docs/try/index.html), at epochix.dev/try/): the extension's
engine bundled from its own sources, its bundle held to `corpus_truth.json`
over the whole corpus, and a browser test that fails on any request after
load. It shows the grade, phase, story sentence and learning curve; the full
dashboard in a browser is a separate question, and #214 says what it would
take.

Two kinds of evidence appear below, and they are not the same:

- **Measured** — `epochix check` run on a real file.
- **Probe** — `epochix check` run on a few lines *typed from memory* of a
  library's layout. A probe says where to look. It is not a fixture and must
  not become one: each of those items starts by recording a real run from a
  neutral folder ([AGENTS.md](AGENTS.md), "A demo or a 'real' fixture is a
  recording"), and the recording decides everything, the probe nothing.

Every item ends in a fixture listed in `tests/fixtures/logs/README.md` with
its script, an entry in `corpus_truth.json`, both engines changed
(`make gen-ts-tables`), and one test that runs the real file through the
pipeline.

### 1. Read the metrics files libraries write

Ultralytics' `results.csv` is read (not yet released; CHANGELOG.md, under
Unreleased): a reader that takes a file by its header, a first row naming an
`epoch` column, and maps each later row through the normaliser. Two recorded
runs' files sit beside their console logs in the corpus, and a test holds each
to its console, reading for reading, and the 30-epoch run to the same story.

Keras's and PyTorch Lightning's `CSVLogger` files are read too, each
recorded with its console and held to it the same way (not yet released).

The Hugging Face `Trainer`'s `trainer_state.json` is read by a parser of its
own (JSON, not CSV), recorded with the console output of the same run and
held to it the same way (not yet released). Nothing of this item is left.

### 2. timm and MMEngine

**Probe.** Lines in timm's layout (`Train: 0 [1250/1251 (100%)]  Loss: …
LR: …` and `Test: [48/48]  … Acc@1: …  Acc@5: …`): no epochs seen, `Acc@1`
not read, and the epoch counter after `Train:` listed as a metric named
`Train`. Lines in MMEngine's layout (`… - mmengine - INFO - Epoch(train)
[1][391/391]  lr: …  eta: 1:23:45  …  loss: …`, then `Epoch(val) [1][79/79]
accuracy/top1: …`): accuracy read, but no epochs seen, and `eta` and `memory`
listed as metrics. Detectron2's layout (`eta: …  iter: 19  total_loss: …
max_mem: 3000M`) fared the same: no iteration read, `eta` a metric.

timm and MMEngine are done (not yet released). timm's `train.py` was
recorded (`timm_real.log`; the current script prints `Test: loss: … top1: …
top5: …`, not `Acc@1`) and is read by the PyTorch example's meter parser, the
same meters with a colon. MMEngine's own getting-started example was recorded
(`mmengine_real.log`; mmpretrain needs `mmcv`, which the recording
environment does not have) and has a parser of its own, `mmengine`: every line is stamped by
one logger, so the stamp decides; `time`, `data_time` and `memory` are not
read, and `eta` is a clock. MMEngine's iteration-counted loop is recorded
too (`mmengine_iter_real.log`, not yet released): it was read by nothing,
and is now told by iteration. So is `Epoch(test)`, `runner.test()` after
an epoch-counted run (`mmengine_real.log`, recorded again with it): claimed
unread, as `Iter(test)` is.

Detectron2 is done too (not yet released): recorded in a Linux container on
the CPU (`detectron2_real.log`, and the `output/log.txt` the run wrote,
`detectron2_logfile_real.log`), with a parser of its own, `detectron2`. It is
told by iteration, and its evaluations as `mAP50`. A GPU run was recorded too
(`detectron2_gpu_real.log`, not yet released): `max_mem` on every row, and a
loss that became NaN at iteration 992, which no engine noticed in that form
until then.

### 3. What is left of the step-counted runs

nanoGPT, the PyTorch ImageNet example, a diffusers LoRA bar (0.7.41) and a
kohya-ss `sd-scripts` run (0.7.42, #195) are read, from recordings. Since
0.7.42 the three that count steps (nanoGPT and both LoRA runs) are told by
step, not as epochs; the ImageNet example has epochs (#194). A bar redrawn
over the whole run is read as it is drawn when piped to `epochix -` or
tailed over SSH (#195), as it already was from a file. The last one:

- **MLX-LM** is done (not yet released). MLX-LM 0.32.2 was recorded in a Linux
  container on MLX's CPU build (`mlx_lm_real.log`); it imports Unix's
  `resource`, so it does not start on Windows. This file described its layout
  as `Iter 10: Train loss …, Learning Rate …`; it really prints a table. Read
  by a parser of its own, `mlx_lm`. A log from a Mac is still wanted, to check
  that it is the same: #297.

### 4. Code no test executes

**Measured.** Coverage ran for the first time on 2026-11-10 (CI job
`coverage`: `tests/unit` and `tests/integration` on ubuntu and Python 3.12,
plus what both `integrations` rows execute with the real frameworks): 85.93%,
5,980 of 6,959 statements, and no file at 0%. The job's summary names every
file at 0%, every module under 50% and every function never entered; the
floor (`fail_under = 85.5` in `pyproject.toml`) only catches a drop. The
per-module figures below are from that run.

Everything the list showed now has a test that runs it the way a person
would, shipped in 0.7.41: the plugin groups (#169), `export(parse(log))`
(#160), the Jupyter magics (#172), the five commands (#171, and #169 for
`export`), the two tests that skipped in every job (#170, now run against
the wheel) and `GET /api/raw` (#177). Running them found most of 0.7.41's
fixes.

Not findings: the Lightning and Hugging Face callbacks, the TensorBoard and
W&B importers and the torch hooks in `sdk/activations.py` read 0% to 45%
without the frameworks installed and are run by the `integrations` jobs,
whose data the `coverage` job adds. The LLM fallback's three request
functions need a running Ollama, which CI does not have. Reading standard
input (`python train.py | epochix`) had never run either; it is small, so it
now has a test (`test_stdin_pipe.py`).

Both are now measured in CI the same way (not yet released).

- **The frontend: measured (not yet released).** `test-frontend` runs the
  suite under coverage over all of `src/` (the generated tables left out),
  holds a floor set just under the first measurement, and publishes the same
  three lists as the Python job. First measurement, 2026-12-12: 51.38% of
  statements (1,815 of 3,532), 46.2% of branches, 61% of functions, 52.54% of
  lines. What it names:
  - `main.js`, 0% of 376 statements: the dashboard's entry point. The
    `browser` job loads it in three real browsers, unmeasured, as the
    integrations jobs once ran the callbacks; it is not unexecuted code.
  - `visualizations/BrainCanvas.js`, 1.3% of 604: it draws on a 2D canvas,
    which jsdom does not have, and is mounted only by `HeroPanel` (41.3%),
    which only `main.js` mounts. The browser job renders it, unmeasured.
  - `visualizations/GradeCard.js` (20.7% of 29), `panels/JourneyPanel.js`
    (35.8% of 215) and `vscode-bridge.js` (40.3% of 62): tested in part, by
    the functions they export, not mounted whole. The bridge is now fed what
    the real panel posts (`panelMessages.golden.json`): 90.8% (59 of 65).
    Its `themeChange` case is now in the recording too: `epochix.theme`
    changed while the panel is open (not yet released).

  The browser job is now measured too (not yet released): what Chromium
  runs of the dashboard in `tests/browser` is added to Vitest's figure by
  source line (`tests/browser/conftest.py`, `scripts/browser_coverage.mjs`,
  `coverage_summary.py --browser`), with a floor of 92%. Combined
  measurement, 2026-12-15: 92.69% of statements (3,181 of 3,432), after the
  teardown nothing called was deleted (below). The files
  above, with the browser: `main.js` 87.2% (328 of 376),
  `visualizations/BrainCanvas.js` 93.0% (562 of 604), `GradeCard.js` 93.1%,
  `JourneyPanel.js` 91.2%, `HeroPanel.js` 89.3%. (The first reading,
  74.49%, lost what a page ran before the test navigated the same tab
  elsewhere, and named the export download as never run.) Browser tests now
  export a GIF through its metric menu, see an export fail, pick two runs on
  the landing page to compare (which found the Compare bar shown when
  nothing was ticked), and open two recordings whose logs print their
  models (a Keras CNN; a GRU encoder-decoder with attention), hovering their
  neurons (every earlier browser test opened a log without a model summary,
  so the network was only ever drawn empty), and hover the learning curve,
  whose readout of the last epoch is checked against the log.
  `vscode-bridge.js` runs only inside VS Code's webview, which no browser
  test opens; Vitest now replays the real panel's messages through it
  (above).

  Every panel's `unmount`, `BrainCanvas.stop` and `WarningStrip.destroy`
  were never run either: nothing in the dashboard tears a panel down, and
  the only callers were two Vitest tests. They are deleted, with the fields
  only they read, not tested.
- **The extension: measured (not yet released).** `test-vscode` runs the
  suite under coverage inside the extension host (`npm run coverage`,
  `scripts/coverage.mjs`), and publishes the same lists with a floor of 95%.
  The code runs from two builds of one source tree: the tests import the
  engine and parsers from tsc's `out/`, and the extension runs from esbuild's
  bundle. c8 combined the two wrongly (`extension.ts`, which only the bundle
  runs, read every line covered), so each is reported on its own and
  `scripts/coverage_summary.py` combines them by source line. A function
  esbuild left out of the bundle is decided by the build that holds it:
  inside the bundle's module c8 had counted its lines as run. c8 counts every
  line of a file, comments included. First measurement, in CI (ubuntu),
  2026-12-13: 95.95%, 7,518 of 7,835 lines in 56 files, the generated tables
  left out (96.04% on Windows). Everything it named now runs in a test or is
  gone (not yet released), and two of them were bugs:
  - `DashboardPanel._regrade`, the open panel's re-grade when `.epochix.yaml`
    changes, runs in a second test host with a folder of its own; a run too
    long to keep did nothing, silently (#241).
  - `StatusBar.clear()`, documented as called when the dashboard closes, was
    called by nothing: a closed run's grade stayed in the status bar (#261).
  - Every way `sidecar/which.ts` finds an installed epochix runs (#253); the
    page for a missing webview bundle is drawn, and gave a command PowerShell
    5.1 rejects (#255); the terminal notice's message and button, and the
    drawing of a model deeper than 24 layers, run (#261).
  - `grader.ts`'s `gradeRank` and `TerminalFeed.reset()` had no caller and
    are gone.

  With both test hosts measured, 97.25% on Windows (7,643 of 7,859 lines);
  no function of 3 statements or more is left unentered. `webview/messages.ts`
  is loaded by no test: it holds only types.

### 5. The parser docs leave out four libraries

**Measured.** `docs/parsers.md` ("Supported Frameworks") has no section for
XGBoost, LightGBM, CatBoost or scikit-learn's `GridSearchCV`; none of the four
names appears anywhere under `docs/`. All four are read, and
`tests/fixtures/logs/` holds real recordings of each. Add the sections with
example lines copied from those recordings, not typed, and a test that fails
when a parser in the registry has no section, so the next one cannot be left
out the same way.

Done (not yet released): a gradient boosting section and a scikit-learn one,
their samples quoted from the recordings. Each section names its parser, and
`test_parser_docs.py` fails on a registered parser with no section and on a
sample line that is not in the recording its section names. Nothing of this
item is left.

### 6. The PDF report has no milestones

**Measured.** Since 0.7.41 a run's milestones are stored and read back, and
the HTML and Markdown reports list them with their epochs. The PDF lists
none: `pdf_export.py` and `_pdf_render.py` never read them, and its
docstrings, which promised a section, were corrected instead (#174). A
section needs a layout of its own and the Farsi shaping the rest of the PDF
already does, in all three languages, and a test that every stored milestone
appears in the PDF of a corpus run.

Done (not yet released): a milestones page after the phases, in the run's
language, each milestone under when it was reached.
`test_pdf_milestones.py` holds every corpus log's English PDF to its stored
milestones, and a sample in French and in a Farsi run that cannot be drawn;
`test_pdf_persian.py` reads the Farsi page back. Nothing of this item is left.

### 7. A `%%epochix` cell test hung once on Windows

**Measured.** On `main` at 89d6d6f (2026-11-30), `test (windows-latest,
3.10)` ran 1,783 tests and then nothing until GitHub cancelled it at six
hours. The next test was
`test_jupyter_magic.py::test_a_cell_that_prints_no_metric_says_so`, a cell
that runs `print('hello')`. A re-run of the same commit passed in 7½ minutes,
as had every earlier run. In the cell magic every wait has a timeout except
reading the cell's own process to its end (`_run_commands`,
`integrations/jupyter.py`), so a child that never closes its output would
hang there; that is where to look, not yet what happened. CI now stops the
job at 30 minutes and pytest prints every thread's stack after 300 s
(`faulthandler_timeout`), so the next occurrence says where it waited. That
stack decides the fix. Bounding the read itself is not one: a real training
cell runs for hours.

---

## Decided — not doing

- **A Claude artifact.** One shipped until 0.7.21 and was withdrawn: a third,
  hand-written engine (last touched in 0.3.0) that graded regression on
  perplexity bands and animated random "activations". A new one is worth
  building only if it is generated from the Python engine's tables and
  replays `grading.golden.json` like the extension's engine — otherwise it is
  a fourth copy to drift.
- **Metaphor packs and task plugins.** Both plugin groups were documented and
  loaded by nothing until 0.7.41 removed them (#169). A pack's cards are free
  text placed beside the grade, which epochix's own sentences may not be
  ([AGENTS.md](AGENTS.md), "A story sentence may say only what the numbers
  support"). A task plugin would regrade runs in the Python engine only; the
  extension grades from tables generated from Python and cannot load one. A
  project sets a task's thresholds in `.epochix.yaml`, which both engines
  read. Exporter plugins stay, and are wired in.
- **Grade and phase changes as milestones.** The extension raised them, and
  Python never did; 0.7.41 removed them (#175) rather than add them to
  Python, its store and its reports. The learning curve, the phase ribbon and
  the grade card show every change in both engines. The extension's version
  also fired once per letter, so a run that fell from B to C and recovered
  read as ending on C. If they come back, they start in Python, firing on
  every change, and reach the extension through the corpus parity test.
- **PDFs for scripts beyond Latin and Arabic.** A Farsi report embeds
  Vazirmatn and shapes its text with uharfbuzz (the `pdf` extra); without the
  shaper it falls back to English chrome and says `pip install
  "epochix[pdf]"`. Any other script — CJK in a run name, say — cannot be drawn
  by either font, and a name made only of such characters is replaced by the
  run id rather than a row of question marks. `test_pdf_export.py` pins
  exactly where that line falls. Drawing it would mean bundling a font per
  script, or one very large one (a full CJK font is 15 MB or more, against
  Vazirmatn's ~245 KB); decided on 2026-09-28 not to grow the package for it.
  The HTML and Markdown exports carry every script already.

- **Universal (fallback) parser at 50k lines/sec.** It runs at ~31k on CI. The
  gate never ran until 0.7.13; it then measured 16.7k. Two output-identical
  passes (single-scan blanking in 0.7.13; line-profiled overhead in 0.7.15 —
  `try/except` for `contextlib.suppress`, cached name lookups, a fail-fast
  regex) took it to 31k. The largest remaining cost is Pydantic validation of
  `RawMetric`, which is part of the public plugin API (`docs/plugins.md`);
  swapping it for a faster type would silently drop validation for
  third-party parsers. Not worth it: 31k lines/sec reads a million-line log in
  about half a minute, and a live run prints a few lines per second. The
  gate's floor for this parser is 24k, to catch regressions; the framework
  parsers keep 50k (64k-129k on CI).

## Checked — not a problem

Claims that were filed as bugs, measured, and found wrong. Kept so they are
not filed again.

- *"The dashboard layout is locked to one screen."* It is not. `#app` is a
  fixed-height shell and `.app-body` scrolls inside it (`overflow-y: auto`) —
  measured live at **3510px of content in a 720px region**, about five
  screens. The claim came from reading `document.scrollHeight ===
  innerHeight`, which is simply how an app shell behaves, in a browser pane
  that was reporting a viewport of 0x0 at the time.
- *"Milestone surfaces are unreachable."* Milestones are rendered by
  `TimelineStory`, mounted through `JourneyPanel`. The run probed had zero
  milestones, so the DOM was empty for a legitimate reason.
