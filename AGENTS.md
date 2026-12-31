# Working on epochix

Notes for anyone — human or agent — changing this repository. Everything here
is a rule that a past bug turned into one.

## The product principle

**No fabricated data, no placeholders, no invented numbers.** If a value cannot
be derived from the log, show nothing. A zero, a guess, or a smooth synthetic
curve in place of a real measurement is a bug, not a fallback — several
shipped releases were spent removing exactly that. When you cannot compute
something, say so in the UI rather than filling the gap.

## Running the test suite

Use `uv`, exactly as CI does:

```bash
uv run --extra dev pytest tests/unit tests/integration
```

**Do not run a bare `python -m pytest`.** On a machine with epochix also
installed system-wide, that resolves the package from site-packages instead of
`src/`, and your edits appear to do nothing. If a result looks impossible,
check with `python -c "import epochix; print(epochix.__file__)"`.

Never assert on pytest's summary text. `addopts` already contains `-q`, so a
second `-q` makes it `-qq` and the "N passed" line disappears entirely. Count
tests by parsing `--junitxml` output instead.

## The full gate before committing

Run each of these separately — chaining with `&&` means an early failure
silently skips the rest and can leave a stale, misleading result:

```bash
uv run --extra dev ruff check src tests
uv run --extra dev ruff format --check src tests
uv run --extra dev bandit -r src/epochix -q -ll
uv run --extra dev mypy --strict src/epochix
uv run --extra dev pytest tests/unit tests/integration
```

Both ruff commands matter. `format` alone once let an undefined name ship.
Bandit is CI's lint job too, and fails on medium and high findings only. It
was missing from this list, and a PR went up red. A `# nosec` names its test
(`# nosec B602`) and has its reason on the line above: bandit reads every
word after `nosec` as a test id.

Frontend and extension have their own suites:

```bash
npm --prefix frontend test
npm --prefix epochix-vscode test    # launches a real VS Code host
```

## Traps specific to this repo

- **`.gitignore` has a `*.log` rule.** Any bundled log asset needs an explicit
  negation *and* a test asserting the file exists and is non-empty. A release
  once shipped its headline demo button pointing at a file git had eaten.
- **`frontend/dist/.gitkeep` is load-bearing.** `vite build` empties `dist/`,
  wiping it; `git add -A` then stages the deletion and the docs build breaks on
  fresh checkouts. Restore it before committing, and force-add it (`dist/` is
  ignored).
- **Parsers exist twice.** Python in `src/epochix/parsers/`, TypeScript in
  `epochix-vscode/src/parsers/`. A fix to one must be ported to the other —
  the extension's copies have drifted behind and reintroduced fixed bugs.
  Every line a Python test feeds a parser directly is recorded with what came
  back (`scripts/parser_recorder.py`) into `parsers.golden.json`, which the
  extension replays line by line (`parsersGolden.test.ts`). After changing a
  parser or its tests run `make gen-ts-tables`; the sync test replays the
  golden through Python and fails until you do. A context handed to a parser
  in a test starts empty, or it cannot be recorded.
- **Unbounded quantifiers are a hang.** Any unanchored regex with `\w+`/`\d+`
  before a delimiter is O(n²) on a long line. Bound them (`\w{1,64}`).
- **Streaming has no end.** The server ingests live runs through
  `StoryEngine.process()`, which never sees an end-of-stream. Do not gate
  emitting a frame on an event that may never arrive — nor writing the run's
  record: it is created holding placeholders (`val_loss`, parser `unknown`),
  and a live run's learning curve drew validation accuracy as an inverted
  "val loss" until the pipeline wrote the real values as soon as they were
  known. The dashboard names the story's metric from the frames
  (`latestPrimaryKey`), never from `run.primary_metric`.
- **A quiet stream is recorded too.** When a live run goes quiet inside the
  sniff window, both engines choose a parser on what has arrived (the idle
  sniff). `pauses.golden.json` is the real Python pipeline gone quiet once
  after each line of every corpus log's sniff window
  (`scripts/pause_recorder.py`), and `pausesGolden.test.ts` replays every
  pause through the extension. Each of #150 and #152 was ported by hand and
  checked by a mirror test; #150's port told one frame fewer than its Python
  and shipped. `make gen-ts-tables` writes the golden. Recording it runs the
  pipeline thousands of times, so its staleness check is the `pause-golden`
  CI job (`python scripts/pause_recorder.py --check`), not pytest.
- **One truth for two engines.** `tests/fixtures/corpus_truth.json` (every
  log in `demo/` and `tests/fixtures/logs/`: task, story metric, frames, last
  value, metric names, where the story's metric starts, the final grade, phase
  and grade note, the cross-validation folds) is asserted by both
  `test_log_corpus_truth.py` and the extension's `corpusParity.test.ts`. A new
  log fails both until it has an entry. Name tables, templates, messages, and
  every grading, direction, phase and pathology threshold are generated from
  Python (`grading.generated.ts`); the few functions that read them are ported
  once and replay `grading.golden.json`, Python's own answers. After changing
  any of it run `make gen-ts-tables` and commit the output;
  `test_ts_engine_tables_sync.py` fails until you do. Do not type a threshold
  into the TypeScript: add it to the Python and the generator. The sentences
  are held to it too: `stories.golden.json` is every corpus log told by
  Python in each language, under run ids that between them pick every variant
  of every template, and `storiesGolden.test.ts` holds the extension to it
  word for word. Corpus parity never compared a sentence, and the engines
  differed in all but 12 of 4,206 frames. A number goes into a sentence
  through `story/pyFormat.ts`, not `toFixed`: JavaScript rounds an exact half
  up, Python to even, and 73.25% was "73.3%" in VS Code only.
- **A task and its primary metric are chosen separately.** The task comes from
  the metric *names* in a log, the primary metric from the first *preferred*
  key actually seen, and they routinely disagree — prose that names its metric
  was wrong whenever they did. And a metric whose direction is not pinned
  inherits its task's default silently, so its grade simply comes out
  inverted. Tests assert the direction of every preferred key; keep it so.
- **A run's metric is the one its story ended on, not the one most frames
  carry.** A story can start on one metric and move to another: training
  accuracy until the first validation pass, a box loss until the first mAP
  (12 of the 55 corpus logs that tell a story). The comparison and the default
  GIF took the majority, so a run graded A- on validation accuracy was
  tabulated as training accuracy beside that grade, and two detection runs
  were ranked on their box loss. Read it with `told_on(frames)`
  (`story_engine/comparison.py`), as the dashboard does with
  `latestPrimaryKey`; `test_compared_on_the_graded_metric.py` holds every
  corpus log to it.
- **A story sentence may say only what the numbers support.** The phase
  templates once claimed "near-expert performance", "ready to ship" and "the
  model handles glasses, makeup, and partial occlusion", and told the
  fingerprint demo "the model sees faces but not people". A template gets the
  value, the epoch, the last change and the metric's name — nothing else — so
  it may state those, name the phase, and assert what the engine guarantees
  while a phase story is told (within 1% of the run's best; the phase's
  threshold). `test_story_claims.py` ties the wording to `PHASE_STEPS`: change
  a threshold and the sentences stating it fail. Change all three languages.
- **A demo or a "real" fixture is a recording, made from a neutral folder.**
  Two bundled demos were written by hand in the shape the parsers expected,
  and real PyTorch Lightning output (`Epoch 3:`, not `Epoch 3/10:`) went
  unread for the life of the project; a real Ultralytics run was told as
  segmentation off its settings line. A demo ships with the script that
  produced it (`demo/*_source.py`, `demo/README.md`). The libraries print the
  paths they use, so record from somewhere like `C:\tmp\epochix_demos` or
  `/tmp/epochix_demos`: two fixtures were committed carrying a scratch
  folder's path and a user name. `test_no_machine_paths.py` scans every
  tracked file. Do not edit a capture afterwards; record it again. Each log
  folder's README lists every log as a recording (with its script) or a
  hand-written format sample (with the layout it imitates, and whether a
  library really prints it); `test_fixture_provenance.py` fails on a log in
  neither list. A sample named after a framework is not that framework's
  output — `pytorch_lightning_30ep.log` is not Lightning's layout.
- **The VS Code dashboard is fed what the panel really posts.** VS Code's
  webview is out of reach of the browser tests, and the dashboard's side of
  the protocol (`frontend/src/vscode-bridge.js`) never ran in a test until
  `panelMessages.golden.json` held the real panel's messages for two logs;
  `vscode-bridge.test.js` replays them. It found a finished log shown as
  live: the run's end was posted before the dashboard's handshake. After
  changing what the panel posts, write the golden again
  (`EPOCHIX_WRITE_PANEL_GOLDEN=1 npm --prefix epochix-vscode test`) and run
  the frontend's tests.
- **A parser that recognises a line and reads nothing from it must claim it.**
  Returning `[]` hands the line to the fallback parsers: the Keras parser
  skipped a partial progress bar and the universal parser read it anyway.
  `return claim(ctx)` (Python and TypeScript) says the line is accounted for.
- **A warning states its measurement and stands only while it is true.** The
  plateau warning said the model "has stopped finding new patterns" beside a
  grade card reading "still improving". It now quotes the detector's own
  numbers (`test_warning_detector.py` ties the sentence to the constants), a
  `<kind>_cleared` withdraws a `<kind>` everywhere warnings are shown — the
  store, the report (`standing_warnings`) — and a scrubbed view shows what
  stood at that frame (`warningsInView`), not the run's final warnings.
- **A name can be a setting in one log and a metric in another.** `precision`
  is `16` in a Lightning log and `0.87` in a training loop; listed as
  configuration, the metric was dropped everywhere. A name like that goes in
  `VALUE_DECIDES` (`parsers/_never_metrics.py`), not in the skip list.
- **Grading reads the project's `.epochix.yaml`.** The loader was unit-tested
  and called by nothing for the life of the feature. `active_grade_config()`
  is what the pipeline and the server call; `tests/conftest.py` turns the
  lookup off (`EPOCHIX_GRADE_CONFIG=off`) so a developer's own file cannot
  change a test, and a test of the feature turns it back on. The repository
  root must not hold a live `.epochix.yaml` — the template is
  `.epochix.example.yaml`, inert as shipped. A task's entry applies only to
  the metric in `GOVERNED_METRICS`. The extension reads the file too
  (`story/gradeConfig.ts`, a port of `config_loader.py`): change the loader
  and `gradeConfig.golden.json` — Python's reading of a set of sample files —
  is regenerated and replayed, so add a sample for a new rule. The panel
  re-reads an open run when the file changes (`webview/replay.ts`), and
  the server it starts is given the workspace folder, not the file, in
  `EPOCHIX_GRADE_CONFIG`, so a file created later is still found.
- **A frame says how its letter was reached.** `StoryFrame.grade_basis` is
  "thresholds", "improvement" or None, set where the grade is computed, in
  both engines, and pinned per log in `corpus_truth.json`. The card under the
  grade reads it. A new way of grading needs a new value and a sentence for it
  in all three languages — not a sentence that is true of most runs.
- **Coverage sees a child process only if it is told.** `[tool.coverage.run]`
  sat in pyproject and was run by nothing until 2026-11-10. CI's `coverage`
  job now measures the unit and integration suites and adds what the
  `integrations` and `packaged-assets` jobs execute (`test_coverage_workflow.py`
  holds every measured job to it); its summary names the files and functions
  nothing ran. Read it: a file at 0% is an item for ROADMAP.md, not a test
  written for the number. The CLI tests start `python -m epochix`, which
  `patch = ["subprocess"]` measures through the `COVERAGE_*` environment
  variables, and a test that built its child's environment from nothing hid
  two commands: pass them on. `--cov` on part of the suite needs
  `--cov-fail-under=0`; the floor is for the whole.
- **CI installs the lock; users get the newest.** `pyproject.toml` holds floors,
  so a fresh `pip install` can differ from everything CI runs: pytest 9.2 and
  Typer 0.27 were both found by accident. `newest-deps.yml` runs the tests
  weekly on an upgraded lock, off the PR path, and keeps one issue open while
  they fail. Fix what it finds; never commit its lock. macOS runs the same
  steps in `newest-deps-macos.yml`: a job GitHub finds no Mac for is cancelled
  and fails its run, which turned the weekly run red three weeks in a row with
  every test passing.
- **macOS is tested after a change lands, not before.** Its runners queued
  15-18 minutes and were cancelled on four PRs in one afternoon, and no user
  runs on a Mac yet. `macos.yml` runs ci.yml's tests (oldest and newest
  Python), the WebKit render (`browser.yml`, shared with ci.yml) and the VS
  Code extension's host tests on every push to `main`, weekly, on demand, and
  on a PR labelled `macos`; a red run opens one issue. Label a PR `macos` when
  it touches paths, sockets, terminals or the browser.
  `test_macos_workflow.py` keeps each macOS job running ci.yml's command.
  A red macOS run that opened no issue usually means GitHub had no Mac free:
  its summary names the jobs that never got a machine (`waited.yml`, shared by
  both macOS workflows), and `mac-retry.yml` runs them again, twice at most. It
  leaves a run alone when a test failed in it.
- **One Node, and a package that does not support it fails the install.** npm
  only warns, so `@vscode/test-electron` 4, which needs Node 24.5, passed every
  check on Node 22. `ci.yml` sets `npm_config_engine_strict`, and
  `test_node_version.py` holds every workflow to one Node version. The
  extension's `@types/node` stays at the Node its oldest VS Code ships.
- **Throughput from separate CI runs cannot be compared.** GitHub's runners come
  in at least two speeds: the same code reads ~30k or ~45k lines/sec on the
  universal parser depending on which it got. `scripts/compare_benchmarks.py`
  measures the base branch and the change on one runner, and is what fails a PR.
- **Test what the release builds.** 0.7.5–0.7.10 shipped a blank VS Code panel
  because the extension tests ran against `frontend/dist` (the server build)
  while the release packages `build:webview` output. When a release step
  rebuilds something (`vscode:prepublish`), test the rebuild; before tagging,
  `npx --no-install vsce package` and look inside the `.vsix`.

## Dependabot

Land Dependabot PRs with `make land PR=<n>` (`scripts/land_dependabot.py`),
never the GitHub merge button or `gh pr merge`. A squash merge keeps
`dependabot[bot]` as the commit author, and GitHub builds the Contributors list
from commit authors — 31 such merges once put the bot on it, and `main`'s
history was rewritten on 2026-09-23 to re-author them. The script commits the
same change as the maintainer, closes the PR, and refuses a PR whose CI did not
run on a base containing current `main`: `main` is not branch-protected, so that
check is the only gate a direct push has. Security-update PRs come from
Dependabot too; land them the same way. (Dependabot security updates, secret
scanning and push protection are on since 2026-09-23; the first full-history
secret scan found nothing.)

## Tests must execute the path

The dominant source of bugs here has been code that shipped, was documented,
and had never once been run. Unit tests covering the pieces did not catch it;
nothing drove the journey. A new code path needs at least one test that
actually executes it end to end — against the real dependency, not a mock.

Where a test can pass by doing nothing (all skipped, an empty fixture), add a
guard that fails instead. And when narrative or output is chosen at random,
assert over every variant rather than one sampled result.
