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
- **Check MLX-LM's layout on a Mac.** The `mlx_lm` parser reads a run
  recorded in a Linux container on MLX's CPU build (`mlx_lm_real.log`);
  MLX-LM imports Unix's `resource`, so it does not start on Windows. A log
  from a Mac would show whether Apple's own build prints the same table: help
  wanted in #297.
- **VS Code Marketplace verified publisher.** Eligibility opens around
  January 2027.

---

## Open

From an audit on 2026-11-10 (0.7.40). It is worked through: what it found
shipped between 0.7.41 and 0.7.47, and [CHANGELOG.md](CHANGELOG.md) says what
each release changed. The formats it found unread are read, each from a
recording: runs that count steps (nanoGPT, the PyTorch ImageNet example, a
diffusers LoRA bar, kohya-ss `sd-scripts`, MLX-LM), reinforcement learning
(Stable-Baselines3), the metrics files libraries write (Ultralytics'
`results.csv`, Keras's and PyTorch Lightning's `CSVLogger`, the Hugging Face
`Trainer`'s `trainer_state.json`), timm, MMEngine and Detectron2, on a CPU and
on a GPU. Everything the first coverage run found unexecuted runs in a test,
and the dashboard, its browser tests and the VS Code extension are measured
the same way. The parser docs have a section for every registered parser, and
the PDF report lists a run's milestones. What is left needs hardware we do not
have (above), or is an item below.

Two kinds of evidence appear in an item, and they are not the same:

- **Measured** — `epochix check` run on a real file.
- **Probe** — `epochix check` run on a few lines *typed from memory* of a
  library's layout. A probe says where to look. It is not a fixture and must
  not become one: an item that reads a new format starts by recording a real
  run from a neutral folder ([AGENTS.md](AGENTS.md), "A demo or a 'real'
  fixture is a recording"), and the recording decides everything, the probe
  nothing.

An item that reads a new format ends in a fixture listed in
`tests/fixtures/logs/README.md` with its script, an entry in
`corpus_truth.json`, both engines changed (`make gen-ts-tables`), and one test
that runs the real file through the pipeline.

### 1. A `%%epochix` cell test hung once on Windows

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

### 2. Move epochix.dev off Material for MkDocs before 5 May 2027

The site's theme gets critical fixes and security updates until that date and
none after it; every docs build prints the notice. Its successor, Zensical, is
by the same team and reads `mkdocs.yml`. Look again in March 2027: Zensical
was at 0.1.7 on 2026-12-22, its first 0.1 release is from 2026-11-05, and its
docs say interfaces may still change before 1.0.

**Measured** on 2026-12-22: Zensical 0.1.7 on a copy of the redesigned site
(#308). As it stands the site does not work there, because Zensical has no
`hooks`, and `scripts/docs_hooks.py` supplies the landing page's replay. With
the changes below it built in strict mode with the same pages, addresses,
headings and sitemap as MkDocs. The docs-site and try-it browser tests passed
on it in Edge (Firefox and WebKit were not run), search worked, and a broken
link or section link still failed the build.

What the move needs:

- **The replay written before the build.** A step runs the hook's `replay()`
  and writes a partial that `overrides/home.html` imports. MkDocs built the
  same copy with it, so this can land first, on its own.
- **`page.is_homepage` replaced in `overrides/main.html`.** Zensical leaves it
  undefined without an error, and link previews of the homepage were titled
  "Home · Epochix". Comparing `page.canonical_url` with `site_url` is right in
  both.
- **`variant: classic`** under `theme`, for the look the site's CSS is written
  against.
- **CSS for the search button**, whose markup is new; it is grey in the light
  scheme.
- **The commands**: the `docs` extra in `pyproject.toml`, `docs.yml` and
  `browser.yml`.

A plugin Zensical does not support is ignored without a warning, so a green
build is not proof: compare the two builds page by page again.

From a look at what other tools do and at runs epochix had not been tried on
(2026-12-23):

### 3. Reinforcement fine-tuning is told by its loss

**Probe.** Thirty rows in the layout of TRL's `GRPOTrainer` were read, every
metric of them, and the story was told by `train_loss`: noise around zero,
graded I, while `reward` rose from 0.25 to 0.96. In GRPO the loss is not a
measure of progress. Rows in `DPOTrainer`'s layout were told by the loss too,
with `rewards/accuracies` read and unused. Start with a recording of each on a
small model; then `reward` needs a direction and a place in a task's preferred
keys, as `ep_rew_mean` has for Stable-Baselines3.

### 4. A loss that spikes and recovers is not mentioned

**Probe.** A validation loss that jumped to six times its value for one epoch
and came back was told "Far along", with no warning. The divergence detector
asks for ten times the best. A spike is worth a sentence that states its size
and epoch, and must not fire on a noisy loss: hold it to every corpus log.

### 5. A coding agent cannot ask about a run

`run --json` answers for one log. W&B and Trackio let an agent list runs, read
one and compare two through a Model Context Protocol server. epochix has the
answers (`run_summary.py`, `compare`) and no such door. It would be an extra
(`epochix[mcp]`), read-only, over stdio, so nothing listens on a port.

### 6. Nobody is told when a run ends

A run can diverge at 2 a.m. and the dashboard says so to an empty room.
`knockknock`, the usual answer, was last changed in 2023. `--notify <url>`
would post one message when a live run diverges, dies or ends. The address is
the user's, off unless given, and what is sent is the run's name, grade and
sentence, never log lines.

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
