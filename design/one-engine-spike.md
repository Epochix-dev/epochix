# One engine, or a cheaper second one — spike

Status: **answered; (b) landed** · was ROADMAP "Open" item 5 · measured
2026-11-30 on `main` at `cee4b30`

Every engine change is written twice: in `src/epochix/pipeline.py` and by hand
in `epochix-vscode/src/webview/StandaloneEngine.ts` (1,293 lines). Parsers,
tables, thresholds and sentences are generated or replayed from goldens. The
pipeline (sniffing, fallbacks, the idle sniff, warm-up, when a frame is told)
is not. #150 and #152 were both changes to the idle sniff, each ported by
hand.

The spike asked two questions:

- **(a)** Can the Python engine run in the extension through Pyodide?
- **(b)** Failing that, can the pipeline's decisions be recorded as a golden?

## Answer

**(a) It runs, and it should not ship.** The Python pipeline loads under
Pyodide in the extension host's runtime and in a webview's. It works offline,
pydantic-core included, and tells all 63 corpus logs exactly as
`corpus_truth.json` records them. It costs:

- a .vsix 21 times today's;
- about 100 times the cold start;
- about 40 times the memory;
- an asynchronous engine where every caller is synchronous today.

**(b) Yes.** A golden of every quiet pause in the sniff window fails the
extension as it was before either port: 428 pauses before #150, 62 before #152.
It passes #152's port exactly. It also found three things no test had:

1. #150's own port was not #150's Python, and that drift shipped in 0.7.40.
2. The same one-frame drift still exists today.
3. Two live runs in the corpus are told wrongly by Python itself after a pause.

**Landed.** Both findings 2 and 3 are fixed (see "What it found"), and the
golden now holds the engines together on all 3,778 pauses:

- [`scripts/pause_recorder.py`](../scripts/pause_recorder.py) records it
  into `epochix-vscode/src/test/fixtures/pauses.golden.json`;
- `make gen-ts-tables` writes it;
- `pausesGolden.test.ts` replays it;
- the `pause-golden` CI job fails when it is stale.

The measurement scripts are in [`one-engine-spike/`](one-engine-spike/), so
the numbers below can be measured again. `gen_pauses.py` there is the
recorder's first form; it can record any checkout, which is how the old
commits were measured.

## Machine

Windows 11, 24 logical CPUs. Node 24.14.1; CPython 3.12.13 (`uv run --extra
dev`, as CI). Pyodide 314.0.7. For the webview I used the Chromium of an
Electron app's browser pane, the engine a VS Code webview uses. Playwright's own
Chromium could not be started on this machine.

## (a) Python in the extension through Pyodide

### What the pipeline imports

I ran `run_pipeline` over every corpus log and collected every module it
loaded, including the ones imported inside functions.

- **epochix:** 36 modules (pipeline, parsers, normalizer, story_engine,
  models, enums, config, scrub, cross_validation) and 192 template files.
  Zipped, that is 201 KB.
- **Third party:**
  - pydantic, pydantic-core, typing-extensions, annotated-types,
    typing-inspection;
  - pydantic-settings and python-dotenv, through `epochix.config.get_settings`,
    which `run_pipeline` and `active_grade_config` call;
  - pyyaml, only when a project has a `.epochix.yaml`.
- **Not imported:** FastAPI, uvicorn, Starlette, SQLAlchemy, Typer, structlog,
  Pillow, fpdf2, anyio, aiofiles and python-ulid were never loaded.

But `run_pipeline` *takes* a `RunStore` (SQLAlchemy) and a `Hub`, and calls 11
store methods and 3 hub methods. Running it without the server stack needed a
small in-memory store and hub ([`pyodide_driver.py`](one-engine-spike/pyodide_driver.py)).
That is not an API today. A Pyodide engine would first need a store-free entry
point in `pipeline.py`.

Pyodide 314.0.7 ships:

- Python 3.14.2;
- pydantic 2.12.5;
- pydantic-core 2.41.5, built for wasm32;
- pyyaml 6.0.3.

pydantic-settings 2.15.0 and python-dotenv 1.2.2 are not part of Pyodide. They
are pure-Python wheels from PyPI, unpacked into site-packages. CI tests CPython
3.12 against pydantic 2.14.2 and pydantic-core 2.50.2 from the lock, so Pyodide
would be a third environment, with its own versions, to test.

### Measured

| | Extension engine today (TypeScript) | Python under Pyodide |
|---|---|---|
| .vsix | 406.73 KB, 17 files (`npx --no-install vsce package`) | **+8.4 MB** compressed. Raw it is 15.7 MB: `pyodide.asm.wasm` 3.5 MB, stdlib 2.5 MB, pydantic-core 1.3 MB, pydantic 0.46 MB, glue 0.26 MB, epochix 0.17 MB |
| Cold start to the first frame of `media/demo.log`, extension host (Node) | **20–29 ms** (load the bundle, `feed`, `flush`) | **2.08–2.32 s**: runtime 1.22–1.29 s, packages 0.17–0.22 s, importing epochix 0.49–0.73 s, the pipeline 0.07–0.23 s |
| The same, webview (Chromium) | not measured | **2.45–2.68 s** |
| Memory | RSS +3 MB | RSS 45 → 160–166 MB (**+~118 MB**); wasm heap 43 MB; JS heap 51–54 MB in Chromium |
| Offline | yes | **yes**: with `fetch` replaced by one that throws, nothing was requested |
| Corpus | — | 63 of 63 logs as `corpus_truth.json` records them (frames, task, metric, last value, grade, phase) |

Each Pyodide row is three cold runs: three processes in Node, three reloads in
Chromium, with no HTTP caching.

### Where it would run

- **Extension host:** works. Pyodide needs Node 18 or later; VS Code 1.92,
  the extension's floor, runs Node 20.
- **Webview:** works, if two things change:
  - the CSP adds `'wasm-unsafe-eval'` (today it is `script-src 'nonce-…'`
    with `connect-src 'none'`);
  - the payload is served through `asWebviewUri`.
- **Web extension host:** does not apply. The extension has no `browser`
  entry: it reads files and starts the Python sidecar.

### What size does not show

The engine is called **synchronously** in the extension host. `CommandReading`
runs `engine.feed(text); engine.flush()` to decide whether a terminal command
was training. `persistLog`, `DashboardPanel.feed` / `settle` / `flush` and
replay do the same. Pyodide loads asynchronously, and `run_pipeline` is a
coroutine. Every caller would become asynchronous, and the first terminal could
not be recognised until about 2 s after start-up. The alternative is to keep the
runtime resident, at about 118 MB per window.

### Verdict (a)

Not worth it. The working-with-no-Python feature survives, but at these costs:

- 21 times the download;
- 100 times the start-up;
- 40 times the memory;
- an asynchronous rewrite of every call site;
- a new store-free entry point in the pipeline;
- a third Python environment for CI.

All of that is to avoid porting a few hundred lines that (b) can hold in place.

## (b) A golden of the pipeline's decisions

### What is recorded

For every log in `corpus_truth.json`:

- **The story without a pause:** the parser, and every frame as
  `[epoch, metric, value, grade, phase]`.
- **One pause at every line `k` below the sniff window**
  (`SNIFF_SAMPLE_LINES` = 200; from line 200 on, the full window has already
  chosen and a pause does nothing). The stream goes quiet once, after line `k`.
  Each pause records:
  - the parser the idle sniff chose, or none;
  - the frames told by then;
  - the parser and frames at the end, but only when they differ from the run
    without a pause.
- **Compression:** consecutive `k` with the same answer share a row, and frames
  told at the pause are stored as a count when they are the first frames of
  the final story.

**How the pause is made.** No clock is involved. The generator gives the
pipeline a stand-in for its `asyncio` whose `wait_for` times out exactly once,
when `k` lines have arrived. The read it guards goes on, as after a real
timeout. The parser chosen is read off the `Run(parser_used=…)` the pipeline
builds when it chooses. The run is the real `run_pipeline`, with the real
`RunStore` and `Hub`.

**How the extension replays it.** It does what `DashboardPanel` does when a
terminal goes quiet: `feed` the first `k` lines, `settle()`, read what was
chosen and told, `feed` the rest, then `flush()`
([`gen_pauses.py`](one-engine-spike/gen_pauses.py),
[`replay_pauses.ts`](one-engine-spike/replay_pauses.ts)).

### Would it have failed before #150 and #152?

For each fix I recorded the golden from that commit's Python in a temporary
worktree. I then replayed it against the extension's engine at the commit's
parent (the port not yet written) and at the commit itself.

| | Golden from #150 (`9883c66`) | Golden from #152 (`1685c11`) | Today (`cee4b30`) |
|---|---|---|---|
| Logs / pauses checked | 57 / 2,799 | 57 / 2,799 | 63 / 3,778 |
| Extension before the port | **fails**: 428 pauses in 34 logs | **fails**: 62 pauses in 7 logs | — |
| Extension with the port | **fails**: 45 pauses in 3 logs | **passes** | **fails**: 3 pauses in 2 logs; 0 after the fixes below |
| Rows / size | 1,181 / 93 KB | 1,170 / 87 KB | 1,242 / 128 KB (18.5 KB gzipped) |
| Generation, one process | 139 s | 138 s | 245 s; 62 s on 4 processes, 19–21 s on 16; the output is the same |
| Replay in Node | 1.8 s | 1.9–2.0 s | 5.5 s |

The #150 failures include the case #150 was about: the CatBoost log paused
after its first line, where the extension chose the universal parser and told
29 frames named `test`. The #152 failures include its cases: Lightning paused
after line 3, and Ultralytics after line 35 or 49. Neither depended on someone
writing a mirror test.

### What it found

1. **#150's port told one frame fewer than #150's Python, and it shipped.**
   With #150 in both engines, a pause in a preamble still chose the universal
   parser (the bug #152 fixed), but the engines did not agree on what followed.
   The Lightning demo paused after line 3: Python told 17 frames, the extension
   16. This affected 45 pauses in `pytorch_lightning.log`,
   `yolo_real_ultralytics.log` and `yolov8_detection.log`. It was in 0.7.40,
   and #152 hid it by making those pauses choose nothing.
2. **The same drift today.** `diffusers_lora_real.log` paused after line 34,
   and `kohya_lora_real.log` after line 120 or 121. Both engines choose the
   universal parser, and Python tells one frame more. Kohya's first frame is
   `py` 29 in Python and `py` 63 in the extension.

   **Cause:** the universal parser holds a name it does not know until it is
   seen again, then returns the held reading with the current one, so a line
   can carry the story's metric twice: the earlier line's reading and its
   own. Python builds a frame per reading, each under its own line's `seq`.
   The extension built one frame per line, from the last reading, under the
   current line's `seq`. So a loop printing its own score with no epoch lost
   its first reading in VS Code and took its baseline from the second. And
   frames replayed after warm-up shared one `seq`, which the dashboard's store
   drops as repeats.

   **Fixed** in the extension, to Python's behaviour. With only that change,
   the extension replays the golden recorded *before* the finding 3 fix with
   0 differences: the drift was exactly this.
3. **Python tells two recorded live runs wrongly after a pause.** These are
   the same kind of bug as #150 and #152, in logs recorded since then.
   - The diffusers LoRA run paused after line 34 tells 242 frames, the first
     ones named `index`, instead of 120 frames of `train_loss` with the
     `step_bar` parser.
   - The kohya run paused after line 120 or 121 tells 284 frames of a metric
     named `py` (29, 63, 847, …) instead of 113 frames of `train_loss`.

   Both engines did it.

   **Cause:** the idle sniff counts a universal reading when it is tied to an
   epoch or step, and the epoch came from an earlier line. kohya's
   `epoch 1/10` was followed by `train_util.py:693`, read as `py` at epoch 1.
   The diffusers script's "Num batches each epoch = 12" set epoch 12.

   **Fixed** in both engines: a reading counts only when its own line, read
   alone by a fresh parser, prints the counter. Across the corpus that changes
   exactly these three pauses, which now choose nothing, and no story told
   without a pause.

   `mixed_frameworks.log` paused after line 5 still chooses `huggingface`.
   That one is known (#152 measured it), and both engines agree on it.

### How it landed

- **Recording.** `scripts/pause_recorder.py` records the golden with a
  process pool: 18 s on this machine. `make gen-ts-tables` calls it.
- **Shape check.** `test_ts_engine_tables_sync.py` holds the golden's shape:
  every corpus log, every line of the sniff window, and the pauses #150,
  #152 and finding 3 were about, choosing nothing.
- **Staleness check.** Whether the golden is current needs the pipeline run
  3,841 times, about a minute on a 4-process runner, where
  `stories.golden.json`'s check runs it 756 times. So that check is the CI
  job `pause-golden` (`pause_recorder.py --check`), not pytest.
- **Replay.** `pausesGolden.test.ts` replays every pause, about 5.5 s.

## What is not known

- **Other machines.** Pyodide's numbers are from one fast machine with a warm
  disk. A slow laptop, macOS or a first install were not measured.
- **VS Code itself.** Node 24 and an Electron browser pane stood in for VS
  Code's own extension host and webview. Neither was measured inside VS Code.
- **Pyodide beyond one run.** Memory for a second concurrent run was not
  measured. Agreement on the corpus is at four decimals on the last value, not
  every frame bit for bit.
- **What (b) does not exercise:**
  - two pauses in one run;
  - a pause in the middle of a line (a chunk boundary inside it);
  - a run-long step bar redrawn over `\r` (`_finishedRedraws`);
  - what `TerminalFeed` and `CommandReading` decide before an engine exists;
  - any log outside the corpus. The golden is as wide as the corpus and no
    wider.
- **A golden pins drift, not correctness.** It records Python's answer,
  including Python's bugs. Finding 3 showed only because a row carried a
  changed parser and story. A reviewer still has to read what changed when
  the golden is regenerated.
