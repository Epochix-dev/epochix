# Measurement scripts for one-engine-spike.md

These scripts produced the numbers in [../one-engine-spike.md](../one-engine-spike.md).
They are not part of the package or the test suite.

## (a) Pyodide

- [`pyodide_driver.py`](pyodide_driver.py) runs the real `run_pipeline` with
  an in-memory store and hub, under CPython or Pyodide.
- [`pyodide_run.mjs`](pyodide_run.mjs) cold-starts it in Node with the network
  cut, and optionally tells every corpus log.

```bash
node design/one-engine-spike/pyodide_run.mjs <payload> epochix-vscode/media/demo.log tests/fixtures/corpus_truth.json .
```

`<payload>` is a folder holding:

- from `npm install pyodide@314.0.7`: `pyodide.mjs`, `pyodide.asm.mjs`,
  `pyodide.asm.wasm`, `python_stdlib.zip` and `pyodide-lock.json`;
- from `https://cdn.jsdelivr.net/pyodide/v314.0.7/full/`, the wheels the lock
  names for `pydantic`, `pydantic-core`, `typing-extensions`,
  `annotated-types` and `typing-inspection`;
- `pydantic_settings-2.15.0` and `python_dotenv-1.2.2` wheels from PyPI;
- `epochix_closure.zip`: every `src/epochix` module the pipeline loads while
  telling the corpus, with `story_engine/templates/`, at their paths below
  `src/`.

## (b) The paused-prefix golden

- [`gen_pauses.py`](gen_pauses.py) records the golden from any checkout's
  Python.
- [`replay_pauses.ts`](replay_pauses.ts) replays it through the extension's
  engine. Its import is relative: copy it into another checkout to replay that
  checkout's engine.

```bash
uv run --extra dev python design/one-engine-spike/gen_pauses.py . pauses.json 16
```

```bash
npx --prefix epochix-vscode esbuild design/one-engine-spike/replay_pauses.ts --bundle --platform=node --outfile=replay.js
```

```bash
node replay.js . pauses.json
```
