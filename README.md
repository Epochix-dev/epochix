<h1 align="center">
  <img src="https://raw.githubusercontent.com/epochix-dev/epochix/main/asset/epochix_mark_512.png" alt="Epochix" width="120"><br/>
  Epochix
</h1>

<p align="center"><em>Visual storytelling for deep learning training runs.</em></p>

<p align="center">

[![PyPI version](https://img.shields.io/pypi/v/epochix.svg?color=blue)](https://pypi.org/project/epochix/)
[![Python](https://img.shields.io/pypi/pyversions/epochix.svg)](https://pypi.org/project/epochix/)
[![CI](https://github.com/epochix-dev/epochix/actions/workflows/ci.yml/badge.svg)](https://github.com/epochix-dev/epochix/actions/workflows/ci.yml)
[![VS Code Marketplace](https://img.shields.io/visual-studio-marketplace/v/epochix.epochix?label=VS%20Code)](https://marketplace.visualstudio.com/items?itemName=epochix.epochix)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-green.svg)](https://github.com/Epochix-dev/epochix/blob/main/LICENSE)

</p>

**See what your model is actually doing — training logs become a plain-English story with a letter grade, live in VS Code.**

<p align="center">
  <img src="https://raw.githubusercontent.com/epochix-dev/epochix/main/asset/epochix_demo.gif" alt="Epochix turns a training log into an animated dashboard with a plain-English story and a letter grade" width="820">
</p>

No code changes — it reads your training output as-is. This is the bundled
Keras demo (`epochix demo keras`) — a CNN trained with Keras on scikit-learn's
handwritten digits by
[`demo/keras_image_classifier_source.py`](https://github.com/Epochix-dev/epochix/blob/main/demo/keras_image_classifier_source.py)
— its last epoch, as Keras printed it, and what Epochix says about it:

<!-- readme-example:keras -->
```
Epoch 20/20
43/43 ━━━━━━━━━━━━━━━━━━━━ 0s 5ms/step - accuracy: 0.9666 - loss: 0.1600 - val_accuracy: 0.9578 - val_loss: 0.1658
```
↓
```
⚡ Mastering phase — Grade A+

Mastering: accuracy 95.8% at epoch 20 — three quarters of the way to a perfect score, or more.
Still improving at the last reading — the grade shows where the run got to, not where it was heading.
```
<!-- /readme-example:keras -->

The sentence is one of several phrasings for this phase, so yours may be worded
differently; the phase, the grade and every number come from the log.

---

## Easiest start — VS Code, no setup at all

Not comfortable with terminals? Install the
[**Epochix extension**](https://marketplace.visualstudio.com/items?itemName=epochix.epochix),
click the **E** icon in the sidebar, and hit **▶ Try a Demo Run** — an animated
dashboard opens on a bundled training run. No Python, no data, nothing to
configure.

From there it's automatic: run your training script in the integrated terminal
and the dashboard **opens by itself** when Epochix recognises training output
(Keras, PyTorch Lightning, YOLO, HuggingFace, fastai, or plain `key=value`
logs). A *Get Started* walkthrough inside the extension covers the rest.

Installing the Python package below is optional — it adds run history, run
comparison and exports, and the extension picks it up automatically.

---

## Install

```bash
pip install epochix
```

That is the whole install — every export format (HTML, PDF, Markdown, JSON,
animated GIF) works from it, with no extras.

Optional extras exist only for the training-framework callbacks:

```bash
pip install "epochix[lightning]" # PyTorch Lightning callback
pip install "epochix[hf]"        # HuggingFace Trainer callback
pip install "epochix[all]"       # both of the above
```

---

## Quick start

### Try it instantly — no log of your own needed

```bash
epochix demo            # seq2seq + attention, PyTorch Lightning
epochix demo yolov8     # YOLOv8n object detection, Ultralytics
epochix demo keras      # Keras image classifier
```

Each demo is the recorded console output of a real training run; the script
that produced it sits beside the log in
[`demo/`](https://github.com/Epochix-dev/epochix/tree/main/demo).

### One-liner: pipe any training log

```bash
python train.py 2>&1 | epochix --live
```

### Parse a saved log file

```bash
epochix training.log    # any subcommand can be omitted — it's the default
```

### Classical ML, not just deep learning

XGBoost, LightGBM and CatBoost are read round by round, with the training and
validation curves kept apart — the gap between them is the overfitting signal.
CatBoost prints no metric name, so its eval metric is called a loss or a score
by which way its own running best moves:

```bash
python train_xgb.py 2>&1 | epochix --live
```

<!-- readme-example:xgboost -->
```
[0]	validation_0-logloss:0.51987	validation_1-logloss:0.52369
[1]	validation_0-logloss:0.40326	validation_1-logloss:0.41045
[2]	validation_0-logloss:0.32871	validation_1-logloss:0.34102
[3]	validation_0-logloss:0.27544	validation_1-logloss:0.29870
[4]	validation_0-logloss:0.23610	validation_1-logloss:0.27411
[5]	validation_0-logloss:0.20412	validation_1-logloss:0.26350
[6]	validation_0-logloss:0.17905	validation_1-logloss:0.26112
[7]	validation_0-logloss:0.15833	validation_1-logloss:0.26498
[8]	validation_0-logloss:0.14002	validation_1-logloss:0.27204
[9]	validation_0-logloss:0.12455	validation_1-logloss:0.28033
```
↓
> **Past its best: 0.2611 at round 6, now 0.2803. None of the last three
> readings has come within 1% of it. Next step: keep the checkpoint from round
> 6 if one was saved, and use early stopping on this metric so the next run
> ends there.**
<!-- /readme-example:xgboost -->

scikit-learn works too. A loop printing whatever you already print is enough —
no delimiter required, and the estimator's own `repr()` is not mistaken for
results:

```
iter 18 rmse 12.2614 r2 0.9960
Train accuracy: 1.0000
Test accuracy: 0.9820
```

Train and test are kept as separate series, so two measurements of two
different sets are never drawn as one declining line.

### Stream a remote log over SSH

Training on a GPU box / cluster node, dashboard on your laptop:

```bash
# Direct: tail any remote log into the local dashboard
epochix --ssh kv@trainbox:/workspace/runs/train.log

# With extras (jump host, custom port, key)
epochix --ssh kv@trainbox:/workspace/train.log \
            --ssh-port 2222 \
            --ssh-identity ~/.ssh/id_ed25519 \
            --ssh-opt ProxyJump=bastion.example.com
```

We spawn `ssh -o BatchMode=yes -o ServerAliveInterval=30 <host> 'tail -F …'`
under the hood — your credentials, `~/.ssh/config`, agent and keys are
inherited automatically. The remote path is shell-quoted before being sent so
exotic filenames are safe. Connection drops surface as a clear error rather
than hanging.

The classic Unix pipe still works too if you prefer:

```bash
ssh trainbox 'tail -F /workspace/runs/train.log' | epochix --live
```

### Start the local dashboard server

```bash
epochix serve
# → opens http://127.0.0.1:7860 in your browser
```

### Python SDK

Parse a finished log:

<!-- readme-example:sdk -->
```python
from epochix import parse

run = parse("training.log")
print(run.final_grade.value, run.story_summary)
```
<!-- /readme-example:sdk -->

Stream live during training (PyTorch Lightning):

```python
import lightning as pl
from epochix.integrations.lightning import StoryCallback

trainer = pl.Trainer(callbacks=[StoryCallback()])
```

---

## Features

| | |
|---|---|
| **16 log parsers** | PyTorch Lightning · Keras/TF · HuggingFace (its console and its **`trainer_state.json`**) · YOLO (its console and its **`results.csv`**) · FastAI · Accelerate · **Gradient boosting** (XGBoost/LightGBM/CatBoost) · **Stable-Baselines3** (PPO, DQN, …) · PyTorch example meters (and **timm**) · **MMEngine** · **Detectron2** · **MLX-LM** · a run-long step bar (diffusers LoRA) · Universal — plus an opt-in **LLM fallback** (Ollama/OpenAI) for formats none of them recognise |
| **9 task types** | Classification · Detection · **Segmentation** · Regression · Biometric · Gaze · NLP · Generative · Reinforcement learning |
| **5 training phases** | Awakening → Learning → Understanding → Mastering → Polishing |
| **11 letter grades** | A+ through F, task-specific thresholds, configurable via `.epochix.yaml` |
| **Live streaming** | WebSocket + SSE with ring-buffer replay on reconnect |
| **Exports** | JSON · Markdown · HTML (self-contained < 2 MB) · PDF · animated GIF |
| **i18n** | English · Farsi (RTL) · French — UI *and* story narratives |
| **VS Code** | Activity-bar panel · one-click demo · terminal auto-detect · run compare · `Ctrl+Alt+M` |
| **Integrations** | PyTorch Lightning · HuggingFace · Keras · Jupyter magics · TensorBoard · W&B |
| **Plugin system** | Custom parsers and exporters via `entry_points` |

---

## Already using Weights & Biases or TensorBoard?

Keep them. Epochix answers a different question.

A tracker records **what happened across many runs** so you can compare them
later. Epochix reads **one run** and tells you what it means — where the model
peaked, whether it is overfitting, which epoch was actually best, and a grade
with its reasoning attached.

|  | Experiment tracker | Epochix |
|---|---|---|
| **Setup** | Add `wandb.init()` / `wandb.log()` to your code | Nothing — it reads what you already print |
| **Account** | Required | None. Runs locally, uploads nothing |
| **Works on someone else's log** | No — no SDK call, no data | Yes, including logs from months ago |
| **Answers** | "What were the numbers?" | "What do the numbers mean?" |
| **Sweeps, registry, team dashboards** | Yes | No, and deliberately so |

Point it at runs you already have:

```bash
epochix import-tensorboard runs/experiment_1
```

Or the W&B runs already sitting on your disk — also no account, no network:

```bash
epochix import-wandb wandb/
```

Pass `entity/project/run_id` instead of a path and it fetches from the W&B API,
which does need a key. Both W&B forms need `pip install wandb`.

Full detail: **[Coming from W&B / TensorBoard](https://epochix.dev/existing-runs/)**

---

## Hardware — and a gap you can help close

Nothing in epochix talks to a GPU vendor API. Reading a log needs no
accelerator at all, and **live activation capture** — the per-layer activity in
the Network State panel — uses PyTorch and Keras *forward hooks*, which are
framework APIs, not CUDA ones. There is no device check anywhere in the SDK.

So it should work the same on Apple Silicon (MPS) and AMD (ROCm) as it does on
NVIDIA. "Should" is doing real work in that sentence: we have run it on **CUDA
and CPU** and nowhere else, and an untested path is not a supported one.

`epochix doctor` runs the real capturer on whatever device you have and prints
what came back:

```
torch          2.11.0+cu128
accelerator    cuda  NVIDIA GeForce RTX 5080 Laptop GPU
activations    working (2 of 2 layers captured)
```

**If you are on an M-series Mac or an AMD card, that output is the single most
useful thing you can send us** — working or broken, it settles the question.
Post it on the issue for [Apple Silicon (MPS)](https://github.com/Epochix-dev/epochix/issues/295) or
[AMD (ROCm)](https://github.com/Epochix-dev/epochix/issues/296).

Two formats are read from logs we recorded on a Linux CPU, and want checking
against the hardware people use them on:
[MLX-LM](https://github.com/Epochix-dev/epochix/issues/297) on a Mac and
[Detectron2](https://github.com/Epochix-dev/epochix/issues/298) on an NVIDIA GPU. Each issue gives the commands to
run and what to send back.

---

## Security & deployment

epochix is **secure-by-default**:

- the server binds to `127.0.0.1` (loopback only),
- read endpoints are open to any same-origin page on your machine,
- **write/delete endpoints require either a Bearer token or a same-machine (loopback) caller** — so a malicious tab on another site cannot delete runs or inject metric events,
- **CORS is same-origin only** (no `Access-Control-Allow-Origin` is emitted unless you configure `EPOCHIX_CORS_ORIGINS`),
- the OpenAPI / Swagger UI is hidden unless `EPOCHIX_EXPOSE_DOCS=1` is set or an auth token is configured.

To expose the server beyond your own machine (a shared box, a container, the internet), turn on authentication and configure the allowed origins:

```bash
# Require a token on every request, and only allow your own origin
export EPOCHIX_AUTH_TOKEN="$(openssl rand -hex 24)"
export EPOCHIX_CORS_ORIGINS="https://story.example.com"
epochix serve --host 0.0.0.0 --port 7860
```

| Setting | Env var | Default | Effect |
|---|---|---|---|
| Auth token | `EPOCHIX_AUTH_TOKEN` | _(empty)_ | Require the token on every `/api/*` route except `/api/health` and `/api/version`, and on the live feeds; when empty, write/delete accept loopback callers only |
| CORS origins | `EPOCHIX_CORS_ORIGINS` | _(empty — same-origin only)_ | Comma-separated allowlist (use the explicit `*` to opt into open CORS) |
| Expose API docs | `EPOCHIX_EXPOSE_DOCS` | `false` | Show `/api/docs`, `/api/redoc`, `/api/openapi.json` (auto-on when an auth token is set) |

How the token is checked:

- **REST** (`/api/*`): send `Authorization: Bearer <token>`, e.g.
  `curl -H "Authorization: Bearer $EPOCHIX_AUTH_TOKEN" https://story.example.com/api/runs`.
- **WebSocket / SSE** (`/ws/live/...`, `/sse/live/...`): pass `?token=<token>` in the URL
  (browsers can't set headers on those transports). Without it, live streams are refused.
- The pages themselves (`/`, `/v/<run>`, `/compare`) and their assets are served without
  it; they hold no run data until the API answers.

**Opening the dashboard with a token.** Open any dashboard page once with the token added
to its address — `https://story.example.com/?token=<token>` or
`https://story.example.com/v/<run>?token=<token>`. The page then:

- takes `?token=` out of the address bar straight away, so it is not left in the browser's
  history, a bookmark or a link copied from the address bar;
- keeps it in memory and in that tab's `sessionStorage`, for as long as the tab is open —
  following links in the tab (the run list, a run, a comparison) needs nothing more, but a
  tab opened afresh starts without it, so add `?token=` there too;
- sends it as the `Authorization: Bearer` header on every API request, and as `?token=`
  on the WebSocket and SSE URLs only. No link on the page carries it. Exports are built
  by the server from the stored run and downloaded through the page, so the token is not
  written into an exported report.

Opened without the token, or with a wrong one, the page says so instead of loading. Two
places still see it: the server's (and your proxy's) access log for the first page load
and for each live-feed request, since it is in those URLs — serve over HTTPS and keep
those logs private.

The VS Code extension's own server is started with `EPOCHIX_AUTH_TOKEN` and
`EPOCHIX_CORS_ORIGINS` emptied and listens on `127.0.0.1` only, so a token exported in
your shell for a remote server does not lock the extension out of it.

> **Note:** wildcard CORS (`*`) and credentialed requests are never combined — credentials
> are enabled only when you set explicit origins.

Settings can also be written to a local `.env`:

```bash
epochix config set auth_token "$(openssl rand -hex 24)"
epochix config show
```

---

## Custom grade thresholds

Put a `.epochix.yaml` in the folder you run epochix from to replace the
built-in cut-offs:

<!-- readme-example:thresholds -->
```yaml
version: 1

grade_thresholds:
  classification:    # a task: applies to its accuracy
    "A+": 0.97       # a tighter standard for your domain
    A:    0.93
    B:    0.85
    C:    0.75
    D:    0.60
    F:    0.0
  val_f1:            # a metric: applies to it in any run
    A: 0.90
    B: 0.75
    C: 0.60
    F: 0.0
```
<!-- /readme-example:thresholds -->

Each entry lists the lowest value that still earns a grade — or the highest,
for a metric where lower is better; the order of the numbers says which. A
task's entry applies to that task's main metric only, so thresholds written
for accuracy are never applied to an AUC. `epochix check <log>` shows which
file is in use and whether it applies to that log, and
[`.epochix.example.yaml`](https://github.com/epochix-dev/epochix/blob/main/.epochix.example.yaml)
lists every entry with the built-in values.

The file is read by the command line, the server, the Python SDK and the
VS Code extension, which looks for it from the workspace's first folder and
re-grades the open run when the file changes.

---

## VS Code Extension

Install from the [VS Code Marketplace](https://marketplace.visualstudio.com/items?itemName=epochix.epochix)
or search **"Epochix"** in the Extensions panel.

- Click the **Epochix** icon in the activity bar for the **Runs** view and **▶ Try a Demo Run**
- Press `Ctrl+Alt+M` (`Cmd+Alt+M` on macOS) to open the dashboard panel
- Works in standalone mode (no Python required) or sidecar mode with the Python package

---

## Documentation

Full docs at **[epochix.dev](https://epochix.dev)**

- [Getting started](https://epochix.dev/quickstart/)
- [CLI reference](https://epochix.dev/cli/)
- [Python SDK](https://epochix.dev/api/)
- [Plugin system](https://epochix.dev/plugins/)
- [Configuration](https://epochix.dev/config/)

---

## Contributing

```bash
git clone https://github.com/epochix-dev/epochix
cd epochix
uv run --extra dev pytest tests/unit tests/integration
```

Use `uv run`, as CI does: a bare `pytest` on a machine that also has epochix
installed tests that copy instead of your checkout.

Please read [CONTRIBUTING.md](https://github.com/Epochix-dev/epochix/blob/main/CONTRIBUTING.md) before opening a pull request.

---

## License

[Apache 2.0](https://github.com/Epochix-dev/epochix/blob/main/LICENSE) — © 2026 Epochix Team
