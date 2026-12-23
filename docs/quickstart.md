---
description: "Get a live Epochix dashboard for your training run: in VS Code with no Python, or from a terminal with one pipe."
---

# Quickstart

Get a live dashboard for your training run, from VS Code or a terminal.
Nothing at hand to train? [Try a recorded run in your browser](try/index.html).

---

## In VS Code, no Python needed

1. Install [**Epochix** from the Marketplace](https://marketplace.visualstudio.com/items?itemName=epochix.epochix).
2. Click the **E** icon in the left sidebar → **▶ Try a Demo Run** — an
   animated dashboard opens on a bundled training run.
3. Run your own training in the integrated terminal — the dashboard opens by
   itself the moment Epochix recognises training output.

That's the whole flow. The Python package below is optional here: the
extension uses it, once installed, for run history, comparison and exports.

---

## From a terminal

### Install

```bash
pip install epochix
```

The [framework callbacks](#common-patterns) are extras: `"epochix[lightning]"`,
`"epochix[hf]"`, or `"epochix[all]"` for both.

### Watch a run as it trains

```bash
python train.py 2>&1 | epochix --live
```

Your browser opens automatically. The dashboard updates in real time.

### Read a finished log

```bash
epochix train.log
```

---

## Common patterns

### PyTorch Lightning

```python
from epochix.integrations.lightning import StoryCallback
import lightning as pl

trainer = pl.Trainer(callbacks=[StoryCallback()])
trainer.fit(model, datamodule=dm)
```

### HuggingFace Trainer

```python
from epochix.integrations.hf import StoryCallback
from transformers import Trainer, TrainingArguments

trainer = Trainer(
    model=model,
    args=TrainingArguments(...),
    callbacks=[StoryCallback(primary_metric="eval_f1")],
)
trainer.train()
```

### Jupyter / Colab

```python
%load_ext epochix

# Parse a finished log:
%epochix train.log

# Live mode — runs this cell and tells its output as it prints:
%%epochix --live
!python train.py
```

The dashboard appears under the cell and stays up for as long as the kernel
runs; both magics share it, on port 7860 unless `--port` says otherwise. A
`%%epochix` cell runs as its own process: either Python, every line, or `!`
shell commands, every line, with `{variables}` from the notebook expanded in
them. It runs until the process ends, and interrupting the kernel stops it.
The story is told from whatever was printed up to then.

### Python SDK

```python
from epochix.sdk import LiveReporter

with LiveReporter(task="classification") as reporter:
    for epoch in range(50):
        # ... your training loop ...
        reporter.log(train_loss=loss.item(), val_accuracy=acc)
```

Pass `model=` to draw the **real** architecture in the Network State panel, and
add `capture_activations=True` to drive the panel's node brightness and dead
nodes from **real** per-layer activation magnitudes captured live during
training (mean `|activation|`, zero-unit fraction, and — via backward hooks —
gradient magnitude). It's opt-in and wall-clock throttled (`activation_hz`,
2 Hz default), so overhead is negligible:

```python
with LiveReporter(
    task="gaze",
    model=model,                  # real layer names / types / params
    capture_activations=True,     # real node activity (default off)
    activation_hz=2.0,            # sampling cap; .item() forces a GPU sync
) as reporter:
    for epoch in range(50):
        # ... train (model.train()) ...
        reporter.log(train_loss=tr_loss, val_loss=va_loss, val_mae_cm=mae)
```

---

## CLI reference

```
epochix --help
```

| Command | Description |
|--|--|
| `epochix <file>` | Parse a finished log file |
| `epochix check <file>` | Say what epochix can read from a log — and what to add |
| `epochix --live` | Pipe stdin in live mode |
| `epochix serve` | Start the dashboard server only |
| `epochix list` | List all saved runs |
| `epochix export <id> --format html` | Export a run |
| `epochix compare <id1> <id2>` | Side-by-side run comparison, as Markdown |
| `epochix race <id1> <id2>` | The comparison as an animated GIF |
| `epochix prune --older-than 30d` | Delete old runs |

---

## Dashboard looks empty or the grade looks wrong?

Ask epochix what it can see:

```bash
epochix check train.log
```

It reports which parser matched, which metrics it found (and their range), the
task it inferred, and — the useful part — exactly what's missing:

```
  parser        universal
  task          custom
  epochs seen   5

  metrics found
    train_loss          5 values   0.4 -> 0.28
    val_loss            5 values   0.207 -> 0.187

  thresholds    built-in

  to improve this run
    ! No task-defining metric (accuracy / AUC / mAP50 / R2 / perplexity ...),
      so the run is told by val_loss and graded on how much it improved
      rather than on a fixed scale. Log one for a grade that says how
      good the model is, e.g.
        print(f"Epoch {epoch}/{total} train_loss={loss:.4f} val_accuracy={acc:.4f}")
    ! No model architecture - the Network panel will stay empty.
      Either print the model summary once at the start ...
```

**Writing your own training loop?** One `print` per epoch is all epochix needs:

```python
print(f"Epoch {epoch}/{total} train_loss={loss:.4f} val_accuracy={acc:.4f}", flush=True)
```

Include the epoch (`Epoch 3/20` or `epoch=3`) so the progress bar advances, and
print your model summary once at the start (Keras `model.summary()`, torchinfo,
or plain `print(model)`) to fill the Network panel.

---

## LLM fallback for unknown log formats (opt-in)

If none of the built-in parsers recognise your log format, epochix can ask a
local Ollama (or OpenAI) to extract the metrics. It is off by default, fires
only at end of stream, and only when the regex parsers found **nothing** — a
normal run never touches it.

```bash
EPOCHIX_LLM_ENABLED=true EPOCHIX_LLM_MODEL=qwen2.5:7b epochix weird.log
```

- **Ollama** (default provider): talks to `EPOCHIX_OLLAMA_URL`
  (default `http://127.0.0.1:11434`).
- **OpenAI**: set `EPOCHIX_LLM_PROVIDER=openai` and `EPOCHIX_LLM_KEY=sk-…`.
- `--no-llm` disables it for a single run.
- LLM-extracted metrics are marked with lower confidence than regex parses,
  and non-numeric or non-finite hallucinations are dropped.

---

## Remote & reverse-proxy deployment

`epochix serve` is a single-origin app; it works well behind a TLS-terminating
reverse proxy **as long as the app is served at the root of its origin** (a
dedicated host/subdomain), because the dashboard references assets, the API and
the WebSocket with absolute-from-root paths (`/assets`, `/api`, `/ws/live`).

- **Bind address**: `epochix serve --host 0.0.0.0 --port 7860` to accept
  non-localhost connections (only do this on a trusted network or behind a
  proxy).
- **TLS**: terminate HTTPS at the proxy. The dashboard detects `https://` and
  automatically upgrades the live feed to `wss://` — no config needed.
- **WebSocket**: the proxy must forward the WebSocket upgrade for `/ws/live/*`
  (e.g. nginx `proxy_set_header Upgrade $http_upgrade; proxy_set_header
  Connection "upgrade";`). If the proxy refuses the upgrade, the dashboard
  falls back to Server-Sent Events at `/sse/live/*` after two refused
  attempts (about a second), and stays live over plain HTTP. The proxy must
  not buffer that response: epochix sends `X-Accel-Buffering: no` for nginx.
- **Auth**: set `EPOCHIX_AUTH_TOKEN` to require a token on the API (as
  `Authorization: Bearer <token>`) and on the WS/SSE feed (as `?token=<token>`),
  and to reveal the API docs at `/api/docs`; leave it unset for localhost-only
  use. In a browser, open any dashboard page once with the token added to its
  address, e.g. `https://story.example.com/?token=<token>`. The page takes it
  out of the address bar at once, keeps it for that tab until the tab is
  closed (a tab opened afresh needs `?token=` again), and sends it on every
  request — as the Bearer header to the API and as `?token=` on the live feed
  only. No link on the page carries it and no export contains it. It does
  appear in the access log of the server and the proxy for that first page
  load and for each live-feed request, so serve over HTTPS and keep those logs
  private. Opened without the token, the page says that it needs one. See
  [Deployment](deployment.md#team-server-lan).
- **CORS**: `EPOCHIX_CORS_ORIGINS` (comma-separated) opts into cross-origin API
  access; the default is same-origin only.

**Not supported:** serving under a URL sub-path (e.g. `https://host/epochix/`).
The dashboard assumes it lives at the origin root — proxy it at the root of a
(sub)domain instead.

---

## Next steps

- [Supported frameworks](parsers.md) — see all supported log formats
- [Deployment](deployment.md) — share with your team
- [Plugins](plugins.md) — add support for custom frameworks
