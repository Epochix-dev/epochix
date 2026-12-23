---
description: "Every epochix command and its options, from reading a log to exporting, comparing and pruning runs."
---

# CLI reference

Every command below is real and current — run `epochix <command> --help` for the
full option list, which is generated from the code itself.

If the dashboard looks empty or the grade looks wrong, start with
[`epochix check`](#epochix-check). It reports what the parsers can and cannot
read from your log and tells you what to add.

`epochix --version` prints the installed version.

---

## `epochix run`

Parse a training log and visualise it. This is the default action, so
`epochix train.log` and `epochix run train.log` are the same thing.

```bash
epochix run train.log
```

Useful options:

| Option | What it does |
|---|---|
| `--headless` | Do not open a browser. Use in CI. A log file is read without starting a server, so any number can be read at once. |
| `--json` | Print the run as one JSON document and nothing else on stdout: see [below](#for-scripts-and-coding-agents). |
| <code>--export html&#124;pdf&#124;md&#124;json</code> | Write a report (requires `--headless`). |
| `--output`, `-o` | Where to write that report. Parent directories are created. Defaults to `<run_id>.<format>` in the current directory. |
| `--port`, `-p` | Server port (default: `EPOCHIX_PORT`, or `7860`). |
| `--task`, `-t` | Force the task type instead of detecting it. |
| `--name`, `-n` | Give the run a readable name. |
| `--no-llm` | Disable the optional LLM fallback parser. |
| `--notify URL` | Post a message when the run ends or goes wrong. See [below](#be-told-when-a-run-ends). |

Watch a run as it trains by piping into epochix. Piped input is detected
automatically, and `--live` forces it:

```bash
python train.py | epochix
python train.py | epochix --live
```

To follow a file that is still being written, or a log on another machine, see
`--tail` and `--ssh` in `epochix run --help`.

### For scripts and coding agents

```bash
epochix run train.log --json
```

The document says what the run came to, so a sweep, a CI job or a coding agent
can decide what to do next without reading the log:

| Field | What it holds |
|---|---|
| `final_grade`, `grade_basis`, `phase` | The grade, whether it came from `thresholds` or from `improvement`, and the phase. |
| `primary_metric`, `lower_is_better` | The metric the run is told on and which way is better; `null` when nothing says. |
| `latest`, `best` | A `value` and its `epoch`. `counter` says what that number counts: `epoch`, `step`, `iteration` or `round`. |
| `diverged` | `true` when the loss blew up or became NaN and did not recover. |
| `stopped_on_error` | The name of the error the log ends on, such as `KeyboardInterrupt`, or `null`. |
| `warnings` | The warnings still true at the end, each with its `kind`, `epoch` and `message`. |
| `metrics` | The last value of every metric read. |
| `story_summary` | The run in words. |

It also carries `id`, `name` and `task`. A field the log gives no answer for is
`null`, never zero. Piped input works too, with `python train.py | epochix
--json`; if the dashboard's port is taken, the run is read without one.

### Be told when a run ends

Give `--notify` an address, and Epochix posts one message to it when the run
ends, with its grade and the sentence that sums it up:

```bash
python train.py | epochix --notify https://ntfy.sh/my-secret-topic
```

A live run also sends a message:

- **when it diverges**, as it happens, once;
- **when its log goes quiet**: no new line for 30 minutes, which may mean it
  finished, stopped or hung. Change the wait with `--notify-quiet MINUTES`; `0`
  turns it off. A log followed with `--tail` has no end Epochix can see, so
  there this is the message that says the run is over.

A run that crashed is named as such, with its error, if the traceback reached
the log. Add `2>&1` before the pipe so that it does.

| Address | What is posted |
|---|---|
| A [Slack webhook](https://docs.slack.dev/messaging/sending-messages-using-incoming-webhooks/) | A message in its channel |
| A [Discord webhook](https://docs.discord.com/developers/resources/webhook) | A message in its channel, which can mention nobody |
| An [ntfy.sh](https://docs.ntfy.sh/publish/) topic | A notification on your phone. For a server of your own, write `ntfy+https://ntfy.example.org/topic` |
| Anything else | JSON with `text`, `event` (`ended`, `stopped`, `diverged` or `quiet`), `title`, `message`, `run` and `grade` |

Nothing is sent unless you ask for it. What is sent is the run's name, its
grade, the sentence Epochix tells and the name of the error, never a line of
your log. Anyone who knows an ntfy.sh topic can read it, so pick a name nobody
would guess. A message that cannot be sent is reported in the terminal and
changes nothing else.

## `epochix demo`

See the dashboard without training anything of your own. Each demo is the
recorded console output of a real training run; the script that produced it
sits beside the log in the repository's `demo/` folder.

```bash
epochix demo
epochix demo yolov8
epochix demo keras
```

| Demo | The run |
|---|---|
| `seq2seq` (default) | A GRU encoder-decoder with attention translating French to English, trained with PyTorch Lightning. It overfits mildly towards the end, and the dashboard says so. |
| `yolov8` | YOLOv8n fine-tuned with Ultralytics on COCO128, the 128-image tutorial set. Its validation images are its training images, so the mAP shows fit, not generalisation. |
| `keras` | A small CNN on scikit-learn's handwritten digits, trained with Keras 3. It is still setting new bests at its last epoch, and the grade says so. |

## `epochix check`

Explain what epochix can read from a log — and what to add so it can read more.
Nothing is stored and nothing is served; this only reports.

```bash
epochix check train.log
```

Reach for this first when a run produced no story, an unexpected grade, or an
empty architecture panel. It names the metric the run is told by, and which
grade thresholds apply — the built-in ones, or your
[`.epochix.yaml`](config.md#grade-thresholds) and whether any entry in it
applies to this log.

## `epochix serve`

Start the server on its own, without processing a run.

```bash
epochix serve --port 7860
```

If the port is taken, epochix says so and suggests another rather than raising
a traceback. `--host` and `--port` default to `EPOCHIX_HOST` and
`EPOCHIX_PORT`, or `127.0.0.1:7860`. Binding a non-loopback host without
`EPOCHIX_AUTH_TOKEN` prints a warning, from `serve` and from the server
`epochix <log>` starts alike — see [Configuration](config.md).

## `epochix list`

List saved runs, newest first.

## `epochix open`

Open a saved run in the browser by run ID. It starts a server for the
dashboard on `EPOCHIX_HOST` and `--port` (default: `EPOCHIX_PORT`, or
`127.0.0.1:7860`), and stops if that port is already taken, before opening
anything. With `EPOCHIX_OPEN_BROWSER=false` it prints the address
instead.

## `epochix export`

Export a saved run as HTML, PDF, Markdown, or JSON.

```bash
epochix export <run_id> --format md --output report.md
```

PDF needs the extra: `pip install 'epochix[pdf]'`.

## `epochix compare`

Compare two or more saved runs as a document: the same explanation the
dashboard's comparison view gives — who finished ahead, or why the runs
cannot honestly be ranked — and each run's grade, final and best value.

```bash
epochix compare <run_a> <run_b> --output comparison.md
epochix compare <run_a> <run_b> --format pdf --output comparison.pdf
```

Markdown prints to the terminal without `--output`. The PDF adds the runs'
curves overlaid on one chart — only when they measure the same metric, since
the text refuses to rank runs that do not — and is written to
`comparison.pdf` without `--output`. It is told in the first run's language
unless `--locale` says otherwise. The comparison view in the dashboard has
both downloads beside its race GIF.

## `epochix race`

Animate several runs racing on one metric, as a GIF for a slide.

```bash
epochix race <run_a> <run_b> --metric val_accuracy --output race.gif
```

## `epochix prune`

Delete runs that started more than N days ago (`--older-than 30d`; only
days are understood). Check first with `--dry-run`:

```bash
epochix prune --older-than 30d --dry-run
```

## `epochix config`

Show or set configuration values. See [Configuration](config.md).

```bash
epochix config show
epochix config set port 8080
```

## `epochix import-tensorboard`

Tell the story of a run you already logged to TensorBoard. The scalars are
read straight off disk: no account, no network. See
[Already using W&B, TensorBoard, or plain logs?](existing-runs.md).

```bash
epochix import-tensorboard runs/exp1
```

## `epochix import-wandb`

Tell the story of a Weights & Biases run. Give it your local `wandb/`
directory, one run directory inside it, or a `.wandb` file, and nothing
leaves your machine. Give it `entity/project/run_id` to fetch from the W&B
servers instead, which needs your API key in `WANDB_API_KEY`.

```bash
epochix import-wandb wandb/
epochix import-wandb my-team/my-project/abc123
```

## `epochix doctor`

Print diagnostics to paste into a bug report: versions, which optional
features are installed, your accelerator and whether activation capture works
on it, whether the dashboard shipped, and how many runs are stored. It prints
no run names, file paths or log contents.

```bash
epochix doctor
```
