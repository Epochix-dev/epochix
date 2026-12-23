---
template: home.html
description: Epochix reads the training log you already have and tells it in plain English, with a letter grade and a live dashboard. No code changes; it runs on your machine.
hide:
  - navigation
  - toc
  - footer
---

<div class="ex-head" markdown>

## Everything behind the grade

One dashboard for the whole run. These are its real panels, on the run above.

</div>

<div class="ex-bento" markdown>

<div class="ex-wide" markdown>
### The run in plain English

What the model started at, what it learned and where it is now, in words
anyone on the team can read.

![The dashboard's plain English panel: over 20 epochs the model went from 29.3% to 95.8% accuracy](_assets/panels/explain-light.webp#only-light){ width="1476" height="576" loading=lazy }
![The dashboard's plain English panel: over 20 epochs the model went from 29.3% to 95.8% accuracy](_assets/panels/explain-dark.webp#only-dark){ width="1476" height="576" loading=lazy }
</div>

<div class="ex-crop" markdown>
### A grade that shows its reasoning

Fixed thresholds or improvement: it says which. You can
[set your own](config.md#grade-thresholds).

![The grade panel: A+, 95.8% validation accuracy at epoch 20](_assets/panels/grade-light.webp#only-light){ width="766" height="1016" loading=lazy }
![The grade panel: A+, 95.8% validation accuracy at epoch 20](_assets/panels/grade-dark.webp#only-dark){ width="766" height="1016" loading=lazy }
</div>

<div markdown>
### Your model's layers

If the log prints a model summary, you see its real layers and parameter
counts.

![The network panel: Conv2D, MaxPooling2D and two Dense layers, 8.7K parameters](_assets/panels/network-light.webp#only-light){ width="968" height="1190" loading=lazy }
![The network panel: Conv2D, MaxPooling2D and two Dense layers, 8.7K parameters](_assets/panels/network-dark.webp#only-dark){ width="968" height="1190" loading=lazy }
</div>

<div class="ex-wide" markdown>
### What the curves mean

Overfitting, convergence, stability and the best checkpoint, each with the
numbers it was read from.

![The diagnostics panel: overfitting, convergence, best checkpoint, stability and generalisation, each with its measurement](_assets/panels/diagnostics-light.webp#only-light){ width="1476" height="922" loading=lazy }
![The diagnostics panel: overfitting, convergence, best checkpoint, stability and generalisation, each with its measurement](_assets/panels/diagnostics-dark.webp#only-dark){ width="1476" height="922" loading=lazy }
</div>

<div class="ex-wide" markdown>
### Warnings with their measurement

A plateau warning states how little the metric moved and over how many readings,
and is withdrawn when progress resumes.

![A warning: progress has slowed, the metric moved less than 1% over the last 5 readings](_assets/panels/warning-light.webp#only-light){ width="1476" height="148" loading=lazy }
![A warning: progress has slowed, the metric moved less than 1% over the last 5 readings](_assets/panels/warning-dark.webp#only-dark){ width="1476" height="148" loading=lazy }
</div>

<div markdown>
### Reports to send on

Export a run as HTML, PDF, Markdown, JSON or an animated GIF, or
[compare two runs](cli.md).

```bash
epochix train.log \
  --headless --export pdf
```
</div>

</div>

<div class="ex-head" markdown>

## Start where you already work

Nothing to add to your training script. [Get started](quickstart.md) has the
steps for each.

</div>

<div class="ex-ways" markdown>

<div markdown>
### VS Code { .ex-i .ex-i--vscode }

```bash
code --install-extension epochix.epochix
```

Train in the integrated terminal and the dashboard opens by itself. Python isn't
needed. Also on the
[Marketplace](https://marketplace.visualstudio.com/items?itemName=epochix.epochix).
</div>

<div markdown>
### Terminal { .ex-i .ex-i--console }

```bash
python train.py 2>&1 | epochix --live
```

`pip install epochix`, then pipe your script into it. Finished training already?
`epochix train.log` reads the file.
</div>

<div markdown>
### Jupyter and Colab { .ex-i .ex-i--jupyter }

```python
%load_ext epochix
%epochix train.log
```

The dashboard appears under the cell. `%%epochix --live` follows a cell as it
runs.
</div>

<div markdown>
### Your browser { .ex-i .ex-i--web }

Paste a log and see its grade, story and learning curve with nothing installed.
The log never leaves your browser.

[Try it on a log](try/index.html){ .md-button }
</div>

</div>

<div class="ex-pair" markdown>

<div markdown>
## It tells you when it can't tell

If a value isn't in the log, Epochix leaves it out instead of guessing. When a
dashboard looks emptier than you expected, ask what it could read:

```bash
epochix check train.log
```

It lists the metrics it found and the task it inferred, then says what to print
to get the rest.
</div>

<div markdown>
## Keep your experiment tracker

A tracker such as W&B, MLflow or TensorBoard records many runs so you can
compare them later. Epochix explains one run in words, so you can use both.

It can [read runs you already have](existing-runs.md) in W&B and TensorBoard.
Wrote your own loop? One `print` per epoch with named metrics is enough: see
[your own training loop](training-loop.md).
</div>

</div>

<div class="ex-cta" markdown>

## See what your last run was worth

Paste its log in your browser, or set Epochix up where you train.

[Try it in your browser](try/index.html){ .md-button .md-button--primary }
[Get started](quickstart.md){ .md-button }

</div>
