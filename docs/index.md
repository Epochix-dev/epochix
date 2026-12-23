---
template: home.html
description: Epochix reads the training log you already have and tells it in plain English, with a letter grade and a live dashboard. No code changes; it runs on your machine.
hide:
  - navigation
  - toc
  - footer
---

## Start where you already work

<div class="ex-ways" markdown>

<div markdown>
### VS Code

```bash
code --install-extension epochix.epochix
```

Or get it from the
[Marketplace](https://marketplace.visualstudio.com/items?itemName=epochix.epochix).
Train in the integrated terminal and the dashboard opens by itself. Python isn't
needed.
</div>

<div markdown>
### Terminal

```bash
pip install epochix
python train.py 2>&1 | epochix --live
```

Finished training already? `epochix train.log` reads the file.
</div>

<div markdown>
### Jupyter and Colab

```python
%load_ext epochix
%epochix train.log
```

The dashboard appears under the cell. `%%epochix --live` follows a cell as it
runs.
</div>

<div markdown>
### Your browser

Paste a log and see its grade, story and learning curve with nothing installed.
The log never leaves your browser.

[Try it on a log](try/index.html){ .md-button }
</div>

</div>

[Get started](quickstart.md) has the steps for each.

## Everything behind the grade

![The Epochix dashboard on the Keras demo run: a warning that progress has slowed, the network's layers, the grade and the story](_assets/dashboard-light.webp#only-light){ .ex-shot width="2040" height="1275" loading=lazy }
![The Epochix dashboard on the Keras demo run: a warning that progress has slowed, the network's layers, the grade and the story](_assets/dashboard-dark.webp#only-dark){ .ex-shot width="2040" height="1275" loading=lazy }

<div class="ex-facts" markdown>

- **A grade that shows its reasoning.** It says whether the letter comes from
  fixed thresholds or from how much the run improved. You can
  [set your own thresholds](config.md#grade-thresholds).
- **Warnings with their measurement.** A plateau warning states how little the
  metric moved and over how many readings, and is withdrawn when progress
  resumes.
- **Your model's layers.** If the log prints a model summary, the network panel
  shows its real layers and parameter counts.
- **Reports to send on.** Export a run as HTML, PDF, Markdown, JSON or an
  animated GIF.

</div>

## Reads what your framework prints

<div class="ex-frameworks" markdown>

- [PyTorch Lightning](parsers.md#pytorch-lightning)
- [Keras and TensorFlow](parsers.md#keras-tensorflow)
- [Hugging Face Transformers](parsers.md#huggingface-transformers)
- [Ultralytics YOLO](parsers.md#ultralytics-yolo)
- [fastai](parsers.md#fastai)
- [Accelerate](parsers.md#accelerate)
- [timm](parsers.md#timms-trainpy)
- [MMEngine](parsers.md#mmengine)
- [Detectron2](parsers.md#detectron2)
- [MLX-LM](parsers.md#mlx-lm)
- [Stable-Baselines3](parsers.md#stable-baselines3)
- [XGBoost, LightGBM and CatBoost](parsers.md#gradient-boosting-xgboost-lightgbm-catboost)
- [scikit-learn](parsers.md#scikit-learns-searches-and-cross-validation)
- [CSV and JSON metrics files](parsers.md#metrics-files)

</div>

Wrote your own loop? One `print` per epoch with named metrics is enough. See
[your own training loop](training-loop.md).

## It tells you when it can't tell

If a value isn't in the log, Epochix leaves it out instead of guessing. When a
dashboard looks emptier than you expected, ask what it could read:

```bash
epochix check train.log
```

It lists the metrics it found and the task it inferred, then says what to print
to get the rest.

## Keep your experiment tracker

A tracker such as W&B, MLflow or TensorBoard records many runs so you can
compare them later. Epochix explains one run in words. It can
[read runs you already have in W&B and TensorBoard](existing-runs.md), so you
can use both.

[Get started](quickstart.md){ .md-button .md-button--primary }
