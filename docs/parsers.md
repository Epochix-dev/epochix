---
description: "The training frameworks and metrics files Epochix reads, with the lines it looks for in each."
---

# Supported Frameworks

epochix auto-detects the framework from your log output.
The detection uses a "sniff" score — the parser with the highest confidence
above the threshold wins. The universal fallback always fires if nothing
else matches.

---

## PyTorch Lightning

**Parser:** `pytorch_lightning`

**Auto-detection regex:**

```
Epoch \d+/\d+:.*\|
```

**Sample log line:**

```
Epoch 5/50: 100%|=====>| 250/250 [00:12<00:00, loss=0.432, val_acc=0.867]
```

**Detected metrics:** Any `key=value` pair inside the progress bar line, except
the bar's own `loss=` when the bar also carries a logged training loss
(`train_loss=`): Lightning 1.x puts a running mean of the last batches'
losses there, which the run never logged. Alone, it is read as the training
loss.

Lightning's bar for epoch N (counted from 0) shows epoch N-1's results, and
is told as epoch N, counted from 1. A finished epoch's bar is drawn three
times on one line: when training is done, after validation (this epoch's
validation beside the epoch before's training metrics), and once the
epoch's training metrics are logged. Each drawing is read, and the
validation bar between them: the validation run under epoch N's bar is told
as epoch N+1, the training metrics when the bar shows them changed, each
once.

---

## Keras / TensorFlow

**Parser:** `keras_tensorflow`

**Auto-detection:** `Epoch N/N` header + progress bar `[====>]`

**Sample:**

```
Epoch 5/50
1563/1563 [==============================>] - 10s - loss: 0.423 - accuracy: 0.867 - val_loss: 0.401 - val_accuracy: 0.874
```

**Detected metrics:** All `key: value` pairs on the progress bar line.

---

## HuggingFace Transformers

**Parser:** `huggingface`

**Auto-detection:** JSON-like dict with `'loss'` key.

**Sample:**

```
{'loss': 0.5123, 'learning_rate': 5e-05, 'epoch': 1.0}
{'eval_loss': 0.3421, 'eval_accuracy': 0.8765, 'epoch': 1.0}
```

**Detected metrics:** All numeric values in the dict.

### The Trainer's `trainer_state.json`

**Parser:** `trainer_state`

The Trainer keeps its own record of a run, `trainer_state.json`, in every
checkpoint folder, and `trainer.save_state()` writes it into the output
folder: `epochix trainer_output/trainer_state.json`. In VS Code a file of
that name has **Open with Epochix** in the explorer.

**Auto-detection:** the file opens with `{` and holds a `"log_history": [`
line, as the Trainer writes it (indented, one key a line).

**Sample:**

```
  "log_history": [
    {
      "epoch": 1.0,
      "eval_accuracy": 0.8177777777777778,
      "eval_loss": 1.3678773641586304,
      "eval_runtime": 0.0446,
      "step": 43
    },
```

**What is read:** each entry of `log_history`, the same dict the console
prints, read as the console's is: `eval_loss` is the validation loss, the
timings are not readings, and the closing summary (`train_runtime`, whose
`train_loss` averages the whole run) is not one either. A value written as
`NaN` is no reading.

**What is not:** the rest of the file (`global_step`, `num_train_epochs`,
the callbacks' state): how the run was set up and where it stopped.

**Recorded:** transformers 5, with the console output of the same run. Every
reading the console printed is in the file, to the four significant digits
it prints, and the run ends on the same metric, grade, phase, milestones and
sentence from either.

---

## Ultralytics YOLO

**Parser:** `ultralytics_yolo`

**Auto-detection:** Training row `epoch/total GPU_mem box_loss cls_loss dfl_loss`
and validation row `all N N precision recall mAP50 mAP50-95`.

**Sample:**

```
      5/50     1.23G   0.456   0.234   0.123   128
                 all   5000   5000   0.712   0.654   0.678   0.432
```

**Detected metrics:** `box_loss`, `cls_loss`, `dfl_loss`, `precision`, `recall`, `mAP50`, `mAP`.

---

## Metrics files

**Parser:** `metrics_file`

A file a library writes beside its run, a header row naming the columns and
then a row per epoch: `epochix runs/detect/train/results.csv`. In VS Code a
file named `results.csv` has **Open with Epochix** in the explorer.

**Auto-detection:** the file's first line is a comma-separated header that
names an `epoch` column and nothing that is a number, and a row after it has
as many cells and a number for the epoch.

**Sample** (Ultralytics' `results.csv`):

```
epoch,time,train/box_loss,train/cls_loss,train/dfl_loss,metrics/precision(B),metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B),val/box_loss,val/cls_loss,val/dfl_loss,lr/pg0,lr/pg1,lr/pg2
1,0.327301,1.13497,2.61264,1.33303,0.64934,0.63333,0.61957,0.44761,1.63536,1.47444,1.28496,0,0,0
```

**What is read:** every cell, under its column's name. Ultralytics' columns are
the console's metrics (`metrics/mAP50(B)` is `mAP50`, `train/box_loss` is
`box_loss`), so the file is told as the console output of the same run is: the
same task, metric, grade and story. Two things differ. The console prints the
run's length (`1/30`) and the file does not, so a short run's phase is placed
by its improvement alone. And the file holds what the console leaves out: the
validation losses and the learning rate of each parameter group, read under
their own names (`val/box_loss`, `lr/pg0`). A `step` column is the reading's
step. An empty cell is no reading, not a zero.

**What is not:** the `epoch` and `step` columns and `time`, the seconds elapsed.

**Recorded:** Ultralytics 8.4 (detection), Keras 2.15's `CSVLogger` and
PyTorch Lightning 1.9's `CSVLogger` (`metrics.csv`), each with the console
output of the same run. Keras's file counts epochs from 0 where its console
counts from 1, so the same run is told one epoch lower from the file.
Lightning's file writes validation and training on separate rows, each
leaving the other's cells empty; read as no reading, the rows make one epoch's
readings. The Hugging Face Trainer's `trainer_state.json` is JSON, and is read
by its own parser (see [HuggingFace Transformers](#huggingface-transformers)).

---

## FastAI

**Parser:** `fastai`

**Auto-detection:** Tabular header `train_loss  valid_loss  metric  time`.

**Sample:**

```
epoch  train_loss  valid_loss  accuracy   time
0      1.4321      1.2345      0.4567     00:12
1      0.9876      0.8765      0.5678     00:11
```

---

## Accelerate

**Parser:** `accelerate`

**Auto-detection:** JSON-like dict (same format as HuggingFace).

---

## PyTorch example meters

**Parser:** `progress_meter`

The `AverageMeter` / `ProgressMeter` rows of the PyTorch ImageNet example
(`pytorch/examples`, `imagenet/main.py`), which a great deal of research code
copied with it.

**Auto-detection:** two or more rows opening `Epoch: [N][i/n]` or `Test: [i/n]`.

**Sample** (the columns are tab separated):

```
Epoch: [0][16/32]  Time  0.544 ( 0.530)  Data  0.036 ( 0.047)  Loss 2.2088e+00 (3.6574e+00)  Acc@1  18.75 (  8.79)  Acc@5  62.50 ( 45.12)
Test: [ 6/10]  Time  0.175 ( 0.180)  Loss 5.8603e+00 (4.7599e+00)  Acc@1   0.00 ( 15.62)  Acc@5  37.50 ( 51.04)
 *   Acc@1 10.333 Acc@5 64.667
```

**What is read:**

- From a training row, the loss of that batch, placed at the fraction of the
  epoch the row states (batch 16 of 32 in epoch 0 is 0.5 epochs in).
- From the ` *` line, the validation result — `Acc@1` as validation accuracy,
  `Acc@5` as top-5 accuracy — at the number of epochs finished, together with
  the training accuracy of that epoch: the running average in brackets on its
  last training row.
- `Acc@k` is a percentage and is stored as a fraction.

**What is not:** a `Test:` row (a validation pass caught part-way through),
the training rows' `Acc@5`, and the `Time` and `Data` timers.

Until the first validation result the run has printed only a loss, so that is
what the story is told by; from then on it is told by validation accuracy.

### timm's `train.py`

timm's training script grew out of the same example and keeps its meters,
with a colon after each name.

**Auto-detection:** two or more rows opening `Train: N [i/n (p%)]` or
`Test: [i/n]`.

**Sample:**

```
Train: 0 [  10/31 ( 35%)]  Loss: 2.52 (2.55)  Time: 0.052s,  615.58/s  (2.209s,   14.49/s)  LR: 5.000e-02  Data: 0.040 (0.185)
Test: [   9/9]  Time: 0.004 (0.016)  loss: 1.8044  top1: 33.6667  top5: 90.0000
Test: loss: 1.8044  top1: 33.6667  top5: 90.0000
```

**What is read:** from a training row, the loss of that batch and the
learning rate, at the fraction of the epoch the row states; from the
`Test: loss: …` line, the validation loss, `top1` as validation accuracy and
`top5` as top-5 accuracy, at the number of epochs finished. `top1` and `top5`
are percentages and are stored as fractions.

**What is not:** the `Test: [` rows, the timers, and the run's closing lines
(`*** Best metric: …` and the results again as JSON).

**Recorded:** timm 1.0.31 with `train.py` from pytorch-image-models at
d90ea08 (`tests/fixtures/logs/timm_real.log`).

---

## MMEngine

**Parser:** `mmengine`

The training loop under OpenMMLab's libraries (MMPretrain, MMDetection, …),
which prints through one logger.

**Auto-detection:** two or more lines stamped `MM/DD HH:MM:SS - mmengine -
LEVEL - `.

**Sample:**

```
12/14 12:39:56 - mmengine - INFO - Epoch(train) [1][10/32]  lr: 1.0000e-03  eta: 0:00:26  time: 0.1757  data_time: 0.0251  memory: 159  loss: 2.1723
12/14 12:39:58 - mmengine - INFO - Epoch(val) [1][10/10]    eta: 0:00:00  time: 0.0374  data_time: 0.0179  memory: 159
12/14 12:39:58 - mmengine - INFO - Epoch(val) [1][10/10]    accuracy: 88.3333  data_time: 0.0179  time: 0.0374
```

Counted in iterations (`train_cfg=dict(by_epoch=False, ...)`):

```
12/14 11:01:12 - mmengine - INFO - Iter(train) [ 60/320]  lr: 1.0000e-03  eta: 0:01:17  time: 0.0198  data_time: 0.0104  memory: 159  loss: 0.1438
12/14 11:01:12 - mmengine - INFO - Saving checkpoint at 64 iterations
12/14 11:01:12 - mmengine - INFO - Iter(val) [10/10]    accuracy: 94.6667  data_time: 0.0095  time: 0.0393
```

**What is read:** from an `Epoch(train)` row, every named value (the loss, its
parts, the learning rate) at its place in the epoch: `[1][10/32]` is 10/32 of
the first epoch. From an `Epoch(val)` row that carries a metric, the
evaluator's values as validation metrics (`accuracy` is validation accuracy),
at the number of epochs finished. A percentage is stored as a fraction.

A run counted in iterations is told by iteration: an `Iter(train)` row's
values at `[60/320]`, 60 iterations in. An `Iter(val)` row does not say at
which iteration validation ran, so its result is told at the last count the
log stated: a `Saving checkpoint at 64 iterations` line when one came first
(exact when checkpoints and validation share an interval, as in the
recording), otherwise the last training row, up to one logging interval
short.

**What is not:** `time`, `data_time` and `memory`; `eta`, a clock; a
validation row with only those; a test loop's rows (`Epoch(test)`,
`Iter(test)`), the finished model evaluated after training; and every other
line the logger stamps (`Exp name: …`, `Saving checkpoint at 5 epochs`).

**Recorded:** MMEngine 0.10.7's getting-started example, counted in epochs
(`tests/fixtures/logs/mmengine_real.log`) and in iterations
(`tests/fixtures/logs/mmengine_iter_real.log`).

---

## Detectron2

**Parser:** `detectron2`

`tools/train_net.py` and any `DefaultTrainer`, from the console or from the
run's `output/log.txt`.

**Auto-detection:** two or more lines stamped by Detectron2's logger,
`[MM/DD HH:MM:SS d2.…]: ` on the console or `[MM/DD HH:MM:SS] d2.… INFO: ` in
`log.txt`.

**Sample:**

```
[12/19 22:51:06 d2.utils.events]:  eta: 0:13:04  iter: 279  total_loss: 1.76  loss_cls: 0.7767  loss_box_reg: 0.8421    time: 1.0627  last_time: 0.5903  data_time: 0.0051  last_data_time: 0.0058   lr: 0.0025
[12/19 22:51:34 d2.evaluation.testing]: copypaste: Task: bbox
[12/19 22:51:34 d2.evaluation.testing]: copypaste: AP,AP50,AP75,APs,APm,APl
[12/19 22:51:34 d2.evaluation.testing]: copypaste: 0.0138,0.0359,0.0050,0.0006,0.0395,0.0036
```

**What is read:** from an `iter:` row, the losses (each the median of the last
20 iterations, as Detectron2 smooths them) and the learning rate, at the
iteration printed; `total_loss` is told as the training loss. From an
evaluation's `copypaste:` rows, every result. `AP` and `AP50` of the boxes are
`mAP` and `mAP50`; the others keep their task in their name (`bbox/AP75`,
`segm/AP`), as in Detectron2's own `metrics.json`. They are percentages and
are stored as fractions, an AP of 0.8% too. A `nan` is no reading.

A run whose loss becomes NaN stops on `FloatingPointError: Loss became infinite
or NaN at iteration=992!` and the losses it could not log
(`'loss_cls': np.float64(nan)`); the story says the run diverged at that
iteration.

An evaluation does not say at which iteration it ran, and prints just before
that iteration's own row, so it is told at the last iteration the log stated,
up to one logging interval (20) short. The one after training is exact.

**What is not:** `eta`, the timers and `max_mem`; the configuration, the
environment and the model the run prints before it starts; the evaluation's
own tables, which hold the same numbers again.

**Recorded:** Detectron2 0.6's `train_net.py`, a RetinaNet on its own 100-image
COCO sample, on a CPU: the console (`tests/fixtures/logs/detectron2_real.log`)
and the `log.txt` of the same run
(`tests/fixtures/logs/detectron2_logfile_real.log`). On a GPU, the same settings
at the config's image sizes (`tests/fixtures/logs/detectron2_gpu_real.log`):
every row ends with `max_mem`, and the run diverged at iteration 992.

---

## MLX-LM

**Parser:** `mlx_lm`

Fine-tuning with `mlx_lm.lora`.

**Auto-detection:** the table's header, `iter   train_loss     tok/s     tokens`.

**Sample:**

```
  iter   train_loss     tok/s     tokens
     1    val 3.146    26.84s
    10    2.695 ▼       25      0.9k
    40    2.144 ▲       22      3.9k
```

**What is read:** the training loss (the mean since the last report) and, from
a `val` row, the validation loss, each at its iteration.

**What is not:** the tokens per second and the tokens trained so far; the
`Test loss … Test ppl …` line that `--test` prints after training, the
finished model evaluated and no point in the run; the box of settings above
the table; the checkpoints saved.

**Recorded:** MLX-LM 0.32.2 (`tests/fixtures/logs/mlx_lm_real.log`), on Linux
with MLX's CPU build. The table is printed by the same Python code on a Mac,
but no log from one has been checked:
[one is wanted](https://github.com/Epochix-dev/epochix/issues/297). Older
releases are described as printing `Iter 10: Train loss ..., Learning Rate
...`; no such log was recorded, and the parser does not read it.

---

## Stable-Baselines3

**Parser:** `stable_baselines3`

The table Stable-Baselines3 prints at `verbose=1`: every rollout for PPO and
A2C, every `log_interval` episodes for DQN, SAC and TD3.

**Auto-detection:** two or more section rows (`| rollout/ |`, `| time/ |`) and
two rules of dashes.

**Sample:**

```
-----------------------------------------
| rollout/                |             |
|    ep_len_mean          | 25.8        |
|    ep_rew_mean          | 25.8        |
| time/                   |             |
|    iterations           | 2           |
|    total_timesteps      | 4096        |
| train/                  |             |
|    loss                 | 7.28        |
|    n_updates            | 10          |
-----------------------------------------
```

**What is read:** every row, under its section's name (`rollout/ep_rew_mean`,
`train/loss`), one frame a table. The run is told by the mean episode reward,
as a reinforcement-learning task: graded on its rise from the first reading,
since what an episode can pay belongs to the environment and no log states it
(a project that knows can give bands, `reinforcement` in `.epochix.yaml`).

**What it counts by:** a table with `time/iterations` (PPO, A2C) counts by
iteration — not by epoch: PPO runs ten epochs over each rollout. One without
(DQN, SAC, TD3) counts by step, `time/total_timesteps`.

**What is not:** the `time/` section (the counters, frames per second, seconds
elapsed) and `train/n_updates`. The episode length is read but given no
direction: longer is better in CartPole and worse in MountainCar. An
`EvalCallback`'s `eval/` section is read under its own names, but has not been
recorded, and the story is not told by it.

---

## A run-long step bar

**Parser:** `step_bar`

One tqdm bar for the whole training, described `Steps`, as the diffusers
training scripts draw (`train_dreambooth_lora_sdxl.py` and its siblings), or
`steps`, as kohya-ss `sd-scripts` draws (`train_network.py`,
`sdxl_train_network.py`). The bar is everything such a run prints about how
it is going.

**Auto-detection:** two or more redraws of a bar described `Steps` (or
`steps`) that carries `key=value` pairs.

**Samples:**

```
Steps:  32%|###2      | 39/120 [00:26<00:43,  1.85it/s, loss=0.0129, lr=0.0001]
steps:  33%|███▎      | 40/120 [00:28<00:57,  1.39it/s, avr_loss=0.0112]
```

**What is read:** every `key=value` on the bar, each time the values change,
at the step the bar stands at; the bar's total is the run's length. The step
is the x-axis: there is no epoch to count.

The bar is redrawn in place — in a file, a 1,500-step run is a handful of
lines — so this bar's redraws are read one by one where every other line is
read in its final state. A live run is read as the redraws arrive: in the VS
Code terminal, from a tailed file, piped to `epochix -`, and tailed over SSH.
Every other bar still waits for its line to end, on every one of them.

What diffusers' bar carries is the loss of ONE batch. For a diffusion model
that number depends mostly on which noise level the batch drew, so it jumps
from step to step by an order of magnitude on a healthy run. Such a run is
charted as logged and [not given a letter](training-loop.md#readings-that-cannot-be-compared):
one reading does not say where it is.

kohya's `avr_loss` is the training loss averaged over the last epoch's worth
of batches, so it is read as the training loss (`train_loss`) and charted at
every step. It is [not given a letter](training-loop.md#readings-that-cannot-be-compared):
each reading shares all but one batch with the one before, and the first
epoch's readings average fewer batches than the rest. Between epochs kohya
prints `epoch 2/10` on a line of its own; it names no metric, and the step
stays the x-axis.

---

## Gradient boosting: XGBoost, LightGBM, CatBoost

**Parser:** `boosting`

The row each library prints for a boosting round.

**Auto-detection:** rows that open with the round — `[N]`, or CatBoost's
`N:` — and carry a `name: value` pair; three of them settle it.

**Samples** (XGBoost, LightGBM, CatBoost; the columns are tab separated):

```
[0]  validation_0-logloss:0.58058  validation_0-error:0.37324  validation_1-logloss:0.58252  validation_1-error:0.37063
[1]  training's binary_logloss: 0.58005  training's auc: 0.99066  valid_1's binary_logloss: 0.583386  valid_1's auc: 0.963103
0:  learn: 75.1450310  test: 69.8618753  best: 69.8618753 (0)  total: 136ms  remaining: 40.7s
```

**What is read:** every `name: value` pair on a round's row, at that round.
The round is the x-axis; there is no epoch.

- The eval set a name opens with says its split: `validation`, `valid`,
  `eval`, `test`, `holdout` and `dev` are validation; `training`, `train`,
  `learn` and `fit` are training. `valid_1's auc` is the validation AUC.
- XGBoost's scikit-learn API numbers its eval sets (`validation_0`,
  `validation_1`) and does not say which is which. With two or more on a
  row, the first is read as training and the last as validation, the order
  `eval_set=[(X_train, y_train), (X_test, y_test)]` has in XGBoost's
  documentation; one alone is validation. A set between them keeps its
  number. LightGBM's and CatBoost's names are taken at their word.
- CatBoost names the split and not the metric. Its running best (`best:`)
  says which way the metric runs: following the maximum, it is a score
  (`val_score`); following the minimum, a loss (`val_loss`). Rows are held
  until one shows which, at most ten; a metric that has not moved by then is
  told as `val_metric`, which claims no direction (a recorded run whose AUC
  was 1.0 every round is not given a letter). With no eval set the only split is `learn`, the objective being
  minimised (`train_loss`). With several eval sets (`test`, `test1`, …) the
  running best follows the last, so that one is the validation curve and the
  others keep their position (`eval0_loss`).

**What is not:** CatBoost's `best`, `total` and `remaining`; the best round
reprinted when training stops (LightGBM's `Early stopping, best iteration
is:` and the row after it); CatBoost's closing `bestTest =` and
`bestIteration =`.

**Recorded:** XGBoost, LightGBM and CatBoost on scikit-learn's bundled data
(`tests/fixtures/logs/xgboost_real_classifier.log`,
`tests/fixtures/logs/lightgbm_real_classifier.log`,
`tests/fixtures/logs/catboost_real_regressor.log`; all eight runs are made
by `boosting_real_source.py`).

---

## Universal fallback

**Parser:** `universal`

Matches any log that contains at least one of:

- `key=value` pairs
- `key: value` pairs (lower confidence)
- JSON fragments `{...}` containing numeric values

Confidence: `0.10` — it always fires as a last resort.

### Loops that count steps

A row that opens with a counter (`epoch`, `step`, `iter`, `iteration`, `batch`
or `round`, then a number) may carry its metrics as bare `name value` pairs,
as nanoGPT's training loop and the many loops written after it do:

```
step 250: train loss 2.4293, val loss 2.4447
iter 260: loss 2.4461, time 16.42ms, mfu 0.08%
```

- The name must be a metric Epochix recognises; `mfu` above is not read.
- A split word in front of the name belongs to it: `val loss` is the
  validation loss, not a second training loss.
- The value ends at a space, a comma, a semicolon or the end of the line. A
  number glued to its unit (`16.42ms`, `0.08%`) is not a value.
- A line that does not open with a counter is prose, and is not read this way.

A run that prints `step N` and never an epoch is told by step: the step is its
x-axis, as an iteration or a boosting round is. Once an epoch is printed, a
step counts within it.

Python source echoed to the console is settings, not results: an assignment
followed by a `#` comment (`learning_rate = 1e-3 # ...`), and the lines
nanoGPT's configurator opens with `Overriding`.

### scikit-learn's searches and cross-validation

The row `GridSearchCV` prints for each fit at `verbose=3`.

**Samples** (a search; with `return_train_score`; with two `scoring` names):

```
Fitting 3 folds for each of 6 candidates, totalling 18 fits
[CV 1/3] END ................C=0.1, gamma=0.001;, score=0.292 total time=   0.1s
[CV 1/3] END C=0.1, gamma=0.001;, score=(train=0.282, test=0.292) total time=   0.1s
[CV 1/3] END C=0.1, gamma=0.001; accuracy: (train=0.282, test=0.292) f1_macro: (train=0.134, test=0.141) total time=   0.2s
```

**What is read:** a fold is a repeat, not a step, so a row's score is
collected, and the folds are told as one reading when the log ends: their
mean. A search's folds are grouped by the parameters between `END` and `;`,
and the reading is the mean of the candidate that scored highest
(scikit-learn's scorers are higher-is-better; a loss arrives negated, as
`neg_mean_squared_error`). Each `scoring` name is a metric of its own, and of
a `(train=…, test=…)` pair the test score is read.

**What is not:** the parameters, which are settings and not results, and the
time each fit took.

A bare `score` names no metric, so nothing says what scale it is on, and one
reading has no movement to measure: such a search is not given a letter.
`accuracy` is graded on its thresholds. `epochix check` lists every
candidate's mean and spread, and which one is charted.

**Recorded:** scikit-learn 1.9, an SVC on the bundled digits
(`tests/fixtures/logs/gridsearch_real.log`,
`tests/fixtures/logs/gridsearch_real_train_score.log`,
`tests/fixtures/logs/gridsearch_real_multimetric.log`; made by
`gridsearch_real_source.py`). `RandomizedSearchCV` and `cross_val_score`
have not been recorded; a `[CV] END` row with no parameters is read as one
candidate, every fold in its mean.

---

## Not read yet

Every format this page once listed here has been recorded and has a parser.
If yours is read badly, [open an issue](https://github.com/Epochix-dev/epochix/issues)
with a few real lines of it: a parser here is written from a recording, never
from a description.

---

## LLM fallback (opt-in)

For completely unrecognised formats, an optional LLM-powered extractor
can be enabled:

```bash
# Ollama (local)
export EPOCHIX_LLM_URL=http://localhost:11434
epochix train.log

# OpenAI
export EPOCHIX_LLM_KEY=sk-...
epochix train.log
```

The LLM fallback batches 20 lines per call and asks the model to extract
`{key, value, epoch}` tuples as JSON. It has a confidence of `0.55` —
lower than all regex parsers.

---

## Writing a custom parser

See [Plugins](plugins.md).
