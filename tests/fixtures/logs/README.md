# Test logs

Every log here is one of two things, and this file says which.
`tests/unit/test_fixture_provenance.py` fails when a log is in neither list,
or when a listed script is missing.

## Recorded runs

The console output of a real run, byte for byte, progress-bar redraws
included. Record one again from a neutral folder (the libraries print the
paths they use); never edit a capture by hand.

| Log | The run | Script |
|---|---|---|
| `accelerate_real.log` | `accelerator.print({...})` of a dict with the global `step`, from a small loop run through Accelerate 1.15, 4 epochs. | `accelerate_real_source.py` |
| `catboost_real_classifier.log` | CatBoost classifier, `eval_metric="AUC"`, breast cancer data. | `boosting_real_source.py` (`cb_clf`) |
| `catboost_real_flat_auc.log` | CatBoost on data its first tree separates: AUC 1.0 every round, so nothing says which way the metric runs. | `boosting_real_source.py` (`cb_flat_auc`) |
| `catboost_real_no_eval_set.log` | CatBoost classifier fitted with no eval set. | `boosting_real_source.py` (`cb_no_eval_set`) |
| `catboost_real_regressor.log` | CatBoost regressor stopped by its overfitting detector. | `boosting_real_source.py` (`cb_reg`) |
| `catboost_real_two_eval_sets.log` | CatBoost regressor with two eval sets. | `boosting_real_source.py` (`cb_two_eval_sets`) |
| `detectron2_real.log` | Detectron2 0.6's `tools/train_net.py` on its own RetinaNet quick schedule and 100-image COCO sample, 1,500 iterations on a CPU, evaluated every 300. 700 lines of environment, configuration and model first, then `iter: 19  total_loss: …` rows and `copypaste:` results. The detector barely learns (AP50 0.18% at the end), and two of the five evaluations found no prediction: every result `nan`. | `detectron2_real_source.py` |
| `detectron2_gpu_real.log` | The same script's settings on an NVIDIA GPU (an RTX 5080 Laptop, through Docker), at the config's own image sizes: every row ends with `max_mem`. The loss climbs from iteration 519 and becomes NaN at 992; Detectron2 stops with `FloatingPointError`, its logger's traceback printed before the last row, and Python's again at exit. Its three evaluations found nothing (`nan`, then 0). | `detectron2_gpu_real_source.py` |
| `detectron2_logfile_real.log` | The `output/log.txt` Detectron2 wrote in the run above: the same records, stamped `[12/19 22:46:20] d2.utils.events INFO: `. | `detectron2_real_source.py` |
| `diffusers_lora_real.log` | diffusers 0.42's `train_dreambooth_lora_sdxl.py`: an SDXL LoRA, 120 steps on a GPU, a checkpoint every 40. One tqdm bar for the whole run, redrawn in place — five lines of the file hold every step. | `diffusers_lora_real_source.py` |
| `fastai_real.log` | fastai 2.8's results table from a tabular learner, 4 epochs. | `fastai_real_source.py` |
| `gridsearch_real.log` | scikit-learn 1.9's `GridSearchCV` at `verbose=3`, an SVC on the digits. | `gridsearch_real_source.py` (`plain`) |
| `gridsearch_real_multimetric.log` | The same with two `scoring` names and `return_train_score`: `accuracy: (train=…, test=…) f1_macro: (…)`. | `gridsearch_real_source.py` (`multi`) |
| `gridsearch_real_train_score.log` | The same with `return_train_score`: `score=(train=…, test=…)`. | `gridsearch_real_source.py` (`train`) |
| `huggingface_real_trainer.log` | A small MLP trained with `transformers.Trainer` (transformers 5). | `huggingface_real_source.py` |
| `huggingface_real_trainer_v4.log` | The same script on transformers 4.57: bare numbers, and the bar on the same line as the dict. | `huggingface_real_source.py` |
| `huggingface_trainer_state_real.json` | The `trainer_state.json` that `trainer.save_state()` wrote at the end of the run below: the Trainer's own record, its `log_history` holding the dicts the console printed. | `huggingface_trainer_state_real_source.py` |
| `huggingface_trainer_state_real.log` | The `huggingface_real_source.py` run (transformers 5), 10 epochs, saving its state at the end. | `huggingface_trainer_state_real_source.py` |
| `keras2_real_verbose1.log` | A small MLP with Keras 2 (TensorFlow 2.15), `verbose=1`, redirected to a file. | `keras2_real_source.py` (`1`) |
| `keras2_real_verbose2.log` | The same, `verbose=2`. | `keras2_real_source.py` (`2`) |
| `keras2_csvlogger_real.csv` | The `CSVLogger` file of the run below: `epoch,accuracy,loss,lr,val_accuracy,val_loss`, epochs counted from 0. | `keras2_csvlogger_real_source.py` |
| `keras2_csvlogger_real.log` | The `keras2_real_source.py` model and data with Keras 2 (TensorFlow 2.15), `verbose=2`, 12 epochs, and a `CSVLogger` writing the file above in the same run. | `keras2_csvlogger_real_source.py` |
| `keras_real_verbose2.log` | The demo CNN with Keras 3, `verbose=2`. | `../../../demo/keras_image_classifier_source.py` (`steady 2`) |
| `kohya_lora_real.log` | kohya-ss sd-scripts v0.9.1's `sdxl_train_network.py`: an SDXL LoRA on the U-Net, 120 steps (ten epochs of twelve) on a GPU, a checkpoint every 40. One tqdm bar described `steps`, carrying only `avr_loss`, the loss averaged over the last epoch's batches; `epoch N/10` printed between epochs ends its line. | `kohya_lora_real_source.py` |
| `lightning_csvlogger_real.csv` | The `CSVLogger` file (`csv/version_0/metrics.csv`) of the run below: validation and training on separate rows, each leaving the other's cells empty, with `epoch` and `step` columns. | `lightning_csvlogger_real_source.py` |
| `lightning_csvlogger_real.log` | PyTorch Lightning 1.9, a small MLP on four seeded Gaussian clusters, 8 epochs on CPU, the training loss and the validation loss and accuracy on the bar, and a `CSVLogger` writing the file above in the same run. | `lightning_csvlogger_real_source.py` |
| `lightgbm_real_classifier.log` | LightGBM classifier, two eval sets. | `boosting_real_source.py` (`lgb_clf`) |
| `lightgbm_real_early_stopping.log` | LightGBM's native API with early stopping. | `boosting_real_source.py` (`lgb_native`) |
| `loss_spike_data_real.log` | A hand-written PyTorch loop, a small MLP on scikit-learn's digits, 30 epochs on CPU. At epoch 18 the training images arrive unscaled (0 to 16 instead of 0 to 1): the training loss goes from 0.2493 to 0.6178 and is back the next epoch. | `loss_spike_real_source.py` (`data`) |
| `loss_spike_lr_real.log` | The same run with the learning rate 60 times too high at epoch 18 instead: both losses jump about tenfold, accuracy falls from 94% to 11%, and the run never gets back. | `loss_spike_real_source.py` (`lr`) |
| `mlx_lm_real.log` | MLX-LM 0.32.2's `mlx_lm.lora` fine-tuning SmolLM2-135M on its default data (WikiSQL), 200 iterations on Linux with MLX's CPU build, then `--test`. A table, coloured although redirected to a file: a training loss every 10 iterations, a `val` row before the first and every 50. Not checked against a Mac. | `mlx_lm_real_source.py` |
| `mmengine_real.log` | MMEngine 0.10.7's getting-started example (its `BaseModel`, `Accuracy` metric and `Runner`), a ResNet-18 on scikit-learn's digits as an image folder instead of its CIFAR-10 download, 5 epochs on a GPU, then `runner.test()`. Every line stamped `- mmengine - INFO -`: `Epoch(train) [1][10/32]` rows, `Epoch(val)` rows and a result per epoch, and the `Epoch(test)` rows. | `mmengine_real_source.py` |
| `mmengine_iter_real.log` | The same example counted in iterations, as MMEngine's documentation sets one up (`train_cfg=dict(by_epoch=False, max_iters=320, val_interval=64)`, the logger and checkpoint hooks and `log_processor` counting iterations), then `runner.test()`, on a GPU. `Iter(train) [ 10/320]` rows, a `Saving checkpoint at 64 iterations` line before each `Iter(val)` result, and the `Iter(test)` rows. | `mmengine_iter_real_source.py` |
| `nanogpt_real.log` | nanoGPT's `train.py` on its character-level Shakespeare config, the README's CPU settings, 2000 iterations: the config file echoed first, then `step N: train loss …, val loss …` and `iter N: loss …, time …ms, mfu …%`. | `nanogpt_real_source.py` |
| `pytorch_imagenet_real.log` | The PyTorch ImageNet example (`pytorch/examples`, `imagenet/main.py`): ResNet-18 from scratch on scikit-learn's digits written out as an image folder, 8 epochs on CPU. Tab-separated meters, `Name value (average)`. | `pytorch_imagenet_real_source.py` |
| `resnet18_cifar10.log` | ResNet-18 on CIFAR-10, a hand-written PyTorch loop that prints its own lines. | `resnet18_cifar10_source.py` |
| `sb3_dqn_real.log` | Stable-Baselines3 2.9's DQN on CartPole-v1 with the RL Zoo's settings, `verbose=1`, 50,000 steps on CPU: a table every four episodes, counted by `time/total_timesteps` (there are no iterations), reward 25.8 to 249 with a dip from 136 to 108 on the way. | `sb3_dqn_real_source.py` |
| `sb3_ppo_real.log` | Stable-Baselines3 2.9's PPO on CartPole-v1, `verbose=1`, 25 iterations on CPU: a table every rollout, the first without a `train/` section, reward 21.2 to 395. | `sb3_ppo_real_source.py` |
| `timm_real.log` | timm's `train.py` (pytorch-image-models at d90ea08, timm 1.0.31): ResNet-18 from scratch on the same digits folder, 4 epochs on a GPU. `Train: 0 [ 10/31 ( 35%)]` rows with `Loss: value (average)`, `Test:` rows, a `Test: loss: … top1: … top5: …` result per epoch, and the results again as JSON at the end. | `timm_real_source.py` |
| `tqdm_loop_real.log` | A hand-written PyTorch loop with a tqdm bar over the training and the validation batches, `set_postfix` carrying the numbers. | `tqdm_loop_real_source.py` |
| `xgboost_real_classifier.log` | XGBoost classifier, two eval sets, two metrics. | `boosting_real_source.py` (`xgb_clf`) |
| `yolo_real_ultralytics.log` | Ultralytics 8.4 on coco8, 3 epochs on CPU. | `../../../demo/yolov8_detection_source.py` (`3 coco8 320 cpu`) |
| `yolo_real_ultralytics_results.csv` | The `results.csv` Ultralytics wrote in that run's folder (`runs/coco8_3ep/`): one row per epoch, every metric it logged, the validation losses the console does not print. | `../../../demo/yolov8_detection_source.py` (`3 coco8 320 cpu`) |
| `yolov8_detection_results.csv` | The `results.csv` of the run that recorded `../../../demo/yolov8_detection.log` (COCO128, 30 epochs on a GPU), from its folder `runs/coco128_30ep/`. | `../../../demo/yolov8_detection_source.py` |

## Format samples

Written by hand to put a parser in front of a particular layout or edge case.
Their numbers are not measurements of anything, and a story told from one says
nothing about a real run.

| Log | The layout | Is it one a library prints? |
|---|---|---|
| `ansi_colors.log` | Keras 2 lines wrapped in ANSI colour codes. | An edge case. |
| `detection_coco.log` | Ultralytics 8.0's table, with the `Size` column, validating every few epochs. | The table, yes; its schedule was chosen. |
| `diverging_loss.log` | The tqdm-loop layout below, with the loss climbing. | An edge case. |
| `empty.log` | Nothing. | An edge case. |
| `garbage.log` | A web server's log. | Not training output. |
| `gridsearch_cv.log` | scikit-learn's `GridSearchCV` at `verbose=3`. | Yes; the scores were typed — see `gridsearch_real.log`. |
| `hf_classification.log` | Older `transformers.Trainer` dicts, numbers as floats. | Yes (transformers 4), minus the bar it shares a line with — see `huggingface_real_trainer_v4.log`; `transformers 5` prints strings — see `huggingface_real_trainer.log`. |
| `huggingface_5ep.log` | The same, 5 epochs. | As above. |
| `huggingface_nlp_10ep.log` | The same, with an `eval_perplexity` a `compute_metrics` would add. | As above. |
| `interrupted.log` | The tqdm-loop layout, cut off mid-epoch. | An edge case. |
| `keras_100ep.log` | Keras 2 (`tf.keras`) at `verbose=1`: `1563/1563 [====] - 8s 5ms/step - loss: …`. | Yes, Keras 2 — see `keras2_real_verbose1.log`, which also prints the first batch's partial bar; Keras 3 prints `━━━` bars — see `keras_real_verbose2.log`. |
| `keras_50ep.log` | The same, 50 epochs. | As above. |
| `keras_short.log` | The same, 10 epochs. | As above. |
| `mixed_frameworks.log` | Keras 2 lines, then older `Trainer` dicts, in one log. | An edge case. |
| `multiline_json.log` | Older `Trainer` dicts, logged every half epoch. | As `hf_classification.log`. |
| `no_val_metrics.log` | The tqdm-loop layout with no validation. | An edge case. |
| `pl_high_accuracy.log` | The tqdm-loop layout below. | As below. |
| `plateau.log` | The tqdm-loop layout without timings, accuracy flattening. | An edge case. |
| `pytorch_lightning_30ep.log` | `Epoch 1/30: 100%\|…\| 250/250 [00:03<00:00, loss=…, acc=…]`, a training and a validation bar per epoch. | **Not PyTorch Lightning**, whatever the name says: Lightning counts epochs from 0 and puts every metric on one bar (see `../../../demo/seq2seq_attention.log`). It is a hand-written loop's tqdm bars, minus tqdm's rate — `tqdm_loop_real.log` is the real thing. |
| `pytorch_lightning_long.log` | The same, 100 epochs. | As above. |
| `pytorch_lightning_short.log` | The same, 5 epochs. | As above. |
| `scientific_notation.log` | The tqdm-loop layout with numbers in `1e-03` form. | An edge case. |
| `single_epoch.log` | Keras 2, one epoch. | An edge case. |
| `universal_20ep.log` | `[Epoch 1/20] train_loss=… val_accuracy=…` from a loop's own `print`. | Any loop can print it. |
| `universal_kv_colon.log` | The same, 30 epochs. | As above. |
| `yolo_100ep.log` | An Ultralytics-like table. | **No.** No `Size` column, a made-up "YOLOv8 training started" header, validation every fifth epoch where Ultralytics validates every epoch. Real runs: `yolo_real_ultralytics.log` and `../../../demo/yolov8_detection.log`. |
| `yolo_50ep.log` | The same, 50 epochs. | As above. |
| `yolo_short.log` | The same, 10 epochs. | As above. |
