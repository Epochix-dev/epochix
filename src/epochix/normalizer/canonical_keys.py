from __future__ import annotations

from functools import lru_cache

# Maps raw parser key variants → canonical key name.
# Keys are lowercased before lookup.
CANONICAL_MAP: dict[str, str] = {
    # Loss
    "loss": "train_loss",
    "train_loss": "train_loss",
    "training_loss": "train_loss",
    "trn_loss": "train_loss",
    # kohya-ss sd-scripts' bar: the training loss averaged over the last
    # epoch's worth of batches (tests/fixtures/logs/kohya_lora_real.log), as
    # Keras's `loss` is averaged over the epoch so far. Left unrecognised, it
    # was a custom metric whose direction nothing pinned.
    "avr_loss": "train_loss",
    "val_loss": "val_loss",
    "valid_loss": "val_loss",
    "validation_loss": "val_loss",
    "eval_loss": "val_loss",
    "test_loss": "val_loss",
    # Accuracy
    "acc": "accuracy",
    "accuracy": "accuracy",
    "train_acc": "accuracy",
    "train_accuracy": "accuracy",
    "val_acc": "val_accuracy",
    "val_accy": "val_accuracy",
    "val_accuracy": "val_accuracy",
    "valid_accuracy": "val_accuracy",
    "eval_accuracy": "val_accuracy",
    "test_accuracy": "val_accuracy",
    "top1": "accuracy",
    # The PyTorch ImageNet example's meters (parsers/progress_meter.py).
    "acc@1": "accuracy",
    "val_acc@1": "val_accuracy",
    "acc@5": "top5_accuracy",
    "top_1": "accuracy",
    "top1_accuracy": "accuracy",
    # Learning rate
    "lr": "lr",
    "learning_rate": "lr",
    "lrate": "lr",
    # Detection
    "map": "mAP",
    "map50": "mAP50",
    "map_50": "mAP50",
    "map50-95": "mAP",
    "map_50_95": "mAP",
    "box_loss": "box_loss",
    "cls_loss": "cls_loss",
    "dfl_loss": "dfl_loss",
    # Ultralytics' results.csv (parsers/metrics_file.py) names the columns its
    # console prints: "(B)" is the box, and the console's rows are the
    # training losses and the box metrics. Its val/ losses and the masks' (M)
    # and keypoints' (P) columns of other tasks are not printed there, and
    # keep their own names.
    "train/box_loss": "box_loss",
    "train/cls_loss": "cls_loss",
    "train/dfl_loss": "dfl_loss",
    "metrics/precision(b)": "precision",
    "metrics/recall(b)": "recall",
    "metrics/map50(b)": "mAP50",
    "metrics/map50-95(b)": "mAP",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "f1_score": "f1",
    # NLP
    "perplexity": "perplexity",
    "ppl": "perplexity",
    "bleu": "bleu",
    "rouge": "rouge",
    "rouge_l": "rouge",
    # Regression / Gaze
    "mae": "MAE",
    "mean_absolute_error": "MAE",
    "rmse": "RMSE",
    "root_mean_squared_error": "RMSE",
    "mse": "MSE",
    # Biometric
    "eer": "EER",
    "equal_error_rate": "EER",
    "tar": "TAR",
    "far": "FAR",
    "tar_at_far_0001": "TAR_at_FAR_0_001",
    "tar_at_far_0.001": "TAR_at_FAR_0_001",
    # Reinforcement learning: Stable-Baselines3 records the mean reward and
    # length of its last 100 episodes under `rollout/`. The mean reward is the
    # story; the length is kept under its own name and given no direction —
    # longer is better in CartPole and worse in MountainCar.
    "rollout/ep_rew_mean": "ep_rew_mean",
    "ep_rew_mean": "ep_rew_mean",
    "rollout/ep_len_mean": "ep_len_mean",
    "ep_len_mean": "ep_len_mean",
    # Generative
    "fid": "fid",
    "is": "is_score",
    "is_score": "is_score",
    "inception_score": "is_score",
    # Timing
    "epoch_time": "epoch_time",
    "time": "epoch_time",
    "eta": "eta",
    # ── Segmentation ────────────────────────────────────────────────────────
    # Previously every one of these fell through to "custom", so a U-Net run
    # was graded on the generic trajectory scale with no idea what it measured.
    "iou": "IoU",
    "mean_iou": "mIoU",
    "miou": "mIoU",
    "jaccard": "IoU",
    "jaccard_index": "IoU",
    "dice": "Dice",
    "dice_coef": "Dice",
    "dice_coefficient": "Dice",
    "dice_score": "Dice",
    "pixel_accuracy": "pixel_accuracy",
    # ── Classification, beyond plain accuracy ───────────────────────────────
    "auc": "AUC",
    "roc_auc": "AUC",
    "auroc": "AUC",
    "auc_roc": "AUC",
    "pr_auc": "PR_AUC",
    "auprc": "PR_AUC",
    "average_precision": "PR_AUC",
    "top_1_accuracy": "accuracy",
    "top5": "top5_accuracy",
    "top5_accuracy": "top5_accuracy",
    "top_5_accuracy": "top5_accuracy",
    "specificity": "specificity",
    "sensitivity": "recall",
    "tpr": "recall",
    # ── Regression ──────────────────────────────────────────────────────────
    "r2": "R2",
    "r2_score": "R2",
    "r_squared": "R2",
    "mape": "MAPE",
    "smape": "MAPE",
    # ── Image restoration / generative ──────────────────────────────────────
    "psnr": "PSNR",
    "ssim": "SSIM",
    "ms_ssim": "SSIM",
    "lpips": "LPIPS",
    # ── Speech / sequence ───────────────────────────────────────────────────
    "wer": "WER",
    "word_error_rate": "WER",
    "cer": "CER",
    "char_error_rate": "CER",
    "bpc": "BPC",
    "bits_per_char": "BPC",
    # ── Ranking ─────────────────────────────────────────────────────────────
    "ndcg": "NDCG",
    "mrr": "MRR",
    # ── Optimisation health (charted, never a primary metric) ───────────────
    "grad_norm": "grad_norm",
    "gradient_norm": "grad_norm",
    "map75": "mAP75",
    "map_75": "mAP75",
    # ── Gradient boosting: XGBoost / LightGBM / CatBoost ────────────────────
    # These print their objective by its short name, so every boosting run
    # landed in the shared "custom" bucket: a logloss curve and an unrelated
    # scalar were charted as one series.
    "logloss": "log_loss",
    "log_loss": "log_loss",
    "mlogloss": "log_loss",
    "binary_logloss": "log_loss",
    "multi_logloss": "log_loss",
    "crossentropy": "log_loss",
    "cross_entropy": "log_loss",
    # LightGBM names the squared/absolute error objectives l2 and l1.
    "l2": "MSE",
    "l1": "MAE",
    "huber": "huber",
    "quantile": "quantile_loss",
    # XGBoost's "error" is the misclassification rate, NOT a loss — lower is
    # better either way, but calling it a loss would misreport what it is.
    "error": "error_rate",
    "merror": "error_rate",
    "error_rate": "error_rate",
    # ── scikit-learn metric function names ─────────────────────────────────
    "mean_squared_error": "MSE",
    "mean_absolute_percentage_error": "MAPE",
    "median_absolute_error": "MedAE",
    "medae": "MedAE",
    "explained_variance": "explained_variance",
    "explained_variance_score": "explained_variance",
    "rmsle": "RMSLE",
    "root_mean_squared_log_error": "RMSLE",
    "balanced_accuracy": "balanced_accuracy",
    "balanced_accuracy_score": "balanced_accuracy",
    "mcc": "MCC",
    "matthews_corrcoef": "MCC",
    "cohen_kappa": "kappa",
    "cohen_kappa_score": "kappa",
    "kappa": "kappa",
    "brier": "brier",
    "brier_score_loss": "brier",
    "silhouette": "silhouette",
    "silhouette_score": "silhouette",
    # ── Validation-side regression/gaze metrics ────────────────────────────
    # These used to have no split form at all, so a run logging both train and
    # validation RMSE had them stripped to the same canonical key and charted
    # as ONE zig-zagging series. Boosting prints both by default, which is
    # exactly where overfitting shows up, so the collision hid the thing the
    # dashboard exists to point at.
    "val_mae": "val_MAE",
    "valid_mae": "val_MAE",
    "validation_mae": "val_MAE",
    "test_mae": "val_MAE",
    "eval_mae": "val_MAE",
    "val_rmse": "val_RMSE",
    "valid_rmse": "val_RMSE",
    "validation_rmse": "val_RMSE",
    "test_rmse": "val_RMSE",
    "eval_rmse": "val_RMSE",
    "val_mse": "val_MSE",
    "valid_mse": "val_MSE",
    "validation_mse": "val_MSE",
    "test_mse": "val_MSE",
    "eval_mse": "val_MSE",
    "val_l2": "val_MSE",
    "val_l1": "val_MAE",
    "val_r2": "val_R2",
    "valid_r2": "val_R2",
    "test_r2": "val_R2",
    "eval_r2": "val_R2",
    "val_mape": "val_MAPE",
    "test_mape": "val_MAPE",
    "val_log_loss": "val_log_loss",
    "val_logloss": "val_log_loss",
    "valid_logloss": "val_log_loss",
    "validation_logloss": "val_log_loss",
    "test_logloss": "val_log_loss",
    "eval_logloss": "val_log_loss",
    "val_binary_logloss": "val_log_loss",
    "val_multi_logloss": "val_log_loss",
    "val_mlogloss": "val_log_loss",
    "val_error": "val_error_rate",
    "val_error_rate": "val_error_rate",
    "test_error": "val_error_rate",
    "eval_error": "val_error_rate",
    "val_merror": "val_error_rate",
    "val_auc": "val_AUC",
    "valid_auc": "val_AUC",
    "test_auc": "val_AUC",
    "eval_auc": "val_AUC",
    "val_f1": "val_f1",
    "test_f1": "val_f1",
    "eval_f1": "val_f1",
    "val_f1_score": "val_f1",
}

CANONICAL_SET = frozenset(CANONICAL_MAP.values())

# Split-agnostic metrics have no train/val distinction in CANONICAL_MAP (there
# is one `MAE`, not `train_MAE`/`val_MAE`), so a `val_`/`train_` prefix can be
# stripped to recover the base metric. Metrics that DO split (loss, accuracy)
# list their `val_` forms explicitly above and are matched by direct lookup
# first, so they never reach the stripping logic.
_SPLIT_PREFIXES = (
    "validation_",
    "valid_",
    "training_",
    "eval_",
    "test_",
    "train_",
    "val_",
)

# A prefix that names a held-out split. For a metric that HAS a split
# (`val_accuracy`, `val_MAE`), any of these must land on the `val_` form:
# stripping the prefix instead turned `validation_accuracy` into training
# `accuracy` and `test_l1` into training `MAE` — so a run was graded on how
# well it fit the data it trained on.
_VALIDATION_PREFIXES = frozenset({"validation_", "valid_", "eval_", "test_", "val_"})

# Unit suffixes frameworks tack onto regression/gaze metrics
# (e.g. mae_cm, val_rmse_deg, mae_mm).
_UNIT_SUFFIXES = ("_cm", "_mm", "_deg", "_rad", "_px", "_percent", "_pct", "_m")


def _strip_units(key: str) -> str:
    for suf in _UNIT_SUFFIXES:
        if key.endswith(suf) and len(key) > len(suf):
            return key[: -len(suf)]
    return key


# Pure functions of a string, called for every metric of every line; a
# run logs the same few dozen names over and over.
@lru_cache(maxsize=4096)
def is_recognised(key: str) -> bool:
    """Whether *key* is a metric this engine knows by name (raw or canonical)."""
    return key in CANONICAL_SET or canonicalize_key(key) != "custom"


# Pure functions of a string, called for every metric of every line; a
# run logs the same few dozen names over and over.
@lru_cache(maxsize=4096)
def canonicalize_key(raw_key: str) -> str:
    """Return the canonical key for a raw parser key, or 'custom' if unknown.

    Matching order:
      1. exact (lower-cased) lookup — handles the explicit val_/train_ forms,
      2. after stripping a known unit suffix (``mae_cm`` → ``mae``),
      3. after stripping a ``val_``/``train_`` prefix and any unit suffix
         (``val_mae_cm`` → ``mae``). A held-out prefix keeps its split when
         the metric has one (``validation_accuracy`` → ``val_accuracy``,
         ``val_mae_cm`` → ``val_MAE``); otherwise the base metric is used.
         The split is the base metric's, not the spelling's: ``val_top1``
         is ``val_accuracy`` because ``top1`` is ``accuracy`` and accuracy
         has a ``val_accuracy``, though no table lists ``val_top1``. Read
         by the spelling, timm's validation top-1 was told as training
         accuracy, and ``val_roc_auc`` as training ``AUC``.
    """
    key = raw_key.lower().strip()

    if key in CANONICAL_MAP:
        return CANONICAL_MAP[key]

    base = _strip_units(key)
    if base in CANONICAL_MAP:
        return CANONICAL_MAP[base]

    for pre in _SPLIT_PREFIXES:
        if key.startswith(pre):
            rest = _strip_units(key[len(pre) :])
            held = pre in _VALIDATION_PREFIXES
            if held and f"val_{rest}" in CANONICAL_MAP:
                return CANONICAL_MAP[f"val_{rest}"]
            if rest in CANONICAL_MAP:
                base_metric = CANONICAL_MAP[rest]
                if held and f"val_{base_metric}" in CANONICAL_SET:
                    return f"val_{base_metric}"
                return base_metric
            break

    return "custom"
