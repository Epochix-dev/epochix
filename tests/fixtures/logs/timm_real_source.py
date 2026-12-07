"""timm's own training script, console output kept.

pytorch-image-models' `train.py` (a shallow clone beside this file, recorded
at commit d90ea08, with the timm 1.0.31 package) trains a ResNet-18 from
scratch on scikit-learn's handwritten digits, saved as an image folder
(`digits/train/<class>/*.png`, `digits/val/<class>/*.png`; the same folder
pytorch_imagenet_real_source.py writes), 4 epochs on 32x32 inputs, on the GPU
when there is one (the recording's was). It prints a `Train:` row every few
batches, `Test:` rows through each validation pass and a `Test:` line with
the pass's result, then the best metric and every epoch's results as JSON.

    Needs:  pip install timm; git clone --depth 1
            https://github.com/huggingface/pytorch-image-models
    Run:    python timm_real_source.py > timm_real.log 2>&1

Run from a neutral folder: the script prints where it saves its checkpoints.
Nothing is edited afterwards: the log is train.py's output, byte for byte.
"""

from __future__ import annotations

import subprocess
import sys

ARGS = [
    "--data-dir", "digits",
    "--train-split", "train",
    "--val-split", "val",
    "--model", "resnet18",
    "--num-classes", "10",
    "--input-size", "3", "32", "32",
    "--epochs", "4",
    "--batch-size", "32",
    "--lr", "0.05",
    "--warmup-epochs", "0",
    "--log-interval", "10",
    "--workers", "0",
    "--seed", "3",
    "--output", "out",
]  # fmt: skip

sys.exit(subprocess.call([sys.executable, "pytorch-image-models/train.py", *ARGS]))
