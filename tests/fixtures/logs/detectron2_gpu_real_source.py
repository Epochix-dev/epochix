"""Detectron2's own training script on a GPU, console output kept.

The run of detectron2_real_source.py, on an NVIDIA GPU instead of the CPU:
`tools/train_net.py` from a shallow clone beside this file (the versions are in
the log's environment table), on its RetinaNet quick-schedule config and the
100-image COCO sample its `datasets/prepare_for_tests.sh` downloads. The
config's 40 iterations are raised to 1500, with the learning rate cut at 1200
and an evaluation every 300; the images keep the config's own sizes. On a GPU
every row ends with the memory it used (`max_mem`), which the CPU log does not
have.

The run did not finish: its loss climbed from iteration 519 and became NaN at
992, where Detectron2 stopped with `FloatingPointError`. It is kept as it ran,
the failure being what a GPU log here had to show.

Recorded on Linux in Docker, on an RTX 5080 Laptop GPU passed through.
Detectron2 was built without NVIDIA's compiler, so its own CUDA kernels are
absent; this model does not call them.

    Needs:  pip install setuptools wheel ninja torch==2.11.0 torchvision==0.26.0
              --index-url https://download.pytorch.org/whl/cu128
            git clone --depth 1 https://github.com/facebookresearch/detectron2.git
            pip install --no-build-isolation ./detectron2
            DETECTRON2_DATASETS=$PWD/datasets bash detectron2/datasets/prepare_for_tests.sh
    Run:    python detectron2_gpu_real_source.py > detectron2_gpu_real.log 2>&1

Run from a neutral folder: Detectron2 prints its environment, its full config
and its cache folder. Nothing is edited afterwards: the log is train_net.py's
output, byte for byte.
"""

from __future__ import annotations

import os
import subprocess
import sys

ARGS = [
    "--num-gpus", "1",
    "--config-file", "detectron2/configs/quick_schedules/retinanet_R_50_FPN_instant_test.yaml",
    "SOLVER.MAX_ITER", os.environ.get("ITERS", "1500"),
    "SOLVER.STEPS", "(1200,)",
    "SOLVER.IMS_PER_BATCH", "2",
    "SOLVER.BASE_LR", "0.0025",
    "SOLVER.WARMUP_ITERS", "100",
    "TEST.EVAL_PERIOD", os.environ.get("EVAL", "300"),
    "SEED", "3",
]  # fmt: skip

env = {**os.environ, "DETECTRON2_DATASETS": "datasets", "FVCORE_CACHE": "cache"}
sys.exit(subprocess.call([sys.executable, "detectron2/tools/train_net.py", *ARGS], env=env))
