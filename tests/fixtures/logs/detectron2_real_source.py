"""Detectron2's own training script, console output kept.

`tools/train_net.py` from a shallow clone beside this file (at 8b61e10,
2026-12-17; the versions are in the log's environment table), on one of its own
quick-schedule configs: a RetinaNet with an ImageNet ResNet-50, trained on the
100-image COCO sample its `datasets/prepare_for_tests.sh` downloads. The
config's 40 iterations are raised to 1500, with the learning rate cut at 1200
and an evaluation every 300, on images scaled to 320 pixels to be bearable on a
CPU. It validates on the images it trains on, and still barely learns in so
short a run: the AP50 ends at 0.18%, and two of the five evaluations found no
prediction at all, so every result they print is `nan`.

The run also writes its own log, `output/log.txt`, the same records in another
stamp: copied as it was, it is detectron2_logfile_real.log.

Recorded on Linux on the CPU. On a GPU every row also ends with `max_mem`,
which this log therefore does not have.

    Needs:  pip install setuptools wheel ninja torch==2.11.0 torchvision==0.26.0
            (Detectron2 calls torch.jit.script, which PyTorch 2.16 no longer has)
            git clone --depth 1 https://github.com/facebookresearch/detectron2.git
            pip install --no-build-isolation ./detectron2
            DETECTRON2_DATASETS=$PWD/datasets bash detectron2/datasets/prepare_for_tests.sh
    Run:    python detectron2_real_source.py > detectron2_real.log 2>&1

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
    "INPUT.MIN_SIZE_TRAIN", "(320,)",
    "INPUT.MAX_SIZE_TRAIN", "533",
    "INPUT.MIN_SIZE_TEST", "320",
    "INPUT.MAX_SIZE_TEST", "533",
    "MODEL.DEVICE", "cpu",
    "SEED", "3",
]  # fmt: skip

env = {**os.environ, "DETECTRON2_DATASETS": "datasets", "FVCORE_CACHE": "cache"}
sys.exit(subprocess.call([sys.executable, "detectron2/tools/train_net.py", *ARGS], env=env))
