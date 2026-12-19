"""MLX-LM's own LoRA command, console output kept.

`mlx_lm.lora` (MLX-LM 0.32.2 on MLX 0.33.0) fine-tunes a small model,
SmolLM2-135M-Instruct, on the WikiSQL sample that is its default data: a
training report every 10 iterations, the validation loss before the first
iteration and every 50, the adapter saved every 100, and the test loss at the
end. One sequence a batch and four LoRA layers, to be bearable on a CPU.

Recorded on Linux on MLX's CPU build. MLX's home is Apple silicon; the
lines come from the same Python code there, and only the speeds should
differ. That has not been checked against a Mac's log.

    Needs:  pip install "mlx-lm[train]" "mlx[cpu]"
            (on a Mac: pip install "mlx-lm[train]")
    Run:    python mlx_lm_real_source.py > mlx_lm_real.log 2>&1

Run from a neutral folder, once before recording: the first run downloads the
model and the data, and draws bars for it. Nothing is edited afterwards: the
log is the command's output, byte for byte.
"""

from __future__ import annotations

import os
import subprocess
import sys

ARGS = [
    "--model", "mlx-community/SmolLM2-135M-Instruct",
    "--train",
    "--test",
    "--data", "mlx-community/WikiSQL",
    "--iters", os.environ.get("ITERS", "200"),
    "--steps-per-report", "10",
    "--steps-per-eval", "50",
    "--val-batches", os.environ.get("VAL_BATCHES", "10"),
    "--test-batches", os.environ.get("VAL_BATCHES", "10"),
    "--batch-size", "1",
    "--num-layers", "4",
    "--learning-rate", "1e-4",
]  # fmt: skip

# The cache beside the script, not in the user's profile; UTF-8 as on a Mac.
env = {**os.environ, "HF_HOME": "hf", "PYTHONUTF8": "1"}
sys.exit(subprocess.call([sys.executable, "-m", "mlx_lm", "lora", *ARGS], env=env))
