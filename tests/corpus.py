"""The corpus: every recorded or sampled file the engine is held to.

Console logs (``*.log``) and the metrics files libraries write beside them
(``*.csv``, read by ``parsers/metrics_file.py``; the Hugging Face Trainer's
``trainer_state.json``, ``*.json``, read by ``parsers/trainer_state.py``).
Every test that walks the
corpus takes its files from here, so a new kind of file cannot be told by
one check and skipped by the rest.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = ("*.log", "*.csv", "*.json")
FOLDERS = (ROOT / "demo", ROOT / "tests" / "fixtures" / "logs")


def files_in(folder: Path) -> list[Path]:
    """The corpus files in *folder*, sorted."""
    return sorted(p for pattern in PATTERNS for p in folder.glob(pattern))


def corpus_files() -> list[Path]:
    """Every corpus file, the demos first."""
    return [p for folder in FOLDERS for p in files_in(folder)]
