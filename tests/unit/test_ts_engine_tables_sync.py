"""The extension's engine tables are generated from this engine's — keep them so.

`scripts/gen_ts_engine_tables.py` writes the TypeScript tables and a golden
file of this engine's canonical names, which the extension's own test replays.
Hand-porting them let 170 of 319 names drift, including `valid_loss` read as
training loss. Change the Python, run the script, commit both.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

REPO = Path(__file__).resolve().parents[2]


def _generator() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "gen_ts_engine_tables", REPO / "scripts" / "gen_ts_engine_tables.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _committed(path: Path) -> str:
    assert path.is_file(), f"missing generated file: {path}"
    return path.read_text(encoding="utf-8").replace("\r\n", "\n")


def test_ts_tables_are_current() -> None:
    gen = _generator()
    assert _committed(gen.TARGET) == gen.render(), (
        "epochix-vscode/src/story/engineTables.generated.ts is stale — "
        "run: python scripts/gen_ts_engine_tables.py"
    )


def test_golden_names_are_current() -> None:
    gen = _generator()
    assert _committed(gen.GOLDEN) == gen.render_golden(), (
        "canonical.golden.json is stale — run: python scripts/gen_ts_engine_tables.py"
    )


def test_grading_tables_are_current() -> None:
    gen = _generator()
    assert _committed(gen.GRADING) == gen.render_grading(), (
        "epochix-vscode/src/story/grading.generated.ts is stale — "
        "run: python scripts/gen_ts_engine_tables.py"
    )


def test_frontend_direction_is_current() -> None:
    gen = _generator()
    assert _committed(gen.FRONTEND_DIRECTION) == gen.render_frontend_direction(), (
        "frontend/src/direction.generated.js is stale: run `make gen-ts-tables`"
    )


def test_grading_golden_is_current() -> None:
    gen = _generator()
    assert _committed(gen.GRADING_GOLDEN) == gen.render_grading_golden(), (
        "grading.golden.json is stale — run: python scripts/gen_ts_engine_tables.py"
    )


def test_grading_golden_covers_what_had_drifted() -> None:
    """The cases the hand-ported logic got wrong must be in the replay."""
    golden = json.loads(_committed(_generator().GRADING_GOLDEN))
    assert len(golden["compute_grade"]) > 500
    assert len(golden["compute_phase"]) > 500
    # Direction pins for LightGBM's raw names now live in Python.
    assert golden["metric_lower_better"]["l1"] is True
    assert golden["metric_lower_better"]["val_mape"] is True
    # The improvement ratio is clamped: a value past the ideal is 1, not more.
    assert [0.0, 1.4, 0.0, None] not in golden["relative_improvement"]
    assert any(v == 1.4 and r == 1.0 for v, _, _, r in golden["relative_improvement"])
    # Unknown progress is None, not a made-up 0.05.
    assert any(p is None for p, *_ in golden["compute_phase"])


def test_golden_covers_the_names_that_drifted() -> None:
    golden = json.loads(_committed(_generator().GOLDEN))
    assert len(golden) > 300
    assert golden["valid_loss"] == "val_loss"
    assert golden["eval_loss"] == "val_loss"
    assert golden["val_mae"] == "val_MAE"
    assert golden["mae"] == "MAE"


def test_parsers_golden_is_what_the_parsers_answer() -> None:
    """Every recorded call, fed back to the Python parsers, gives what it gave.

    Recording runs the parser tests (scripts/parser_recorder.py), too slow for
    here; this replay is what fails when a parser changes and the golden the
    extension replays was not regenerated.
    """
    gen = _generator()
    golden = json.loads(_committed(gen.PARSERS_GOLDEN))
    wrong = gen.replay_parsers_golden(golden)
    assert wrong == [], (
        f"parsers.golden.json is stale ({len(wrong)} calls differ) — "
        "run: make gen-ts-tables\n" + "\n".join(wrong[:10])
    )


def test_parsers_golden_reaches_every_port() -> None:
    golden = json.loads(_committed(_generator().PARSERS_GOLDEN))
    rows = [row for sequences in golden.values() for s in sequences for row in s.get("events", [])]
    # About 2,900 calls: every line of every corpus log, split as the ingester
    # splits it, plus the parser tests' own.
    assert len(rows) > 2500, "the parser golden lost its recordings"
    ported = {
        "accelerate",
        "boosting",
        "detectron2",
        "fastai",
        "huggingface",
        "keras_tensorflow",
        "metrics_file",
        "mlx_lm",
        "mmengine",
        "progress_meter",
        "pytorch_lightning",
        "stable_baselines3",
        "step_bar",
        "trainer_state",
        "ultralytics_yolo",
        "universal",
    }
    assert {row[0] for row in rows} == ported


def test_every_test_that_feeds_a_parser_is_recorded() -> None:
    """A new test file that calls a parser directly must be in the golden, or
    its lines never reach the extension's ports."""
    gen = _generator()
    recorded = {node.split("::")[0] for node in json.loads(_committed(gen.PARSERS_GOLDEN))}
    missing = sorted(set(gen._recorded_test_files()) - recorded)
    assert missing == [], f"not in parsers.golden.json — run: make gen-ts-tables: {missing}"


def test_stories_golden_is_current() -> None:
    """Every corpus log, told by the whole pipeline in every language and variant.

    The extension's engine replays the corpus against it (storiesGolden.test.ts)
    and must tell it word for word. Corpus parity never compared sentences, and
    the engines told 4,194 of 4,206 frames differently under one run id.
    """
    gen = _generator()
    assert _committed(gen.STORIES_GOLDEN) == gen.render_stories_golden(), (
        "stories.golden.json is stale: run `make gen-ts-tables`"
    )


def test_stories_golden_reaches_every_variant() -> None:
    """The run ids between them pick every variant of every template."""
    from epochix.story_engine import narrator

    gen = _generator()
    run_ids = json.loads(_committed(gen.STORIES_GOLDEN))["run_ids"]
    assert run_ids == gen.stories_run_ids()
    templates = REPO / "src" / "epochix" / "story_engine" / "templates"
    for path in templates.rglob("*.txt"):
        variants = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        picked = {narrator._pick(variants, run_id) for run_id in run_ids}
        assert picked == set(variants), f"{path.relative_to(REPO)}: not every variant is told"


def test_stories_golden_tells_the_whole_corpus() -> None:
    gen = _generator()
    golden = json.loads(_committed(gen.STORIES_GOLDEN))
    truth = json.loads((REPO / "tests" / "fixtures" / "corpus_truth.json").read_text("utf-8"))
    assert sorted(golden["logs"]) == sorted(truth)
    frames = [f for told in golden["logs"].values() for t in told.values() for f in t["frames"]]
    kinds = {w[0] for told in golden["logs"].values() for t in told.values() for w in t["warnings"]}
    # Guards: an emptied golden would pass the extension's replay.
    assert len(frames) > 3000
    assert {"lr_drop", "overfit", "overfit_cleared", "plateau", "plateau_cleared"} <= kinds
    assert {"loss_spike", "loss_spike_cleared"} <= kinds


def test_format_golden_is_current() -> None:
    gen = _generator()
    assert _committed(gen.FORMAT_GOLDEN) == gen.render_format_golden(), (
        "format.golden.json is stale: run `make gen-ts-tables`"
    )


def test_pauses_golden_covers_the_corpus_and_the_pauses_that_went_wrong() -> None:
    """What the pipeline tells when a live stream goes quiet (pauses.golden.json).

    Recording it runs the pipeline thousands of times, so whether it is current
    is checked by a CI step of its own (`python scripts/pause_recorder.py
    --check`). This holds its shape: every corpus log, every line of the sniff
    window, and the pauses #150, #152 and the LoRA fix were about, choosing
    nothing.
    """
    from epochix.parsers.registry import SNIFF_SAMPLE_LINES

    gen = _generator()
    golden = json.loads(_committed(gen.PAUSES_GOLDEN))
    truth = json.loads((REPO / "tests" / "fixtures" / "corpus_truth.json").read_text("utf-8"))
    assert sorted(golden) == sorted(truth)
    checked = 0
    for name, entry in golden.items():
        rows = (REPO / truth[name]["path"]).read_bytes().decode("utf-8", "replace").split("\n")
        lines = len(rows) - (rows[-1] == "")
        covered = [k for first, last, *_ in entry["pauses"] for k in range(first, last + 1)]
        assert covered == list(range(1, min(lines, SNIFF_SAMPLE_LINES - 1) + 1)), name
        checked += len(covered)
    # Guards: an emptied golden would pass the extension's replay.
    assert checked > 3500
    assert sum(len(entry["story"]) for entry in golden.values()) > 1000

    def at(name: str, k: int) -> list[object]:
        return next(row for row in golden[name]["pauses"] if row[0] <= k <= row[1])

    for name, k in (
        ("catboost_real_flat_auc.log", 1),  # #150
        ("pytorch_lightning.log", 3),  # #152
        ("yolo_real_ultralytics.log", 35),
        ("yolo_real_ultralytics.log", 49),
        ("diffusers_lora_real.log", 34),  # a counter set by an earlier line
        ("kohya_lora_real.log", 120),
        ("kohya_lora_real.log", 121),
    ):
        assert at(name, k)[2:] == [None, 0], f"{name}, quiet after line {k}"
    # And one pause that changes the story, so the extension's replay of that
    # branch is exercised: a hand-written sample whose first lines look like
    # Hugging Face's.
    assert at("mixed_frameworks.log", 5)[2] == "huggingface"
    assert len(at("mixed_frameworks.log", 5)) == 6
