"""Generate the extension's engine tables from the Python engine's.

The VS Code extension carries a TypeScript copy of the story engine. Its key
tables were ported by hand and drifted: a differential run over 319 metric
names found 170 that the two engines canonicalised differently — including
`valid_loss` and `eval_loss` becoming TRAINING loss in the extension, and
`val_mae` merging into training MAE. Same log, different task, primary metric
and grade depending on which engine read it.

So the tables — and the narrative templates, which were English-only in the
extension — are no longer ported; they are generated from the Python source,
and `tests/unit/test_ts_engine_tables_sync.py` fails when a committed file is
stale. The parsers themselves are still ported by hand; what this writes for
them is a golden of every call the Python tests make to one, recorded by
running those tests (so it needs the dev extras: `make gen-ts-tables`).

    python scripts/gen_ts_engine_tables.py          # rewrite the generated files
    python scripts/gen_ts_engine_tables.py --check  # exit 1 if it is stale
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import epochix.story_engine as engine  # noqa: E402
from epochix import check_advice  # noqa: E402
from epochix.enums import Grade, Phase, TaskType  # noqa: E402
from epochix.normalizer import canonical_keys as ck  # noqa: E402
from epochix.normalizer.units import UNIT_MAP  # noqa: E402
from epochix.parsers import architecture_parser as arch  # noqa: E402
from epochix.parsers._never_metrics import NEVER_METRICS, VALUE_DECIDES  # noqa: E402
from epochix.parsers.base import COUNTED_BY, LINE_CLAIMED, ParserContext  # noqa: E402
from epochix.parsers.registry import SNIFF_SAMPLE_LINES, SNIFF_THRESHOLD, get_registry  # noqa: E402
from epochix.parsers import universal as universal_parser  # noqa: E402
from epochix.parsers.universal import _NN_REPR_KWARGS  # noqa: E402
from epochix.story_engine import (  # noqa: E402  # noqa: E402  # noqa: E402
    _ON_SCALE_KEYS,
    _PREFERRED_KEYS_FOR_TASK,
    grade,
    messages,
    narrator,
    phases,
)
from epochix.story_engine import config_loader  # noqa: E402
from epochix.story_engine import milestones as milestones_mod  # noqa: E402
from epochix.story_engine import steadiness  # noqa: E402
from epochix.story_engine import warnings as warnings_mod  # noqa: E402
from epochix.story_engine.task_classifier import _TASK_SIGNALS  # noqa: E402

TARGET = REPO / "epochix-vscode" / "src" / "story" / "engineTables.generated.ts"
# The narrative templates, per locale, exactly as the Python loader resolves
# them (a missing translation falls back to English there too). The extension
# carried its own English-only copy, so its stories ignored the locale setting.
NARRATIVES = REPO / "epochix-vscode" / "src" / "story" / "narratives.generated.ts"
LOCALES = ("en", "fa", "fr")
# Python's answer for every name below, which the extension's test replays
# through its own canonicaliser: the differential that found the drift, kept.
GOLDEN = REPO / "epochix-vscode" / "src" / "test" / "fixtures" / "canonical.golden.json"
# Grading, direction, phase and pathology constants. The logic reading them was
# hand-ported and had drifted (no first-reading phase baseline, an unclamped
# improvement ratio, direction pins Python lacked); now every number is
# generated, and GRADING_GOLDEN pins what the Python functions answer.
GRADING = REPO / "epochix-vscode" / "src" / "story" / "grading.generated.ts"
# The dashboard's copy of how a metric name reads: which way is better. It
# had a list of its own, eleven names long, and read every YOLO loss (box,
# cls, dfl), every boosting log_loss and error_rate, and val_MAE upside down.
FRONTEND_DIRECTION = REPO / "frontend" / "src" / "direction.generated.js"
GRADING_GOLDEN = REPO / "epochix-vscode" / "src" / "test" / "fixtures" / "grading.golden.json"
# What the Python loader makes of a set of .epochix.yaml files, and which bands
# it then applies to which metric. The extension's loader replays it.
CONFIG_GOLDEN = REPO / "epochix-vscode" / "src" / "test" / "fixtures" / "gradeConfig.golden.json"
# Every call a Python test makes to a parser directly, and what it returned
# (scripts/parser_recorder.py). The parsers are ported, not generated, and the
# ports drifted; the extension compared only whole logs, through its whole
# engine, so a line one parser read differently could hide behind another.
# Its test replays every recorded line through its own parser.
PARSERS_GOLDEN = REPO / "epochix-vscode" / "src" / "test" / "fixtures" / "parsers.golden.json"
# Every corpus log told by the whole Python pipeline, in each language, under
# one run id: each frame's sentence and each warning. The extension replays
# the corpus and must tell it word for word. Nothing compared the two engines'
# sentences: they picked variants differently, rounded an exact half
# differently, and the extension raised no learning-rate warning at all.
STORIES_GOLDEN = REPO / "epochix-vscode" / "src" / "test" / "fixtures" / "stories.golden.json"
# The stem of the run ids it is told under: see stories_run_ids().
STORIES_RUN_ID = "corpus"
# Python's own formatting of numbers into those sentences, which the
# extension's formatters (story/pyFormat.ts) replay.
FORMAT_GOLDEN = REPO / "epochix-vscode" / "src" / "test" / "fixtures" / "format.golden.json"
# Random input and lines megabytes long are not samples worth replaying, and
# the LLM fallback has no port in the extension.
_UNRECORDED_TESTS = frozenset(
    {"test_fuzz_parsers.py", "test_parser_redos.py", "test_llm_fallback.py"}
)

_BASES = (
    "mae", "rmse", "mse", "r2", "mape", "l1", "l2", "loss", "accuracy", "acc", "iou", "miou",
    "dice", "auc", "f1", "precision", "recall", "eer", "perplexity", "map", "map50", "logloss",
    "log_loss", "error", "error_rate", "psnr", "ssim", "fid", "wer", "bleu", "rouge", "medae",
    "rmsle", "mae_cm", "rmse_deg",
)
_PREFIXES = ("", "val_", "valid_", "validation_", "test_", "eval_", "train_", "training_")


def _js(value: object) -> str:
    # Persian needs the zero-width (non-)joiner, but an invisible character in
    # source is what tests/unit/test_source_security.py exists to keep out.
    # Escaped, the string is the same and the source shows what is in it.
    return (
        json.dumps(value, ensure_ascii=False)
        .replace("‌", "\\u200c")
        .replace("‍", "\\u200d")
    )


def _on_scale(task: TaskType) -> list[str]:
    # A CUSTOM run is always graded on how far it moved (needs_trajectory in
    # story_engine/__init__.py), whatever its first preferred key is.
    if task is TaskType.CUSTOM:
        return []
    if task in _ON_SCALE_KEYS:
        return sorted(_ON_SCALE_KEYS[task])
    return list(_PREFERRED_KEYS_FOR_TASK.get(task, ())[:1])


def render() -> str:
    tasks = [t for t in TaskType]
    lines = [
        "// GENERATED by scripts/gen_ts_engine_tables.py from the Python engine",
        "// (normalizer/canonical_keys.py, story_engine/__init__.py,",
        "// story_engine/task_classifier.py). Do not edit: change the Python and",
        "// regenerate. tests/unit/test_ts_engine_tables_sync.py fails if stale.",
        "",
        'import type { TaskType } from "./grader";',
        "",
        "/** Raw (lower-cased) metric name -> canonical name. */",
        "export const CANONICAL_MAP: ReadonlyMap<string, string> = new Map([",
    ]
    lines += [f"  [{_js(k)}, {_js(v)}]," for k, v in ck.CANONICAL_MAP.items()]
    lines += [
        "]);",
        "",
        f"export const SPLIT_PREFIXES: readonly string[] = {_js(list(ck._SPLIT_PREFIXES))};",
        "",
        "export const VALIDATION_PREFIXES: ReadonlySet<string> = new Set("
        f"{_js(sorted(ck._VALIDATION_PREFIXES))});",
        "",
        f"export const UNIT_SUFFIXES: readonly string[] = {_js(list(ck._UNIT_SUFFIXES))};",
        "",
        "/** Canonical names whose unit is % (normalizer/units.py UNIT_MAP): a",
        " *  reading above 1 is a percentage, stored as a fraction. */",
        "export const PERCENT_METRICS: ReadonlySet<string> = new Set("
        f"{_js(sorted(k for k, u in UNIT_MAP.items() if u == '%'))});",
        "",
        "/** First match wins; a run matching none is \"custom\". */",
        "export const TASK_SIGNALS: ReadonlyArray<readonly [TaskType, ReadonlySet<string>]> = [",
    ]
    lines += [f"  [{_js(task.value)}, new Set({_js(sorted(keys))})]," for keys, task in _TASK_SIGNALS]
    lines += [
        "];",
        "",
        "/** Primary-metric preference per task, best first. */",
        "export const PREFERRED_KEYS: Readonly<Record<TaskType, readonly string[]>> = {",
    ]
    lines += [
        f"  {t.value}: {_js(list(_PREFERRED_KEYS_FOR_TASK.get(t, ())))}," for t in tasks
    ]
    lines += [
        "};",
        "",
        "/** The metrics a task's absolute grade bands are for; anything else is",
        " *  graded on improvement. */",
        "export const ON_SCALE: Readonly<Record<TaskType, ReadonlySet<string>>> = {",
    ]
    lines += [f"  {t.value}: new Set({_js(_on_scale(t))})," for t in tasks]
    lines += [
        "};",
        "",
        "/** Names that are never a metric: run config, model-summary totals, units",
        " *  (parsers/_never_metrics.py). */",
        f"export const NEVER_METRICS: ReadonlySet<string> = new Set({_js(sorted(NEVER_METRICS))});",
        "",
        "/** Names that are a setting or a metric depending on the value (is_setting). */",
        f"export const VALUE_DECIDES: ReadonlySet<string> = new Set({_js(sorted(VALUE_DECIDES))});",
        "",
        "/** Keyword arguments of a torch `print(model)` dump (parsers/universal.py). */",
        f"export const NN_REPR_KWARGS: ReadonlySet<string> = new Set({_js(sorted(_NN_REPR_KWARGS))});",
        "",
        "/** Lines sampled before a parser is chosen (parsers/registry.py). */",
        f"export const SNIFF_SAMPLE_LINES = {SNIFF_SAMPLE_LINES};",
        f"export const SNIFF_THRESHOLD = {SNIFF_THRESHOLD};",
        "",
        "/** Layer-type keyword -> [tech label, plain label, visual type], most",
        " *  specific first (parsers/architecture_parser.py). The extension's copy",
        " *  was a hand-kept subset with no ResNet, VGG or YOLO entries. */",
        "export const ARCH_TYPE_MAP: ReadonlyArray<readonly [string, readonly [string, string, string]]> = [",
    ]
    lines += [
        f"  [{_js(k)}, [{_js(m['tech_label'])}, {_js(m['plain_label'])}, {_js(m['visual_type'])}]],"
        for k, m in arch._TYPE_MAP
    ]
    fb = arch._FALLBACK_META
    lines += [
        "];",
        "",
        "export const ARCH_FALLBACK: readonly [string, string, string] = "
        f"[{_js(fb['tech_label'])}, {_js(fb['plain_label'])}, {_js(fb['visual_type'])}];",
        "",
        "/** Layers left out of the diagram when richer ones exist. */",
        f"export const ARCH_TRIVIAL: readonly string[] = {_js(list(arch._TRIVIAL))};",
        "",
        "/** `print(model)` containers opened one level instead of listed. */",
        f"export const ARCH_REPR_CONTAINERS: ReadonlySet<string> = new Set({_js(sorted(arch._REPR_CONTAINERS))});",
        "",
        f"export const ARCH_MAX_LAYERS = {arch._MAX_LAYERS};",
        "",
        "/** A line with this many assignments, this share of them not numbers, is a",
        " *  settings dump and carries no metric (parsers/universal.py). */",
        f"export const CONFIG_DUMP_MIN_PAIRS = {universal_parser.CONFIG_DUMP_MIN_PAIRS};",
        "export const CONFIG_DUMP_NON_NUMERIC_SHARE = "
        f"{universal_parser.CONFIG_DUMP_NON_NUMERIC_SHARE};",
        "",
        "/** What `epochix check` says when a log tells no story (check_advice.py).",
        " *  The try-it page on epochix.dev shows it instead of a story. */",
        "export const CHECK_ADVICE = {",
        f"  emptyFile: {_js(check_advice.EMPTY_FILE)},",
        f"  example: {_js(check_advice.EXAMPLE)},",
        f"  nothingRecognised: {_js(list(check_advice.NOTHING_RECOGNISED))},",
        f"  notAScore: {_js(list(check_advice.NOT_A_SCORE))},",
        "} as const;",
        "",
    ]
    return "\n".join(lines)


# Every corpus log whose architecture Python reads from a `print(model)` dump —
# the format the extension's parser shares with it — and what Python makes of
# it. The extension's test replays each log through its own parser.
ARCH_GOLDEN = REPO / "epochix-vscode" / "src" / "test" / "fixtures" / "architecture.golden.json"


def _arch_rows(layers: list[arch.ArchLayer]) -> list[list[str]]:
    return [
        [lyr.name, lyr.layer_type, lyr.tech_label, lyr.plain_label, lyr.visual_type]
        for lyr in layers
    ]


# `print(model)` shapes the corpus lacks: a model that is itself a Sequential,
# a recurrent model, containers inside containers, a ModuleList.
_ARCH_SAMPLES: dict[str, list[str]] = {
    "sequential_root": [
        "Sequential(",
        "  (0): Conv2d(1, 32, kernel_size=(3, 3), stride=(1, 1))",
        "  (1): ReLU()",
        "  (2): MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)",
        "  (3): Flatten(start_dim=1, end_dim=-1)",
        "  (4): Linear(in_features=5408, out_features=10, bias=True)",
        ")",
    ],
    "bilstm": [
        "SeqClassifier(",
        "  (embedding): Embedding(10000, 300)",
        "  (lstm): LSTM(300, 256, num_layers=2, bidirectional=True)",
        "  (fc): Linear(in_features=512, out_features=5, bias=True)",
        ")",
    ],
    "nested_containers": [
        "Net(",
        "  (features): Sequential(",
        "    (0): Conv2d(3, 16, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))",
        "    (1): BatchNorm2d(16, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)",
        "    (2): Sequential(",
        "      (0): Conv2d(16, 32, kernel_size=(3, 3), stride=(1, 1))",
        "    )",
        "  )",
        "  (blocks): ModuleList(",
        "    (0-3): 4 x TransformerEncoderLayer(",
        "      (self_attn): MultiheadAttention(",
        "      )",
        "    )",
        "  )",
        "  (head): Linear(in_features=32, out_features=10, bias=True)",
        ")",
    ],
    # More layers than a drawing keeps (_MAX_LAYERS): the evenly spaced choice,
    # first and last kept. No corpus model is this deep, so the extension's
    # port of it (pyRound in clean()) had never run.
    "deeper_than_drawn": [
        "Sequential(",
        *(f"  ({i}): Linear(in_features=64, out_features=64, bias=True)" for i in range(40)),
        ")",
    ],
}


def render_arch_golden() -> str:
    logs = sorted(
        [*(REPO / "demo").glob("*.log"), *(REPO / "tests" / "fixtures" / "logs").glob("*.log")]
    )
    from_logs: dict[str, list[list[str]]] = {}
    for path in logs:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        best = arch.parse_architecture(lines)
        repr_only = arch._clean(arch._parse_module_repr(lines))
        if best and _arch_rows(best) == _arch_rows(repr_only):
            from_logs[path.relative_to(REPO).as_posix()] = _arch_rows(best)
    samples = {
        name: {"lines": lines, "layers": _arch_rows(arch.parse_architecture(lines))}
        for name, lines in _ARCH_SAMPLES.items()
    }
    golden = {"logs": from_logs, "samples": samples, "pipeline": _pipeline_architectures(logs)}
    return json.dumps(golden, indent=1, ensure_ascii=False, sort_keys=True) + "\n"


def _pipeline_architectures(logs: list[Path]) -> dict[str, list[list[str]]]:
    """What the whole Python pipeline makes of each corpus log's architecture.

    The extension's engine replays the same logs and must draw the same model:
    it read Keras and `print(model)` only, so a Lightning or Ultralytics run
    had an architecture in the browser and none in VS Code.
    """
    import asyncio

    from epochix.ingester.file_batch import FileBatchIngester
    from epochix.pipeline import run_pipeline
    from epochix.server.hub import Hub
    from epochix.store.sqlite_store import RunStore

    out: dict[str, list[list[str]]] = {}
    for path in logs:
        run = asyncio.run(
            run_pipeline(
                ingester=FileBatchIngester("g", str(path)),
                run_id="g",
                store=RunStore(":memory:"),
                hub=Hub(),
            )
        )
        layers = (run.config or {}).get("architecture") or []
        out[path.relative_to(REPO).as_posix()] = [
            [
                lyr["name"],
                lyr["layer_type"],
                lyr["tech_label"],
                lyr["plain_label"],
                lyr["visual_type"],
            ]
            for lyr in layers
        ]
    return out


def render_narratives() -> str:
    special = {
        "pastPeak": lambda loc: narrator._load_special(
            "_pastpeak", loc, "The run is past its best value."
        ),
        "belowBest": lambda loc: narrator._load_special(
            "_belowbest", loc, "{value}, below the best of {best}."
        ),
        "stalled": narrator._load_stalled,
        "stalledReinforcement": narrator._load_stalled_reinforcement,
        "diverged": narrator._load_diverged,
        "singleReading": lambda loc: narrator._load_special(
            "_single_reading", loc, "A single result: {metric} {value}. There is no trend to read."
        ),
        "unsteady": lambda loc: narrator._load_special(
            "_unsteady", loc, "{Counter} {epoch}: {metric} {value}. One reading says little here."
        ),
        "runningMean": lambda loc: narrator._load_special(
            "_running_mean", loc, "{Counter} {epoch}: {metric} {value}, a running average."
        ),
        "undirected": lambda loc: narrator._load_special(
            "_undirected", loc, "{Counter} {epoch}: {metric} {value}."
        ),
    }
    lines = [
        "// GENERATED by scripts/gen_ts_engine_tables.py from the Python engine's",
        "// templates (story_engine/templates) and narrator.py. Do not edit: change",
        "// the Python and regenerate. tests/unit/test_ts_engine_tables_sync.py fails",
        "// if this is stale.",
        "",
        'import type { TaskType } from "./grader";',
        "",
        f"export const LOCALES = {_js(list(LOCALES))} as const;",
        "export type Locale = (typeof LOCALES)[number];",
        "",
        '/** "task/phase" -> variants, per locale. */',
        "export const PHASE_TEMPLATES: Readonly<Record<Locale, Readonly<Record<string, readonly string[]>>>> = {",
    ]
    for loc in LOCALES:
        lines.append(f"  {loc}: {{")
        for task in TaskType:
            for phase in Phase:
                variants = narrator._load_templates(task, phase, loc)
                lines.append(f"    {_js(task.value + '/' + phase.value)}: {_js(variants)},")
        lines.append("  },")
    lines += [
        "};",
        "",
        "/** Phase-independent stories: a run past its peak, stalled, diverged, or a",
        " *  single result with no arc. */",
        "export const SPECIAL_TEMPLATES: Readonly<Record<Locale, Readonly<{",
        "  pastPeak: readonly string[];",
        "  belowBest: readonly string[];",
        "  stalled: readonly string[];",
        "  stalledReinforcement: readonly string[];",
        "  diverged: readonly string[];",
        "  singleReading: readonly string[];",
        "  unsteady: readonly string[];",
        "  runningMean: readonly string[];",
        "  undirected: readonly string[];",
        "}>>> = {",
    ]
    for loc in LOCALES:
        lines.append(f"  {loc}: {{")
        lines += [f"    {name}: {_js(load(loc))}," for name, load in special.items()]
        lines.append("  },")
    lines += [
        "};",
        "",
        "/** The metrics a task's prose names outright (\"Accuracy {value_pct}\"). For",
        " *  any other primary metric the neutral custom set is used instead. */",
        "export const PROSE_ASSUMES: Readonly<Partial<Record<TaskType, ReadonlySet<string>>>> = {",
    ]
    lines += [
        f"  {task.value}: new Set({_js(sorted(keys))}),"
        for task, keys in narrator._PROSE_ASSUMES.items()
    ]
    lines += [
        "};",
        "",
        "/** How a split prefix is spoken, in the sentence's own language and word order. */",
        "export const METRIC_SPLIT_WORDS: Readonly<Record<Locale, ReadonlyArray<readonly [string, string]>>> = {",
    ]
    lines += [
        f"  {loc}: {_js([list(p) for p in narrator._METRIC_SPLIT_WORDS[loc]])},"
        for loc in LOCALES
    ]
    lines += [
        "};",
        "",
        f"export const NO_METRIC: Readonly<Record<Locale, string>> = {_js(narrator._NO_METRIC)};",
        "",
        "/** Warning and milestone messages (story_engine/messages.py). */",
        "export const MESSAGES: Readonly<Record<Locale, Readonly<Record<string, string>>>> = {",
    ]
    lines += [f"  {loc}: {_js(messages.MESSAGES[loc])}," for loc in LOCALES]
    lines += [
        "};",
        "",
        "/** What the number in a frame's epoch slot counts (models.Counter). */",
        f"export const COUNTERS = {_js(list(messages.COUNTERS))} as const;",
        "export type Counter = (typeof COUNTERS)[number];",
        "",
        "/** The counter's name in every form a sentence takes it in, per locale and",
        " *  kind (messages.COUNTER_FORMS). Whole forms, written by hand: no form is",
        " *  built from another. */",
        "export const COUNTER_FORMS: Readonly<",
        "  Record<Locale, Readonly<Record<Counter, Readonly<Record<string, string>>>>>",
        "> = {",
    ]
    for loc in LOCALES:
        lines.append(f"  {loc}: {{")
        lines += [
            f"    {kind}: {_js(messages.COUNTER_FORMS[loc][kind])}," for kind in messages.COUNTERS
        ]
        lines.append("  },")
    lines += ["};", ""]
    return "\n".join(lines)


def render_golden() -> str:
    # Every name in the table under every prefix: a held-out prefix keeps the
    # split of the metric a name spells (`val_top1`), not of the spelling.
    bases = set(_BASES) | set(ck.CANONICAL_MAP)
    names = sorted(set(ck.CANONICAL_MAP) | {p + b for p in _PREFIXES for b in bases})
    # Python files unknown names under "custom"; the extension keeps the name.
    golden = {}
    for name in names:
        canonical = ck.canonicalize_key(name)
        golden[name] = name if canonical == "custom" else canonical
    return json.dumps(golden, indent=1, ensure_ascii=False, sort_keys=True) + "\n"


def _num(value: float) -> str:
    """A number as TypeScript source; JSON has no infinity."""
    if value == float("inf"):
        return "Infinity"
    if value == float("-inf"):
        return "-Infinity"
    return json.dumps(value)


def _bands(rows: list[tuple[Grade, float]]) -> str:
    return "[" + ", ".join(f"[{_js(g.value)}, {_num(v)}]" for g, v in rows) + "]"


def render_grading() -> str:
    """Grading, direction, phase and pathology constants, from the Python engine.

    The logic that reads them is ported once in grader.ts / phases.ts; every
    number it compares against comes from here, and grading.golden.json pins
    what the Python functions answer for a sweep of inputs.
    """
    tasks = list(TaskType)
    classification = grade._DEFAULT_THRESHOLDS[TaskType.CLASSIFICATION]
    lines = [
        "// GENERATED by scripts/gen_ts_engine_tables.py from the Python engine",
        "// (story_engine/grade.py, phases.py, warnings.py, milestones.py, __init__.py).",
        "// Do not edit: change the Python and regenerate.",
        "",
        "export type TaskType = " + " | ".join(_js(t.value) for t in tasks) + ";",
        "export type Grade = " + " | ".join(_js(g.value) for g in Grade) + ";",
        "export type Phase = " + " | ".join(_js(p.value) for p in Phase) + ";",
        "export type Threshold = [Grade, number];",
        "export const TASK_TYPES: readonly TaskType[] = " + _js([t.value for t in tasks]) + ";",
        "",
        "/** Letter grades best first, without I (incomplete). */",
        "export const GRADE_ORDER: readonly Grade[] = "
        + _js([g.value for g in Grade if g is not Grade.INCOMPLETE])
        + ";",
        "",
        "/** Bands per task, best first; a task without its own uses classification's. */",
        "export const DEFAULT_THRESHOLDS: Readonly<Record<TaskType, readonly Threshold[]>> = {",
    ]
    for task in tasks:
        rows = grade._DEFAULT_THRESHOLDS.get(task, classification)
        lines.append(f"  {task.value}: {_bands(rows)},")
    lines += [
        "};",
        "",
        "export const LOWER_BETTER_TASKS: ReadonlySet<TaskType> = new Set("
        + _js(sorted(t.value for t in grade._LOWER_BETTER))
        + ");",
        "",
        "/** Bands that belong to a metric, not a task: R2 and ROC AUC carry their own scale. */",
        "export const METRIC_THRESHOLDS: Readonly<Record<string, readonly Threshold[]>> = {",
    ]
    for metric, rows in sorted(grade._METRIC_THRESHOLDS.items()):
        lines.append(f"  {_js(metric)}: {_bands(rows)},")
    lines += [
        "};",
        "",
        "export const DIRECTION_BY_KEY: Readonly<Record<string, boolean>> = "
        + _js(dict(sorted(grade._DIRECTION_BY_KEY.items())))
        + ";",
        "export const LOWER_NAME_HINTS: readonly string[] = "
        + _js(list(grade._LOWER_NAME_HINTS))
        + ";",
        "export const HIGHER_NAME_HINTS: readonly string[] = "
        + _js(list(grade._HIGHER_NAME_HINTS))
        + ";",
        "",
        "/** Improvement fraction -> grade, best first, for metrics with no scale. */",
        "export const TRAJECTORY_THRESHOLDS: readonly Threshold[] = "
        + _bands(grade._TRAJECTORY_THRESHOLDS)
        + ";",
        "",
        f"export const FEW_READINGS = {grade.FEW_READINGS};",
        "",
        f"export const AWAKENING_BELOW = {_num(phases.AWAKENING_BELOW)};",
        "/** (phase, advancement bar, improvement bar): see compute_phase. */",
        "export const PHASE_STEPS: readonly [Phase, number, number][] = ["
        + ", ".join(f"[{_js(p.value)}, {_num(a)}, {_num(r)}]" for p, a, r in phases.PHASE_STEPS)
        + "];",
        "",
        f"export const PAST_PEAK_REL_DROP = {_num(engine._PAST_PEAK_REL_DROP)};",
        f"export const PAST_PEAK_READINGS = {engine._PAST_PEAK_READINGS};",
        f"export const STALL_MIN_EPOCHS = {engine._STALL_MIN_EPOCHS};",
        f"export const STALL_REL_IMPROVEMENT = {_num(engine._STALL_REL_IMPROVEMENT)};",
        f"export const OVERFIT_WINDOW = {warnings_mod._OVERFIT_WINDOW};",
        f"export const PLATEAU_WINDOW = {warnings_mod._PLATEAU_WINDOW};",
        f"export const PLATEAU_DELTA = {_num(warnings_mod._PLATEAU_DELTA)};",
        f"export const DIVERGE_GROWTH = {_num(warnings_mod._DIVERGE_GROWTH)};",
        f"export const SPIKE_GROWTH = {_num(warnings_mod._SPIKE_GROWTH)};",
        f"export const SPIKE_WINDOW = {warnings_mod._SPIKE_WINDOW};",
        f"export const LR_DROP_RATIO = {_num(warnings_mod._LR_DROP_RATIO)};",
        "",
        "/** When one reading cannot be set against another (story_engine/steadiness.py). */",
        f"export const UNSTEADY_MIN_READINGS = {steadiness.UNSTEADY_MIN_READINGS};",
        f"export const UNSTEADY_WINDOW = {steadiness.UNSTEADY_WINDOW};",
        f"export const UNSTEADY_TURN_SHARE = {_num(steadiness.UNSTEADY_TURN_SHARE)};",
        f"export const UNSTEADY_STEP = {_num(steadiness.UNSTEADY_STEP)};",
        "/** Names logged as a running average over overlapping batches. */",
        "export const RUNNING_MEANS: ReadonlySet<string> = new Set("
        + _js(sorted(steadiness.RUNNING_MEANS))
        + ");",
        "",
        "/** Metrics that cannot leave [0, 1] (grade.UNIT_BOUNDED_METRICS). */",
        "export const UNIT_BOUNDED_METRICS: ReadonlySet<string> = new Set("
        + _js(sorted(grade.UNIT_BOUNDED_METRICS))
        + ");",
        "/** Higher-is-better metrics with no ideal (grade.NO_IDEAL_METRICS): their",
        " *  improvement is read from the first reading, not as a share of 1.0. */",
        "export const NO_IDEAL_METRICS: ReadonlySet<string> = new Set("
        + _js(sorted(grade.NO_IDEAL_METRICS))
        + ");",
        "/** The fractions a milestone announces crossing (story_engine/milestones.py). */",
        "export const MILESTONE_THRESHOLDS: readonly number[] = ["
        + ", ".join(_num(t) for t in milestones_mod._ACCURACY_THRESHOLDS)
        + "];",
        "/** Bounded to [0, 1] but not a fraction of anything: no \"crossed N%\". */",
        "export const NOT_A_FRACTION: ReadonlySet<string> = new Set("
        + _js(sorted(milestones_mod._NOT_A_FRACTION))
        + ");",
        "",
        "/** How a letter was reached (models.GradeBasis). */",
        'export type GradeBasis = "thresholds" | "improvement";',
        "",
        "/** .epochix.yaml: other spellings of a grade label (config_loader.py). */",
        "export const LABEL_ALIASES: Readonly<Record<string, string>> = "
        + _js(dict(sorted(config_loader.LABEL_ALIASES.items())))
        + ";",
        "/** .epochix.yaml: the metric a task's entry is written for. */",
        "export const GOVERNED_METRICS: Readonly<Record<string, readonly string[]>> = "
        + _js({t.value: sorted(m) for t, m in config_loader.GOVERNED_METRICS.items()})
        + ";",
        "",
    ]
    return "\n".join(lines)


def render_frontend_direction() -> str:
    """story_engine/grade.py's direction tables, for the dashboard (viz-util.js)."""
    return "\n".join(
        [
            "// GENERATED by scripts/gen_ts_engine_tables.py from story_engine/grade.py.",
            "// Do not edit: change the Python and regenerate.",
            "",
            "/** Which way is better for a metric named exactly so (lower-cased). */",
            "export const DIRECTION_BY_KEY = "
            + _js(dict(sorted(grade._DIRECTION_BY_KEY.items())))
            + ";",
            "/** Parts of a name that say lower is better, then higher. */",
            "export const LOWER_NAME_HINTS = " + _js(list(grade._LOWER_NAME_HINTS)) + ";",
            "export const HIGHER_NAME_HINTS = " + _js(list(grade._HIGHER_NAME_HINTS)) + ";",
            "",
        ]
    )


def _sweep(rows: list[tuple[Grade, float]]) -> list[float]:
    """Every band edge, a hair either side of it, and the far ends."""
    out: set[float] = {0.0, 1.0, -1.0, 1e6, 0.5}
    for _, v in rows:
        if v in (float("inf"), float("-inf")):
            continue
        out.update({v, v - 1e-6, v + 1e-6})
    return sorted(out)


def render_grading_golden() -> str:
    """What the Python functions answer, for the extension's tests to replay."""
    compute = []
    for task in TaskType:
        classification = grade._DEFAULT_THRESHOLDS[TaskType.CLASSIFICATION]
        rows = grade._DEFAULT_THRESHOLDS.get(task, classification)
        for value in _sweep(rows):
            compute.append([task.value, value, None, grade.compute_grade(task, value).value])
        for metric, mrows in grade._METRIC_THRESHOLDS.items():
            for value in _sweep(mrows):
                got = grade.compute_grade(task, value, metric=metric).value
                compute.append([task.value, value, metric, got])

    trajectory = []
    for baseline in (1.0, 0.5, 2.3, 0.0, -1.0, 1e-12):
        for frac in (-0.5, -0.03, -0.02, 0.0, 0.004, 0.005, 0.04, 0.09, 0.16, 0.25, 0.35, 0.45,
                     0.55, 0.7, 0.9):
            for lower in (True, False):
                current = baseline * (1 - frac) if lower else baseline * (1 + frac)
                got = grade.grade_by_trajectory(baseline, current, lower).value
                trajectory.append([baseline, current, lower, got])

    names = sorted(
        set(ck.CANONICAL_MAP)
        | set(ck.CANONICAL_MAP.values())
        | set(grade._DIRECTION_BY_KEY)
        | {p + b for p in _PREFIXES for b in _BASES}
        | {"", "custom", "throughput", "lr", "val_mape_pct", "ppl", "bleu4", "psnr_db"}
    )
    direction = {name: grade.metric_lower_better(name) for name in names}

    relative = []
    phase = []
    values = (0.0, 0.05, 0.3, 0.5, 0.74, 0.76, 0.9, 0.96, 1.0, 1.4)
    for baseline in (0.0, 0.1, 0.5, 1.0, 2.0):
        for value in values:
            for lower in (True, False):
                rel = phases.relative_improvement(value, baseline, lower_better=lower)
                relative.append([value, baseline, lower, rel])
                for progress in (None, 0.0, 0.05, 0.1, 0.39, 0.4, 0.69, 0.7, 0.94, 0.95, 1.0):
                    got = phases.compute_phase(progress, value, baseline, lower_better=lower).value
                    phase.append([progress, value, baseline, lower, got])

    # A metric with no ideal: baselines above 1, at 0 and below it (a reward
    # starts negative), and values that fall, hold, and rise past each bar.
    relative_unbounded = []
    phase_unbounded = []
    for baseline in (-1500.0, -1.0, 0.0, 1e-12, 0.5, 2.0, 20.0):
        for share in (-0.5, -0.02, 0.0, 0.029, 0.03, 0.39, 0.4, 0.74, 0.75, 0.94, 0.95, 1.0, 3.5):
            for lower in (True, False):
                move = abs(baseline) * share
                value = baseline - move if lower else baseline + move
                rel = phases.relative_improvement(
                    value, baseline, lower_better=lower, unbounded=True
                )
                relative_unbounded.append([value, baseline, lower, rel])
                for progress in (None, 0.0, 0.05, 0.1, 0.4, 0.7, 0.95, 1.0):
                    got = phases.compute_phase(
                        progress, value, baseline, lower_better=lower, unbounded=True
                    ).value
                    phase_unbounded.append([progress, value, baseline, lower, got])
    no_ideal = {name: grade.has_no_ideal(name) for name in names}

    note = []
    for g in (Grade.A, Grade.F, Grade.INCOMPLETE):
        for readings in (0, 1, 2, 4, 5, 6, 200):
            for has_epoch in (True, False):
                for new_best in (True, False):
                    got = grade.grade_note(g, readings, has_epoch=has_epoch, new_best=new_best)
                    note.append([g.value, readings, has_epoch, new_best, got])

    note_unsteady = [
        [
            g.value,
            readings,
            has_epoch,
            new_best,
            grade.grade_note(
                g, readings, has_epoch=has_epoch, new_best=new_best, unsteady=True
            ),
        ]
        for g in Grade
        for readings in (1, 6, 200)
        for has_epoch in (True, False)
        for new_best in (True, False)
    ]

    note_running_mean = [
        [
            g.value,
            readings,
            unsteady,
            grade.grade_note(
                g, readings, has_epoch=True, new_best=True, unsteady=unsteady, running_mean=True
            ),
        ]
        for g in Grade
        for readings in (1, 6, 200)
        for unsteady in (True, False)
    ]
    running = [
        [name, steadiness.running_mean(name)]
        # Every name the normaliser knows, each in two cases, and the edges.
        for name in sorted(
            {n for k in ck.CANONICAL_MAP for n in (k, k.upper())} | {"avg_loss", ""}
        )
        + [None]
    ]

    # Series of every kind the measure has to tell apart: falling, flat,
    # wobbling a little, wobbling a lot, too short to say, longer than the
    # window, through zero and below it. Seeded, so the file does not churn.
    rng = random.Random(20261111)
    series: list[list[float]] = [
        [],
        [1.0, 0.5],
        [1.0, 2.0, 1.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [4.0, 2.0, 1.0, 0.5, 0.25, 0.125, 0.0625],
        [0.5, 0.1, 0.4, 0.1, 0.5, 0.1],
        [0.5, 0.1, 0.4, 0.1, 0.5],
        [1.0, 0.76, 1.0, 0.76, 1.0, 0.76],
        [1.0, 0.75, 1.0, 0.75, 1.0, 0.75],
        [-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0],
        [0.3, 0.3, 0.9, 0.9, 0.2, 0.2, 0.8, 0.8],
    ]
    for length in (3, 5, 6, 7, 20, 49, 50, 51, 120):
        for _ in range(2):
            # One batch's loss; a falling loss with a little wobble; an
            # accuracy near its ceiling.
            series.append([round(rng.lognormvariate(-4.5, 1.0), 5) for _ in range(length)])
            series.append(
                [round(2.0 * 0.97**i * (1 + 0.02 * rng.uniform(-1, 1)), 4) for i in range(length)]
            )
            series.append([round(0.9 + 0.05 * rng.uniform(-1, 1), 4) for _ in range(length)])
    swings = []
    for values in series:
        found = steadiness.swing(values)
        measured = (
            None
            if found is None
            else [found.readings, found.turns, found.step, found.step_text]
        )
        swings.append([values, measured, steadiness.unsteady(values) is not None])

    # No value that is an exact tie at four figures: Python rounds those to
    # even and JavaScript up, and a warning's last digit is not worth a port of
    # float formatting.
    loss = [
        [m * 10.0**p, warnings_mod.loss_text(m * 10.0**p)]
        for m in (1.0, 1.5, 2.5, 3.59, 9.999, 9.9996, 1.2346)
        for p in range(-8, 9)
    ]

    golden = {
        "compute_grade": compute,
        "grade_by_trajectory": trajectory,
        "metric_lower_better": direction,
        "relative_improvement": relative,
        "compute_phase": phase,
        "relative_improvement_unbounded": relative_unbounded,
        "compute_phase_unbounded": phase_unbounded,
        "has_no_ideal": no_ideal,
        "grade_note": note,
        "grade_note_unsteady": note_unsteady,
        "grade_note_running_mean": note_running_mean,
        "running_mean": running,
        "swing": swings,
        "loss_text": loss,
    }
    return json.dumps(golden, indent=0, ensure_ascii=False, sort_keys=True) + "\n"


# Thresholds files the two loaders must read alike: what works, what is
# wrong in a way the file's author can fix, and what cannot be read at all.
_CONFIG_SAMPLES: dict[str, str] = {
    "strict_classification": (
        "version: 1\ngrade_thresholds:\n  classification:\n"
        '    "A+": 0.999\n    A: 0.998\n    B: 0.997\n    C: 0.996\n    D: 0.995\n    F: 0.0\n'
    ),
    "regression_error_bands": (
        "grade_thresholds:\n  regression:\n"
        "    A: 1.0\n    B: 2.5\n    C: 5.0\n    D: 10.0\n    F: .inf\n"
    ),
    "metric_entry_canonicalised": (
        "grade_thresholds:\n  eval_f1:\n    A: 0.90\n    B: 0.75\n    C: 0.60\n    F: 0.0\n"
    ),
    "custom_lower_better": (
        "grade_thresholds:\n  custom:\n    A: 10.0\n    B: 20.0\n    C: 40.0\n    F: .inf\n"
        "lower_better:\n  custom: true\n  nlp: false\n"
    ),
    "alias_labels": (
        "grade_thresholds:\n  classification:\n    A_plus: 0.95\n    APLUS: 0.96\n"
        "    b_minus: 0.70\n    F: 0.0\n"
    ),
    "unknown_label": (
        'grade_thresholds:\n  classification:\n    "A++": 0.99\n    A: 0.9\n    F: 0.0\n'
    ),
    "not_a_number": (
        "grade_thresholds:\n  classification:\n    A: high\n    B: 0.8\n    C:\n    F: 0.0\n"
    ),
    "quoted_number": 'grade_thresholds:\n  detection:\n    A: "0.6"\n    F: 0.0\n',
    "out_of_order": "grade_thresholds:\n  classification:\n    A: 0.9\n    B: 0.95\n    C: 0.6\n",
    "single_band": "grade_thresholds:\n  val_AUC:\n    A: 0.99\n",
    "entry_not_a_mapping": "grade_thresholds:\n  classification: 0.9\n  detection:\n    A: 0.5\n",
    "sections_missing": "version: 1\n",
    "comments_only": "# nothing here\n# grade_thresholds:\n#   classification:\n",
    "empty": "",
    "whitespace_only": "   \n\n  \n",
    "document_marker_only": "---\n# nothing set\n...\n",
    "explicit_null": "~\n",
    "top_level_list": "- a\n- b\n",
    "not_yaml": "grade_thresholds: [unclosed\n",
    "mixed_case_task": "grade_thresholds:\n  Classification:\n    A: 0.9\n    F: 0.0\n",
    "unrecognised_metric_entry": "grade_thresholds:\n  my_metric:\n    A: 0.9\n    F: 0.0\n",
    "yaml_1_1_booleans": "lower_better:\n  custom: yes\n  nlp: no\n  gaze: On\n  biometric: off\n",
}

_CONFIG_QUERIES: tuple[tuple[str, str], ...] = (
    ("classification", "val_accuracy"),
    ("classification", "accuracy"),
    ("classification", "val_AUC"),
    ("classification", "val_f1"),
    ("regression", "val_MAE"),
    ("regression", "val_R2"),
    ("detection", "mAP50"),
    ("detection", "mAP"),
    ("custom", "my_metric"),
    ("custom", "val_loss"),
    ("nlp", "perplexity"),
)

_CONFIG_GRADES: tuple[float, ...] = (-1.0, 0.0, 0.3, 0.6, 0.75, 0.9, 0.95, 0.9961, 1.0, 2.0, 7.0, 30.0)


def _json_number(value: float) -> float | str:
    """JSON has no infinity; the test decodes these."""
    if value == float("inf"):
        return "inf"
    if value == float("-inf"):
        return "-inf"
    return value


def _json_bands(bands: dict[str, float] | None) -> dict[str, float | str] | None:
    return None if bands is None else {k: _json_number(v) for k, v in bands.items()}


def render_config_golden() -> str:
    """What config_loader makes of each sample, for the extension to replay."""
    samples = dict(_CONFIG_SAMPLES)
    example = (REPO / ".epochix.example.yaml").read_text(encoding="utf-8")
    samples["example_file_as_shipped"] = example
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    marker = "<!-- readme-example:thresholds -->"
    block = readme.split(marker, 1)[1].split("```yaml\n", 1)[1].split("```", 1)[0]
    samples["readme_example"] = block

    cases = {}
    for name, text in sorted(samples.items()):
        config, error = config_loader.parse_grade_config(text)
        entry: dict[str, object] = {"yaml": text, "error": error, "config": None}
        if config is not None:
            queries = []
            for task_name, metric in _CONFIG_QUERIES:
                bands = config.bands_for(TaskType(task_name), metric)
                direction = config_loader.bands_lower_better(bands) if bands else None
                grades = []
                if bands:
                    for value in _CONFIG_GRADES:
                        for lower in (True, False):
                            got = grade.compute_grade(
                                TaskType(task_name),
                                value,
                                custom_thresholds=bands,
                                direction=lower,
                            )
                            grades.append([value, lower, got.value])
                queries.append(
                    {
                        "task": task_name,
                        "metric": metric,
                        "bands": _json_bands(bands),
                        "lower_better": direction,
                        "grades": grades,
                    }
                )
            entry["config"] = {
                "grade_thresholds": {
                    k: _json_bands(v) for k, v in sorted(config.grade_thresholds.items())
                },
                "metric_thresholds": {
                    k: _json_bands(v) for k, v in sorted(config.metric_thresholds.items())
                },
                "lower_better": dict(sorted(config.lower_better_override.items())),
                "problems": config.problems,
            }
            entry["queries"] = queries
        cases[name] = entry
    return json.dumps(cases, indent=1, ensure_ascii=False, sort_keys=True) + "\n"


def _recorded_test_files() -> list[str]:
    """The test files that call a parser themselves."""
    files = []
    for folder in ("unit", "integration"):
        for path in sorted((REPO / "tests" / folder).glob("test_*.py")):
            if path.name in _UNRECORDED_TESTS:
                continue
            if re.search(r"\.(?:parse_line|sniff)\(", path.read_text(encoding="utf-8")):
                files.append(path.relative_to(REPO).as_posix())
    return files


def render_parsers_golden() -> str:
    """Run the parser tests with the recorder, and keep what it saw."""
    with tempfile.TemporaryDirectory() as tmp:
        recording = Path(tmp) / "recording.json"
        path = [str(REPO / "scripts"), str(REPO / "src"), os.environ.get("PYTHONPATH", "")]
        env = {
            **os.environ,
            "EPOCHIX_PARSER_RECORDING": str(recording),
            "PYTHONPATH": os.pathsep.join(p for p in path if p),
        }
        plugins = ["-p", "parser_recorder", "-p", "no:cacheprovider"]
        done = subprocess.run(
            [sys.executable, "-m", "pytest", *plugins, *_recorded_test_files()],
            cwd=REPO,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if done.returncode != 0 or not recording.exists():
            raise SystemExit("the parser tests failed; nothing recorded\n" + done.stdout[-4000:])
        result = json.loads(recording.read_text(encoding="utf-8"))
    if result["skipped"]:
        raise SystemExit(
            f"{result['skipped']} parser context(s) reached a parser already carrying extra "
            "state, which the extension's context cannot be given: start them empty"
        )
    return _dump_parsers_golden(result["tests"])


def _compact(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _event_row(event: dict[str, Any]) -> list[Any]:
    """A call as a row: [parser, seq, line, out, claimed, [epoch, step,
    total_epochs] after it], or [parser, "flush", out]. A seventh item names
    what the line counted by, when the parser said it was not an epoch."""
    if event.get("flush"):
        return [event["parser"], "flush", event["out"]]
    keys = ("parser", "seq", "line", "out", "claimed", "state")
    row = [event[k] for k in keys]
    return [*row, event["counted"]] if event.get("counted") else row


def _dump_parsers_golden(tests: dict[str, list[dict[str, Any]]]) -> str:
    """One line per parser call, as a row rather than an object: a third of
    the size, and a changed answer shows in a diff as the one line it is."""
    nodes = []
    for node in sorted(tests):
        sequences = []
        for sequence in tests[node]:
            if "sniff" in sequence:
                sequences.append(_compact(sequence))
                continue
            rows = ",\n".join(_compact(_event_row(e)) for e in sequence["events"])
            sequences.append(f'{{"start":{_compact(sequence["start"])},"events":[\n{rows}\n]}}')
        nodes.append(f"{_compact(node)}:[\n" + ",\n".join(sequences) + "\n]")
    return "{\n" + ",\n".join(nodes) + "\n}\n"


def _golden_number(v: float | str | None) -> float | str | None:
    if v is None or isinstance(v, str) or math.isfinite(v):
        return v
    return "nan" if math.isnan(v) else ("inf" if v > 0 else "-inf")


def replay_parsers_golden(golden: dict[str, list[dict[str, Any]]]) -> list[str]:
    """Feed the golden back to the Python parsers; every difference, described.

    Re-recording means running the parser tests; this is the quick check that
    the committed file is still what the parsers answer.
    """
    kinds = {p.name: type(p) for p in get_registry()}
    wrong: list[str] = []
    for node, sequences in golden.items():
        for n, sequence in enumerate(sequences):
            where = f"{node} #{n}"
            if "sniff" in sequence:
                got = kinds[sequence["sniff"]]().sniff(sequence["lines"])
                if got != sequence["score"]:
                    wrong.append(f"{where}: sniff {got} != {sequence['score']}")
                continue
            epoch, step, total = sequence["start"]
            ctx = ParserContext(
                run_id="golden", current_epoch=epoch, current_step=step, total_epochs=total
            )
            parsers: dict[str, Any] = {}
            for row in sequence["events"]:
                parser = parsers.setdefault(row[0], kinds[row[0]]())
                if row[1] == "flush":
                    out, want, line = parser.flush(ctx), row[2], "flush"
                else:
                    _, ctx.seq, line, want, want_claimed, want_state, *said = row
                    want_counted = said[0] if said else None
                    ctx.extra.pop(LINE_CLAIMED, None)
                    ctx.extra.pop(COUNTED_BY, None)
                    out = parser.parse_line(line, ctx)
                    claimed = bool(ctx.extra.get(LINE_CLAIMED))
                    counted = ctx.extra.get(COUNTED_BY)
                    state = [_golden_number(ctx.current_epoch), ctx.current_step, ctx.total_epochs]
                    if (claimed, state, counted) != (want_claimed, want_state, want_counted):
                        wrong.append(
                            f"{where} {line!r}: claimed/state/counted "
                            f"{claimed, state, counted} != "
                            f"{want_claimed, want_state, want_counted}"
                        )
                got = [
                    [m.key, _golden_number(m.value), _golden_number(m.epoch), m.step, m.seq]
                    for m in out
                ]
                if got != want:
                    wrong.append(f"{where} {line!r}: {got} != {want}")
    return wrong


def stories_run_ids() -> list[str]:
    """Run ids that, between them, reach every variant of every template.

    The variant is the run id's hash modulo the number of variants
    (narrator._pick). With M the most variants any template has and L the
    least common multiple of every count, M ids whose hashes are 0 .. M-1
    modulo L reach every variant of a template with m variants, for each m.
    One id reached one variant of each, and a drift in a sentence only
    another variant uses went unseen: the first reading's "+7.8 points".
    """
    counts = {
        len([line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()])
        for path in (REPO / "src" / "epochix" / "story_engine" / "templates").rglob("*.txt")
    }
    counts.discard(0)
    most = max(counts)
    lcm = math.lcm(*counts)
    found: dict[int, str] = {}
    n = 0
    while len(found) < most:
        run_id = f"{STORIES_RUN_ID}-{n}"
        residue = int(narrator._pick([str(i) for i in range(lcm)], run_id))
        if residue < most and residue not in found:
            found[residue] = run_id
        n += 1
    return [found[i] for i in range(most)]


def render_stories_golden() -> str:
    """Every log in corpus_truth.json, told in every locale and every variant.

    Each log is told under each of stories_run_ids(). A frame keeps its epoch
    and its sentence under each id, or one sentence when every id told the
    same. A frame's warnings are the ones raised at it, so the run's warnings
    are theirs in frame order, the list the extension's engine keeps; a
    warning has no variants, and the generator checks every id agrees.
    """
    import asyncio

    from epochix.ingester.file_batch import FileBatchIngester
    from epochix.pipeline import run_pipeline
    from epochix.server.hub import Hub
    from epochix.store.sqlite_store import RunStore

    truth = json.loads(
        (REPO / "tests" / "fixtures" / "corpus_truth.json").read_text(encoding="utf-8")
    )
    run_ids = stories_run_ids()
    # A developer's own .epochix.yaml must not change what is recorded.
    before = os.environ.get("EPOCHIX_GRADE_CONFIG")
    os.environ["EPOCHIX_GRADE_CONFIG"] = "off"
    try:
        logs: dict[str, dict[str, Any]] = {}
        for name in sorted(truth):
            told: dict[str, Any] = {}
            for locale in LOCALES:
                runs = []
                for run_id in run_ids:
                    store = RunStore(":memory:")
                    asyncio.run(
                        run_pipeline(
                            ingester=FileBatchIngester(run_id, str(REPO / truth[name]["path"])),
                            run_id=run_id,
                            store=store,
                            hub=Hub(),
                            locale=locale,
                        )
                    )
                    runs.append(store.get_story_frames(run_id))
                epochs = [[_golden_number(f.epoch) for f in frames] for frames in runs]
                warnings = [
                    [
                        [w.kind, _golden_number(w.epoch), w.message]
                        for f in frames
                        for w in f.warnings
                    ]
                    for frames in runs
                ]
                assert all(e == epochs[0] for e in epochs), f"{name}: epochs vary by run id"
                assert all(w == warnings[0] for w in warnings), f"{name}: warnings vary by run id"
                frames_out: list[list[Any]] = []
                for i, epoch in enumerate(epochs[0]):
                    said = [frames[i].narrative for frames in runs]
                    frames_out.append([epoch, said[0] if len(set(said)) == 1 else said])
                told[locale] = {"frames": frames_out, "warnings": warnings[0]}
            logs[name] = told
    finally:
        if before is None:
            del os.environ["EPOCHIX_GRADE_CONFIG"]
        else:
            os.environ["EPOCHIX_GRADE_CONFIG"] = before
    golden = {"run_ids": run_ids, "logs": logs}
    return json.dumps(golden, indent=1, ensure_ascii=False, sort_keys=True) + "\n"


def _format_inputs() -> list[float]:
    """Values worth formatting: exact ties, edges, and a spread of magnitudes."""
    values = [
        0.0, -0.0, 1.0, -1.0, 0.5, 1.5, 2.5, -2.5, 0.125, 0.375, -0.375,
        73.25, 79.25, 89.25, -73.25, 0.7325, 0.00125, 0.00015, 0.99995, 9.9995, 99.995,
        999.95, 9999.5, 99999.5, 0.0001, 0.00001, 1e-5, 1.5e-5, 2.5e-7, 123456.789, 1e16,
        1.7976931348623157e308, 5e-324, 2.2250738585072014e-308, 1e-3, 5e-4, 6.07e-4, 3.07e-4,
        6.98e-06, float("nan"), float("inf"), float("-inf"),
    ]
    rng = random.Random(1909)
    for _ in range(300):
        values.append(rng.uniform(-1, 1) * 10 ** rng.randint(-8, 8))
    for _ in range(200):
        # k / 2**n: exact in binary, so many are exact halves at some digit.
        values.append(rng.randint(-4096, 4096) / 2 ** rng.randint(1, 16))
    return values


def _format_key(x: float) -> float | str:
    if math.isnan(x):
        return "nan"
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    if x == 0 and math.copysign(1.0, x) < 0:
        return "-0"
    return x


def render_format_golden() -> str:
    cases = [
        [_format_key(x), f"{x:.4f}", f"{x:.1f}", f"{x * 100:.1f}", f"{x:.2e}", f"{x:.4g}"]
        for x in _format_inputs()
    ]
    golden = {"columns": ["x", ".4f", ".1f", "x*100 .1f", ".2e", ".4g"], "cases": cases}
    return json.dumps(golden, indent=0, ensure_ascii=False) + "\n"


# What the pipeline tells when a live stream goes quiet after each line of the
# sniff window (scripts/pause_recorder.py); the extension replays every pause.
# Its staleness check is a CI step of its own: recording it runs the pipeline
# thousands of times.
PAUSES_GOLDEN = REPO / "epochix-vscode" / "src" / "test" / "fixtures" / "pauses.golden.json"


def render_pauses_golden() -> str:
    sys.path.insert(0, str(REPO / "scripts"))
    import pause_recorder

    assert pause_recorder.GOLDEN == PAUSES_GOLDEN
    return pause_recorder.render(pause_recorder.record())


def main() -> int:
    outputs = {
        TARGET: render(),
        NARRATIVES: render_narratives(),
        GOLDEN: render_golden(),
        GRADING: render_grading(),
        FRONTEND_DIRECTION: render_frontend_direction(),
        GRADING_GOLDEN: render_grading_golden(),
        CONFIG_GOLDEN: render_config_golden(),
        ARCH_GOLDEN: render_arch_golden(),
        PARSERS_GOLDEN: render_parsers_golden(),
        STORIES_GOLDEN: render_stories_golden(),
        FORMAT_GOLDEN: render_format_golden(),
        PAUSES_GOLDEN: render_pauses_golden(),
    }
    if "--check" in sys.argv:
        stale = [
            path
            for path, text in outputs.items()
            if not path.exists() or path.read_text(encoding="utf-8").replace("\r\n", "\n") != text
        ]
        for path in stale:
            print(f"{path.relative_to(REPO)} is stale: run python scripts/gen_ts_engine_tables.py")
        return 1 if stale else 0
    for path, text in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {path.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
