"""The summary the coverage job publishes, made from a real measurement.

`scripts/coverage_summary.py` exists to name code nothing executed. So this
measures a package that has some — a module never imported, a function never
called — with coverage itself, and reads what the script says about it. The
frontend's report is measured the same way, by Vitest.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "coverage_summary.py"


def _run(*args: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    # When this suite is itself being measured, a child process starts
    # coverage on its own (`patch = ["subprocess"]`). The measurement made
    # here is a separate one, of a separate package, so it must not inherit
    # that.
    env = {k: v for k, v in os.environ.items() if not k.startswith("COVERAGE_")}
    return subprocess.run(  # noqa: S603
        [sys.executable, *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        cwd=str(cwd),
        env={**env, "PYTHONIOENCODING": "utf-8"},
        check=False,
    )


@pytest.fixture
def report(tmp_path: Path) -> Path:
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "used.py").write_text(
        "def called():\n"
        "    return 1\n"
        "\n"
        "\n"
        "def never_called():\n"
        "    a = 1\n"
        "    b = 2\n"
        "    return a + b\n",
        encoding="utf-8",
    )
    (package / "never_imported.py").write_text("VALUE = 1\nOTHER = 2\n", encoding="utf-8")
    (tmp_path / "main.py").write_text("from pkg.used import called\n\ncalled()\n", encoding="utf-8")
    (tmp_path / ".coveragerc").write_text("[run]\nsource = pkg\n", encoding="utf-8")

    measured = _run("-m", "coverage", "run", "main.py", cwd=tmp_path)
    assert measured.returncode == 0, measured.stderr
    written = _run("-m", "coverage", "json", "-o", "coverage.json", cwd=tmp_path)
    assert written.returncode == 0, written.stderr
    return tmp_path / "coverage.json"


def test_it_names_what_nothing_executed(report: Path) -> None:
    totals = json.loads(report.read_text(encoding="utf-8"))["totals"]
    # Guard: a measurement that covered everything would prove nothing below.
    assert 0 < totals["covered_lines"] < totals["num_statements"]

    done = _run(str(SCRIPT), str(report), "--measured", "one small package", cwd=report.parent)
    assert done.returncode == 0, done.stderr
    text = done.stdout

    assert (
        f"## Coverage: {totals['percent_covered']:.2f}% "
        f"({totals['covered_lines']} of {totals['num_statements']} statements"
    ) in text
    assert "Measured: one small package." in text

    never, low, functions = (
        text.split("### Files no test executed")[1].split("### Modules under")[0],
        text.split("### Modules under")[1].split("<details>")[0],
        text.split("<details>")[1],
    )
    assert never.startswith(": 1\n")
    assert "| `pkg/never_imported.py` | 2 |" in never
    assert "used.py" not in never

    # used.py ran 3 of its 6 statements: exactly half is not "under 50%".
    assert low.startswith(" 50%: 0\n")

    assert "| `pkg/used.py` | `never_called` | 3 |" in functions
    assert "`called`" not in functions
    # The file at 0% is listed once, whole, not again function by function.
    assert "never_imported" not in functions


def test_a_report_that_measured_nothing_is_an_error(tmp_path: Path) -> None:
    """An empty report would otherwise be published as "no file at 0%"."""
    empty = tmp_path / "coverage.json"
    empty.write_text(
        json.dumps({"files": {}, "totals": {"num_statements": 0, "covered_lines": 0}}),
        encoding="utf-8",
    )
    done = _run(str(SCRIPT), str(empty), cwd=tmp_path)
    assert done.returncode == 1
    assert done.stdout == ""
    assert "measured no statements" in done.stderr


# --- The frontend's report: Istanbul's, written by Vitest ----------------------

VITEST = ROOT / "frontend" / "node_modules" / "vitest" / "vitest.mjs"
# The test-frontend job sets this: there the frontend's packages are installed,
# so a skip would mean the reading of the report it publishes went untested.
REQUIRE_VITEST = os.environ.get("EPOCHIX_REQUIRE_VITEST") == "1"


@pytest.fixture
def istanbul_report(tmp_path: Path) -> Path:
    node = shutil.which("node")
    if node is None or not VITEST.is_file():
        if REQUIRE_VITEST:
            pytest.fail(f"EPOCHIX_REQUIRE_VITEST is set and node or {VITEST} is missing")
        pytest.skip("needs node and the frontend's packages (npm --prefix frontend ci)")
    src = tmp_path / "src"
    src.mkdir()
    (src / "used.js").write_text(
        "export function called() {\n"
        "  return 1;\n"
        "}\n"
        "\n"
        "export function neverCalled() {\n"
        "  const a = 1;\n"
        "  const b = 2;\n"
        "  return a + b;\n"
        "}\n"
        "\n"
        "export const twice = [1, 2].map((x) => {\n"
        "  const y = x * 2;\n"
        "  return y + 1;\n"
        "});\n",
        encoding="utf-8",
    )
    (src / "shapes.js").write_text(
        "export class Made {\n"
        "  constructor() {\n"
        "    this.a = 1;\n"
        "  }\n"
        "}\n"
        "\n"
        "export class NeverMade {\n"
        "  constructor() {\n"
        "    this.a = 1;\n"
        "    this.b = 2;\n"
        "    this.c = 3;\n"
        "  }\n"
        "}\n",
        encoding="utf-8",
    )
    (src / "neverImported.js").write_text(
        "export const VALUE = 1;\nexport const OTHER = 2;\n", encoding="utf-8"
    )
    (tmp_path / "used.test.js").write_text(
        "import { test, expect } from 'vitest';\n"
        "import { called } from './src/used.js';\n"
        "import { Made } from './src/shapes.js';\n"
        "test('runs part of it', () => {\n"
        "  expect(called()).toBe(1);\n"
        "  expect(new Made().a).toBe(1);\n"
        "});\n",
        encoding="utf-8",
    )
    measured = subprocess.run(  # noqa: S603
        [
            node,
            str(VITEST),
            "run",
            "--root",
            str(tmp_path),
            "--coverage.enabled",
            "--coverage.provider=v8",
            "--coverage.reporter=json",
            "--coverage.include=src/**/*.js",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        cwd=str(tmp_path),
        check=False,
    )
    assert measured.returncode == 0, measured.stdout + measured.stderr
    return tmp_path / "coverage" / "coverage-final.json"


def test_it_reads_the_frontends_report(istanbul_report: Path) -> None:
    done = _run(
        str(SCRIPT),
        str(istanbul_report),
        "--istanbul",
        "--measured",
        "three small modules",
        "--floor-note",
        "Floor: held by Vitest.",
        cwd=istanbul_report.parent,
    )
    assert done.returncode == 0, done.stderr
    text = done.stdout

    raw = json.loads(istanbul_report.read_text(encoding="utf-8"))
    statements = sum(len(data["s"]) for data in raw.values())
    executed = sum(1 for data in raw.values() for count in data["s"].values() if count)
    # Guard: a measurement that covered everything would prove nothing below.
    assert 0 < executed < statements
    assert f"({executed} of {statements} statements, 3 files)" in text
    assert "Measured: three small modules." in text
    assert "Floor: held by Vitest." in text
    assert "pyproject" not in text

    never, functions = (
        text.split("### Files no test executed")[1].split("### Modules under")[0],
        text.split("<details>")[1],
    )
    assert never.startswith(": 1\n")
    assert "| `neverImported.js` | 2 |" in never

    assert "| `used.js` | `neverCalled, line 5` | 3 |" in functions
    assert "`called" not in functions
    # The arrow passed to map ran, so it is not listed under any name.
    assert "anonymous" not in functions
    # Istanbul calls the second constructor `constructor_2`; the line finds it.
    assert "| `shapes.js` | `constructor_2, line 8` | 3 |" in functions
    assert "line 2`" not in functions


def test_the_frontend_job_measures_and_publishes() -> None:
    """Vitest's coverage was configured and run by nothing, as Python's was."""
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text("utf-8"))
    steps = workflow["jobs"]["test-frontend"]["steps"]
    runs = [step.get("run", "") for step in steps]
    # The coverage run is the test run: `npm test` beside it would run them twice.
    assert "cd frontend && npm run coverage" in runs
    assert not any("npm test" in run for run in runs)
    package = json.loads((ROOT / "frontend" / "package.json").read_text("utf-8"))
    assert package["scripts"]["coverage"] == "vitest run --coverage"

    publish = next(step for step in steps if "coverage_summary.py" in step.get("run", ""))
    assert "frontend/coverage/coverage-final.json --istanbul" in publish["run"]
    assert publish["if"] == "${{ !cancelled() }}"
    config = (ROOT / "frontend" / "vitest.config.js").read_text("utf-8")
    # coverage-final.json is the `json` reporter's file.
    assert "reporter: ['text', 'json'" in config
    assert "include: ['src/**/*.js']" in config

    required = next(step for step in steps if "test_coverage_summary.py" in step.get("run", ""))
    assert required["env"] == {"EPOCHIX_REQUIRE_VITEST": "1"}
