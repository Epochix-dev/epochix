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


# --- The extension's reports: two builds of one source tree, from c8 ----------

EXTENSION_MODULES = ROOT / "epochix-vscode" / "node_modules"
# The test-vscode job sets this: there the extension's packages are installed.
REQUIRE_C8 = os.environ.get("EPOCHIX_REQUIRE_C8") == "1"

LIB = """/** Three functions: one each build runs, one neither does. */
export function called(): number {
  const a = 1;
  return a + 1;
}

export function onlyByTheBundle(): number {
  const a = 2;
  return a + 1;
}

export function neverCalled(): number {
  const a = 3;
  const b = 4;
  return a + b;
}
"""


@pytest.fixture
def two_builds(tmp_path: Path) -> Path:
    """`out/` by tsc and `dist/` by esbuild, run under V8 coverage, as the
    extension's are, and each reported by c8 on its own."""
    node = shutil.which("node")
    tools = [
        EXTENSION_MODULES / "typescript" / "bin" / "tsc",
        # Its API, as esbuild.config.mjs uses it: bin/esbuild is a script on
        # Windows and the native binary on Linux.
        EXTENSION_MODULES / "esbuild" / "lib" / "main.js",
        EXTENSION_MODULES / "c8" / "bin" / "c8.js",
    ]
    if node is None or not all(tool.is_file() for tool in tools):
        if REQUIRE_C8:
            pytest.fail("EPOCHIX_REQUIRE_C8 is set and node, tsc, esbuild or c8 is missing")
        pytest.skip("needs node and the extension's packages (npm --prefix epochix-vscode ci)")
    tsc, esbuild, c8 = (str(tool) for tool in tools)
    src = tmp_path / "src"
    (src / "test").mkdir(parents=True)
    (src / "lib.ts").write_text(LIB, encoding="utf-8")
    (src / "tables.generated.ts").write_text("export const TABLE = { a: 1 };\n", encoding="utf-8")
    (src / "types.ts").write_text("export interface Shape {\n  a: number;\n}\n", encoding="utf-8")
    # The bundle's entry, as extension.ts is: esbuild drops what it never
    # imports, neverCalled among it.
    (src / "main.ts").write_text(
        'import { onlyByTheBundle } from "./lib";\n'
        'import { TABLE } from "./tables.generated";\n'
        "onlyByTheBundle();\n"
        "console.log(TABLE.a);\n",
        encoding="utf-8",
    )
    # A test, as the suite's are: it imports from out/.
    (src / "test" / "run.ts").write_text(
        'import { called } from "../lib";\ncalled();\n', encoding="utf-8"
    )
    (tmp_path / "tsconfig.json").write_text(
        json.dumps(
            {
                "compilerOptions": {
                    "module": "commonjs",
                    "target": "ES2022",
                    "outDir": "out",
                    "rootDir": "src",
                    "sourceMap": True,
                    "strict": True,
                },
                "include": ["src/**/*"],
            }
        ),
        encoding="utf-8",
    )
    raw = tmp_path / "coverage" / "v8"
    steps = [
        [node, tsc, "-p", "tsconfig.json"],
        [
            node,
            "-e",
            f"require({json.dumps(esbuild)}).buildSync({{entryPoints: ['src/main.ts'], "
            "bundle: true, platform: 'node', format: 'cjs', sourcemap: true, "
            "outfile: 'dist/main.js'})",
        ],
        [node, "out/test/run.js"],
        [node, "dist/main.js"],
        [node, c8, "report", "--temp-directory", str(raw), "--reports-dir", "coverage/out",
         "--reporter", "json", "--include", "out/**", "--exclude", "out/test/**"],
        [node, c8, "report", "--temp-directory", str(raw), "--reports-dir", "coverage/bundle",
         "--reporter", "json", "--include", "dist/**"],
    ]  # fmt: skip
    for step in steps:
        done = subprocess.run(  # noqa: S603
            step,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=120,
            cwd=str(tmp_path),
            env={**os.environ, "NODE_V8_COVERAGE": str(raw)},
            check=False,
        )
        assert done.returncode == 0, (step, done.stdout, done.stderr)
    return tmp_path


def _summarise_two(builds: Path, *extra: str) -> subprocess.CompletedProcess[str]:
    return _run(
        str(SCRIPT),
        str(builds / "coverage" / "out" / "coverage-final.json"),
        str(builds / "coverage" / "bundle" / "coverage-final.json"),
        "--istanbul",
        "--sources",
        str(builds / "src"),
        *extra,
        cwd=builds,
    )


def test_two_builds_are_combined_by_source_line(two_builds: Path) -> None:
    bundle = (two_builds / "dist" / "main.js").read_text(encoding="utf-8")
    # Guard: the case this is about. The bundle has no neverCalled to run.
    assert "onlyByTheBundle" in bundle
    assert "neverCalled" not in bundle

    done = _summarise_two(two_builds)
    assert done.returncode == 0, done.stderr
    text = done.stdout

    # lib.ts and main.ts. The test is not measured, the generated table is
    # data, and the file of types alone was never loaded: named, not counted.
    assert ", 2 files)" in text
    assert "tables.generated" not in text
    loaded = text.split("### Files no test loaded")[1].split("###")[0]
    assert loaded.startswith(": 1\n")
    assert "- `types.ts`" in loaded

    functions = text.split("<details>")[1]
    # Each build ran one function, the other build's not: both count.
    assert "`called" not in functions
    assert "`onlyByTheBundle" not in functions
    assert "| `lib.ts` | `neverCalled, line 12` | 5 |" in functions

    # c8 counts every line as a statement. The bundle counted neverCalled's
    # five lines as run, inside the module it did run, because it does not
    # hold them; only out/ holds them, and they did not run. Those five are
    # the whole of what did not.
    header = text.splitlines()[0]
    executed, total = (int(n) for n in header.split("(")[1].split(" statements")[0].split(" of "))
    assert total - executed == 5


def test_a_combined_figure_under_its_floor_fails_after_the_summary(two_builds: Path) -> None:
    done = _summarise_two(two_builds, "--fail-under", "99.9")
    assert done.returncode == 2
    assert done.stdout.startswith("## Coverage: ")
    assert "under the floor of 99.9%" in done.stderr
    assert _summarise_two(two_builds, "--fail-under", "50").returncode == 0


def _lines_report(path: Path, ran: range, entered: dict[str, int]) -> dict[str, object]:
    """A report in v8-to-istanbul's shape, as scripts/browser_coverage.mjs
    writes it: one statement per line of the file, functions by their line."""
    count = len(path.read_text(encoding="utf-8").splitlines())
    statements = {
        str(i): {"start": {"line": i + 1, "column": 0}, "end": {"line": i + 1, "column": 80}}
        for i in range(count)
    }
    functions = {
        str(i): {
            "name": name,
            "decl": {"start": {"line": line, "column": 0}, "end": {"line": line, "column": 9}},
            "loc": {"start": {"line": line, "column": 0}, "end": {"line": line + 4, "column": 1}},
            "line": line,
        }
        for i, (name, line) in enumerate(entered.items())
    }
    return {
        str(path): {
            "path": str(path),
            "statementMap": statements,
            "s": {sid: int(int(sid) + 1 in ran) for sid in statements},
            "fnMap": functions,
            "f": dict.fromkeys(functions, 1),
            "branchMap": {},
            "b": {},
        }
    }


@pytest.mark.parametrize(
    "listed",
    [{"neverCalled": 5}, {}],
    ids=["function-listed", "function-not-listed"],
)
def test_what_a_browser_ran_is_added_by_source_line(
    istanbul_report: Path, listed: dict[str, int]
) -> None:
    """Vitest's statements stay the unit; one the browser ran counts as run.

    The browser ran `neverCalled` (lines 5-9 of used.js) and loaded nothing
    else, so exactly its statements and its function change, and shapes.js
    keeps Vitest's figure. v8-to-istanbul lists no anonymous function, so a
    function counts as entered from the lines of its body too: with the
    function left out of the browser's report, it is still entered.
    """
    used = istanbul_report.parent.parent / "src" / "used.js"
    browser = istanbul_report.parent / "browser.json"
    browser.write_text(json.dumps(_lines_report(used, range(5, 10), listed)), encoding="utf-8")
    raw = json.loads(istanbul_report.read_text(encoding="utf-8"))
    vitest = next(data for path, data in raw.items() if path.endswith("used.js"))
    inside = [
        sid for sid, where in vitest["statementMap"].items() if 5 <= where["start"]["line"] <= 9
    ]
    assert inside and not any(vitest["s"][sid] for sid in inside), "the premise: never run"
    statements = sum(len(data["s"]) for data in raw.values())
    executed = sum(1 for data in raw.values() for count in data["s"].values() if count)

    done = _run(
        str(SCRIPT),
        str(istanbul_report),
        "--istanbul",
        "--browser",
        str(browser),
        cwd=istanbul_report.parent,
    )
    assert done.returncode == 0, done.stderr
    assert f"({executed + len(inside)} of {statements} statements, 3 files)" in done.stdout
    functions = done.stdout.split("<details>")[1]
    assert "neverCalled" not in functions
    # A file the browser did not load keeps Vitest's word.
    assert "| `shapes.js` | `constructor_2, line 8` | 3 |" in functions


def test_the_browser_job_measures_on_the_pr_path_only() -> None:
    """ci.yml's browser run measures and publishes; macOS's renders only."""
    workflows = ROOT / ".github" / "workflows"
    browser = yaml.safe_load((workflows / "browser.yml").read_text("utf-8"))
    ci = yaml.safe_load((workflows / "ci.yml").read_text("utf-8"))
    macos = yaml.safe_load((workflows / "macos.yml").read_text("utf-8"))
    assert ci["jobs"]["browser"]["with"]["measure"] is True
    assert "measure" not in macos["jobs"]["browser"]["with"]
    # PyYAML reads the key `on` as True.
    assert browser[True]["workflow_call"]["inputs"]["measure"]["default"] is False

    steps = browser["jobs"]["render"]["steps"]
    render = next(step for step in steps if step.get("name") == "Render on every engine")
    # The variable tests/browser/conftest.py reads.
    conftest = (ROOT / "tests" / "browser" / "conftest.py").read_text("utf-8")
    assert 'ENV = "EPOCHIX_BROWSER_COVERAGE"' in conftest
    assert "browser-coverage" in render["env"]["EPOCHIX_BROWSER_COVERAGE"]
    publish = next(step for step in steps if "coverage_summary.py" in step.get("run", ""))
    assert "inputs.measure" in publish["if"]
    assert (
        "node scripts/browser_coverage.mjs browser-coverage browser-coverage.json"
        in (publish["run"])
    )
    assert "--browser browser-coverage.json" in publish["run"]
    assert "--fail-under" in publish["run"]
    # Source maps, so Chromium's figure reaches frontend/src.
    assert any("--sourcemap" in step.get("run", "") for step in steps)
