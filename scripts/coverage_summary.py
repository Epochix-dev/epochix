#!/usr/bin/env python3
"""Turn a coverage JSON report into the summary the CI job publishes.

The total is the least useful line of a coverage report. This project's
recurring bug is code that shipped without ever having run, so what gets
published is the list a reviewer can act on: the files nothing executed, the
modules mostly not executed, and the functions never entered.

Usage::

    coverage json -o coverage.json --fail-under=0
    python scripts/coverage_summary.py coverage.json >> "$GITHUB_STEP_SUMMARY"

The frontend's report is Istanbul's (`coverage/coverage-final.json`, Vitest's
`json` reporter), read with `--istanbul`; it is put in coverage.py's shape
first, so every job publishes the same three lists.

The extension's code runs from two builds of one source tree, so it comes as
two Istanbul reports from c8 (epochix-vscode/scripts/coverage.mjs), combined
here by source line: a line ran if either build ran it. `--sources` keeps the
files under a folder and names the ones there that no test loaded.

The dashboard also runs in real browsers (tests/browser), where its entry
point and its canvas run and jsdom cannot: `--browser` adds what Chromium ran
there (scripts/browser_coverage.mjs) to Vitest's report. Vitest's statements
stay the unit; one counts as run when the browser ran the line it starts on.

The floor is `fail_under` in pyproject.toml, held by `coverage report`, or the
frontend's `coverage.thresholds`, held by Vitest (`--floor-note` says so).
Only the extension's figure exists nowhere but here, so `--fail-under` holds
it. Otherwise it exits non-zero only when the report measured nothing, because
an empty report would otherwise read as "no file at 0%".
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

# A module below this is listed by name.
LOW = 50.0
# A never-entered function shorter than this is left out of the list: a
# one-line `__repr__` is not what the list is for.
MIN_FUNCTION_STATEMENTS = 3


def _name(path: str) -> str:
    """`src\\epochix\\cli.py` and `src/epochix/cli.py` as `epochix/cli.py`."""
    posix = path.replace("\\", "/")
    return posix.split("src/", 1)[1] if "src/" in posix else posix


def _summary(statements: int, covered: int) -> dict[str, Any]:
    percent = 100.0 * covered / statements if statements else 100.0
    return {
        "summary": {
            "num_statements": statements,
            "covered_lines": covered,
            "percent_covered": percent,
        }
    }


def _within(position: dict[str, Any], loc: dict[str, Any]) -> bool:
    here = (position["line"], position["column"])
    start, end = loc["start"], loc["end"]
    # Istanbul leaves an end column null when it runs to the end of the line.
    end_column = end["column"] if end["column"] is not None else sys.maxsize
    return (start["line"], start["column"]) <= here <= (end["line"], end_column)


def from_istanbul(report: dict[str, Any]) -> dict[str, Any]:
    """Istanbul's coverage-final.json in the shape `coverage json` writes.

    A statement is Istanbul's statement, so the figures are statements, as
    Vitest's own "% Stmts" column counts them. A function's statements are
    those that start inside it, its nested functions' included. Each is
    listed with the line it starts on.
    """
    files: dict[str, Any] = {}
    statements = covered = 0
    for path, data in report.items():
        hits = data["s"]
        ran = sum(1 for count in hits.values() if count)
        entry = _summary(len(hits), ran)
        functions: dict[str, Any] = {}
        for key, function in data["fnMap"].items():
            inside = [
                sid
                for sid, where in data["statementMap"].items()
                if _within(where["start"], function["loc"])
            ]
            # Istanbul numbers what it cannot name, and a second function of
            # the same name (two classes' constructors: `constructor_2`), so
            # the line is what finds it.
            name, start = function["name"], function["loc"]["start"]
            if not name or name.startswith("(anonymous"):
                name = "anonymous"
            name = f"{name}, line {start['line']}"
            if name in functions:
                # Two unnamed arrows on one line.
                name = f"{name}:{start['column']}"
            functions[name] = _summary(len(inside), len(inside) if data["f"][key] else 0)
        entry["functions"] = functions
        files[data.get("path", path)] = entry
        statements += len(hits)
        covered += ran
    totals = _summary(statements, covered)["summary"]
    return {"files": files, "totals": totals}


def _generated(path: str) -> bool:
    """The engine's tables, written by scripts/gen_ts_engine_tables.py: data."""
    return ".generated." in Path(path).name


def _functions(data: dict[str, Any]) -> dict[str, tuple[dict[str, Any], int]]:
    """A report's functions keyed by the line each starts on: `line#nth`.

    tsc maps `export function f` to the `function`, esbuild to the `export`, so
    the line is what the two builds agree on; the second function on a line is
    matched to the second. esbuild adds functions of its own at line 1, column
    0 (a module's initialiser, an export's getter); they are not in the
    source, so are left out.
    """
    out: dict[str, tuple[dict[str, Any], int]] = {}
    on_line: dict[int, int] = {}
    for fid, function in data["fnMap"].items():
        start = function["loc"]["start"]
        if (start["line"], start["column"]) == (1, 0):
            continue
        nth = on_line[start["line"]] = on_line.get(start["line"], 0) + 1
        out[f"{start['line']}#{nth}"] = (function, data["f"][fid])
    return out


def merge_istanbul(reports: Iterable[dict[str, Any]], sources: Path | None) -> dict[str, Any]:
    """Several Istanbul reports of one source tree as one, by source line.

    c8 counts every line of a source file as a statement, in either build, so
    a statement is matched by where it starts and ran if a build ran it. But
    esbuild leaves out a function nothing in the bundle calls, and c8 then
    counts its lines as run, inside the module the bundle did run: the
    bundle's word on a function it does not hold is not taken. With
    `sources`, only files under it are kept: the bundle also holds its
    dependencies.
    """
    root = None if sources is None else os.path.normcase(str(sources.resolve()))
    builds: dict[str, list[dict[str, Any]]] = {}
    paths: dict[str, str] = {}
    for report in reports:
        for path, data in report.items():
            key = os.path.normcase(str(Path(path).resolve()))
            if root is not None and not key.startswith(root + os.sep):
                continue
            if _generated(path):
                continue
            paths.setdefault(key, path)
            builds.setdefault(key, []).append(data)

    merged: dict[str, Any] = {}
    for key, views in builds.items():
        functions = [_functions(view) for view in views]
        entry: dict[str, Any] = {
            "path": paths[key],
            "statementMap": {},
            "s": {},
            "fnMap": {},
            "f": {},
        }
        for view, held in zip(views, functions, strict=True):
            # Functions another build holds and this one does not.
            missing = [
                function["loc"]
                for other in functions
                if other is not held
                for at, (function, _) in other.items()
                if at not in held
            ]
            for sid, where in view["statementMap"].items():
                at = f"{where['start']['line']}:{where['start']['column']}"
                entry["statementMap"].setdefault(at, where)
                ran = view["s"][sid]
                if any(_within(where["start"], loc) for loc in missing):
                    ran = 0
                entry["s"][at] = entry["s"].get(at, 0) + ran
            for at, (function, count) in held.items():
                entry["fnMap"].setdefault(at, function)
                entry["f"][at] = entry["f"].get(at, 0) + count
        merged[paths[key]] = entry
    return merged


def add_browser(report: dict[str, Any], browser: dict[str, Any]) -> dict[str, Any]:
    """Vitest's report, with what a browser ran counted as run.

    The browser's report comes from v8-to-istanbul, whose statements are
    lines; Vitest's are statements. So Vitest's stay the unit, and a
    statement Vitest never ran counts as run when the browser ran the line it
    starts on. A function counts as entered when the browser entered one
    starting on its line, or ran a line of its body after the first: a line
    inside a function runs only once it is entered, and v8-to-istanbul lists
    no anonymous function at all, so the export button's click handler read
    as never entered beside the 58 of its 67 lines that ran. A file the
    browser did not load keeps Vitest's figure.
    """
    by_path = {os.path.normcase(str(Path(path).resolve())): data for path, data in browser.items()}
    out: dict[str, Any] = {}
    for path, data in report.items():
        seen = by_path.get(os.path.normcase(str(Path(path).resolve())))
        if seen is None:
            out[path] = data
            continue
        lines = {
            seen["statementMap"][sid]["start"]["line"] for sid, count in seen["s"].items() if count
        }
        entered = {
            seen["fnMap"][fid]["loc"]["start"]["line"] for fid, count in seen["f"].items() if count
        }

        def ran_inside(function: dict[str, Any]) -> bool:
            first, last = function["loc"]["start"]["line"], function["loc"]["end"]["line"]
            if {first, function["decl"]["start"]["line"]} & entered:
                return True
            # The first line runs when the function is defined, so it says
            # nothing; a one-line function has no other.
            return any(first < line <= last for line in lines)

        s = {
            sid: count or (1 if data["statementMap"][sid]["start"]["line"] in lines else 0)
            for sid, count in data["s"].items()
        }
        f = {
            fid: count or (1 if ran_inside(data["fnMap"][fid]) else 0)
            for fid, count in data["f"].items()
        }
        out[path] = {**data, "s": s, "f": f}
    return out


def unloaded(report: dict[str, Any], sources: Path) -> list[str]:
    """Source files under `sources` that no report holds, by name.

    No figure is given for them: a file never loaded was never compiled for
    the measurement, and one holding only types has no line to run.
    """
    held = {os.path.normcase(str(Path(path).resolve())) for path in report}
    found = []
    for path in sorted(sources.resolve().rglob("*")):
        relative = path.relative_to(sources.resolve())
        if (
            path.suffix not in {".ts", ".js"}
            or path.name.endswith(".d.ts")
            or _generated(path.name)
            or {"test", "tests"} & set(relative.parts[:-1])
        ):
            continue
        if os.path.normcase(str(path)) not in held:
            found.append(relative.as_posix())
    return found


def _floor() -> float | None:
    """The `fail_under` that `coverage report` will hold, read as it reads it."""
    try:
        from coverage import Coverage
    except ImportError:
        return None
    value = Coverage().get_option("report:fail_under")
    return float(value) if isinstance(value, (int, float)) and value else None


def summarise(
    report: dict[str, Any],
    measured: str | None,
    floor: str | None,
    not_loaded: list[str] | None = None,
) -> str:
    totals = report["totals"]
    files = sorted(
        (_name(path), data)
        for path, data in report["files"].items()
        if data["summary"]["num_statements"]
    )
    out: list[str] = []
    out.append(
        f"## Coverage: {totals['percent_covered']:.2f}% "
        f"({totals['covered_lines']} of {totals['num_statements']} statements, "
        f"{len(files)} files)"
    )
    out.append("")
    if measured:
        out.append(f"Measured: {measured}.")
    if floor is not None:
        out.append(floor)
    out.append("")

    never = [(name, data) for name, data in files if data["summary"]["covered_lines"] == 0]
    out.append(f"### Files no test executed: {len(never)}")
    out.append("")
    if never:
        out.append("| File | Statements |")
        out.append("| --- | ---: |")
        out.extend(f"| `{name}` | {data['summary']['num_statements']} |" for name, data in never)
    else:
        out.append("None: every file with a statement in it had at least one executed.")
    out.append("")

    if not_loaded is not None:
        out.append(f"### Files no test loaded: {len(not_loaded)}")
        out.append("")
        if not_loaded:
            out.append(
                "Not in the figure above: never compiled for the measurement, they have "
                "no count, and a file of types alone has nothing to run."
            )
            out.append("")
            out.extend(f"- `{name}`" for name in not_loaded)
        else:
            out.append("None.")
        out.append("")

    low = sorted(
        (data["summary"]["percent_covered"], name, data)
        for name, data in files
        if data["summary"]["covered_lines"] and data["summary"]["percent_covered"] < LOW
    )
    out.append(f"### Modules under {LOW:g}%: {len(low)}")
    out.append("")
    if low:
        out.append("| Module | Executed | Statements | Covered |")
        out.append("| --- | ---: | ---: | ---: |")
        out.extend(
            f"| `{name}` | {data['summary']['covered_lines']} "
            f"| {data['summary']['num_statements']} | {percent:.1f}% |"
            for percent, name, data in low
        )
    else:
        out.append("None.")
    out.append("")

    functions = [
        (name, function, data["summary"]["num_statements"])
        for name, file_data in files
        # A file at 0% is already listed whole, above.
        if file_data["summary"]["covered_lines"]
        for function, data in file_data.get("functions", {}).items()
        if function
        and data["summary"]["covered_lines"] == 0
        and data["summary"]["num_statements"] >= MIN_FUNCTION_STATEMENTS
    ]
    out.append(
        f"<details><summary>Functions never entered, in files that did run: "
        f"{len(functions)} (of {MIN_FUNCTION_STATEMENTS} statements or more)</summary>"
    )
    out.append("")
    if functions:
        out.append("| File | Function | Statements |")
        out.append("| --- | --- | ---: |")
        out.extend(f"| `{name}` | `{function}` | {count} |" for name, function, count in functions)
    else:
        out.append("None.")
    out.append("")
    out.append("</details>")
    return "\n".join(out) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "report",
        type=Path,
        nargs="+",
        help="output of `coverage json`; with --istanbul, one or more coverage-final.json",
    )
    parser.add_argument("--measured", help="what was run, for the reader of the summary")
    parser.add_argument(
        "--istanbul",
        action="store_true",
        help="the report is Istanbul's coverage-final.json (Vitest's `json` reporter)",
    )
    parser.add_argument("--floor-note", help="where the floor is held, when it is not pyproject's")
    parser.add_argument(
        "--sources",
        type=Path,
        help="with --istanbul: keep the files under this folder, and name those no test loaded",
    )
    parser.add_argument(
        "--browser",
        type=Path,
        help="with --istanbul: what a browser ran (scripts/browser_coverage.mjs), added",
    )
    parser.add_argument(
        "--fail-under",
        type=float,
        help="exit non-zero, after the summary, when the total is under this percentage",
    )
    args = parser.parse_args()
    if not args.istanbul and (
        len(args.report) > 1 or args.sources is not None or args.browser is not None
    ):
        parser.error("several reports, --sources and --browser are read with --istanbul only")

    raw = [json.loads(path.read_text(encoding="utf-8")) for path in args.report]
    not_loaded = None
    if args.istanbul:
        one = raw[0]
        if len(raw) > 1 or args.sources is not None:
            one = merge_istanbul(raw, args.sources)
        if args.browser is not None:
            one = add_browser(one, json.loads(args.browser.read_text(encoding="utf-8")))
        if args.sources is not None:
            not_loaded = unloaded(one, args.sources)
        report = from_istanbul(one)
    else:
        report = raw[0]
    if not report.get("files") or not report["totals"]["num_statements"]:
        print("coverage_summary: the report measured no statements", file=sys.stderr)
        return 1
    floor = args.floor_note
    if floor is None:
        value = _floor()
        floor = None if value is None else f"Floor (`fail_under` in pyproject.toml): {value:g}%."
    sys.stdout.write(summarise(report, args.measured, floor, not_loaded))
    total = report["totals"]["percent_covered"]
    if args.fail_under is not None and total < args.fail_under:
        print(
            f"coverage_summary: {total:.2f}% is under the floor of {args.fail_under:g}%",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
