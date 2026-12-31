"""macOS is tested off the PR path, and a red macOS run is seen.

Every PR ran the tests on macOS at four Pythons and the dashboard in WebKit on
a Mac. Those runners queue: on 2026-11-19 four PRs' macOS jobs waited 15-18
minutes for one and were cancelled without running a step. No user runs on a
Mac yet, so ci.yml no longer waits on one; macos.yml runs the same tests and
render on macOS after a change lands, weekly, on demand, and on a PR that asks.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"


def _load(name: str) -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))
    # YAML 1.1 reads the key `on` as True.
    if True in data:
        data["on"] = data.pop(True)  # type: ignore[call-overload]
    return data


CI = _load("ci.yml")
MAC = _load("macos.yml")
BROWSER = _load("browser.yml")
WAITED = _load("waited.yml")
RETRY = _load("mac-retry.yml")


def _pytest_runs(job: dict[str, Any]) -> list[str]:
    return [s["run"] for s in job["steps"] if "pytest" in s.get("run", "")]


def test_no_pr_job_waits_on_a_mac() -> None:
    assert CI["jobs"]["test"]["strategy"]["matrix"]["os"] == ["ubuntu-latest", "windows-latest"]
    assert CI["jobs"]["browser"] == {
        "uses": "./.github/workflows/browser.yml",
        "with": {"os": "ubuntu-latest", "measure": True},
    }
    for name, job in CI["jobs"].items():
        assert "macos" not in str(job.get("runs-on", "")), name
        assert "macos" not in str(job.get("strategy", "")), name


def test_macos_runs_after_landing_weekly_on_demand_and_when_a_pr_asks() -> None:
    on = MAC["on"]
    assert on["push"]["branches"] == ["main"]
    assert on["schedule"]
    assert "workflow_dispatch" in on
    assert "labeled" in on["pull_request"]["types"]


def test_it_runs_what_ci_runs_at_the_oldest_and_newest_python() -> None:
    ci_test, mac_test = CI["jobs"]["test"], MAC["jobs"]["test"]
    assert _pytest_runs(mac_test) == _pytest_runs(ci_test)
    assert _pytest_runs(ci_test), "ci.yml's test job runs no pytest: this checks nothing"
    assert mac_test["steps"][-1].get("env") == ci_test["steps"][-1].get("env")
    pythons = ci_test["strategy"]["matrix"]["python"]
    assert mac_test["strategy"]["matrix"]["python"] == [pythons[0], pythons[-1]]
    assert mac_test["runs-on"] == "macos-latest"


def test_both_workflows_render_with_the_one_browser_job() -> None:
    assert MAC["jobs"]["browser"]["uses"] == "./.github/workflows/browser.yml"
    assert MAC["jobs"]["browser"]["with"] == {"os": "macos-latest"}
    assert "workflow_call" in BROWSER["on"]
    (render,) = BROWSER["jobs"].values()
    assert render["runs-on"] == "${{ inputs.os }}"
    assert "strategy" not in render
    # Still demands that every engine ran, on whichever OS calls it.
    assert render["env"]["EPOCHIX_REQUIRE_ALL_BROWSERS"] == "1"
    assert any(
        'ran != {"chromium", "firefox", "webkit"}' in s.get("run", "") for s in render["steps"]
    )


def _step(job: dict[str, Any], name: str) -> dict[str, Any]:
    (found,) = [s for s in job["steps"] if s.get("name") == name]
    return found


def test_it_runs_the_extension_host_tests_as_ci_does() -> None:
    ci_job, mac_job = CI["jobs"]["test-vscode"], MAC["jobs"]["vscode"]
    assert mac_job["runs-on"] == "macos-latest"
    # Same checkout, Python environment, Node and install as ci.yml. The
    # sidecar tests start the repository's own epochix from .venv and fail
    # without it, so the uv steps and their Python are part of what matches.
    install = ["actions/checkout", "astral-sh/setup-uv", "uv sync --frozen", "actions/setup-node"]
    head = ci_job["steps"][: len(install) + 1]
    for step, expected in zip(head, install, strict=False):
        assert expected in step.get("uses", step.get("run", "")), (step, expected)
    assert head[-1].get("run") == "cd epochix-vscode && npm ci"
    assert mac_job["steps"][: len(head)] == head
    assert mac_job["env"] == ci_job["env"] == {"UV_PYTHON": "3.12"}
    # The webview the release ships, built the same way.
    build = "Build the webview bundle exactly as the release does"
    assert _step(mac_job, build) == _step(ci_job, build)
    # The same suite; only Linux needs a virtual display for it, and only
    # Linux measures it (`npm run coverage` is `npm test` under coverage).
    run = "Run extension host integration tests"
    ci_run, mac_run = _step(ci_job, run), _step(mac_job, run)
    assert ci_run["run"] == "xvfb-run -a npm run coverage"
    assert mac_run == {**ci_run, "run": "npm test"}
    package = json.loads((ROOT / "epochix-vscode" / "package.json").read_text("utf-8"))
    assert package["scripts"]["coverage"] == "npm run pretest && node scripts/coverage.mjs"
    coverage = (ROOT / "epochix-vscode" / "scripts" / "coverage.mjs").read_text("utf-8")
    assert '"./out/test/runTest.js"' in coverage


def test_every_mac_job_waits_for_the_decision() -> None:
    for name in ("test", "browser", "vscode"):
        job = MAC["jobs"][name]
        assert job["needs"] == "decide", name
        assert job["if"] == "needs.decide.outputs.run == 'true'", name


def test_a_red_mac_run_is_reported() -> None:
    report = MAC["jobs"]["report"]
    # A summary that could not be written is not a broken test.
    assert set(report["needs"]) == set(MAC["jobs"]) - {"report", "waited"}
    assert "failure()" in report["if"]
    assert "github.event_name != 'pull_request'" in report["if"]
    assert report["permissions"] == {"issues": "write"}


# ── the decision, executed ────────────────────────────────────────────────────


def _bash() -> str | None:
    found = shutil.which("bash")
    # Windows' System32 bash is WSL, which may have no distribution at all.
    if found is None or "system32" in found.lower():
        git_bash = (
            Path(os.environ.get("PROGRAMFILES", r"C:\Program Files")) / "Git" / "bin" / "bash.exe"
        )
        return str(git_bash) if git_bash.is_file() else None
    return found


def _decide(tmp_path: Path, *, event: str, labelled: bool = False, files: str = "") -> str:
    bash = _bash()
    if bash is None:
        pytest.skip("no bash to run the step with")
    (step,) = MAC["jobs"]["decide"]["steps"]
    script = tmp_path / "decide.sh"
    script.write_text(step["run"], encoding="utf-8", newline="\n")
    fake = tmp_path / "bin"
    fake.mkdir()
    # `gh pr view N --json files --jq ...` answers the PR's changed files.
    (fake / "gh").write_text(
        '#!/bin/sh\nprintf "%s" "$FAKE_FILES"\n', encoding="utf-8", newline="\n"
    )
    (fake / "gh").chmod(0o755)
    output = tmp_path / "output"
    output.write_text("", encoding="utf-8")
    env = {
        **os.environ,
        "PATH": f"{fake}{os.pathsep}{os.environ['PATH']}",
        "EVENT": event,
        "PR": "7",
        "LABELLED": "true" if labelled else "false",
        "FAKE_FILES": files,
        "GITHUB_OUTPUT": str(output),
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
    }
    done = subprocess.run(  # noqa: S603
        [bash, str(script)], env=env, capture_output=True, text=True, timeout=60, check=False
    )
    assert done.returncode == 0, done.stderr
    return output.read_text(encoding="utf-8").strip()


@pytest.mark.parametrize("event", ["push", "schedule", "workflow_dispatch"])
def test_anything_but_a_pr_runs(tmp_path: Path, event: str) -> None:
    assert _decide(tmp_path, event=event) == "run=true"


def test_a_pr_runs_when_labelled_macos(tmp_path: Path) -> None:
    assert _decide(tmp_path, event="pull_request", labelled=True, files="src/a.py") == "run=true"


@pytest.mark.parametrize(
    "changed", [f".github/workflows/{name}.yml" for name in ("macos", "browser", "waited")]
)
def test_a_pr_that_changes_the_mac_jobs_runs_them(tmp_path: Path, changed: str) -> None:
    files = f"src/epochix/cli.py\n{changed}\n"
    assert _decide(tmp_path, event="pull_request", files=files) == "run=true"


def test_any_other_pr_waits_for_main(tmp_path: Path) -> None:
    files = "src/epochix/cli.py\n.github/workflows/ci.yml\n"
    assert _decide(tmp_path, event="pull_request", files=files) == "run=false"


# ── the jobs that never got a machine ─────────────────────────────────────────


def test_a_red_run_names_the_jobs_that_never_got_a_mac() -> None:
    """Two runs on 2026-12-16 were red with no test failed, and nothing said so."""
    waited = MAC["jobs"]["waited"]
    assert waited["uses"] == "./.github/workflows/waited.yml"
    # After every macOS job, however it ended; and not on a PR that ran none.
    assert set(waited["needs"]) == {"decide", "test", "browser", "vscode"}
    assert waited["if"] == "always() && needs.decide.outputs.run == 'true'"
    assert waited["permissions"] == {"actions": "read"}
    assert "workflow_call" in WAITED["on"]


@pytest.mark.parametrize(
    "waited",
    ["", "test (macos-latest, 3.11)\nbrowser / browser (macos-latest)"],
    ids=["none", "two"],
)
def test_the_summary_names_what_never_ran(tmp_path: Path, waited: str) -> None:
    bash = _bash()
    if bash is None:
        pytest.skip("no bash to run the step with")
    (job,) = WAITED["jobs"].values()
    (step,) = job["steps"]
    script = tmp_path / "waited.sh"
    script.write_text(step["run"], encoding="utf-8", newline="\n")
    fake = tmp_path / "bin"
    fake.mkdir()
    # `gh api ... --jq ...` answers the names of the jobs that never started.
    (fake / "gh").write_text(
        '#!/bin/sh\nprintf "%s" "$FAKE_JOBS"\n', encoding="utf-8", newline="\n"
    )
    (fake / "gh").chmod(0o755)
    summary = tmp_path / "summary"
    env = {
        **os.environ,
        "PATH": f"{fake}{os.pathsep}{os.environ['PATH']}",
        "JOBS": "unused",
        "FAKE_JOBS": waited,
        "GITHUB_STEP_SUMMARY": str(summary),
    }
    done = subprocess.run(  # noqa: S603
        [bash, "-e", str(script)], env=env, capture_output=True, text=True, timeout=60, check=False
    )
    assert done.returncode == 0, done.stderr
    told = summary.read_text(encoding="utf-8")
    if not waited:
        assert told.strip() == "Every job got a machine."
        assert done.stdout == ""
        return
    assert "never got a machine" in told
    assert done.stdout.startswith("::warning::")
    for name in waited.splitlines():
        assert f"- {name}\n" in told
        assert name in done.stdout


# ── running them again ────────────────────────────────────────────────────────


def test_both_mac_workflows_are_retried_and_a_pr_is_not() -> None:
    names = {_load(f"{name}.yml")["name"] for name in ("macos", "newest-deps-macos")}
    assert set(RETRY["on"]["workflow_run"]["workflows"]) == names
    assert RETRY["on"]["workflow_run"]["types"] == ["completed"]
    (job,) = RETRY["jobs"].values()
    # A run cancelled by hand concludes `cancelled`; one that lacked a Mac, `failure`.
    assert "workflow_run.conclusion == 'failure'" in job["if"]
    assert "workflow_run.event != 'pull_request'" in job["if"]
    assert "workflow_run.run_attempt < 3" in job["if"]
    assert RETRY["permissions"] == {"actions": "write"}
    # It holds a token that can start runs, so it runs nothing from a checkout.
    assert not any("uses" in step for step in job["steps"])


NEVER = {"name": "vscode (macos-latest)", "conclusion": "cancelled", "steps": []}
PASSED = {"name": "test (macos-latest, 3.11)", "conclusion": "success", "steps": [{}]}
SKIPPED = {"name": "report", "conclusion": "skipped", "steps": []}
FAILED = {"name": "test (macos-latest, 3.13)", "conclusion": "failure", "steps": [{}]}
TIMED_OUT = {"name": "browser / browser", "conclusion": "cancelled", "steps": [{}]}


def _retry(
    tmp_path: Path, jobs: list[dict[str, Any]], *, event: str = "push", tip: str = "abc"
) -> tuple[str, str]:
    """Run the step on *jobs*; what `gh run rerun` was asked, and the summary."""
    bash, jq = _bash(), shutil.which("jq")
    if bash is None or jq is None:
        # The step's own filter is what decides, so CI may not skip it.
        assert "CI" not in os.environ or os.name == "nt", "no bash or jq to run the step with"
        pytest.skip("no bash or jq to run the step with")
    (job,) = RETRY["jobs"].values()
    (step,) = job["steps"]
    script = tmp_path / "retry.sh"
    script.write_text(step["run"], encoding="utf-8", newline="\n")
    (tmp_path / "jobs.json").write_text(json.dumps({"jobs": jobs}), encoding="utf-8")
    fake = tmp_path / "bin"
    fake.mkdir()
    # GitHub's answers, through the step's own --jq filters.
    (fake / "gh").write_text(
        "#!/bin/sh\n"
        'case "$1 $2" in\n'
        '  "run rerun") echo "$*" >> asked ;;\n'
        '  *"/attempts/1/jobs"*) jq -r "$4" jobs.json ;;\n'
        '  *"/commits/main") echo "$TIP" ;;\n'
        '  *) echo "unexpected: $*" >&2; exit 1 ;;\n'
        "esac\n",
        encoding="utf-8",
        newline="\n",
    )
    (fake / "gh").chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{fake}{os.pathsep}{os.environ['PATH']}",
        "GH_REPO": "o/r",
        "RUN": "7",
        "ATTEMPT": "1",
        "EVENT": event,
        "SHA": "abc",
        "TIP": tip,
        "GITHUB_STEP_SUMMARY": "summary",
    }
    done = subprocess.run(  # noqa: S603
        [bash, "-e", str(script)],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    asked = tmp_path / "asked"
    return (
        asked.read_text(encoding="utf-8").strip() if asked.exists() else "",
        (tmp_path / "summary").read_text(encoding="utf-8"),
    )


@pytest.mark.parametrize("event", ["push", "schedule"])
def test_a_job_that_never_got_a_mac_is_run_again(tmp_path: Path, event: str) -> None:
    asked, told = _retry(tmp_path, [PASSED, NEVER, SKIPPED], event=event)
    assert asked == "run rerun 7 --failed"
    assert "attempt 2 of 3" in told
    assert "- vscode (macos-latest)\n" in told
    assert "3.11" not in told


@pytest.mark.parametrize("broke", [FAILED, TIMED_OUT], ids=["failed", "timed out"])
def test_a_run_in_which_a_test_failed_is_left_alone(tmp_path: Path, broke: dict[str, Any]) -> None:
    asked, told = _retry(tmp_path, [NEVER, broke])
    assert asked == ""
    assert "a job started and did not pass" in told


def test_a_push_main_has_moved_past_is_left_alone(tmp_path: Path) -> None:
    asked, told = _retry(tmp_path, [NEVER], tip="def")
    assert asked == ""
    assert "main has moved on" in told


def test_a_weekly_run_is_retried_wherever_main_is(tmp_path: Path) -> None:
    asked, _ = _retry(tmp_path, [NEVER], event="schedule", tip="def")
    assert asked == "run rerun 7 --failed"


def test_a_run_with_nothing_left_over_is_left_alone(tmp_path: Path) -> None:
    asked, told = _retry(tmp_path, [PASSED, SKIPPED])
    assert asked == ""
    assert "No job was left unfinished" in told
