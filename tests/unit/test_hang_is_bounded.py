"""A hung test fails the job in minutes and says where it waited.

On main at 89d6d6f (2026-11-30) a test hung on windows 3.10 and the job ran
until GitHub cancelled it at six hours. The log was a row of dots: nothing
said which thread waited on what (ROADMAP.md, "A %%epochix cell test hung
once on Windows").
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"


def _suite_jobs() -> list[tuple[str, dict[str, Any]]]:
    """Every workflow job that runs the unit or integration tests."""
    out = []
    for path in sorted(WORKFLOWS.glob("*.yml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        for name, job in (data.get("jobs") or {}).items():
            runs = " ".join(str(s.get("run", "")) for s in job.get("steps", []))
            if "pytest" in runs and ("tests/unit" in runs or "tests/integration" in runs):
                out.append((f"{path.name}:{name}", job))
    return out


def test_every_job_that_runs_the_suite_has_a_time_limit() -> None:
    jobs = _suite_jobs()
    assert any(name == "ci.yml:test" for name, _ in jobs), "ci.yml's test job was not found"
    unbounded = [name for name, job in jobs if "timeout-minutes" not in job]
    assert unbounded == []


def test_a_test_still_running_after_five_minutes_prints_its_stacks(
    request: pytest.FixtureRequest,
) -> None:
    # What pytest itself read from pyproject.toml, not what the file says.
    assert request.config.inipath == ROOT / "pyproject.toml"
    assert request.config.getini("faulthandler_timeout") == 300.0
