"""Every job whose Python is measured hands it to the `coverage` job.

The coverage summary names the functions nothing executed. Two kept appearing
there although a job ran them every time: the HTML export's inlining of the
dashboard bundle runs only in `packaged-assets`, where the wheel's bundle is in
place, and that job was not measured. A job measured and not combined is the
same gap: it shows up only as a lower number. So each measured job must write
its own data file, upload it, and be waited for, downloaded, checked by name
and combined.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

CI_YML = Path(__file__).parents[2] / ".github" / "workflows" / "ci.yml"
CI: dict[str, Any] = yaml.safe_load(CI_YML.read_text(encoding="utf-8"))
JOBS: dict[str, Any] = CI["jobs"]
COVERAGE = JOBS["coverage"]

# The job, and the data file (or, for a matrix, the files) it hands over.
MEASURED = {
    "integrations": ["coverage-integrations-latest", "coverage-integrations-floor"],
    "packaged-assets": ["coverage-packaged-assets"],
}


def _steps(job: dict[str, Any]) -> list[dict[str, Any]]:
    # A job that calls a reusable workflow (`uses:`) has no steps of its own.
    return list(job.get("steps", []))


def _runs(job: dict[str, Any]) -> str:
    return "\n".join(str(s.get("run", "")) for s in _steps(job))


@pytest.mark.parametrize("name", sorted(MEASURED))
def test_a_measured_job_writes_and_uploads_its_data(name: str) -> None:
    job = JOBS[name]
    measured = [s for s in _steps(job) if "--cov" in str(s.get("run", ""))]
    assert measured, f"{name} runs no pytest under --cov"
    for step in measured:
        assert "--cov-fail-under=0" in step["run"], "a part has no floor of its own"
        assert str(step.get("env", {}).get("COVERAGE_FILE", "")).startswith("coverage-")
    uploads = [
        s for s in _steps(job) if str(s.get("uses", "")).startswith("actions/upload-artifact")
    ]
    assert any(str(u["with"]["name"]).startswith("coverage-") for u in uploads), name


@pytest.mark.parametrize("name", sorted(MEASURED))
def test_the_coverage_job_waits_for_it_and_combines_its_data(name: str) -> None:
    needs = COVERAGE["needs"]
    assert name in ([needs] if isinstance(needs, str) else needs)
    combined = _runs(COVERAGE)
    for data in MEASURED[name]:
        assert f"test -s coverage-integrations/{data}" in combined, data
    assert "coverage combine --append coverage-integrations/*" in combined


def test_every_job_under_cov_is_one_the_coverage_job_reads() -> None:
    """A newly measured job must be added above, and so to the coverage job."""
    measured = {name for name, job in JOBS.items() if name != "coverage" and "--cov" in _runs(job)}
    assert measured == set(MEASURED)
