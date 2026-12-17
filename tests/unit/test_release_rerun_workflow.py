"""A release can be run again for a version that is already published.

v0.7.45's tag was moved after the release had gone out, which started both
release workflows again. The Marketplace step skips a version it already has
(`vsce publish --skip-duplicate`) and PyPI's second attempt skips existing
files, but Open VSX's step had no such flag: a re-run could only have failed
on "already published". Every publish step now tolerates its version being
there, so re-running a release passes or fails on what is actually wrong.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
EXTENSION = ROOT / "epochix-vscode"


def _steps(workflow: str) -> list[dict[str, Any]]:
    data: dict[str, Any] = yaml.safe_load((WORKFLOWS / workflow).read_text(encoding="utf-8"))
    return [step for job in data["jobs"].values() for step in job.get("steps", [])]


#: How each tool's publish command is spelt in vscode-release.yml.
_INVOCATIONS = {"vsce": "--no-install vsce publish", "ovsx": "$OVSX publish"}


def _publish_lines(tool: str) -> list[str]:
    return [
        line.strip()
        for step in _steps("vscode-release.yml")
        for line in step.get("run", "").splitlines()
        if _INVOCATIONS[tool] in line
    ]


@pytest.mark.parametrize("tool", ["vsce", "ovsx"])
def test_every_extension_publish_skips_a_published_version(tool: str) -> None:
    lines = _publish_lines(tool)
    assert lines, f"no {tool} publish line found in vscode-release.yml"
    for line in lines:
        assert "--skip-duplicate" in line, line


def test_pypi_retry_skips_existing_files() -> None:
    publishes = [
        step
        for step in _steps("release.yml")
        if "pypa/gh-action-pypi-publish" in step.get("uses", "")
    ]
    assert len(publishes) == 2, publishes
    assert publishes[-1].get("with", {}).get("skip-existing") is True


def test_the_locked_ovsx_knows_the_flag() -> None:
    """The flag is read by the ovsx the release installs, not a newer one."""
    cli = EXTENSION / "node_modules" / "ovsx" / "bin" / "ovsx"
    if not cli.exists():
        pytest.skip("the extension's packages are not installed (npm ci)")
    out = subprocess.run(  # nosec B603
        ["node", str(cli), "publish", "--help"],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    ).stdout
    assert "--skip-duplicate" in out
