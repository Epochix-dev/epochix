"""Every workflow uses one Node, and CI refuses a package that does not support it.

`@vscode/test-electron` 4 declares Node 24.5 or newer. Its PR passed every check
on Node 22 (2026-12-26), because npm only warns about a package's `engines`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

WORKFLOWS = Path(__file__).parents[2] / ".github" / "workflows"


def _load(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data


def _nodes() -> dict[str, str]:
    """The Node each setup-node step asks for, by workflow and job."""
    found: dict[str, str] = {}
    for path in sorted(WORKFLOWS.glob("*.yml")):
        workflow = _load(path)
        for name, job in workflow["jobs"].items():
            for index, step in enumerate(job.get("steps", [])):
                if "actions/setup-node" not in step.get("uses", ""):
                    continue
                version = str(step["with"]["node-version"])
                if version == "${{ env.NODE_VERSION }}":
                    version = str(workflow["env"]["NODE_VERSION"])
                found[f"{path.name}:{name}:{index}"] = version
    return found


def test_every_workflow_uses_the_same_node() -> None:
    nodes = _nodes()
    # The jobs that test and the jobs that publish, or this compares nothing.
    for workflow in ("ci.yml", "release.yml", "vscode-release.yml", "macos.yml"):
        assert any(key.startswith(f"{workflow}:") for key in nodes), workflow
    assert set(nodes.values()) == {"24"}, nodes


def test_ci_refuses_a_package_that_does_not_support_that_node() -> None:
    assert _load(WORKFLOWS / "ci.yml")["env"]["npm_config_engine_strict"] == "true"
