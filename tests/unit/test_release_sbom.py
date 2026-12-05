"""A release carries one SBOM, the one the release workflow checked.

`anchore/sbom-action` uploads its own copy to the tag's GitHub Release when
that release already exists, which it does whenever vscode-release.yml has
attached the .vsix first. Which workflow got there first decided whether a
release carried one SBOM or two: 0.7.40 and 0.7.44 had two, 0.7.41-0.7.43 one.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

WORKFLOWS = Path(__file__).parents[2] / ".github" / "workflows"
SBOM_ACTION = "anchore/sbom-action@"
RELEASE_ACTION = "softprops/action-gh-release@"


def _steps() -> list[tuple[str, dict[str, Any]]]:
    found = []
    for path in sorted(WORKFLOWS.glob("*.yml")):
        jobs = yaml.safe_load(path.read_text(encoding="utf-8")).get("jobs", {})
        for job in jobs.values():
            found += [(path.name, step) for step in job.get("steps", [])]
    return found


def test_the_sbom_action_attaches_nothing_to_a_release() -> None:
    generating = [(name, step) for name, step in _steps() if SBOM_ACTION in step.get("uses", "")]
    assert generating, "no workflow runs anchore/sbom-action: this test checks nothing"
    for name, step in generating:
        assert step.get("with", {}).get("upload-release-assets") is False, name


def test_the_release_workflow_attaches_the_sbom_it_checked() -> None:
    attached = [
        step["with"]["files"]
        for name, step in _steps()
        if RELEASE_ACTION in step.get("uses", "")
        and "sbom" in str(step.get("with", {}).get("files"))
    ]
    assert attached == ["sbom.cyclonedx.json"]
    release = (WORKFLOWS / "release.yml").read_text(encoding="utf-8")
    assert 'open("sbom.cyclonedx.json"' in release, "the component check reads another file"
