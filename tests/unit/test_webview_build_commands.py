"""The commands the VS Code panel shows for a missing bundle are the ones CI runs.

The page said `cd frontend && npm run build:webview`: PowerShell 5.1 rejects
`&&`, and a fresh checkout had no frontend packages to build with. It now
lists `BUILD_WEBVIEW_COMMANDS` (epochix-vscode/src/webview/webview.html.ts),
and the extension jobs build the bundle by running exactly those, so a
command that stopped working would fail CI before it reached a reader.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
STEP = "Build the webview bundle exactly as the release does"


def _commands() -> list[str]:
    source = (ROOT / "epochix-vscode" / "src" / "webview" / "webview.html.ts").read_text(
        encoding="utf-8"
    )
    block = re.search(r"BUILD_WEBVIEW_COMMANDS = \[(.*?)\] as const", source, re.S)
    assert block, "BUILD_WEBVIEW_COMMANDS not found"
    return re.findall(r'"([^"]+)"', block.group(1))


def _run_lines(workflow: str, job: str) -> list[str]:
    data = yaml.safe_load((ROOT / ".github" / "workflows" / workflow).read_text("utf-8"))
    step = next(s for s in data["jobs"][job]["steps"] if s.get("name") == STEP)
    return [
        line.strip()
        for line in step["run"].splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def test_the_extension_jobs_build_with_the_commands_the_panel_shows() -> None:
    commands = _commands()
    assert commands == ["npm --prefix frontend ci", "npm --prefix frontend run build:webview"]
    for workflow, job in (("ci.yml", "test-vscode"), ("macos.yml", "vscode")):
        lines = _run_lines(workflow, job)
        assert lines[: len(commands)] == commands, (workflow, lines)
    assert not any("&&" in command for command in commands)
