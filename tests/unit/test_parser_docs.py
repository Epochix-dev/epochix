"""docs/parsers.md has a section for every parser, and its recorded samples are real.

Gradient boosting and scikit-learn's searches were read for many releases
with no word in the parser docs: nothing tied the page to the registry, so
nothing noticed. Each section now names its parser on a ``**Parser:**`` line,
and a parser in the registry without one fails here.

A section whose ``**Recorded:**`` line names logs under ``tests/fixtures/logs``
quotes them: every line of its samples must be in one of those logs, so a
sample cannot be typed in the shape a parser expects and passed off as a
library's output. Tabs are shown as spaces on the page, so runs of whitespace
are compared as one space, and colour codes are left out of the page, so they
are left out of the log (MLX-LM colours its table even in a file).
"""

from __future__ import annotations

import re
from pathlib import Path

from epochix.parsers.registry import get_registry

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "parsers.md"

_PARSER_LINE = re.compile(r"^\*\*Parser:\*\* `([a-z0-9_]{1,40})`$", re.MULTILINE)
_HEADING = re.compile(r"^#{2,3} .{1,120}$", re.MULTILINE)
_FENCE = re.compile(r"^```[a-z]{0,12}\n(.*?)^```$", re.MULTILINE | re.DOTALL)
_RECORDED = re.compile(r"^\*\*Recorded:\*\*(.*?)(?:\n\n|\Z)", re.MULTILINE | re.DOTALL)
_COLOUR = re.compile(r"\x1b\[[0-9;]{0,20}m")
_FIXTURE = re.compile(r"`(tests/fixtures/logs/[\w.\-]{1,80})`")


def _doc() -> str:
    return DOC.read_text(encoding="utf-8").replace("\r\n", "\n")


def _flat(text: str) -> str:
    return " ".join(text.split())


def _sections() -> list[tuple[str, str]]:
    doc = _doc()
    starts = [m.start() for m in _HEADING.finditer(doc)]
    return [
        (doc[a:b].split("\n", 1)[0], doc[a:b])
        for a, b in zip(starts, [*starts[1:], len(doc)], strict=True)
    ]


def test_every_registered_parser_has_a_section() -> None:
    documented = _PARSER_LINE.findall(_doc())
    registered = {p.name for p in get_registry()}
    assert registered, "the registry is empty"
    assert sorted(registered - set(documented)) == [], "parsers with no section in parsers.md"
    assert sorted(set(documented) - registered) == [], "sections naming no registered parser"
    assert len(documented) == len(set(documented)), "a parser with two sections"


def test_each_section_names_its_parser_once() -> None:
    for heading, body in _sections():
        assert len(_PARSER_LINE.findall(body)) <= 1, heading


def test_recorded_samples_are_in_their_recordings() -> None:
    checked = 0
    for heading, body in _sections():
        recorded = _RECORDED.search(body)
        if recorded is None:
            continue
        logs = _FIXTURE.findall(recorded.group(1))
        if not logs:
            continue
        texts = []
        for rel in logs:
            path = ROOT / rel
            assert path.is_file(), f"{heading}: {rel} does not exist"
            text = _COLOUR.sub("", path.read_text(encoding="utf-8"))
            texts.append([_flat(line) for line in text.splitlines()])
        samples = [
            line for block in _FENCE.findall(body) for line in block.splitlines() if line.strip()
        ]
        assert samples, f"{heading} names its recordings but quotes none"
        for line in samples:
            assert any(_flat(line) in lines for lines in texts), (
                f"{heading}: not a line of {', '.join(logs)}: {line!r}"
            )
            checked += 1
    # The boosting section quotes three logs, the scikit-learn one three, timm one.
    assert checked >= 10, f"only {checked} sample lines were checked"
