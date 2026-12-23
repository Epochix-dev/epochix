"""`epochix run --json` answers a script, whatever else is running.

Five `run --json` commands started together printed one document between them:
each started a web server nobody had asked for, and four stopped on "Port 7860
is already in use". An open dashboard did the same to a single one. And the
document that did come back held a grade and a sentence, so a caller could not
tell a diverged or crashed run from a good one without reading English.

These drive the real CLI and hold what it prints to `corpus_truth.json`.
"""

from __future__ import annotations

import http.server
import json
import os
import socket
import subprocess
import sys
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
TRUTH = json.loads((ROOT / "tests/fixtures/corpus_truth.json").read_text(encoding="utf-8"))
KERAS = "keras_50ep.log"
CRASHED = "detectron2_gpu_real.log"


@pytest.fixture
def taken() -> Iterator[int]:
    """A port something else is listening on, as an open dashboard would be."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as held:
        held.bind(("127.0.0.1", 0))
        held.listen()
        yield int(held.getsockname()[1])


def _epochix(
    tmp_path: Path, *args: str, stdin: str | None = None, db: str = "runs.db", **env: str
) -> subprocess.CompletedProcess[str]:
    clean = {k: v for k, v in os.environ.items() if k not in {"EPOCHIX_HOST", "EPOCHIX_PORT"}}
    return subprocess.run(  # noqa: S603 — this package's own CLI
        [sys.executable, "-m", "epochix", *args],
        input=stdin,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        cwd=tmp_path,
        env={
            **clean,
            "EPOCHIX_DB": str(tmp_path / db),
            "EPOCHIX_GRADE_CONFIG": "off",
            "PYTHONIOENCODING": "utf-8",
            "PYTHONPATH": str(ROOT / "src"),
            **env,
        },
        check=False,
    )


def _log(name: str) -> str:
    return str(ROOT / TRUTH[name]["path"])


def test_a_log_is_read_while_a_dashboard_holds_the_port(tmp_path: Path, taken: int) -> None:
    out = tmp_path / "report.md"
    for args in (["--json"], ["--headless", "--export", "md", "-o", str(out)]):
        done = _epochix(tmp_path, "run", _log(KERAS), *args, EPOCHIX_PORT=str(taken))
        assert done.returncode == 0, (args, done.stderr)
    assert f"**{TRUTH[KERAS]['final_grade']}**" in out.read_text(encoding="utf-8")


def test_runs_read_at_once_into_one_store_are_all_answered(tmp_path: Path) -> None:
    """A sweep: one store, one default port, several logs together."""
    names = [KERAS, CRASHED, "pytorch_lightning.log", "accelerate_real.log"]
    with ThreadPoolExecutor(len(names)) as pool:
        runs = list(pool.map(lambda n: _epochix(tmp_path, "run", _log(n), "--json"), names))
    for name, done in zip(names, runs, strict=True):
        assert done.returncode == 0, (name, done.stderr)
        assert json.loads(done.stdout)["final_grade"] == TRUTH[name]["final_grade"], name


def test_a_piped_run_whose_port_is_taken_is_still_read(tmp_path: Path, taken: int) -> None:
    """Stopping would close the pipe on the training that is writing to it."""
    text = Path(_log(KERAS)).read_text(encoding="utf-8")
    done = _epochix(tmp_path, "--json", stdin=text, EPOCHIX_PORT=str(taken))
    assert done.returncode == 0, done.stderr
    assert "without a live dashboard" in done.stderr
    assert json.loads(done.stdout)["latest"]["value"] == TRUTH[KERAS]["last_value"]


def test_a_live_run_that_wants_its_dashboard_is_still_told_the_port_is_taken(
    tmp_path: Path, taken: int
) -> None:
    done = _epochix(
        tmp_path, "--live", "--headless", stdin="Epoch 1/2 loss=1.0\n", EPOCHIX_PORT=str(taken)
    )
    assert done.returncode == 1
    assert "already in use" in done.stderr


def test_the_document_says_what_the_run_came_to(tmp_path: Path) -> None:
    log = tmp_path / "past_best.log"
    losses = [1.1, 0.9, 0.7, 0.5, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    log.write_text(
        "".join(
            f"Epoch {e}/10 - train_loss: {1 / e:.4f} - val_loss: {loss:.4f}\n"
            for e, loss in enumerate(losses, 1)
        ),
        encoding="utf-8",
    )
    told = json.loads(_epochix(tmp_path, "run", str(log), "--json").stdout)
    assert told["primary_metric"] == "val_loss"
    assert told["lower_is_better"] is True
    assert told["latest"] == {"value": 0.9, "epoch": 10.0}
    assert told["best"] == {"value": 0.4, "epoch": 5.0}
    assert told["grade_basis"] == "improvement"
    assert told["metrics"] == {"train_loss": 0.1, "val_loss": 0.9}
    assert [w["kind"] for w in told["warnings"]] == ["overfit"]
    assert told["diverged"] is False
    assert told["stopped_on_error"] is None


@pytest.mark.parametrize("locale", ["en", "fa", "fr"])
def test_a_run_that_diverged_and_died_says_both(tmp_path: Path, locale: str) -> None:
    done = _epochix(tmp_path, "run", _log(CRASHED), "--json", "--locale", locale)
    told = json.loads(done.stdout)
    assert told["diverged"] is True
    assert told["stopped_on_error"] == "FloatingPointError"
    assert told["counter"] == TRUTH[CRASHED]["counter"]


def test_a_log_with_no_metric_answers_null_not_zero(tmp_path: Path) -> None:
    log = tmp_path / "junk.log"
    log.write_text("hello world\nnothing to see\n", encoding="utf-8")
    told = json.loads(_epochix(tmp_path, "run", str(log), "--json").stdout)
    for field in ("final_grade", "grade_basis", "phase", "latest", "best", "stopped_on_error"):
        assert told[field] is None, field
    assert told["metrics"] == {}
    assert told["warnings"] == []


@pytest.fixture
def model() -> Iterator[tuple[str, list[bytes]]]:
    """A local stand-in for Ollama that keeps what it is sent."""
    asked: list[bytes] = []

    class Ollama(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802 — the name http.server calls
            asked.append(self.rfile.read(int(self.headers["Content-Length"])))
            body = json.dumps({"response": "[]"}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_: Any) -> None:  # noqa: ANN401
            """Quiet."""

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Ollama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", asked
    server.shutdown()
    server.server_close()


def test_no_llm_sends_nothing(tmp_path: Path, model: tuple[str, list[bytes]]) -> None:
    """The flag was read by nothing: the lines went to the model all the same."""
    url, asked = model
    log = tmp_path / "prose.log"
    log.write_text("the model did rather well today\nand better tomorrow\n", encoding="utf-8")
    env = {"EPOCHIX_LLM_ENABLED": "true", "EPOCHIX_OLLAMA_URL": url}

    done = _epochix(tmp_path, "run", str(log), "--json", "--no-llm", **env)
    assert done.returncode == 0, done.stderr
    assert asked == []

    # Without the flag the same log is sent, or the check above proves nothing.
    done = _epochix(tmp_path, "run", str(log), "--json", **env)
    assert done.returncode == 0, done.stderr
    assert len(asked) == 1
    assert b"rather well" in asked[0]
