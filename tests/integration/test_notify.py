"""`epochix run --notify <url>`, posting to a real web server on this machine.

What each service reads is checked against its own documentation: Slack takes
`{"text": …}`, Discord `{"content": …}` and an `allowed_mentions` that stops a
run's name from paging a server, ntfy a plain body with its title in a header
(RFC 2047 when it is not ASCII).
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import threading
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import replace
from datetime import UTC, datetime
from email.header import decode_header, make_header
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

import epochix.pipeline as pipeline
from epochix.i18n import SUPPORTED_LOCALES
from epochix.ingester import BaseIngester
from epochix.models import RawLogLine
from epochix.notify import Note, Notifier, build_request, check_url, send
from epochix.store.sqlite_store import RunStore

ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / "tests" / "fixtures" / "logs"
SECRET = "T0PSECRET"
NOTE = Note(event="ended", title="r has ended", message="Said.", run="r", grade="A")


class _Inbox:
    """A web server that keeps what is posted to it and answers *status*."""

    def __init__(self) -> None:
        self.status = 200
        self.got: list[tuple[str, dict[str, str], bytes]] = []
        inbox = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                body = self.rfile.read(int(self.headers["Content-Length"]))
                inbox.got.append((self.path, dict(self.headers), body))
                self.send_response(inbox.status)
                if inbox.status == 302:
                    self.send_header("Location", "/elsewhere")
                self.end_headers()

            def do_GET(self) -> None:  # noqa: N802
                inbox.got.append((self.path, {}, b""))
                self.send_response(200)
                self.end_headers()

            def log_message(self, *_args: object) -> None:
                pass

        self._server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}/{SECRET}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def said(self) -> list[dict[str, Any]]:
        return [json.loads(body) for _path, _headers, body in self.got]

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def inbox() -> Iterator[_Inbox]:
    box = _Inbox()
    yield box
    box.close()


class TestWhatEachServiceIsSent:
    @staticmethod
    def _json(url: str, note: Note = NOTE) -> dict[str, Any]:
        data = build_request(url, note).data
        assert isinstance(data, bytes)
        return json.loads(data)

    def test_slack_gets_text_with_its_control_characters_escaped(self) -> None:
        note = Note(event="ended", title="a<b & c", message="x > y", run="r")
        got = self._json("https://hooks.slack.com/services/x", note)
        assert got == {"text": "a&lt;b &amp; c\nx &gt; y"}

    def test_discord_gets_content_that_can_page_nobody(self) -> None:
        got = self._json("https://discord.com/api/webhooks/1/x")
        assert got == {"content": "r has ended\nSaid.", "allowed_mentions": {"parse": []}}

    def test_the_services_limits_are_kept(self) -> None:
        note = Note(event="ended", title="t" * 900, message="m" * 9000, run="r")
        got = self._json("https://discord.com/api/webhooks/1/x", note)
        assert 1800 < len(got["content"]) <= 2000
        ntfy = build_request("https://ntfy.sh/t", replace(note, message="خ" * 9000)).data
        assert isinstance(ntfy, bytes) and len(ntfy) <= 4096

    @pytest.mark.parametrize(
        "url", ["https://ntfy.sh/topic", "ntfy+https://ntfy.example.org/topic"]
    )
    def test_ntfy_gets_a_plain_body_and_a_title_header(self, url: str) -> None:
        note = Note(event="stopped", title="اجرا متوقف شد", message="خطا", run="r")
        request = build_request(url, note)
        assert request.full_url == url.removeprefix("ntfy+")
        assert request.data == "خطا".encode()
        title = request.get_header("Title")
        assert title is not None and title.isascii()
        assert str(make_header(decode_header(title))) == note.title
        assert request.get_header("Priority") == "high"

    def test_a_name_with_a_line_break_cannot_add_a_header(self) -> None:
        note = Note(event="ended", title="a\r\nX-Evil: 1", message="m", run="r")
        assert build_request("https://ntfy.sh/t", note).get_header("Title") == "a X-Evil: 1"

    def test_any_other_address_gets_the_parts_as_well(self) -> None:
        assert self._json("https://example.org/hook") == {
            "text": "r has ended\nSaid.",
            "event": "ended",
            "title": "r has ended",
            "message": "Said.",
            "run": "r",
            "grade": "A",
        }


class TestSending:
    def test_a_message_arrives(self, inbox: _Inbox) -> None:
        assert send(inbox.url, NOTE) is None
        ((path, headers, _body),) = inbox.got
        assert path == f"/{SECRET}"
        assert headers["User-Agent"].startswith("epochix/")

    @pytest.mark.parametrize("status", [404, 500])
    def test_a_refusal_is_reported(self, inbox: _Inbox, status: int) -> None:
        inbox.status = status
        assert send(inbox.url, NOTE) == f"the address answered HTTP {status}"

    def test_a_redirect_is_not_taken_for_delivery(self, inbox: _Inbox) -> None:
        inbox.status = 302
        assert send(inbox.url, NOTE) == "the address answered HTTP 302"
        assert len(inbox.got) == 1, "the message was followed as a GET without its body"

    def test_no_server_is_reported_without_the_address(self, inbox: _Inbox) -> None:
        url = inbox.url
        inbox.close()
        failed = send(url, NOTE)
        assert failed and SECRET not in failed

    @pytest.mark.parametrize(
        "bad", ["", "hooks.slack.com/x", "file:///etc/passwd", "ftp://h/x", "http://", "http://h:x"]
    )
    def test_an_address_that_cannot_be_posted_to_is_refused(self, bad: str) -> None:
        with pytest.raises(ValueError, match="must start with http"):
            check_url(bad)


class _Stream(BaseIngester):
    """Lines, then silence until it is told to end."""

    def __init__(self, rows: list[str]) -> None:
        self._rows = rows
        self.end = asyncio.Event()
        self.closed = False

    async def lines(self) -> AsyncIterator[RawLogLine]:
        try:
            for i, text in enumerate(self._rows, start=1):
                yield RawLogLine(seq=i, timestamp=datetime.now(tz=UTC), text=text, source="stdin")
            await self.end.wait()
        finally:
            self.closed = True


async def _until(there: Callable[[], object], what: str) -> None:
    for _ in range(250):  # up to 5 s
        if there():
            return
        await asyncio.sleep(0.02)
    raise AssertionError(what)


class TestALiveRun:
    @staticmethod
    def _start(
        url: str, rows: list[str], *, quiet_minutes: float = 30
    ) -> tuple[_Stream, Notifier, asyncio.Future[None]]:
        notifier = Notifier(url, name="night run", quiet_minutes=quiet_minutes)
        stream = _Stream(rows)
        store = RunStore(":memory:")

        async def go() -> None:
            run = await pipeline.run_pipeline(
                ingester=notifier.watch(stream), run_id="r", store=store, hub=notifier.hub
            )
            await notifier.ended(run, store)

        return stream, notifier, asyncio.ensure_future(go())

    async def test_a_divergence_is_said_while_the_run_is_live_and_once(
        self, inbox: _Inbox, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(pipeline, "IDLE_SNIFF_SECS", 0.02)
        rows = [f"Epoch {n}/9 - loss: {x} - val_loss: {x}" for n, x in enumerate((0.9, 0.7, 0.5))]
        rows += [f"Epoch {n}/9 - loss: nan - val_loss: nan" for n in (4, 5, 6)]
        stream, _notifier, run = self._start(inbox.url, rows)
        await _until(lambda: inbox.got, "nothing was said while the run was live")
        assert not run.done()
        stream.end.set()
        await run
        said = inbox.said()
        assert [s["event"] for s in said] == ["diverged", "ended"]
        assert said[0]["title"] == "night run has diverged"
        assert "undefined (NaN or infinite)" in said[0]["message"]
        assert said[1]["title"] == "night run has ended: grade F"

    async def test_a_silent_log_is_said_once(self, inbox: _Inbox) -> None:
        rows = [f"Epoch {n}/9 - loss: {1 / n:.4f}" for n in (1, 2, 3)]
        stream, _notifier, run = self._start(inbox.url, rows, quiet_minutes=0.005)
        await _until(lambda: inbox.got, "a silent log was not said")
        await asyncio.sleep(0.7)
        (said,) = inbox.said()
        assert said["event"] == "quiet"
        assert "for 0.005 minutes" in said["message"]
        stream.end.set()
        await run
        assert [s["event"] for s in inbox.said()] == ["quiet", "ended"]

    async def test_zero_minutes_never_says_quiet(self, inbox: _Inbox) -> None:
        stream, notifier, run = self._start(inbox.url, ["Epoch 1/9 - loss: 0.5"], quiet_minutes=0)
        assert notifier._watch is None
        stream.end.set()
        await run
        assert [s["event"] for s in inbox.said()] == ["ended"]

    async def test_an_interrupted_run_closes_its_source(self, inbox: _Inbox) -> None:
        """Or `--ssh` leaves its `ssh` process running after Ctrl-C."""
        stream, notifier, run = self._start(inbox.url, ["Epoch 1/9 - loss: 0.5"])
        await asyncio.sleep(0.1)
        run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run
        await notifier.close()
        assert stream.closed
        assert inbox.got == []


@pytest.mark.parametrize("locale", SUPPORTED_LOCALES)
async def test_every_language_fills_in_every_message(inbox: _Inbox, locale: str) -> None:
    notifier = Notifier(inbox.url, name=None, locale=locale)
    titles = set()
    for event in ("diverged", "quiet", "stopped", "ended"):
        note = notifier._note(event, "m", "B+")  # type: ignore[arg-type]
        assert "{" not in note.title and "notify." not in note.title, note.title
        assert "B+" in note.title
        titles.add(note.title)
    assert len(titles) == 4


class TestTheCommand:
    """The whole journey, as a user runs it."""

    @staticmethod
    def _run(
        tmp_path: Path, *args: str, text: str | None = None
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(  # noqa: S603
            [sys.executable, "-m", "epochix", "run", *args],
            input=text,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=120,
            cwd=str(tmp_path),
            env={
                **os.environ,
                "EPOCHIX_DB": str(tmp_path / "runs.db"),
                "EPOCHIX_GRADE_CONFIG": "off",
                "EPOCHIX_PORT": "0",
                "PYTHONIOENCODING": "utf-8",
                "PYTHONPATH": str(ROOT / "src"),
            },
            check=False,
        )

    def test_a_finished_log_is_one_message_with_its_grade(
        self, tmp_path: Path, inbox: _Inbox
    ) -> None:
        log = str(LOGS / "keras_short.log")
        result = self._run(tmp_path, log, "--json", "--notify", inbox.url)
        assert result.returncode == 0, result.stderr
        summary = json.loads(result.stdout)
        (said,) = inbox.said()
        assert said["event"] == "ended"
        assert said["title"] == f"keras_short has ended: grade {summary['final_grade']}"
        assert said["message"] == summary["story_summary"]

    def test_a_diverged_log_read_to_its_end_is_one_message(
        self, tmp_path: Path, inbox: _Inbox
    ) -> None:
        log = tmp_path / "bad.log"
        rows = [f"Epoch {n}/5 - loss: {x}" for n, x in enumerate((0.9, 0.7, 0.5, "nan"), start=1)]
        log.write_text("\n".join(rows), encoding="utf-8")
        assert self._run(tmp_path, str(log), "--headless", "--notify", inbox.url).returncode == 0
        assert [s["title"] for s in inbox.said()] == ["bad has diverged: grade F"]

    def test_a_piped_run_that_crashed_names_its_error(self, tmp_path: Path, inbox: _Inbox) -> None:
        text = "".join(f"Epoch {n}/9 - loss: {1 / n:.4f}\n" for n in range(1, 5))
        text += 'Traceback (most recent call last):\n  File "t.py", line 1, in <module>\n'
        text += "torch.OutOfMemoryError: CUDA out of memory.\n"
        result = self._run(
            tmp_path, "--live", "--headless", "--name", "exp 7", "--notify", inbox.url, text=text
        )
        assert result.returncode == 0, result.stderr
        (said,) = inbox.said()
        assert said["event"] == "stopped"
        assert said["title"].startswith("exp 7 stopped on an error")
        assert "OutOfMemoryError" in said["message"]
        assert "CUDA" not in json.dumps(said), "a line of the log was sent"

    def test_a_message_that_cannot_be_sent_changes_nothing_else(
        self, tmp_path: Path, inbox: _Inbox
    ) -> None:
        inbox.status = 404
        log = str(LOGS / "keras_short.log")
        result = self._run(tmp_path, log, "--json", "--notify", inbox.url)
        assert result.returncode == 0
        assert json.loads(result.stdout)["final_grade"]
        assert "Notification not sent: the address answered HTTP 404." in result.stderr
        assert SECRET not in result.stdout + result.stderr

    def test_a_bad_address_is_refused_before_anything_is_read(self, tmp_path: Path) -> None:
        log = str(LOGS / "keras_short.log")
        result = self._run(tmp_path, log, "--notify", f"hooks.slack.com/{SECRET}")
        assert result.returncode == 2
        assert "--notify: the address must start with http" in result.stderr
        assert SECRET not in result.stderr
        assert not (tmp_path / "runs.db").exists()
