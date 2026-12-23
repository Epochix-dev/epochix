"""One message to an address the user chose, when a run ends or goes wrong.

A run can diverge, crash or hang at 2 a.m., and the dashboard says so to an
empty room. `epochix run --notify <url>` posts to a chat webhook or an ntfy
topic instead: when a live run diverges, when nothing new has reached its log
for a while, and when it ends.

It is off unless the flag is given, and it sends the run's name, its grade and
the sentence Epochix tells about it: never a line of the log. The address is a
secret (anyone holding a Slack webhook can post with it), so no message or
error printed here repeats it. A notification that cannot be sent is said on
stderr and changes nothing else: the run is read and told as it would have been.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import time
import urllib.error
import urllib.request
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast
from urllib.parse import urlsplit

from epochix.i18n import t
from epochix.ingester import BaseIngester
from epochix.server.hub import Hub
from epochix.story_engine.warnings import standing_warnings

if TYPE_CHECKING:
    from epochix.models import RawLogLine, Run, WSMessage
    from epochix.store.sqlite_store import RunStore

Event = Literal["diverged", "quiet", "stopped", "ended"]

_TIMEOUT = 10.0
# Discord takes 2,000 characters, title included, and ntfy 4,096 bytes; a
# Persian letter is two bytes. The longest sentence told is a few hundred
# characters.
_MAX_TITLE = 200
_MAX_TEXT = 1700

_SLACK_HOSTS = frozenset({"hooks.slack.com", "hooks.slack-gov.com"})
_DISCORD_HOSTS = frozenset(
    {"discord.com", "discordapp.com", "ptb.discord.com", "canary.discord.com"}
)
# A topic on a server of one's own looks like any other address, so it is
# marked: ntfy+https://ntfy.example.org/my-runs
_NTFY_PREFIX = "ntfy+"


@dataclass(frozen=True)
class Note:
    """What is sent."""

    event: Event
    title: str
    message: str
    run: str
    grade: str | None = None


def check_url(url: str) -> str:
    """*url* if a message can be posted to it; ValueError, without it, if not."""
    try:
        parts = urlsplit(url.removeprefix(_NTFY_PREFIX))
        host = parts.hostname
        _ = parts.port  # raises on a port that is no number
    except ValueError:
        host = None
    if host is None or parts.scheme not in ("http", "https"):
        raise ValueError("the address must start with http:// or https:// and name a host")
    return url


def _one_line(text: str) -> str:
    """Whitespace collapsed: a title is one line, and in ntfy's case a header."""
    return " ".join("".join(c if c.isprintable() else " " for c in text).split())


def _header(text: str) -> str:
    """A header value ntfy reads back as *text*: RFC 2047 when it is not ASCII."""
    if text.isascii():
        return text
    return f"=?UTF-8?B?{base64.b64encode(text.encode()).decode('ascii')}?="


def build_request(url: str, note: Note) -> urllib.request.Request:
    """The POST that carries *note*, in the form the service at *url* reads."""
    from epochix import __version__

    title = _one_line(note.title)[:_MAX_TITLE]
    body = note.message.strip()[:_MAX_TEXT]
    # Discord sits behind a filter that refuses urllib's own name.
    headers = {"User-Agent": f"epochix/{__version__}"}
    address = url.removeprefix(_NTFY_PREFIX)
    host = (urlsplit(address).hostname or "").lower()

    if host == "ntfy.sh" or url.startswith(_NTFY_PREFIX):
        headers["Title"] = _header(title)
        headers["Priority"] = "default" if note.event == "ended" else "high"
        headers["Content-Type"] = "text/plain; charset=utf-8"
        return urllib.request.Request(address, data=body.encode(), headers=headers, method="POST")

    text = f"{title}\n{body}"
    payload: dict[str, Any]
    if host in _SLACK_HOSTS:
        # Slack's three control characters; anything else is literal.
        for raw, escaped in (("&", "&amp;"), ("<", "&lt;"), (">", "&gt;")):
            text = text.replace(raw, escaped)
        payload = {"text": text}
    elif host in _DISCORD_HOSTS:
        # A run named "@everyone" must not page a whole server.
        payload = {"content": text, "allowed_mentions": {"parse": []}}
    else:
        # `text` alone is what Mattermost and most chat webhooks want; the
        # rest is for a script of one's own.
        payload = {
            "text": text,
            "event": note.event,
            "title": title,
            "message": body,
            "run": note.run,
            "grade": note.grade,
        }
    headers["Content-Type"] = "application/json"
    return urllib.request.Request(
        address, data=json.dumps(payload).encode(), headers=headers, method="POST"
    )


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirected POST is repeated as a GET without its body, and answers 200:
    a message nobody got would be reported as sent."""

    def redirect_request(self, *args: object, **kwargs: object) -> None:
        return None


def send(url: str, note: Note) -> str | None:
    """Post *note*; what went wrong, or None when the service took it."""
    try:
        request = build_request(check_url(url), note)
        opener = urllib.request.build_opener(_NoRedirect)
        with opener.open(request, timeout=_TIMEOUT):
            return None
    except urllib.error.HTTPError as exc:
        return f"the address answered HTTP {exc.code}"
    except urllib.error.URLError as exc:
        reason = exc.reason
        return (reason.strerror if isinstance(reason, OSError) else None) or "no connection"
    except TimeoutError:
        return f"no answer in {_TIMEOUT:g} seconds"
    except (OSError, ValueError):
        # Not the exception's own words: a malformed address is quoted in them.
        return "the address could not be reached"


class WatchedHub(Hub):
    """A hub that shows every message to *seen* as it is published.

    A subscriber's queue drops frames when it is full, and the frame that
    carries a divergence is a frame like any other.
    """

    def __init__(self, seen: Callable[[WSMessage], None]) -> None:
        super().__init__()
        self._seen = seen

    def publish(self, run_id: str, msg: WSMessage) -> None:
        super().publish(run_id, msg)
        self._seen(msg)


class _TimedIngester(BaseIngester):
    """Another ingester's lines, noting when each one came."""

    def __init__(self, inner: BaseIngester, seen: Callable[[], None]) -> None:
        self._inner = inner
        self._seen = seen

    async def lines(self) -> AsyncIterator[RawLogLine]:
        # Closed with this one, or an interrupted --ssh run leaves its `ssh`
        # process behind (see run_pipeline).
        source = cast("AsyncGenerator[RawLogLine, None]", self._inner.lines())
        async with contextlib.aclosing(source) as lines:
            async for line in lines:
                self._seen()
                yield line


class Notifier:
    """Watches one run and sends what there is to say about it.

    `live` is False for a file read to its end: all it has to say is said once,
    when it has been read, rather than a divergence and an ending together.
    """

    def __init__(
        self,
        url: str,
        *,
        name: str | None,
        locale: str = "en",
        live: bool = True,
        quiet_minutes: float = 30,
        complain: Callable[[str], None] = lambda _reason: None,
    ) -> None:
        self._url = check_url(url)
        self._locale = locale
        self._name = _one_line(name or "") or t("notify.unnamed", locale)
        self._live = live
        self._quiet_minutes = quiet_minutes
        self._complain = complain
        self._diverged = False
        self._last_line = time.monotonic()
        self._told_quiet = False
        self._sending: set[asyncio.Task[None]] = set()
        self._watch: asyncio.Task[None] | None = None
        self.hub = WatchedHub(self._published)

    def _note(self, event: Event, message: str, grade: str | None = None) -> Note:
        title = t(f"notify.{event}", self._locale).replace("{name}", self._name)
        if grade is not None:
            title += t("notify.grade", self._locale).replace("{grade}", grade)
        return Note(event=event, title=title, message=message, run=self._name, grade=grade)

    async def _send(self, note: Note) -> None:
        # In a thread: a slow webhook must not hold up the reading of the log.
        failed = await asyncio.to_thread(send, self._url, note)
        if failed is not None:
            self._complain(failed)

    def _send_soon(self, note: Note) -> None:
        task = asyncio.create_task(self._send(note))
        self._sending.add(task)
        task.add_done_callback(self._sending.discard)

    def _published(self, msg: WSMessage) -> None:
        if not self._live or self._diverged or msg.type != "story_frame":
            return
        for warning in msg.payload.get("warnings") or []:
            if warning["kind"] == "divergence":
                # Once a run. One that recovers and diverges again has already
                # called its owner to look.
                self._diverged = True
                self._send_soon(self._note("diverged", warning["message"]))
                return

    def _line_came(self) -> None:
        self._last_line = time.monotonic()
        self._told_quiet = False

    async def _watch_for_quiet(self) -> None:
        limit = self._quiet_minutes * 60
        while True:
            left = self._last_line + limit - time.monotonic()
            if left > 0:
                await asyncio.sleep(left)
                continue
            if not self._told_quiet:
                self._told_quiet = True
                said = t("notify.quiet_message", self._locale)
                minutes = f"{self._quiet_minutes:g}"
                self._send_soon(self._note("quiet", said.replace("{minutes}", minutes)))
            await asyncio.sleep(min(limit, 1.0))

    def watch(self, ingester: BaseIngester) -> BaseIngester:
        """*ingester*, watched for silence from now on when the run is a live one."""
        if not self._live or self._quiet_minutes <= 0:
            return ingester
        self._last_line = time.monotonic()
        self._watch = asyncio.create_task(self._watch_for_quiet())
        return _TimedIngester(ingester, self._line_came)

    async def ended(self, run: Run, store: RunStore) -> None:
        """Say how the run ended, once anything sent before it has gone out."""
        await self.close()
        frames = store.get_story_frames(run.id)
        stopped = [m for m in store.get_milestones(run.id) if m.kind == "training_stopped"]
        standing = standing_warnings(w for frame in frames for w in frame.warnings)
        diverged = [w for w in standing if w.kind == "divergence"]
        event: Event = "stopped" if stopped else "diverged" if diverged else "ended"
        if event == "diverged" and self._diverged:
            event = "ended"  # that it diverged was said when it did
        parts = [m.message for m in stopped[-1:]]
        parts += [run.story_summary or t("notify.nothing_read", self._locale)]
        grade = run.final_grade.value if run.final_grade else None
        await self._send(self._note(event, " ".join(parts), grade))

    async def close(self) -> None:
        """Stop watching, and let what is being sent finish."""
        if self._watch is not None:
            self._watch.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._watch
            self._watch = None
        if self._sending:
            await asyncio.gather(*self._sending)
