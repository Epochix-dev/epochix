"""epochix CLI — one command to rule them all.

Entry point: ``epochix`` (configured in pyproject.toml).

Usage
-----
::

    epochix train.log                   # batch: parse file, open browser
    epochix --live                      # live: read stdin, open browser
    epochix --live --tail train.log     # live: tail file, open browser
    epochix --headless --export html    # CI: export HTML, no browser
    epochix serve --port 7860           # start server only
    epochix list                        # show saved runs
    epochix open <run_id>               # open a saved run in the browser
    epochix export <run_id> --format html|pdf|md|json
    epochix prune --older-than 30d      # delete old runs
    epochix config show
    epochix config set <key> <value>
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import sys
from datetime import UTC
from pathlib import Path
from statistics import fmean, stdev
from typing import TYPE_CHECKING, Any, cast

import typer
import uvicorn

from epochix import cross_validation
from epochix.browser import open_in_browser
from epochix.config import Settings, get_settings
from epochix.console import console_safe, console_symbols, harden_streams
from epochix.enums import TaskType
from epochix.i18n import SUPPORTED_LOCALES

if TYPE_CHECKING:
    from fastapi import FastAPI

    from epochix.notify import Notifier
    from epochix.store.sqlite_store import RunStore

app = typer.Typer(
    name="epochix",
    help="Visual storytelling for deep learning training runs.",
    no_args_is_help=True,
    add_completion=False,
)

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


# Backends nobody has run activation capture on. Not "unsupported" - the code
# path is identical to the verified ones - but untested is not the same as
# working, and saying either without evidence would be a guess.
_UNVERIFIED_BACKENDS = frozenset({"mps", "rocm", "xpu"})


def _plain(value: object, default: str) -> str:
    """Unwrap a Typer default when a command is called as a plain function.

    Typer fills defaults at *invocation* time. Call `cmd_demo(...)` directly —
    as the e2e suite does, and as `demo` itself calls `run` — and every
    parameter you omit arrives as the `OptionInfo` descriptor rather than its
    value. Validating that rejected `<typer.models.OptionInfo object>` and took
    down `epochix demo`, the one command the onboarding flow depends on.
    """
    return value if isinstance(value, str) else default


def _configure_logging(log_level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format="%(levelname)s  %(name)s  %(message)s",
    )


def _new_run_id() -> str:
    from ulid import ULID

    return str(ULID())


def _open_browser(port: int, run_id: str) -> None:
    url = f"http://127.0.0.1:{port}/v/{run_id}"
    if open_in_browser(url):
        typer.echo(f"  Opening: {url}")
    else:
        typer.echo(f"  Dashboard: {url}")


def _task_from_str(task_str: str | None) -> TaskType | None:
    if task_str is None:
        return None
    try:
        return TaskType(task_str)
    except ValueError as exc:
        raise typer.BadParameter(
            f"Unknown task type: {task_str!r}. Valid values: {[t.value for t in TaskType]}"
        ) from exc


# ------------------------------------------------------------------
# Main command: epochix [LOG_FILE]
# ------------------------------------------------------------------


@app.command("run")
def cmd_run(  # noqa: C901
    log_file: Path | None = typer.Argument(
        None,
        help="Log file to parse (batch mode).",
        show_default=False,
    ),
    live: bool = typer.Option(False, "--live", help="Read from stdin (live mode)."),
    tail: Path | None = typer.Option(
        None, "--tail", help="Tail a file in live mode.", show_default=False
    ),
    ssh: str | None = typer.Option(
        None,
        "--ssh",
        help="Tail a remote log over SSH: '[user@]host:/path/to/log'.",
        show_default=False,
    ),
    ssh_port: int | None = typer.Option(
        None,
        "--ssh-port",
        help="SSH port (default uses ~/.ssh/config).",
        show_default=False,
    ),
    ssh_identity: str | None = typer.Option(
        None,
        "--ssh-identity",
        help="Path to SSH private key.",
        show_default=False,
    ),
    ssh_opt: list[str] = typer.Option(
        [],
        "--ssh-opt",
        help="Extra ssh -o option(s); repeatable, e.g. --ssh-opt ProxyJump=bastion.",
        show_default=False,
    ),
    port: int | None = typer.Option(
        None,
        "--port",
        "-p",
        help="Server port. [default: EPOCHIX_PORT, or 7860]",
        show_default=False,
    ),
    task: str | None = typer.Option(
        None, "--task", "-t", help="Force task type (e.g. biometric).", show_default=False
    ),
    no_llm: bool = typer.Option(False, "--no-llm", help="Disable LLM fallback parser."),
    headless: bool = typer.Option(False, "--headless", help="Do not open the browser."),
    json_out: bool = typer.Option(
        False,
        "--json",
        help="Print the run summary as JSON on stdout (implies --headless).",
    ),
    export_format: str | None = typer.Option(
        None,
        "--export",
        help="Export format (html|pdf|md|json|gif) in headless mode.",
        show_default=False,
    ),
    output: Path | None = typer.Option(
        None,
        "--output",
        "-o",
        help="Where to write --export output (default: <run_id>.<format> here).",
        show_default=False,
    ),
    name: str | None = typer.Option(None, "--name", "-n", help="Run name.", show_default=False),
    locale: str = typer.Option(
        "en",
        "--locale",
        "-L",
        help="Language for the story and exports (en, fa, fr).",
    ),
    notify: str | None = typer.Option(
        None,
        "--notify",
        metavar="URL",
        help="Post a message here when the run ends, diverges or goes quiet: "
        "a Slack or Discord webhook, an ntfy topic, or any address that takes JSON.",
        show_default=False,
    ),
    notify_quiet: int = typer.Option(
        30,
        "--notify-quiet",
        min=0,
        metavar="MINUTES",
        help="With --notify, how long a live log may be silent before saying so (0: never).",
    ),
    log_level: str = typer.Option("INFO", "--log-level", help="Logging level."),
) -> None:
    """Parse a training log and visualize it in the browser (the default action)."""
    _configure_logging(log_level)
    settings = get_settings()

    effective_task = _task_from_str(task)

    locale = _plain(locale, "en")
    if locale not in SUPPORTED_LOCALES:
        # Refuse rather than silently narrating in English: a user who asked
        # for Farsi and got English has been told nothing about why.
        typer.echo(
            f"Error: unknown locale {locale!r}. Available: {', '.join(SUPPORTED_LOCALES)}",
            err=True,
        )
        raise typer.Exit(2)

    # Before anything is read: an address with a typo in it would otherwise be
    # found out when the run ends, hours later.
    notify = _plain(notify, "") or None
    if notify is not None:
        from epochix.notify import check_url

        try:
            check_url(notify)
        except ValueError as exc:
            typer.echo(f"Error: --notify: {exc}.", err=True)
            raise typer.Exit(2) from None

    ssh_target_host: str | None = None
    ssh_remote_path: str | None = None
    if ssh is not None:
        from epochix.ingester.ssh import parse_ssh_target

        try:
            ssh_target_host, ssh_remote_path = parse_ssh_target(ssh)
        except ValueError as exc:
            typer.echo(f"Error: --ssh {exc}", err=True)
            raise typer.Exit(2) from exc

    # Determine ingestion source
    if ssh is not None:
        source = "ssh"
        source_path = ssh_remote_path
        live = True
    elif log_file is not None:
        source = "file"  # batch: read once and stop
        source_path = str(log_file)
        if not log_file.exists():
            typer.echo(f"Error: file not found: {log_file}", err=True)
            raise typer.Exit(1)
        # A folder got as far as opening it: a PermissionError traceback on
        # Windows, and a run stuck "in progress" in `epochix list`.
        if log_file.is_dir():
            typer.echo(f"Error: {log_file} is a folder; give the log file inside it.", err=True)
            raise typer.Exit(1)
    elif tail is not None:
        source = "file_tail"  # live: poll indefinitely
        source_path = str(tail)
        live = True
        if tail.is_dir():
            typer.echo(f"Error: {tail} is a folder; give the log file to follow.", err=True)
            raise typer.Exit(1)
    elif live or not sys.stdin.isatty():
        source = "stdin"
        source_path = None
    else:
        typer.echo(
            "Provide a log file, --live, --tail, --ssh, or pipe stdin. Use --help for usage.",
            err=True,
        )
        raise typer.Exit(1)

    run_id = _new_run_id()
    _, port = _bind_address(settings, None, port)

    # Start server + pipeline
    asyncio.run(
        _run_batch_or_live(
            settings=settings,
            run_id=run_id,
            # Name the run after the log when the caller did not name it.
            # Without this every unnamed run is titled by its ULID —
            # `01M1CY50EAPJFA7S5DVNJH77XD` at the top of a PDF report, in the
            # run list, and in every export. The filename is what the person
            # actually calls this run.
            run_name=name or (log_file.stem if log_file is not None else None),
            locale=locale,
            source=source,
            source_path=source_path,
            task=effective_task,
            port=port,
            # --json is for automation, which has no browser to open.
            headless=headless or json_out,
            json_out=json_out,
            no_llm=no_llm,
            export_format=export_format,
            export_output=output,
            ssh_target=ssh_target_host,
            ssh_port=ssh_port,
            ssh_identity=ssh_identity,
            ssh_opts=tuple(ssh_opt),
            notify=notify,
            notify_quiet=notify_quiet,
        )
    )


async def _run_batch_or_live(
    *,
    settings: Settings,
    run_id: str,
    run_name: str | None,
    locale: str = "en",
    source: str = "file",
    source_path: str | None,
    task: TaskType | None,
    port: int,
    headless: bool,
    json_out: bool,
    no_llm: bool = False,
    export_format: str | None,
    export_output: Path | None = None,
    ssh_target: str | None = None,
    ssh_port: int | None = None,
    ssh_identity: str | None = None,
    ssh_opts: tuple[str, ...] = (),
    notify: str | None = None,
    notify_quiet: int = 30,
) -> None:
    from epochix.ingester import make_ingester
    from epochix.pipeline import run_pipeline
    from epochix.run_summary import summarize_run
    from epochix.server.app import create_app
    from epochix.server.hub import Hub
    from epochix.store.sqlite_store import RunStore

    store = RunStore(db_path=settings.db)
    hub = Hub()
    notifier: Notifier | None = None
    if notify is not None:
        from epochix.notify import Notifier

        notifier = Notifier(
            notify,
            name=run_name or (Path(source_path).stem if source_path else None),
            locale=locale,
            live=source != "file",
            quiet_minutes=notify_quiet,
            # stderr, so `--json` keeps stdout to its one document.
            complain=lambda reason: typer.echo(f"  Notification not sent: {reason}.", err=True),
        )
        hub = notifier.hub

    _app = create_app(settings=settings)
    # Override the app state with our pre-built store and hub
    _app.state.store = store
    _app.state.hub = hub
    _app.state.engine_map = {}

    ingester = make_ingester(
        source=source,
        run_id=run_id,
        path=source_path,
        ssh_target=ssh_target,
        ssh_port=ssh_port,
        ssh_identity=ssh_identity,
        ssh_opts=ssh_opts,
    )

    # A log read to its end with no browser to open has nobody to serve. The
    # server started anyway, so a second `run --json` — a sweep, a CI job, a
    # coding agent — or one beside an open dashboard failed on "port in use".
    server: uvicorn.Server | None = None
    server_task: asyncio.Task[None] | None = None
    if not headless or source != "file":
        server = _start_server(_app, settings, port, required=not json_out)
    if server is not None:
        server_task = asyncio.create_task(server.serve())
        # Give the server a moment to start before opening the browser
        await asyncio.sleep(0.5)

    if not headless:
        _open_browser(port, run_id)
    elif not json_out:
        # --json owns stdout: anything else printed there would sit in front of
        # the document and break `json.load` for the caller.
        typer.echo(f"  Run ID: {run_id}")

    try:
        finished_run = await run_pipeline(
            ingester=notifier.watch(ingester) if notifier is not None else ingester,
            run_id=run_id,
            store=store,
            hub=hub,
            run_name=run_name,
            locale=locale,
            task=task,
            llm_enabled=False if no_llm else None,
        )
        if notifier is not None:
            await notifier.ended(finished_run, store)
    finally:
        if notifier is not None:
            await notifier.close()
        if server is not None and server_task is not None:
            server.should_exit = True
            server.force_exit = True  # don't wait for in-flight connections
            try:
                await asyncio.wait_for(server_task, timeout=3.0)
            except (TimeoutError, asyncio.CancelledError):
                server_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await server_task

    grade = finished_run.final_grade

    if json_out:
        # One JSON document on stdout and nothing else, so a caller can pipe
        # this straight into `json.load`. The GitHub Action does exactly that.
        typer.echo(
            json.dumps(
                summarize_run(finished_run, store),
                # ASCII escapes, not raw characters. typer.echo hands the string
                # to stdout, which encodes with the process locale — cp1252 on
                # Windows, where the em dash the narratives are full of becomes
                # the single byte 0x97. JSON is defined as UTF-8, so piping this
                # into json.load died with "invalid start byte". It was
                # intermittent, because the template is chosen from a hash of
                # the run id: the same log emitted valid output one run and
                # undecodable output the next. \\uXXXX is valid under every
                # encoding and json.load restores the character.
                ensure_ascii=True,
            )
        )
    else:
        # Print summary
        typer.echo("")
        typer.echo(f"  Run: {finished_run.name or finished_run.id}")
        typer.echo(f"  Grade: {grade.value if grade else 'N/A'}")
        typer.echo(f"  Task: {finished_run.task_type.value}")
        if finished_run.story_summary:
            typer.echo(f"\n  {finished_run.story_summary}\n")

    # Headless export
    if export_format and headless:
        _cli_export(
            run_id=run_id,
            fmt=export_format,
            store=store,
            outfile=export_output,
            quiet=json_out,
        )


def _start_server(
    server_app: FastAPI, settings: Settings, port: int, *, required: bool
) -> uvicorn.Server | None:
    """The dashboard's server for a run, not yet serving.

    With `--json` the document is what was asked for and the dashboard an
    extra (*required* is False). A piped run whose port was taken stopped
    there, which closes the pipe on the training that writes to it; it is now
    read without a dashboard, and says so.
    """
    if not required:
        try:
            _bind_as_the_server_will(settings.host, port)
        except OSError:
            typer.echo(
                f"Cannot listen on {settings.host} port {port}: "
                "reading the run without a live dashboard.",
                err=True,
            )
            return None
    _warn_if_exposed(settings, settings.host, port)
    _require_free_port(settings.host, port)
    return uvicorn.Server(
        uvicorn.Config(
            server_app,
            host=settings.host,
            port=port,
            log_level="warning",
            lifespan="off",  # we manage the lifespan manually
        )
    )


def _bind_as_the_server_will(host: str, port: int) -> None:
    """Bind *host*:*port* the way uvicorn's server will, then let go.

    uvicorn listens through `asyncio.create_server`, so this follows its rules:
    every address *host* resolves to, `SO_REUSEADDR` on POSIX (not on Windows,
    where it would let two servers share the port), IPv6 sockets IPv6-only.
    Raises the OSError the server would meet.

    The probe used to bind one IPv4 socket without `SO_REUSEADDR` everywhere.
    On Linux and macOS that is refused for a minute after a server on the port
    stops, while its old connections sit in TIME_WAIT — and the server itself
    would have started. Restarting `epochix serve` was told the port was in
    use. `--host ::1`, an address IPv4 cannot hold, was told the same.
    """
    import os
    import socket

    reuse = os.name == "posix" and sys.platform != "cygwin"
    infos = socket.getaddrinfo(
        host or None, port, socket.AF_UNSPEC, socket.SOCK_STREAM, 0, socket.AI_PASSIVE
    )
    with contextlib.ExitStack() as held:
        for family, kind, proto, _canonical, address in dict.fromkeys(infos):
            probe = held.enter_context(socket.socket(family, kind, proto))
            if reuse:
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if family == socket.AF_INET6 and hasattr(socket, "IPPROTO_IPV6"):
                probe.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
            probe.bind(address)


def _port_taken(exc: OSError) -> bool:
    """Whether a bind failed because something else holds the port."""
    import errno

    # Windows reports its own codes: WSAEADDRINUSE, and WSAEACCES for a port
    # another process holds exclusively.
    taken = {errno.EADDRINUSE, getattr(errno, "WSAEADDRINUSE", errno.EADDRINUSE)}
    if sys.platform == "win32":
        taken.add(getattr(errno, "WSAEACCES", errno.EACCES))
    return exc.errno in taken or getattr(exc, "winerror", None) in taken


# `serve` takes --host; the commands that start a server of their own read
# the setting.
_HOST_HINT = "  Use an address this machine has, such as 127.0.0.1 (--host, or EPOCHIX_HOST)."


def _bind_address(settings: Settings, host: str | None, port: int | None) -> tuple[str, int]:
    """Where a server listens: the flag, else EPOCHIX_HOST / EPOCHIX_PORT, else
    127.0.0.1:7860. `serve` ignored both settings and nothing read
    EPOCHIX_PORT at all, while the docs gave them as the server's address."""
    return (host or settings.host, settings.port if port is None else port)


def _warn_if_exposed(settings: Settings, host: str, port: int) -> None:
    """Say so when a server is bound beyond this machine with no token.

    The server treats loopback clients as trusted for writes; bound publicly
    without a token, anyone who can reach it can create or delete runs. Only
    `serve` used to say so: `epochix <log>` and `--live` bound EPOCHIX_HOST in
    silence. On stderr, so `--json` keeps stdout to its one document.
    """
    from epochix.server.auth import public_bind_warning

    message = public_bind_warning(settings, host, port)
    if message:
        typer.secho(f"⚠  {message}", fg=typer.colors.YELLOW, err=True)


def _require_free_port(host: str, port: int) -> None:
    """Fail with a usable message instead of a raw OSError traceback.

    The server is started as a background asyncio task, so a bind failure
    surfaced as an unhandled OSError stack trace with no hint about what to do.
    Only a port something holds is called "in use": every bind failure was,
    including an address this machine does not have.
    """
    import socket

    try:
        _bind_as_the_server_will(host, port)
    except socket.gaierror as exc:
        typer.secho(f"Cannot listen on {host}: {exc.strerror}.", fg=typer.colors.RED, err=True)
        typer.echo(_HOST_HINT, err=True)
        raise typer.Exit(1) from None
    except OSError as exc:
        if _port_taken(exc):
            typer.secho(
                f"Port {port} on {host} is already in use.",
                fg=typer.colors.RED,
                err=True,
            )
            typer.echo(
                f"  Another epochix server may already be running. "
                f"Try a different port:  --port {port + 1}",
                err=True,
            )
        else:
            typer.secho(
                f"Cannot listen on {host} port {port}: {exc.strerror or exc}.",
                fg=typer.colors.RED,
                err=True,
            )
            typer.echo(_HOST_HINT, err=True)
        raise typer.Exit(1) from None


def _cli_export(
    run_id: str,
    fmt: str,
    store: RunStore,
    outfile: Path | None = None,
    metric: str | None = None,
    chart: str = "curve",
    # `--json` owns stdout: one document and nothing else, or the caller's
    # json.load fails on "Extra data". The guard added in 0.5.80 covered the
    # line printed BEFORE the document and missed the export confirmation
    # printed after it, so `run --json --export md` emitted invalid JSON.
    quiet: bool = False,
) -> None:
    from epochix.plugins.exporter_registry import (
        BUILTIN_FORMATS,
        ExporterFailed,
        available_formats,
        export_with_plugin,
        plugin_exporter,
    )

    # Before "Exporting … →" and before creating its folder: neither is true
    # of a format nothing can write.
    if fmt not in BUILTIN_FORMATS and plugin_exporter(fmt) is None:
        formats = ", ".join(available_formats())
        typer.echo(f"  Unknown export format: {fmt!r}. Use one of: {formats}.", err=True)
        raise typer.Exit(1)

    outfile = outfile or Path(f"{run_id}.{fmt}")

    def say(message: str) -> None:
        """Progress chatter — to stderr when stdout is carrying JSON.

        Errors already go to stderr unconditionally; only the informational
        lines need redirecting, and they must still be SEEN, so stderr rather
        than silence.
        """
        typer.echo(message, err=quiet)

    # Absolute: the default lands in the current directory, and "Exporting HTML
    # -> 01K….html" left people hunting for a file they could not place.
    say(f"  Exporting {fmt.upper()} {console_symbols()[0]} {outfile.resolve()}")

    # `--output reports/run.md` should work without a prior mkdir.
    try:
        if outfile.parent != Path():
            outfile.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        typer.echo(f"  Cannot create {outfile.parent}: {exc.strerror}", err=True)
        raise typer.Exit(1) from None

    if fmt == "json":
        import json

        run = store.get_run(run_id)
        frames = store.get_story_frames(run_id)
        events = store.get_metric_events(run_id)
        payload = {
            "run": run.model_dump(mode="json") if run else {},
            "frames": [f.model_dump(mode="json") for f in frames],
            "events": [e.model_dump(mode="json") for e in events],
        }
        outfile.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    elif fmt == "md":
        from epochix.exporters.markdown_export import build_markdown

        outfile.write_text(build_markdown(run_id=run_id, store=store), encoding="utf-8")
    elif fmt == "html":
        from epochix.exporters.html_export import build_html

        try:
            outfile.write_text(build_html(run_id=run_id, store=store), encoding="utf-8")
        except FileNotFoundError:
            typer.echo(
                "  HTML export needs the frontend bundle. Run `make build-frontend` first.",
                err=True,
            )
            raise typer.Exit(1) from None
    elif fmt == "gif":
        from epochix.exporters.gif_export import build_gif, build_overlay_gif

        try:
            if chart == "overlay":
                outfile.write_bytes(build_overlay_gif(run_id=run_id, store=store))
            else:
                outfile.write_bytes(build_gif(run_id=run_id, store=store, metric=metric))
        except NotImplementedError as exc:
            typer.echo(f"  {exc}", err=True)
            raise typer.Exit(1) from None
        except ValueError as exc:
            typer.echo(f"  Cannot animate this run: {exc}", err=True)
            raise typer.Exit(1) from None
    elif fmt == "pdf":
        from epochix.exporters.pdf_export import build_pdf

        try:
            outfile.write_bytes(build_pdf(run_id=run_id, store=store))
        except (NotImplementedError, ImportError, OSError) as exc:
            # OSError included: `pip install weasyprint` succeeds on Windows and
            # then the import dies loading GTK. Telling that user to install the
            # extra they just installed is worse than useless, so print the
            # exporter's own message — it names both causes and offers the
            # no-install route (export HTML, print to PDF from the browser).
            typer.echo(f"  {exc}", err=True)
            raise typer.Exit(1) from None
    else:
        # A format an installed plugin adds (`epochix.exporters`), checked to
        # exist above. Documented for the life of the project and never
        # loaded: this branch said "Unknown export format" for every one.
        try:
            export_with_plugin(fmt, run_id, store, outfile)
        except (ExporterFailed, ValueError) as exc:
            typer.echo(f"  {exc}", err=True)
            raise typer.Exit(1) from None


# ------------------------------------------------------------------
# Sub-commands
# ------------------------------------------------------------------


@app.command("serve")
def cmd_serve(
    port: int | None = typer.Option(
        None,
        "--port",
        "-p",
        help="Port to listen on. [default: EPOCHIX_PORT, or 7860]",
        show_default=False,
    ),
    host: str | None = typer.Option(
        None,
        "--host",
        help="Host to bind to. [default: EPOCHIX_HOST, or 127.0.0.1]",
        show_default=False,
    ),
    log_level: str = typer.Option("INFO", "--log-level"),
) -> None:
    """Start the epochix server without processing a run."""
    _configure_logging(log_level)
    from epochix.server.app import create_app

    settings = get_settings()
    _app = create_app(settings=settings)
    host, port = _bind_address(settings, host, port)
    _warn_if_exposed(settings, host, port)

    _require_free_port(host, port)
    typer.echo(f"Starting epochix server on http://{host}:{port}")
    uvicorn.run(_app, host=host, port=port, log_level=log_level.lower())


@app.command("list")
def cmd_list(
    limit: int = typer.Option(20, "--limit", "-n", help="Max runs to show."),
    log_level: str = typer.Option("WARNING", "--log-level"),
) -> None:
    """List saved runs (newest first)."""
    _configure_logging(log_level)
    settings = get_settings()
    store = _open_store(settings)
    runs = store.list_runs(limit=limit)
    if not runs:
        typer.echo("No runs found.")
        return
    _, tick, _, spin = console_symbols()
    for run in runs:
        grade = run.final_grade.value if run.final_grade else "-"
        status = tick if run.finished_at else spin
        typer.echo(
            f"  {status}  {run.id}  [{grade}]  {run.task_type.value}"
            f"  {run.started_at.strftime('%Y-%m-%d %H:%M')}"
            f"  {run.name or '(unnamed)'}"
        )


@app.command("open")
def cmd_open(
    run_id: str = typer.Argument(..., help="Run ID to open."),
    port: int | None = typer.Option(
        None,
        "--port",
        "-p",
        help="Server port. [default: EPOCHIX_PORT, or 7860]",
        show_default=False,
    ),
    log_level: str = typer.Option("WARNING", "--log-level"),
) -> None:
    """Open a saved run in the browser."""
    _configure_logging(log_level)
    settings = get_settings()
    store = _open_store(settings)
    run = store.get_run(run_id)
    if run is None:
        typer.echo(f"Run not found: {run_id}", err=True)
        raise typer.Exit(1)
    from epochix.server.app import create_app

    # The settings, as every other command that starts a server reads them.
    # `open` alone bound 127.0.0.1:7860 whatever EPOCHIX_HOST and EPOCHIX_PORT
    # said, so with EPOCHIX_PORT=9000 it served — and opened the browser on —
    # a port the user had moved epochix off.
    host, port = _bind_address(settings, None, port)
    _warn_if_exposed(settings, host, port)
    # Before the browser: with the port taken, the page opened was whatever
    # already listened there — another epochix on another database answering
    # "run not found", or not epochix at all — while this server failed to bind.
    _require_free_port(host, port)
    _app = create_app(settings=settings)
    typer.echo(console_safe(f"Opening run {run_id} …"))
    _open_browser(port, run_id)
    uvicorn.run(_app, host=host, port=port, log_level="warning")


@app.command("export")
def cmd_export(
    run_id: str = typer.Argument(..., help="Run ID to export."),
    fmt: str = typer.Option(
        "html",
        "--format",
        "-f",
        help="Format: html|pdf|md|json|gif, or one an installed exporter plugin adds.",
    ),
    metric: str | None = typer.Option(
        None,
        "--metric",
        "-m",
        help="GIF only: which metric to animate (default: the run's primary metric).",
    ),
    chart: str = typer.Option(
        "curve",
        "--chart",
        help="GIF only: curve|overlay. 'overlay' draws train vs val, marking the best epoch.",
    ),
    output: Path | None = typer.Option(None, "--output", "-o", help="Output path."),
    log_level: str = typer.Option("WARNING", "--log-level"),
) -> None:
    """Export a run as HTML, PDF, Markdown, JSON, or an animated GIF."""
    _configure_logging(log_level)
    settings = get_settings()
    store = _open_store(settings)
    if store.get_run(run_id) is None:
        typer.echo(f"Run not found: {run_id}", err=True)
        raise typer.Exit(1)
    _cli_export(run_id=run_id, fmt=fmt, store=store, outfile=output, metric=metric, chart=chart)


@app.command("race")
def cmd_race(
    run_ids: list[str] = typer.Argument(..., help="Two or more run IDs to race."),
    metric: str | None = typer.Option(
        None, "--metric", "-m", help="Metric to race on (default: one they share)."
    ),
    output: Path = typer.Option(Path("race.gif"), "--output", "-o", help="Output path."),
    log_level: str = typer.Option("WARNING", "--log-level"),
) -> None:
    """Animate several runs racing on one metric — the version for a slide.

    Curves align by epoch, so runs of different lengths finish at different
    moments. That is the honest picture: reaching 0.95 in 8 epochs is not the
    same result as reaching it in 40.
    """
    _configure_logging(log_level)
    settings = get_settings()
    store = _open_store(settings)

    for rid in run_ids:
        if store.get_run(rid) is None:
            typer.echo(f"Run not found: {rid}", err=True)
            raise typer.Exit(1)

    from epochix.exporters.gif_export import build_comparison_gif

    try:
        data = build_comparison_gif(list(run_ids), store, metric=metric)
    except NotImplementedError as exc:
        typer.echo(f"  {exc}", err=True)
        raise typer.Exit(1) from None
    except ValueError as exc:
        typer.echo(f"  Cannot race these runs: {exc}", err=True)
        raise typer.Exit(1) from None

    # `-o slides/race.gif` should work without a prior mkdir, as export's does.
    try:
        if output.parent != Path():
            output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(data)
    except OSError as exc:
        typer.echo(f"  Cannot write {output}: {exc.strerror}", err=True)
        raise typer.Exit(1) from None
    typer.echo(f"  Race GIF -> {output}")


@app.command("compare")
def cmd_compare(
    run_ids: list[str] = typer.Argument(..., help="Two or more run IDs to compare."),
    fmt: str = typer.Option("md", "--format", "-f", help="Format: md|pdf."),
    output: Path | None = typer.Option(
        None,
        "--output",
        "-o",
        help="Write here. Markdown prints when omitted; a PDF goes to comparison.pdf.",
    ),
    locale: str | None = typer.Option(
        None, "--locale", help="Language (default: the first run's)."
    ),
    log_level: str = typer.Option("WARNING", "--log-level"),
) -> None:
    """Compare runs as a document: why they differ, and each run's numbers.

    The written counterpart of `race`: the same explanation the dashboard's
    comparison view gives, with every run's grade, final and best value.
    """
    _configure_logging(log_level)
    store = _open_store(get_settings())
    from epochix.exporters.compare_export import (
        build_comparison_markdown,
        build_comparison_pdf,
    )

    if fmt not in ("md", "pdf"):
        typer.echo(f"  Unknown format {fmt!r}: use md or pdf.", err=True)
        raise typer.Exit(1)
    try:
        if fmt == "pdf":
            data = build_comparison_pdf(list(run_ids), store, locale=locale)
        else:
            text = build_comparison_markdown(list(run_ids), store, locale=locale)
    except ValueError as exc:
        typer.echo(f"  Cannot compare these runs: {exc}", err=True)
        raise typer.Exit(1) from None
    if fmt == "pdf":
        target = output or Path("comparison.pdf")
        target.write_bytes(data)
        typer.echo(f"  Comparison -> {target}")
        return
    if output is None:
        typer.echo(console_safe(text))
    else:
        output.write_text(text, encoding="utf-8")
        typer.echo(f"  Comparison -> {output}")


@app.command("prune")
def cmd_prune(
    older_than: str = typer.Option("30d", "--older-than", help="Delete runs older than N days."),
    dry_run: bool = typer.Option(False, "--dry-run", help="List what would be deleted."),
    log_level: str = typer.Option("WARNING", "--log-level"),
) -> None:
    """Delete runs older than a given age."""
    import re
    from datetime import datetime, timedelta

    _configure_logging(log_level)
    m = re.fullmatch(r"(\d+)d", older_than.strip())
    if not m:
        typer.echo("--older-than must be like '30d'", err=True)
        raise typer.Exit(1)
    days = int(m.group(1))
    cutoff = datetime.now(tz=UTC) - timedelta(days=days)

    settings = get_settings()
    store = _open_store(settings)
    # Every run: list_runs is newest first, so a cap left out exactly the
    # oldest — the ones this command exists to delete.
    runs = store.list_runs(limit=None)
    to_delete = [r for r in runs if r.started_at.replace(tzinfo=UTC) < cutoff]

    if not to_delete:
        typer.echo("Nothing to prune.")
        return

    for run in to_delete:
        typer.echo(f"  {'[dry-run] ' if dry_run else ''}Deleting {run.id}  {run.started_at}")
        if not dry_run:
            store.delete_run(run.id)

    if not dry_run:
        typer.echo(f"  Pruned {len(to_delete)} run(s).")


@app.command("demo")
def cmd_demo(
    name: str = typer.Argument(
        "seq2seq",
        help="Which bundled demo to load: seq2seq · yolov8 · keras.",
    ),
    port: int = typer.Option(7860, "--port", "-p", help="Server port."),
    headless: bool = typer.Option(False, "--headless", help="Do not open the browser."),
    locale: str = typer.Option(
        "en", "--locale", "-L", help="Language for the story and exports (en, fa, fr)."
    ),
    log_level: str = typer.Option("INFO", "--log-level"),
) -> None:
    """Visualise a bundled demo log — no training of your own needed.

    Newcomers can see the dashboard in one command. Each demo is the recorded
    output of a real training run::

        epochix demo            # seq2seq + attention, PyTorch Lightning
        epochix demo yolov8     # YOLOv8n object detection, Ultralytics
        epochix demo keras      # Keras image classifier
    """
    from importlib.resources import files

    _configure_logging(log_level)

    aliases = {
        "seq2seq": "seq2seq_attention.log",
        "yolov8": "yolov8_detection.log",
        "yolo": "yolov8_detection.log",
        "keras": "keras_image_classifier.log",
    }
    fname = aliases.get(name.lower(), name)
    demo_root = files("epochix").joinpath("_demos")
    demo_path = demo_root.joinpath(fname)
    if not demo_path.is_file():
        available = ", ".join(sorted(aliases))
        typer.secho(
            f"Demo {name!r} not found. Available: {available}",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(1)

    typer.secho(
        console_safe(f"▶ Running bundled demo: {fname}"),
        fg=typer.colors.CYAN,
    )
    # Reuse the regular `run` path so behaviour matches what users see with
    # their own logs (parsing, story engine, browser open).
    cmd_run(
        log_file=Path(str(demo_path)),
        live=False,
        tail=None,
        ssh=None,
        ssh_port=None,
        ssh_identity=None,
        ssh_opt=[],
        port=port,
        task=None,
        no_llm=True,
        headless=headless,
        json_out=False,
        export_format=None,
        # Every argument is passed explicitly. Calling a Typer command as a
        # plain function means any omitted parameter arrives as the OptionInfo
        # *descriptor* rather than its default value — `--locale` validation
        # then rejected `<typer.models.OptionInfo object>` and broke
        # `epochix demo` outright. `output` was already omitted and only
        # harmless because export_format is None here.
        output=None,
        name=f"Demo · {fname}",
        locale=_plain(locale, "en"),
        log_level=log_level,
    )


@app.command("check")
def cmd_check(
    log_file: Path = typer.Argument(..., help="Training log to inspect."),
    log_level: str = typer.Option("WARNING", "--log-level"),
) -> None:
    """Explain what epochix can and cannot read from a log - and what to add.

    Nothing is stored or served; this only reports. Use it when the dashboard
    looks empty or the grade seems wrong, to see exactly which parser matched,
    which metrics were found, and what is missing.
    """
    _configure_logging(log_level)

    if not log_file.is_file():
        typer.echo(f"No such file: {log_file}", err=True)
        raise typer.Exit(1)

    from epochix import check_advice
    from epochix.models import Counter
    from epochix.normalizer import normalize
    from epochix.parsers.architecture_parser import parse_architecture
    from epochix.parsers.base import ParserContext, counter_after
    from epochix.parsers.registry import SNIFF_SAMPLE_LINES, detect_parser
    from epochix.pipeline import _clean_line
    from epochix.story_engine import story_metric
    from epochix.story_engine.config_loader import (
        config_error,
        configured_path,
        load_grade_config,
    )
    from epochix.story_engine.messages import counter_words
    from epochix.story_engine.task_classifier import classify_task

    raw_lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
    lines = [_clean_line(ln) for ln in raw_lines]
    if not lines:
        typer.echo(check_advice.EMPTY_FILE)
        raise typer.Exit(1)

    parser = detect_parser(lines[:SNIFF_SAMPLE_LINES])
    ctx = ParserContext(run_id="check")
    # name -> [count, first, last, any_epoch]
    found: dict[str, list[float]] = {}
    seen_keys: set[str] = set()
    epochs: set[float] = set()
    # What the run counts by: 201 iterations were reported as "epochs seen 201".
    counter: Counter = "epoch"

    for i, line in enumerate(lines):
        ctx.seq = i
        slot = ctx.current_epoch
        raw_metrics = parser.parse_line(line, ctx)
        counter = counter_after(ctx, slot, counter)
        for raw in raw_metrics:
            try:
                event = normalize(raw, run_id="check")
            except ValueError:
                continue
            seen_keys.add(event.canonical_key)
            if event.epoch is not None:
                epochs.add(event.epoch)
            entry = found.get(event.canonical_key)
            if entry is None:
                found[event.canonical_key] = [1, event.value, event.value]
            else:
                entry[0] += 1
                entry[2] = event.value

    # Folds are collected during the pass and reduced at the end, so `check`
    # has to flush exactly like the pipeline does or it reports metrics the
    # real run would have and this command would not.
    flush = getattr(parser, "flush", None)
    for raw in flush(ctx) if flush is not None else []:
        try:
            event = normalize(raw, run_id="check")
        except ValueError:
            continue
        seen_keys.add(event.canonical_key)
        entry = found.get(event.canonical_key)
        if entry is None:
            found[event.canonical_key] = [1, event.value, event.value]
        else:
            entry[0] += 1
            entry[2] = event.value

    cv_folds = cast("dict[str, list[float]]", ctx.extra.get("cv_folds") or {})
    cv_candidates = cast("dict[str, dict[str, list[float]]]", ctx.extra.get("cv_candidates") or {})

    task = classify_task(seen_keys)
    arch = parse_architecture(lines)
    arrow, tick, cross, _ = console_symbols()

    typer.echo("")
    typer.echo(f"  file          {log_file}")
    typer.echo(f"  lines         {len(lines)}")
    typer.echo(f"  parser        {parser.name}")
    typer.echo(f"  task          {task.value}")
    seen = f"{counter_words('{counters}', counter)} seen"
    typer.echo(f"  {seen:<13} {len(epochs) or '-'}")
    typer.echo("")

    if found:
        typer.echo("  metrics found")
        for key in sorted(found):
            count, first, last = found[key]
            typer.echo(f"    {key:<16} {int(count):>4} values   {first:.4g} {arrow} {last:.4g}")
    else:
        typer.echo("  metrics found   (none)")
    typer.echo("")

    # Which thresholds a run of this log would be graded with. A project's
    # .epochix.yaml was documented and read by nothing for a long time; now
    # that it is read, saying so here is how a person finds out it applied.
    told_by = story_metric(task, list(found))
    thresholds_file = configured_path()
    if thresholds_file is None:
        typer.echo("  thresholds    built-in")
    else:
        typer.echo(f"  thresholds    {thresholds_file}")
        indent = " " * 16
        unusable = config_error(thresholds_file)
        grade_config = load_grade_config(thresholds_file)
        if unusable is not None:
            typer.echo(f"{indent}not used: {unusable}")
        elif grade_config is None:
            typer.echo(f"{indent}sets nothing, so the built-in thresholds apply")
        else:
            for problem in grade_config.problems:
                typer.echo(f"{indent}! {problem}")
            if told_by is not None and grade_config.bands_for(task, told_by):
                typer.echo(f"{indent}{told_by} is graded on its thresholds")
            else:
                entries = sorted([*grade_config.grade_thresholds, *grade_config.metric_thresholds])
                typer.echo(
                    f"{indent}no entry applies to this run"
                    + (f", which is told by {told_by}" if told_by else "")
                    + f" (the file sets: {', '.join(entries) or 'nothing'})"
                )
    typer.echo("")

    if cv_folds and cv_candidates:
        # A parameter search. Its candidates are separate populations, so one
        # mean across all of them answers nothing — the search exists to pick
        # a winner. Show every candidate so the choice is visible rather than
        # asserted, best first.
        folds_each = max(
            (len(v) for metrics in cv_candidates.values() for v in metrics.values()), default=0
        )
        typer.echo(f"  cross-validation  ({len(cv_candidates)} candidates x {folds_each} folds)")
        # Ranked by the same code the exports use, so both name one winner.
        for r in cross_validation.summarise({"folds": cv_folds, "candidates": cv_candidates}):
            spread = f"+/- {r.std:.4g}" if r.std is not None else ""
            mark = "  <- charted" if r.chosen else ""
            typer.echo(f"    {r.metric:<10} {r.mean:<8.4g} {spread:<14} {r.setting}{mark}")
        typer.echo("    only the winning candidate is charted; fold order carries no meaning.")
        typer.echo("")
    elif cv_folds:
        # The spread across folds is the reason to cross-validate at all, and
        # it is the one thing a mean cannot tell you. Charting the folds in
        # finishing order would imply a trend they do not have, so this is
        # where they get reported.
        typer.echo("  cross-validation")
        for key in sorted(cv_folds):
            values = cv_folds[key]
            if len(values) < 2:
                continue
            typer.echo(
                f"    {key:<16} {len(values):>4} folds    "
                f"{fmean(values):.4g} +/- {stdev(values):.4g}   "
                f"(min {min(values):.4g}, max {max(values):.4g})"
            )
        typer.echo("    fold order carries no meaning, so no trend is charted.")
        typer.echo("")

    # ── actionable gaps ──────────────────────────────────────────────────────
    problems: list[str] = []

    if not found:
        problems.append(check_advice.for_cli(check_advice.NOTHING_RECOGNISED))
    elif task is TaskType.CUSTOM:
        # Name what the run is actually told by. This said "graded on how much
        # its loss improved" to a log with no loss in it, and listed F1 and
        # MAE as the way to "a real grade" — both are graded on improvement.
        example = (
            '        print(f"Epoch {epoch}/{total} train_loss={loss:.4f} val_accuracy={acc:.4f}")'
        )
        if told_by is None:
            problems.append(
                check_advice.for_cli(
                    check_advice.NOT_A_SCORE,
                    names=", ".join(sorted(found)),
                    verb="is" if len(found) == 1 else "are",
                )
            )
        else:
            problems.append(
                "No task-defining metric (accuracy / AUC / mAP50 / R2 / perplexity ...),\n"
                f"      so the run is told by {told_by} and graded on how much it improved\n"
                "      rather than on a fixed scale. Log one for a grade that says how\n"
                "      good the model is, e.g.\n" + example
            )
    elif task is TaskType.REGRESSION and not (seen_keys & {"R2", "val_R2"}):
        problems.append(
            "No R2, so the grade reflects how much the error IMPROVED, not how\n"
            "      good the model is. MAE and RMSE are in your target's units - an\n"
            "      MAE of 9.8 is excellent for house prices and terrible for a\n"
            "      probability - so they cannot be scored on an absolute scale.\n"
            "      R2 can: log it for a grade that means something.\n"
            '        print(f"R2: {r2_score(y_true, y_pred):.4f}")'
        )

    if found and not epochs and all(entry[0] == 1 for entry in found.values()):
        problems.append(
            "Every metric was measured once, so this is a result rather than a\n"
            "      training run - there is no curve, no best epoch and no overfitting\n"
            "      to detect. The grade still reflects the numbers. To get a story\n"
            "      about how the model learned, log a value per epoch."
        )
    elif not epochs:
        problems.append(
            "No epoch numbers were found, so the progress bar cannot advance.\n"
            '      Include the epoch on the metric line: "Epoch 3/20 ..." or "epoch=3".'
        )

    if not arch:
        problems.append(
            "No model architecture - the Network panel will stay empty.\n"
            "      Either print the model summary once at the start (Keras\n"
            "      model.summary(), torchinfo, or plain print(model)), or use the SDK:\n"
            "        from epochix.sdk import LiveReporter\n"
            "        with LiveReporter(model=model) as r: r.log(...)"
        )

    if problems:
        typer.echo("  to improve this run")
        for p in problems:
            typer.echo(f"    {cross} {p}")
    else:
        typer.echo(f"  {tick} everything epochix needs is present ({len(arch)} layers detected)")
    typer.echo("")


@app.command("doctor")
def cmd_doctor() -> None:
    """Print diagnostics to paste into a bug report.

    Deliberately reports only what is needed to reproduce a problem: versions,
    which optional extras resolve, whether the dashboard bundle shipped, and
    how many runs the database holds. No run names, no file paths, no log
    contents — a run name comes from a log file and is not ours to publish.
    """
    import platform
    import sys

    # Not importlib.metadata: beside an older installed copy it reports that
    # copy's number (0.5.94 from a 0.7.22 tree) — wrong in a bug report.
    from epochix import __version__

    lines: list[str] = ["<!-- epochix doctor -->", "```"]
    lines.append(f"epochix        {__version__}")
    lines.append(f"python         {sys.version.split()[0]} ({platform.python_implementation()})")
    lines.append(f"platform       {platform.system()} {platform.release()} {platform.machine()}")

    # Capabilities, not extras. GIF and PDF ship in the base install now, so
    # their libraries are listed to prove they are THERE — doctor kept probing
    # weasyprint after PDF moved to fpdf2 and reported "PDF export unavailable"
    # while PDF worked, which is the exact false statement this tool exists to
    # avoid. Only `llm` is genuinely optional.
    for extra, module, what in (
        ("gif", "PIL", "animated GIF export"),
        ("pdf", "fpdf", "PDF export"),
        ("llm", "httpx", "LLM fallback parser"),
    ):
        try:
            __import__(module)
            state = "installed"
        except ImportError:
            state = f"MISSING - {what} unavailable (pip install 'epochix[{extra}]')"
        except Exception as exc:  # noqa: BLE001
            # `doctor` is what you run WHEN SOMETHING IS WRONG, so it must not
            # be the thing that breaks. weasyprint imports cleanly from pip and
            # then raises OSError loading GTK — that took the whole command down
            # with a traceback on exactly the machine someone would run it on.
            # Report the broken import as a finding; that IS the diagnosis.
            state = f"BROKEN - installed but fails to import: {type(exc).__name__}: {exc}"
            state = console_safe(state.replace("\n", " "))[:160]
        lines.append(f"extra {extra:<10} {state}")

    lines.extend(_accelerator_report())

    # The dashboard is vendored into the wheel at release time. When it is
    # absent every HTML export and the whole web UI 501s, which reads like a
    # server fault and is not one.
    dist = Path(__file__).resolve().parent / "_frontend" / "dist" / "index.html"
    bundled = "bundled" if dist.is_file() else "MISSING (index.html not vendored)"
    lines.append(f"dashboard      {bundled}")

    settings = get_settings()
    try:
        store = _open_store(settings)
        runs = store.list_runs(limit=1000)
        total = len(runs) if isinstance(runs, list) else 0
        lines.append(f"database       ok, {total} run(s)")
    except Exception as exc:
        lines.append(f"database       ERROR {type(exc).__name__}: {exc}")

    lines.append("```")
    lines.append("")
    lines.append("Report a problem: https://github.com/Epochix-dev/epochix/issues/new")
    lines.append("If a number or a sentence looks WRONG rather than broken, say so -")
    lines.append("that is the kind of bug this project most wants to hear about.")
    typer.echo("\n".join(lines))


def _accelerator_report() -> list[str]:
    """Which accelerator is active, and does activation capture work on it?

    Activation capture uses PyTorch/Keras forward hooks. Those are part of the
    framework, not a vendor API, so nothing in it is CUDA-specific and there is
    no device gating anywhere in the SDK. It should therefore work on Apple MPS
    and AMD ROCm exactly as it does on CUDA.

    "Should" is the problem. Nobody has run it on those backends, and an
    untested path is not a supported one. Rather than guess in either
    direction, this runs the real capturer on a two-layer model on whatever
    device is actually present and reports what came back. On an unverified
    backend it also asks for the result, because that report is the only thing
    standing between "should work" and "known to work".
    """
    out: list[str] = []
    try:
        import torch
    except ImportError:
        out.append("accelerator    n/a (PyTorch not installed)")
        return out
    except Exception as exc:  # noqa: BLE001
        out.append(f"accelerator    ERROR importing torch: {type(exc).__name__}: {exc}")
        return out

    backend = "cpu"
    detail = ""
    try:
        if torch.cuda.is_available() and torch.cuda.device_count():
            # ROCm builds report themselves through the cuda namespace, so the
            # version string is what tells the two apart.
            backend = "rocm" if getattr(torch.version, "hip", None) else "cuda"
            detail = torch.cuda.get_device_name(0)
        elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            backend = "mps"
            detail = "Apple Silicon"
        elif getattr(torch, "xpu", None) is not None and torch.xpu.is_available():
            backend = "xpu"
            detail = "Intel"
    except Exception as exc:  # noqa: BLE001 - detection must never be the fault
        detail = f"(detection failed: {type(exc).__name__})"

    out.append(f"torch          {torch.__version__}")
    out.append(f"accelerator    {backend}{'  ' + detail if detail else ''}")

    try:
        from epochix.sdk.activations import ActivationCapturer

        model = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.ReLU(), torch.nn.Linear(8, 2))
        device = torch.device(backend if backend in {"cuda", "mps", "xpu"} else "cpu")
        model.to(device)
        cap = ActivationCapturer(model, hz=1000.0, gradients=True)
        model(torch.randn(4, 8, device=device)).pow(2).mean().backward()
        captured = sum(1 for v in cap.snapshot().values() if v.get("mag", 0.0) > 0.0)
        cap.remove()
    except Exception as exc:  # noqa: BLE001
        out.append(f"activations    ERROR {type(exc).__name__}: {console_safe(str(exc))[:100]}")
        captured = -1

    if captured > 0:
        out.append(f"activations    working ({captured} of 2 layers captured)")
    elif captured == 0:
        out.append("activations    NO LAYERS CAPTURED - the Network panel will not animate")

    if backend in _UNVERIFIED_BACKENDS:
        # Unconditional, including after an error. Gating this on success hid
        # the invitation in exactly the case worth hearing about: capture
        # failing on a backend nobody has tried.
        out.append(f"               {backend} is not verified by us - please report the line above")

    return out


@app.command("config")
def cmd_config(
    action: str = typer.Argument(..., help="show | set"),
    key: str | None = typer.Argument(None, help="Config key."),
    value: str | None = typer.Argument(None, help="Config value."),
) -> None:
    """Show or set configuration values.

    Config is read from environment variables (EPOCHIX_*) or a .env file.
    Use ``set`` to write to .env in the current directory.
    """
    if action == "show":
        for field, val in get_settings().model_dump().items():
            # `config show` is what gets pasted into a bug report.
            shown = "(set, hidden)" if field in _SECRET_SETTINGS and val else repr(val)
            typer.echo(f"  {field} = {shown}")
    elif action == "set":
        if key is None or value is None:
            typer.echo("Usage: epochix config set <key> <value>", err=True)
            raise typer.Exit(1)
        _config_set(key, value)
    else:
        typer.echo(f"Unknown action: {action!r}. Use 'show' or 'set'.", err=True)
        raise typer.Exit(1)


_SECRET_SETTINGS = frozenset({"auth_token", "llm_key"})


def _config_set(key: str, value: str) -> None:
    """Write one setting to ./.env, or refuse and write nothing.

    Every value written here is read back by every later command run from this
    folder, so it is checked first: an unknown key was written and read by
    nothing, and a value that does not validate (``port abc``) made every
    command there fail on start.
    """
    from pydantic import ValidationError

    # Accept both "port" and "EPOCHIX_PORT" — blindly prefixing turned the
    # latter into EPOCHIX_EPOCHIX_PORT, a key nothing ever reads.
    field = key.lower().removeprefix("epochix_")
    if field not in Settings.model_fields:
        typer.echo(
            f"  Unknown setting {key!r}. Settings: {', '.join(Settings.model_fields)}.",
            err=True,
        )
        raise typer.Exit(1)
    if "\n" in value or "\r" in value:
        typer.echo("  A setting's value must be one line.", err=True)
        raise typer.Exit(1)
    try:
        # Without the .env being replaced, so a bad line there can be fixed.
        candidate: dict[str, Any] = {"_env_file": None, field: value}
        Settings(**candidate)
    except ValidationError as exc:
        typer.echo(f"  Not set: {_settings_problem(exc)}", err=True)
        raise typer.Exit(1) from None

    env_key = f"EPOCHIX_{field.upper()}"
    env_path = Path(".env")
    lines = env_path.read_text(encoding="utf-8").splitlines() if env_path.exists() else []
    new_line = f"{env_key}={value}"

    def names(line: str) -> bool:
        # The reader matches names in any case, with `export ` and spaces
        # around `=`; a line written any of those ways is this setting's.
        name = line.split("=", 1)[0].strip()
        return "=" in line and name.removeprefix("export ").strip().upper() == env_key

    at = next((i for i, line in enumerate(lines) if names(line)), None)
    if at is None:
        lines.append(new_line)
    else:
        lines[at] = new_line
        # A second line for the same name would decide the value instead.
        lines = [ln for i, ln in enumerate(lines) if i <= at or not names(ln)]
    env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    shown = "(hidden)" if field in _SECRET_SETTINGS else value
    typer.echo(f"  Set {env_key}={shown}  (in {env_path})")


def _settings_problem(exc: Exception) -> str:
    """One line per invalid setting, naming it as the user would write it."""
    from pydantic import ValidationError

    if not isinstance(exc, ValidationError):
        return str(exc)
    out = []
    for err in exc.errors():
        loc = ".".join(str(p) for p in err["loc"])
        msg = str(err["msg"]).removeprefix("Value error, ")
        out.append(f"EPOCHIX_{loc.upper()}: {msg}" if loc else msg)
    return "; ".join(out)


# ------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------


def _open_store(settings: Settings) -> RunStore:
    from epochix.store.sqlite_store import RunStore

    return RunStore(db_path=settings.db)


# ------------------------------------------------------------------
# Console entry point
# ------------------------------------------------------------------


@app.command("import-tensorboard")
def cmd_import_tensorboard(
    logdir: Path = typer.Argument(..., help="TensorBoard log directory (events.out.tfevents.*)."),
    port: int = typer.Option(7860, "--port", "-p", help="Server port."),
    name: str | None = typer.Option(None, "--name", "-n", help="Run name.", show_default=False),
    headless: bool = typer.Option(False, "--headless", help="Do not open the browser."),
    log_level: str = typer.Option("WARNING", "--log-level"),
) -> None:
    """Turn an existing TensorBoard logdir into an epochix story.

    Needs no account and no network: the scalars are read straight off disk.
    """
    _configure_logging(log_level)
    if not logdir.exists():
        typer.echo(f"Error: logdir not found: {logdir}", err=True)
        raise typer.Exit(1)

    # The importer starts its own server through LiveReporter, so a busy port
    # is a bind failure inside a background asyncio task — surfacing as a raw
    # uvicorn traceback and SystemExit(3). `run` has guarded this since 0.5.32;
    # these commands were added without it, and the likeliest reason 7860 is
    # taken is that the user already has an epochix dashboard open.
    _require_free_port(get_settings().host, port)

    from epochix.integrations.tensorboard_import import import_tensorboard

    try:
        runs = import_tensorboard(logdir, port=port, open_browser=not headless, run_name=name)
    except ImportError as exc:
        typer.echo(f"  {exc}", err=True)
        raise typer.Exit(1) from None
    if not runs:
        typer.echo(
            "  No scalar events found. Point this at the directory holding "
            "events.out.tfevents.* files.",
            err=True,
        )
        raise typer.Exit(1)
    typer.echo(f"  Imported {len(runs)} run(s) from {logdir}")


@app.command("import-wandb")
def cmd_import_wandb(
    run_ref: str = typer.Argument(
        ...,
        help="A local wandb/ path (no account needed), or 'entity/project/run_id'.",
    ),
    port: int = typer.Option(7860, "--port", "-p", help="Server port."),
    api_key: str | None = typer.Option(
        None,
        "--api-key",
        help="W&B API key. Falls back to the WANDB_API_KEY environment variable.",
        show_default=False,
    ),
    headless: bool = typer.Option(False, "--headless", help="Do not open the browser."),
    log_level: str = typer.Option("WARNING", "--log-level"),
) -> None:
    """Turn an existing Weights & Biases run into an epochix story.

    Give it a PATH — your wandb/ directory, one run directory inside it, or a
    .wandb file — and everything is read off local disk: no account, no key,
    no network. Give it 'entity/project/run_id' instead and it fetches from
    the W&B API, which does need credentials.
    """
    _configure_logging(log_level)

    # A path that exists is a local run: read it off disk, no credentials.
    # This is the common case for anyone who already has a wandb/ directory,
    # and it is checked first so the account-only path is the fallback rather
    # than the entry price.
    _require_free_port(get_settings().host, port)

    local = Path(run_ref)
    if local.exists():
        from epochix.integrations.wandb_import import import_wandb_dir

        try:
            ids = import_wandb_dir(local, port=port, open_browser=not headless)
        except (FileNotFoundError, ImportError) as exc:
            typer.echo(f"  {exc}", err=True)
            raise typer.Exit(1) from None
        if not ids:
            typer.echo(f"  No run history found under {local}.", err=True)
            raise typer.Exit(1)
        typer.echo(f"  Imported {len(ids)} run(s) from {local}")
        return

    parts = run_ref.split("/")
    if len(parts) != 3 or not all(parts):
        typer.echo(
            f"Error: expected 'entity/project/run_id', got {run_ref!r}.",
            err=True,
        )
        raise typer.Exit(2)
    entity, project, run_id = parts

    from epochix.integrations.wandb_import import import_wandb

    try:
        imported = import_wandb(
            entity=entity,
            project=project,
            run_id=run_id,
            port=port,
            open_browser=not headless,
            api_key=api_key,
        )
    except ImportError as exc:
        typer.echo(f"  {exc}", err=True)
        raise typer.Exit(1) from None
    if imported is None:
        typer.echo(f"  No history found for {run_ref}.", err=True)
        raise typer.Exit(1)
    typer.echo(f"  Imported {run_ref} as {imported}")


# Real subcommands. Anything else in first position is treated as a log file
# and routed to the implicit ``run`` command, so both of these work:
#   epochix train.log          (shorthand → `run train.log`)
#   epochix --live             (shorthand → `run --live`)
#   epochix serve --port 8000  (dispatches the serve subcommand)
def _subcommand_names() -> frozenset[str]:
    """Names of every registered subcommand, read from the Typer app itself.

    This used to be a hardcoded set, so a newly added command was silently
    unreachable — the router treated its name as a log-file path and handed it
    to ``run`` ("Got unexpected extra argument"). Deriving it means adding a
    command is enough.
    """
    names: set[str] = set()
    for cmd in app.registered_commands:
        if cmd.name:
            names.add(cmd.name)
        elif cmd.callback is not None:
            names.add(cmd.callback.__name__.removeprefix("cmd_").replace("_", "-"))
    return frozenset(names)


# Derived once at import — after every @app.command above has registered.
_SUBCOMMANDS = _subcommand_names()


def main_entry() -> None:
    """Console-script entry point (``epochix``).

    Typer cannot mix a positional argument on the group callback with
    subcommands without the subcommand name being swallowed as that argument.
    To keep the friendly ``epochix <log>`` shorthand *and* working
    subcommands, we route any invocation whose first positional token is not a
    known subcommand to the default ``run`` command.
    """
    harden_streams()
    argv = sys.argv[1:]

    # No args, or a top-level help flag → let Typer show the group help.
    if not argv or argv[0] in ("-h", "--help"):
        app()
        return

    # `--version` is the first thing many people type. With no subcommand it
    # was routed to `run`, which answered "No such option: --version" under a
    # "Usage: epochix run" banner.
    if argv[0] in ("-V", "--version"):
        from epochix import __version__

        typer.echo(f"epochix {__version__}")
        return

    first_positional = next((a for a in argv if not a.startswith("-")), None)
    if first_positional not in _SUBCOMMANDS:
        sys.argv = [sys.argv[0], "run", *argv]

    from pydantic import ValidationError

    try:
        app()
    except ValidationError as exc:
        # A setting that does not validate — in the environment or in this
        # folder's .env — stopped every command with a page of traceback.
        if exc.title != Settings.__name__:
            raise
        typer.secho(f"epochix: {_settings_problem(exc)}", fg=typer.colors.RED, err=True)
        typer.echo(
            "  Settings come from EPOCHIX_* environment variables and ./.env; "
            "see `epochix config set --help`.",
            err=True,
        )
        raise SystemExit(1) from None


if __name__ == "__main__":
    main_entry()
