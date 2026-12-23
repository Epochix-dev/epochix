"""Photograph the dashboard's panels for the landing page's feature cards.

    uv run --extra dev --with pillow python scripts/site_shots.py [--channel msedge]

Every picture on epochix.dev is the real dashboard on a real run: this serves
``demo/keras_image_classifier.log`` (a recording, see demo/README.md) on a
database of its own and saves each panel in light and dark, at twice the size
the page shows it, into ``docs/_assets/panels``.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "demo" / "keras_image_classifier.log"
OUT = ROOT / "docs" / "_assets" / "panels"
PORT = "7899"
# Picture: the panel, and the window width that lays it out as wide as its card.
PANELS = {
    "explain": (".panel-educational", 1026),
    "grade": ("#journey-panel", 1280),
    "network": ("#hero-panel", 1100),
    "diagnostics": (".panel-diagnostics", 1026),
    "warning": ("#warning-strip", 1026),
}


@contextlib.contextmanager
def dashboard() -> Iterator[str]:
    """The demo run's page on a server of its own."""
    epochix = [sys.executable, "-m", "epochix"]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        env = {
            **os.environ,
            "EPOCHIX_DB": str(Path(tmp) / "runs.db"),
            "EPOCHIX_PORT": PORT,
            "EPOCHIX_OPEN_BROWSER": "false",
            "EPOCHIX_GRADE_CONFIG": "off",
        }
        told = subprocess.run(
            [*epochix, str(LOG)],
            env=env,
            capture_output=True,
            encoding="utf-8",
            stdin=subprocess.DEVNULL,
            timeout=60,
            check=True,
        ).stdout
        url = re.search(r"http://\S{1,80}/v/\w{1,64}", told)
        if not url:
            raise SystemExit(f"epochix named no dashboard:\n{told}")
        server = subprocess.Popen([*epochix, "serve", "--port", PORT], env=env)
        try:
            for _ in range(80):
                with socket.socket() as s:
                    if s.connect_ex(("127.0.0.1", int(PORT))) == 0:
                        break
                time.sleep(0.25)
            yield url[0]
        finally:
            server.terminate()
            server.wait(10)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channel", help="an installed browser to use, such as msedge")
    channel = parser.parse_args().channel
    OUT.mkdir(parents=True, exist_ok=True)
    with dashboard() as url, sync_playwright() as pw:
        browser = pw.chromium.launch(channel=channel)
        for theme in ("light", "dark"):
            context = browser.new_context(
                viewport={"width": 1280, "height": 1100},
                device_scale_factor=2,
                color_scheme=theme,
                reduced_motion="reduce",
            )
            context.add_init_script(f"localStorage.setItem('ms-theme', '{theme}')")
            page = context.new_page()
            page.goto(url, wait_until="domcontentloaded")
            page.wait_for_selector("#grade-letter")
            # The top bar is fixed and would cover a panel scrolled under it.
            page.add_style_tag(content="#app-topbar { visibility: hidden }")
            for name, (panel, width) in PANELS.items():
                page.set_viewport_size({"width": width, "height": 1100})
                target = page.locator(panel).first
                target.scroll_into_view_if_needed()
                page.wait_for_timeout(1500)
                picture = Image.open(io.BytesIO(target.screenshot())).convert("RGB")
                picture.save(OUT / f"{name}-{theme}.webp", quality=88, method=6)
                print(f"{name}-{theme}: {picture.width}x{picture.height}")
            context.close()
        browser.close()


if __name__ == "__main__":
    main()
