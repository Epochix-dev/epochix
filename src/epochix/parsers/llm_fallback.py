"""LLM fallback parser — Ollama / OpenAI batch extraction.

This parser is the last resort for log formats that none of the
regex-based parsers can handle.  It batches lines into blocks of up to
``BLOCK_LINES`` and submits them to a local Ollama instance (or OpenAI
if configured) asking for a JSON list of ``{key, value, epoch}`` objects.

Opt-in only — **never enabled by default**.  Users must set either:
- ``EPOCHIX_LLM_URL`` (Ollama endpoint, e.g. ``http://localhost:11434``)
- ``EPOCHIX_LLM_KEY`` (OpenAI API key)

in their environment or ``.epochix.yaml`` config.

Usage::

    from epochix.parsers.llm_fallback import LLMFallbackParser
    # Register with the global registry:
    from epochix.parsers.registry import register_parser
    register_parser(LLMFallbackParser)
"""

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request
from typing import Any

from epochix.models import RawMetric
from epochix.parsers.base import ParserContext

logger = logging.getLogger(__name__)

BLOCK_LINES = 20  # Lines submitted per LLM call

# Seconds to wait for a local model's answer. A run's first block is the
# model's first call, which loads it: with Ollama just started, an 8B model
# (gemma4:e4b, 9.6 GB) did not answer within the 30 s this was, and the block's
# metrics were dropped with only a logged warning. Loaded, it answered the same
# four-line block well inside that. A load from disk cannot be reproduced in a
# test (a reload comes from the OS file cache), so no test pins this number.
OLLAMA_TIMEOUT = 300

# Ollama/OpenAI structured-output schema. Passing the bare string "json" only
# constrains the model to *some* valid JSON, and models routinely collapse to a
# single object ({"key":…,"value":…}) instead of the array we ask for — so a
# multi-metric log came back as one object and _parse_response dropped it,
# extracting nothing. An explicit array schema forces the array.
_METRIC_ARRAY_SCHEMA: dict[str, Any] = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "key": {"type": "string"},
            "value": {"type": "number"},
            "epoch": {"type": ["number", "null"]},
        },
        "required": ["key", "value"],
    },
}
_PROMPT_TEMPLATE = """\
You are a metric extractor. I will give you lines from a machine learning training log.
Extract all numeric training metrics and return ONLY valid JSON — an array of objects.
Each object must have exactly these keys:
  "key":   metric name (string, snake_case)
  "value": numeric value (number, not string)
  "epoch": current epoch if detectable (number or null)

Return [] if no metrics are found. No explanation, no markdown, only the JSON array.

LOG LINES:
{lines}
"""


def _strip_code_fence(text: str) -> str:
    """Remove a leading/trailing markdown code fence if the model added one."""
    if not text.startswith("```"):
        return text
    lines = text.splitlines()
    # Drop the opening fence (``` or ```json) and a closing fence if present.
    lines = lines[1:]
    if lines and lines[-1].strip().startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines).strip()


_ALLOWED_LLM_SCHEMES = frozenset({"http", "https"})


def _checked_request(url: str) -> str:
    """Reject a configured endpoint that is not HTTP(S).

    ``EPOCHIX_LLM_URL`` is user-set, and ``urlopen`` honours ``file://`` — a
    typo or a hostile config file would otherwise turn "call my local model"
    into "read this path off the disk and post it into a prompt".
    """
    from urllib.parse import urlparse

    scheme = urlparse(url).scheme.lower()
    if scheme not in _ALLOWED_LLM_SCHEMES:
        raise ValueError(
            f"LLM endpoint must be http or https, got {scheme or 'no'} scheme: {url!r}"
        )
    return url


class LLMFallbackParser:
    """LLM-powered fallback parser (opt-in, requires Ollama or OpenAI)."""

    name = "llm_fallback"
    priority = 0  # even lower than universal — true last resort

    def __init__(self) -> None:
        # Env vars take precedence (the long-documented manual path); otherwise
        # fall back to Settings — but only when the fallback is actually
        # enabled, so is_available() stays False for unconfigured installs
        # (ollama_url has a localhost default that must not count as "set up").
        from epochix.config import get_settings

        settings = get_settings()
        self._llm_url = os.environ.get("EPOCHIX_LLM_URL", "")
        self._llm_key = os.environ.get("EPOCHIX_LLM_KEY", "")
        self._model = os.environ.get("EPOCHIX_LLM_MODEL", "") or settings.llm_model

        if settings.llm_enabled:
            if not self._llm_url and settings.llm_provider == "ollama":
                self._llm_url = settings.ollama_url
            if not self._llm_key and settings.llm_provider == "openai":
                self._llm_key = settings.llm_key

        self._block: list[str] = []
        self._pending: list[tuple[int, int]] = []  # (seq, block_start_seq)

    def sniff(self, sample_lines: list[str]) -> float:  # noqa: ARG002
        """Always 0 — this parser must be explicitly enabled."""
        return 0.0

    def is_available(self) -> bool:
        """Return True if an LLM backend is configured."""
        return bool(self._llm_url or self._llm_key)

    def parse_line(self, line: str, ctx: ParserContext) -> list[RawMetric]:
        """Accumulate lines; flush and call LLM every BLOCK_LINES lines."""
        self._block.append(line)
        self._pending.append((ctx.seq, ctx.seq - len(self._block) + 1))

        if len(self._block) < BLOCK_LINES:
            return []

        return self._flush(ctx)

    def flush_remaining(self, ctx: ParserContext) -> list[RawMetric]:
        """Call at end of file to process any remaining buffered lines."""
        if not self._block:
            return []
        return self._flush(ctx)

    # ── Private ───────────────────────────────────────────────────────────────

    def _flush(self, ctx: ParserContext) -> list[RawMetric]:
        block = self._block[:]
        self._block.clear()
        self._pending.clear()

        try:
            extracted = self._call_llm("\n".join(block))
        except Exception as exc:  # noqa: BLE001
            logger.warning("LLM fallback call failed: %s", exc)
            return []

        metrics: list[RawMetric] = []
        for item in extracted:
            key = str(item.get("key", "")).strip()
            raw_val = item.get("value")
            epoch = item.get("epoch")
            if not key or raw_val is None:
                continue
            try:
                value = float(raw_val)
                ep = float(epoch) if epoch is not None else ctx.current_epoch
            except (TypeError, ValueError):
                continue
            metrics.append(
                RawMetric(
                    seq=ctx.seq,
                    epoch=ep,
                    step=ctx.current_step,
                    key=key,
                    value=value,
                    parser_name=self.name,
                    confidence=0.55,  # LLM output is less reliable than regex
                )
            )
        return metrics

    def _call_llm(self, lines_text: str) -> list[dict[str, Any]]:
        """Call Ollama or OpenAI and return parsed JSON list."""
        prompt = _PROMPT_TEMPLATE.format(lines=lines_text)

        if self._llm_key:
            return self._call_openai(prompt)
        if self._llm_url:
            return self._call_ollama(prompt)
        return []

    def _call_ollama(self, prompt: str) -> list[dict[str, Any]]:
        url = self._llm_url.rstrip("/") + "/api/generate"
        payload = json.dumps(
            {
                "model": self._model,
                "prompt": prompt,
                "stream": False,
                "format": _METRIC_ARRAY_SCHEMA,
            }
        ).encode()

        req = urllib.request.Request(
            _checked_request(url),
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        # Scheme allow-listed in `_checked_request` where `req` is built;
        # bandit cannot follow that across the call, hence the marker.
        with urllib.request.urlopen(req, timeout=OLLAMA_TIMEOUT) as resp:  # nosec B310
            data = json.loads(resp.read().decode())
        raw = data.get("response", "[]")
        return self._parse_response(raw)

    def _call_openai(self, prompt: str) -> list[dict[str, Any]]:
        url = "https://api.openai.com/v1/chat/completions"
        payload = json.dumps(
            {
                "model": os.environ.get("EPOCHIX_LLM_MODEL", "gpt-4o-mini"),
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "response_format": {"type": "json_object"},
            }
        ).encode()

        req = urllib.request.Request(
            _checked_request(url),
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._llm_key}",
            },
            method="POST",
        )
        # Scheme allow-listed in `_checked_request` where `req` is built;
        # bandit cannot follow that across the call, hence the marker.
        with urllib.request.urlopen(req, timeout=30) as resp:  # nosec B310
            data = json.loads(resp.read().decode())
        raw = data["choices"][0]["message"]["content"]
        return self._parse_response(raw)

    @staticmethod
    def _parse_response(raw: str) -> list[dict[str, Any]]:
        """Parse a JSON array of metrics from an LLM response, defensively.

        Real models, even asked for "only JSON, no markdown", still sometimes
        wrap the array in a ```json fence, return a single object instead of an
        array, or nest it under a key like {"metrics": [...]}. Handle all three
        rather than dropping the extraction on the floor.
        """
        raw = _strip_code_fence(raw.strip())
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return []
        if isinstance(parsed, list):
            return [d for d in parsed if isinstance(d, dict)]
        if isinstance(parsed, dict):
            # A single metric object collapsed out of the array.
            if "key" in parsed and "value" in parsed:
                return [parsed]
            # Or the array nested under a key, e.g. {"metrics": [...]}.
            for v in parsed.values():
                if isinstance(v, list):
                    return [d for d in v if isinstance(d, dict)]
        return []
