"""Pydantic AI Gemini runtime and shared token helpers.

Every model call in the pipeline uses ``get_model``, ``run_agent``,
and ``track_usage``. The ledger totals are what the run log and the
cost line report.
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any

from google.genai import types
from pydantic_ai import Agent, UsageLimits
from pydantic_ai.capabilities import RetryOnModelErrors
from pydantic_ai.messages import UploadedFile
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.providers.google import GoogleProvider
from pydantic_ai.usage import RunUsage

import config

logger = logging.getLogger(__name__)

_LEDGER = "_ledger"
_LOCK = "_lock"
_PROVIDER: GoogleProvider | None = None


def api_key() -> str:
    """Return GEMINI_API_KEY, or raise when it is missing."""
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not set. Add it to the .env file.")
    return key


def get_provider() -> GoogleProvider:
    """Return the shared Gemini API provider."""
    global _PROVIDER
    if _PROVIDER is None:
        _PROVIDER = GoogleProvider(api_key=api_key())
    return _PROVIDER


def get_model() -> GoogleModel:
    """Return a GoogleModel for the model selected on this run."""
    return GoogleModel(config.active_model(), provider=get_provider())


def retry_capability() -> RetryOnModelErrors:
    """Retry transient model errors with the configured attempt count."""
    return RetryOnModelErrors(
        max_attempts=config.RETRY_ATTEMPTS,
        initial_delay=1.0,
        max_delay=8.0,
    )


def upload_pdf(pdf_path: Path) -> UploadedFile:
    """Upload a PDF and wait until Gemini can read it."""
    client = get_provider().client
    uploaded = client.files.upload(file=str(pdf_path))
    while uploaded.state != types.FileState.ACTIVE:
        time.sleep(config.FILE_POLL_SECONDS)
        uploaded = client.files.get(name=uploaded.name)
    if not uploaded.uri:
        raise RuntimeError(f"Gemini did not return a URI for {pdf_path.name}")
    logger.info("Full memorandum available: %s", pdf_path.name)
    return UploadedFile(
        file_id=uploaded.uri,
        provider_name="google",
        media_type=uploaded.mime_type or "application/pdf",
    )


def price_tokens(
    input_tokens: int,
    output_tokens: int,
    cached_tokens: int = 0,
) -> float:
    """Price one set of token counts at the configured per-million rates.

    ``cached_tokens`` is the portion of ``input_tokens`` billed at the
    cached-input rate. The remainder is billed at the input rate.

    Args:
        input_tokens: Prompt tokens, including any cached prefix.
        output_tokens: Generated tokens.
        cached_tokens: Cached part of ``input_tokens``.

    Returns:
        Estimated dollar cost of this call.
    """
    cached = min(max(cached_tokens, 0), max(input_tokens, 0))
    fresh = input_tokens - cached
    return (
        (fresh / 1_000_000) * config.INPUT_RATE
        + (cached / 1_000_000) * config.CACHE_INPUT_RATE
        + (output_tokens / 1_000_000) * config.OUTPUT_RATE
    )


def _call_counts(item: tuple) -> tuple[int, int, int]:
    """Return input, output, and cached input for one ledger row.

    A row written before cached tokens were recorded has two counts.
    That row is treated as having no cached tokens.
    """
    cached = item[2] if len(item) > 2 else 0
    return int(item[0]), int(item[1]), int(cached)


def _usage_counts(usage: object) -> tuple[int, int, int]:
    """Read input, output, and cached tokens from a usage object."""
    if isinstance(usage, RunUsage) or hasattr(usage, "input_tokens"):
        input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
        output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
        cached_tokens = int(getattr(usage, "cache_read_tokens", 0) or 0)
        return input_tokens, output_tokens, cached_tokens
    input_tokens = int(getattr(usage, "total_input_tokens", 0) or 0)
    output_tokens = int(getattr(usage, "total_output_tokens", 0) or 0)
    cached_tokens = int(getattr(usage, "total_cached_tokens", 0) or 0)
    return input_tokens, output_tokens, cached_tokens


def track_usage(token_usage: dict, usage: object, desc: str = "oops") -> None:
    """Record input, cached input, and output tokens for one agent run.

    The latest count for ``desc`` is stored on that key. Every call is also
    appended to an internal ledger so repeated labels still count in the total.
    Each call is logged with its own input, cached input, output, and cost.
    Cached tokens are the portion of the prompt billed at the cache rate.
    When the ledger carries a ``_lock``, concurrent callers take that lock.
    """
    source = usage if hasattr(usage, "input_tokens") else getattr(usage, "usage", usage)
    input_tokens, output_tokens, cached_tokens = _usage_counts(source)
    lock = token_usage.get(_LOCK)

    def record() -> None:
        """Store this call and log its own estimated cost."""
        token_usage[desc] = (input_tokens, output_tokens, cached_tokens)
        ledger = token_usage.setdefault(_LEDGER, [])
        ledger.append((input_tokens, output_tokens, cached_tokens))
        logger.info(
            "LLM call %s input tokens: %s cached tokens: %s "
            "output tokens: %s estimated cost: $%.4f",
            desc,
            input_tokens,
            cached_tokens,
            output_tokens,
            price_tokens(input_tokens, output_tokens, cached_tokens),
        )
        return None

    if lock is None:
        record()
        return None
    with lock:
        record()
    return None


def track_tokens(token_usage: dict, response: object, desc: str = "oops") -> None:
    """Record tokens from a pydantic-ai result or a usage-bearing response."""
    usage = getattr(response, "usage", response)
    track_usage(token_usage, usage, desc)
    return None


def estimate_token_cost(token_usage: dict) -> tuple[int, int, float]:
    """Sum every recorded call and price it at the configured per-million rates.

    Returns:
        Total input tokens, total output tokens, and estimated dollar cost.
    """
    ledger = token_usage.get(_LEDGER, [])
    counts = [_call_counts(item) for item in ledger]
    input_tokens = sum(item[0] for item in counts)
    output_tokens = sum(item[1] for item in counts)
    cost = sum(price_tokens(*item) for item in counts)
    return input_tokens, output_tokens, cost


def log_token_usage(token_usage: dict) -> None:
    """Log per-call counts, input and output totals, and the estimated cost."""
    visible = {
        key: value
        for key, value in token_usage.items()
        if key not in (_LEDGER, _LOCK)
    }
    input_tokens, output_tokens, cost = estimate_token_cost(token_usage)
    cached_tokens = sum(
        _call_counts(item)[2] for item in token_usage.get(_LEDGER, [])
    )
    logger.info(
        "Token usage:\n%s",
        json.dumps(
            {key: list(value) for key, value in visible.items()},
            indent=2,
        ),
    )
    logger.info("Total input tokens: %s", input_tokens)
    logger.info("Total cached input tokens: %s", cached_tokens)
    logger.info("Total output tokens: %s", output_tokens)
    logger.info(
        "Estimated cost: $%.2f (input $%.2f per million, "
        "cached input $%.3f per million, output $%.2f per million)",
        cost,
        config.INPUT_RATE,
        config.CACHE_INPUT_RATE,
        config.OUTPUT_RATE,
    )
    return None


def run_agent(
    agent: Agent[Any, Any],
    prompt: str | list,
    token_usage: dict,
    label: str,
    *,
    deps: object | None = None,
    usage_limits: UsageLimits | None = None,
):
    """Run one agent synchronously and record its token use.

    The pipeline stays synchronous. pydantic-ai runs the event loop
    inside ``run_sync``. Transient model errors retry through
    ``RetryOnModelErrors``.
    """
    result = agent.run_sync(
        prompt,
        model=get_model(),
        deps=deps,
        usage_limits=usage_limits,
        capabilities=[retry_capability()],
    )
    track_usage(token_usage, result.usage, label)
    return result
