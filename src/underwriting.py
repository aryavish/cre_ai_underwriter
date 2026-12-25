"""Autocalc underwriting from the memorandum PDF.

The calc agent reads the whole PDF and may call the Python tool.
Stored calculation lines are then sent to a report agent that has
no tools. Named calculation results are saved in the run folder.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

from pydantic_ai import Agent, RunContext, UsageLimits
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.messages import UploadedFile

import config
from src.llm_client import run_agent, upload_pdf
from src.senior_revision import append_calc_audit, execute_python_analysis

UNDERWRITING_TOOL_ROUNDS = 50
_STR_INVENTORY = "str_report_inventory"

logger = logging.getLogger(__name__)


@dataclass
class AutocalcDeps:
    """Stored results and the run folder for one autocalc pass."""

    output_dir: Path | None = None
    stored: dict[str, object] = field(default_factory=dict)
    executed: dict[tuple[str, str], str | None] = field(default_factory=dict)
    lines: list[str] = field(default_factory=list)
    sequence: int = 0


autocalc_agent: Agent[AutocalcDeps, str] = Agent(
    None,
    deps_type=AutocalcDeps,
    output_type=str,
    defer_model_check=True,
    name="autocalc",
)
report_agent: Agent[None, str] = Agent(
    None,
    output_type=str,
    defer_model_check=True,
    name="autocalc-report",
)


def write_stage_audit(directory: Path, stage_key: str, text: str) -> None:
    """Store one stage output as Markdown in the run folder."""
    safe = "".join(
        character if character.isalnum() or character in "-_" else "_"
        for character in stage_key
    )
    path = directory / f"cot_{safe or 'stage'}.md"
    path.write_text(text, encoding="utf-8")
    logger.info("Wrote underwriting stage audit %s to %s", stage_key, path)
    return None


def _log_str_reports(name: str, result: object) -> None:
    """Write each stored STR report to the run log."""
    if name != _STR_INVENTORY:
        return None
    rows = result if isinstance(result, list) else [result]
    if not rows:
        logger.info("STR report inventory: none found")
        return None
    for row in rows:
        if isinstance(row, dict):
            logger.info(
                "STR report found: %s page %s period %s",
                row.get("report", ""),
                row.get("page", ""),
                row.get("period", ""),
            )
        else:
            logger.info("STR report found: %s", row)
    return None


def _autocalc_name(analysis_name: object, fallback: str) -> str:
    """Return the stored name for one autocalc tool call."""
    if isinstance(analysis_name, str) and analysis_name.strip():
        name = analysis_name.strip()
        if name.startswith("calc_"):
            name = name[len("calc_") :]
        return name
    return fallback


def _short_error(payload: dict) -> str:
    """Return the last line of a tool error, capped for the next reply."""
    error = str(payload.get("error", "")).strip()
    lines = [line.strip() for line in error.splitlines() if line.strip()]
    text = lines[-1] if lines else "The calculation failed."
    if len(text) > 400:
        text = text[:400]
    return text


def _result_line(name: str, result: object) -> str:
    """Return one stored result as a single JSON line."""
    return json.dumps({name: result}, default=str)


def autocalc_history(lines: list[str]) -> str:
    """Return the stable lead plus each stored result, oldest first.

    A later request appends a line. It does not rewrite this text, so
    the lead and the earlier lines stay a cacheable prefix.
    """
    lead = (
        "Stored calculations follow, one JSON object per line, in order. "
        "A later line with the same name replaces the earlier line. "
        "Use any of these results in the next calculation. "
        "Call execute_python_analysis for any further calculation. "
        "When every figure you will cite is stored, "
        "reply READY and nothing else."
    )
    if not lines:
        return lead
    return lead + "\n" + "\n".join(lines)


def autocalc_report_text(history: str) -> str:
    """Keep the stored-result text and add the instruction to write."""
    return (
        history
        + "\nStored calculations are above. Write the full report "
        "now. Use these figures. Do not reply READY. Do not call a tool."
    )


@autocalc_agent.tool(name="execute_python_analysis")
def execute_python_analysis_tool(
    ctx: RunContext[AutocalcDeps],
    code: str,
    analysis_name: str | None = None,
) -> str:
    """Run Python for any calculation, as many times as needed.

    pd and np are already defined. Do not import pandas or numpy.
    compute_seasonal_tables is already defined. month is 1 through 12
    or a month name. A label such as 2025-01 is dropped. Assign the
    figures to result and set analysis_name. A successful earlier
    calculation is defined under that name in the next snippet. A
    failed calculation is not. Do not import, call globals, print the
    tables, run a shell command, or read or write files.
    """
    deps = ctx.deps
    deps.sequence += 1
    name = _autocalc_name(analysis_name, f"calculation_{deps.sequence}")
    if (name, code) in deps.executed:
        prior = deps.executed[(name, code)]
        if prior is None:
            append_calc_audit(
                deps.output_dir,
                name,
                "pass",
                deps.stored.get(name),
            )
            payload = {
                "success": True,
                "reused": True,
                "result": deps.stored.get(name),
            }
        else:
            append_calc_audit(deps.output_dir, name, "fail", prior)
            payload = {"success": False, "error": prior, "reused": True}
        logger.info("Autocalc reused stored calculation %s", name)
        return json.dumps(payload, default=str)
    payload = execute_python_analysis(
        code,
        analysis_name=name,
        output_dir=deps.output_dir,
        prior_results=deps.stored,
    )
    if payload.get("success"):
        deps.stored[name] = payload.get("result")
        deps.executed[(name, code)] = None
        deps.lines.append(_result_line(name, deps.stored[name]))
        _log_str_reports(name, deps.stored[name])
        logger.info("Autocalc returned %s for the next calculation", name)
    else:
        error = _short_error(payload)
        deps.executed[(name, code)] = error
        deps.lines.append(
            _result_line(name, {"status": "fail", "error": error})
        )
        logger.info("Autocalc calculation %s failed: %s", name, error)
    return json.dumps(payload, default=str)


def _tool_limits() -> UsageLimits:
    """Cap autocalc and senior tool loops at the previous round count."""
    return UsageLimits(request_limit=UNDERWRITING_TOOL_ROUNDS + 1)


def _report_text(output: object, missing: str) -> str:
    """Return stripped report text, or raise when the model returned none."""
    text = "" if output is None else str(output).strip()
    if not text:
        raise RuntimeError(missing)
    return text


def run_underwriting(
    token_usage: dict,
    output_dir: Path | None = None,
    include_pf_noi: bool = False,
    source_pdf: Path | None = None,
    uploaded: UploadedFile | None = None,
) -> list[str]:
    """Write the preliminary report from the memorandum PDF.

    The calc agent receives the whole PDF and the autocalc prompt. It
    exposes only the Python tool. Empty frames are passed as deps.
    After calculations are stored, the report agent writes from those
    lines and has no tools. When ``include_pf_noi`` is true, the NOI
    section is part of the same prompt and uses the memorandum as the
    dollar source.

    Args:
        token_usage: Mutable token ledger updated for each agent run.
        output_dir: Run folder for the analysis Markdown and CSVs.
        include_pf_noi: When true, add the NOI forecast from the memorandum.
        source_pdf: Whole memorandum. Required unless ``uploaded`` is set.
        uploaded: Already uploaded memorandum. Tests may pass this.

    Returns:
        A one-item list with the model report text.

    Raises:
        ValueError: If neither the PDF path nor an upload is given.
        RuntimeError: If the model returns no report or does not finish
            its calculations.
    """
    if uploaded is None:
        if source_pdf is None:
            raise ValueError("Autocalc requires the memorandum PDF.")
        uploaded = upload_pdf(source_pdf)
    prompt = config.load_prompt(config.PROMPT_MASTER_AUTOCALC)
    prompt = config.append_formatting(prompt)
    if include_pf_noi:
        prompt = config.append_year1_noi(prompt)
    opening = [uploaded, prompt]
    deps = AutocalcDeps(output_dir=output_dir)
    try:
        calc_result = run_agent(
            autocalc_agent,
            opening,
            token_usage,
            "master analysis",
            deps=deps,
            usage_limits=_tool_limits(),
        )
    except UsageLimitExceeded as exc:
        raise RuntimeError(
            "The master analysis did not finish its calculations."
        ) from exc
    if deps.stored:
        history = autocalc_history(deps.lines)
        report_prompt = [uploaded, prompt, autocalc_report_text(history)]
        report_result = run_agent(
            report_agent,
            report_prompt,
            token_usage,
            "master analysis report",
        )
        report = _report_text(
            report_result.output,
            "The master analysis did not return a report.",
        )
    else:
        report = _report_text(
            calc_result.output,
            "The master analysis did not return a report.",
        )
    if output_dir is not None:
        write_stage_audit(output_dir, "master", report)
    logger.info("Master analysis report generated")
    return [f"{report.rstrip()}\n"]
