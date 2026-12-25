"""Revise the preliminary report after the three audits.

The senior underwriter reads the report, the three audit files, and
the consensus section of the audit board, then edits the report.
That call may run Python to correct a calculation error the senior
accepts. The Python helpers in this module are also used by the
initial underwriter.
"""

from __future__ import annotations

import copy
import csv
import json
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic_ai import Agent, UsageLimits
from pydantic_ai.exceptions import UsageLimitExceeded

import config
from src import sandbox_exec
from src.llm_client import run_agent

logger = logging.getLogger(__name__)

_AUDIT_ROLES = ("financial", "market", "investment")
_CALC_AUDIT_NAME = "calc_audits_full.csv"
_AUDIT_SNIPPET = 500
# One log line describing a senior correction. Longer text is cut.
_CORRECTION_ISSUE_LIMIT = 160


# Snippets that reach the shell or the filesystem are refused.
_BLOCKED_SNIPPETS = (
    "subprocess",
    "os.system",
    "os.popen",
    "os.remove",
    "os.unlink",
    "os.rmdir",
    "os.removedirs",
    "os.exec",
    "shutil",
    "pathlib",
    "Popen",
    "open(",
    "__import__",
    "eval(",
    "exec(",
    "compile(",
    "breakpoint(",
    ".to_csv",
    ".to_excel",
    ".to_pickle",
    ".to_parquet",
    ".to_hdf",
    ".to_json",
    ".to_html",
    ".to_feather",
    ".to_stata",
    ".to_sql",
)

_RESERVED_NAMES = {
    "pd",
    "np",
    "compute_seasonal_tables",
    "result",
}


# An import statement, including one after a semicolon on the same line.
_IMPORT_STATEMENT = re.compile(
    r"(?:^|[;\n])[ \t]*"
    r"(?:import[ \t]+[A-Za-z_][\w.]*|from[ \t]+\S+[ \t]+import\b)"
)


def _without_comments(code: str) -> str:
    """Drop comments so a mention of import is not an import statement.

    A hash inside a single-quoted or double-quoted string is kept.
    """
    kept: list[str] = []
    for line in code.splitlines():
        in_single = False
        in_double = False
        cut = len(line)
        for index, char in enumerate(line):
            if char == "'" and not in_double:
                in_single = not in_single
            elif char == '"' and not in_single:
                in_double = not in_double
            elif char == "#" and not in_single and not in_double:
                cut = index
                break
        kept.append(line[:cut])
    return "\n".join(kept)


def _refused_reason(code: str) -> str | None:
    """Return why a snippet is not analysis code, or None when it is.

    A comment that mentions import is allowed. An ``import`` or
    ``from ... import`` statement is refused.
    """
    for token in _BLOCKED_SNIPPETS:
        if token in code:
            return token
    if _IMPORT_STATEMENT.search(_without_comments(code)):
        return "import"
    return None


def _plain(result: object) -> object:
    """Convert a pandas or numpy result into plain Python values."""
    if isinstance(result, pd.DataFrame):
        return result.to_dict(orient="records")
    if isinstance(result, pd.Series):
        return result.to_dict()
    if isinstance(result, np.ndarray):
        return result.tolist()
    if isinstance(result, np.generic):
        return result.item()
    return result


def _calculation_slug(analysis_name: object) -> str | None:
    """Return a file-safe calculation name, or None when it is not one.

    A leading ``calc_`` is removed so the saved file is not named twice.
    """
    if not isinstance(analysis_name, str):
        return None
    slug = analysis_name.strip()
    if slug.startswith("calc_"):
        slug = slug[len("calc_"):]
    if not slug or re.fullmatch(r"[A-Za-z0-9_]+", slug) is None:
        return None
    return slug


REQUIRED_CALCULATIONS = (
    "seasonal_subject",
    "seasonal_comp",
    "room_revenue_split",
    "historical_financials",
    "expense_metrics",
    "year1_proforma",
    "renovation_stabilization",
)


def _is_table(value: object) -> bool:
    """Return whether a value is a table rather than one record."""
    if isinstance(value, (pd.DataFrame, pd.Series, list)):
        return True
    return False # false when it is a single record


def _named_tables(result: object, analysis_name: object) -> dict[str, object]:
    """Map each calculation name to its full table.

    A dict whose keys are the required calculation names saves every
    table from one snippet. Any other result stays one named table.
    """
    if isinstance(result, dict):
        found = {}
        for key, value in result.items():
            slug = _calculation_slug(key)
            if slug in REQUIRED_CALCULATIONS and _is_table(value):
                found[slug] = value
        if found:
            return found
    slug = _calculation_slug(analysis_name)
    if slug is None:
        return {}
    return {slug: result}


def _as_frame(result: object) -> pd.DataFrame | None:
    """Turn a calculation result into a table, or None when it is empty."""
    if result is None:
        return None
    if isinstance(result, pd.DataFrame):
        return result.copy()
    if isinstance(result, pd.Series):
        return result.to_frame()
    if isinstance(result, np.ndarray):
        return pd.DataFrame({"value": result.tolist()})
    if isinstance(result, dict):
        return pd.DataFrame([result])
    if isinstance(result, list):
        if result and all(isinstance(item, dict) for item in result):
            return pd.DataFrame(result)
        return pd.DataFrame({"value": result})
    if isinstance(result, np.generic):
        return pd.DataFrame({"value": [result.item()]})
    if isinstance(result, (int, float, str, bool)):
        return pd.DataFrame({"value": [result]})
    return None


def _save_calculation(
    output_dir: Path,
    analysis_name: object,
    result: object,
) -> str | None:
    """Write one calculation table as ``calc_{name}.csv``.

    The snippet does not write the file. An unusable name or an empty
    result is logged and skipped.

    Args:
        output_dir: Run folder that receives the CSV.
        analysis_name: Name supplied with the tool call.
        result: Value assigned to ``result`` in the snippet.

    Returns:
        The file name, or None when nothing was written.
    """
    slug = _calculation_slug(analysis_name)
    if slug is None:
        if analysis_name not in (None, ""):
            logger.info("Calculation name %r was not saved.", analysis_name)
        return None
    frame = _as_frame(result)
    if frame is None:
        logger.info("Calculation %s had no table to save.", slug)
        return None
    filename = f"calc_{slug}.csv"
    path = Path(output_dir) / filename
    frame.to_csv(path, index=False)
    logger.info("Saved calculation %s", path)
    return filename


def _audit_snippet(value: object) -> str:
    """Return the first 500 characters of a result or an error."""
    if isinstance(value, str):
        text = value
    else:
        text = json.dumps(value, default=str)
    return text[:_AUDIT_SNIPPET]


def append_calc_audit(
    output_dir: Path | None,
    analysis_name: object,
    status: str,
    snippet: object,
) -> None:
    """Append one calculation request to ``calc_audits_full.csv``.

    A missing run folder skips the file. The snippet is the first 500
    characters of the result, or of the error when the call failed.

    Args:
        output_dir: Run folder that receives the audit file.
        analysis_name: Name supplied with the tool call.
        status: ``pass`` or ``fail``.
        snippet: Result or error text recorded for this request.
    """
    if output_dir is None:
        return None
    path = Path(output_dir) / _CALC_AUDIT_NAME
    new_file = not path.exists()
    name = "" if analysis_name is None else str(analysis_name)
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        if new_file:
            writer.writerow(["analysis_name", "status", "result_snippet"])
        writer.writerow([name, status, _audit_snippet(snippet)])
    return None


def _bind_prior_results(
    namespace: dict,
    prior_results: dict[str, object] | None,
) -> None:
    """Define each earlier successful calculation under its name.

    A name that is not an identifier, or that would replace ``pd``,
    ``np``, or ``result``, is left unbound. The bound value is a copy.

    Args:
        namespace: Execution mapping for one snippet.
        prior_results: Stored autocalc results, keyed by analysis name.
    """
    if not prior_results:
        return None
    for name, value in prior_results.items():
        if not isinstance(name, str):
            continue
        if name in _RESERVED_NAMES:
            continue
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) is None:
            continue
        namespace[name] = copy.deepcopy(value)
    return None


def execute_python_analysis(
    code: str,
    analysis_name: str | None = None,
    output_dir: Path | None = None,
    prior_results: dict[str, object] | None = None,
) -> dict:
    """Run one analysis snippet in the sandbox container.

    Shell commands and file reads or writes are refused before the
    container starts. The snippet and its outcome are written to the
    logger. When ``output_dir`` is set and ``analysis_name`` is usable,
    the host writes the result to ``calc_{analysis_name}.csv``. Every
    call also appends one row to ``calc_audits_full.csv`` with the
    name, pass or fail, and a result snippet. A call to
    ``compute_seasonal_tables`` also writes
    ``calc_seasonal_subject.csv`` and ``calc_seasonal_comp.csv``.
    ``prior_results`` names are defined in this snippet only.

    Args:
        code: Python analysis. The final value is assigned to ``result``.
        analysis_name: Audit name for the saved CSV. Optional.
        output_dir: Run folder for that CSV and the audit file.
            None skips both.
        prior_results: Earlier successful autocalc results, keyed by
            analysis name.

    Returns:
        ``success``, ``result`` or ``error``, captured ``stdout``, and
        ``saved_as`` when a CSV was written.
    """
    logger.info("Analysis calculation:\n%s", code)
    reason = _refused_reason(code)
    if reason is not None:  # code is blocked
        error = f"Refused analysis snippet containing {reason!r}."
        logger.info("Analysis calculation refused: %s", error)
        append_calc_audit(output_dir, analysis_name, "fail", error)
        return {"success": False, "error": error, "stdout": ""}

    allowed: dict[str, object] = {}
    _bind_prior_results(allowed, prior_results)
    outcome = sandbox_exec.run_in_sandbox(code, allowed)
    stdout = outcome.get("stdout") or ""
    if not outcome.get("success"):
        error = str(
            outcome.get("error") or "The sandbox did not return a result."
        )
        logger.info(
            "Analysis calculation failed stdout=%s error=%s",
            stdout,
            error,
        )
        append_calc_audit(output_dir, analysis_name, "fail", error)
        return {"success": False, "error": error, "stdout": stdout}

    if output_dir is not None:
        for slug in ("seasonal_subject", "seasonal_comp"):
            table = outcome.get(slug)
            if table is not None:
                _save_calculation(output_dir, slug, table)
    raw = outcome.get("result")
    tables = _named_tables(raw, analysis_name)
    saved_names: list[str] = []
    plains: dict[str, object] = {}
    for slug, value in tables.items():
        plains[slug] = _plain(value)
        if output_dir is None:
            continue
        filename = _save_calculation(output_dir, slug, value)
        if filename is not None:
            saved_names.append(filename)
    if len(plains) > 1:
        result = plains
        saved_as: str | list[str] | None = saved_names or None
    elif len(plains) == 1:
        result = next(iter(plains.values()))
        saved_as = saved_names[0] if saved_names else None
    else:
        result = _plain(raw)
        saved_as = None
    logger.info(
        "Analysis calculation succeeded stdout=%s result=%s",
        stdout,
        result,
    )
    payload = {
        "success": True,
        "result": result,
        "stdout": stdout,
    }
    if saved_as is not None:
        payload["saved_as"] = saved_as
    append_calc_audit(output_dir, analysis_name, "pass", result)
    return payload


def revision_prompt(
    report: str,
    audits: dict[str, str],
    consensus: dict,
    data_prompt: str = "",
    om_prompt: str = "",
) -> str:
    """Join the revision instructions, sources, audits, and consensus.

    The debate posts stay off this prompt. Only the consensus section
    of the audit board is included.

    Args:
        report: Preliminary underwriting report.
        audits: Audit text keyed by financial, market, and investment.
        consensus: The ``consensus`` object from the audit board.
        data_prompt: CSV blocks for the three extracts. Empty when absent.
        om_prompt: Memorandum markdown block. Empty when absent.

    Returns:
        The full text for the senior-revision call.
    """
    parts = [
        config.append_formatting(
            config.load_prompt(config.PROMPT_SENIOR_REVISION)
        ).rstrip()
    ]
    if data_prompt.strip():
        parts.append(data_prompt.strip())
    if om_prompt.strip():
        parts.append(om_prompt.strip())
    for role in _AUDIT_ROLES:
        heading = f"{role.upper()} AUDIT"
        parts.append(f"{heading}\n{audits[role].strip()}")
    parts.append(
        "AUDIT CONSENSUS\n" + json.dumps(consensus, indent=2)
    )
    parts.append(f"PRELIMINARY UNDERWRITING REPORT\n{report.strip()}")
    return "\n\n".join(parts) + "\n"


def _audit_texts(output_dir: Path) -> dict[str, str]:
    """Read the three audit files written for this run."""
    audits = {}
    for role in _AUDIT_ROLES:
        path = output_dir / f"audit_agent_{role}_anal.txt"
        if not path.is_file():
            raise FileNotFoundError(f"Audit file not found: {path}")
        audits[role] = path.read_text(encoding="utf-8")
    return audits


def _consensus(output_dir: Path) -> dict:
    """Read only the consensus section of the audit board.

    Args:
        output_dir: Run folder that holds the audit board.

    Returns:
        The ``consensus`` object.

    Raises:
        FileNotFoundError: If the board file is missing.
        ValueError: If the board has no consensus object.
    """
    path = output_dir / config.AUDIT_BOARD_NAME
    if not path.is_file():
        raise FileNotFoundError(f"Audit board not found: {path}")
    board = json.loads(path.read_text(encoding="utf-8"))
    consensus = board.get("consensus")
    if not isinstance(consensus, dict):
        raise ValueError("Audit board has no consensus section.")
    return consensus


def _issue_line(raw: object) -> str:
    """Return one issue line, cut to the correction log limit."""
    text = "" if raw is None else str(raw)
    text = " ".join(text.split())
    if not text:
        return "unspecified"
    return text[:_CORRECTION_ISSUE_LIMIT]


senior_agent: Agent[None, str] = Agent(
    None,
    output_type=str,
    defer_model_check=True,
    name="senior-revision",
)


@senior_agent.tool_plain(name="execute_python_analysis")
def execute_python_analysis_tool(
    code: str,
    issue: str,
    analysis_name: str | None = None,
) -> dict:
    """Run Python to correct a calculation error you accept.

    Assign the final output to result. Name the calculation
    correction_ and a short topic. Pass issue as one line describing
    that calculation error.
    """
    payload = execute_python_analysis(
        code,
        analysis_name=analysis_name,
        output_dir=None,
    )
    label = analysis_name if analysis_name not in (None, "") else "unnamed"
    if payload.get("success"):
        logger.info(
            "Senior calculation correction %s status=%s detail=%s",
            label,
            "pass",
            payload.get("result"),
        )
        logger.info("Senior correction: %s", _issue_line(issue))
    else:
        logger.info(
            "Senior calculation correction %s status=%s detail=%s",
            label,
            "fail",
            payload.get("error"),
        )
    return payload


def run_senior_revision(
    report: str,
    token_usage: dict,
    output_dir: Path,
    data_prompt: str = "",
    om_prompt: str = "",
) -> str:
    """Edit the preliminary report from the audits and the consensus.

    The call may run Python to correct a calculation. The debate posts
    are not sent.

    Args:
        report: Preliminary underwriting report.
        token_usage: Mutable token ledger updated for this response.
        output_dir: Run folder with the audit files and the board.
        data_prompt: Extracted-table block. Empty for the full-PDF path.
        om_prompt: Memorandum block. Empty for the full-PDF path.

    Returns:
        The revised underwriting report.

    Raises:
        FileNotFoundError: If an audit file or the board is missing.
        ValueError: If the board has no consensus section.
        RuntimeError: If the revision does not return a report.
    """
    from src.underwriting import UNDERWRITING_TOOL_ROUNDS

    prompt = revision_prompt(
        report,
        _audit_texts(output_dir),
        _consensus(output_dir),
        data_prompt,
        om_prompt,
    )
    try:
        result = run_agent(
            senior_agent,
            prompt,
            token_usage,
            "senior revision",
            usage_limits=UsageLimits(
                request_limit=UNDERWRITING_TOOL_ROUNDS + 1
            ),
        )
    except UsageLimitExceeded as exc:
        raise RuntimeError(
            "The senior revision did not finish its calculations."
        ) from exc
    text = "" if result.output is None else str(result.output).strip()
    if not text:
        raise RuntimeError("The senior revision did not return a report.")
    return text

