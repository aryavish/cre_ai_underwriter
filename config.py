"""Central configuration for the hotel underwriting pipeline."""

from __future__ import annotations

import contextvars
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")

PDF_PATH = PROJECT_ROOT / "none.pdf"
LOG_PATH = PROJECT_ROOT / "hotel_om.log"

MODEL = "gemini-3.8-flash"
CHEAP_MODEL = "gemini-3.1-flash-lite"

_SELECTED_MODEL: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "selected_model",
    default=None,
)

INPUT_RATE = 0.75  # $ per million input tokens
# Cached input is the repeated prefix Gemini bills at a 90 percent discount.
CACHE_INPUT_RATE = 0.075  # $ per million cached input tokens
OUTPUT_RATE = 3.75  # $ per million output tokens

# Forward years in the independent NOI section, starting at Year 1.
NOI_FORECAST_YEARS = 1

# The three auditors post to the shared board, then comment in order.
AUDIT_BOARD_NAME = "audit_board.json"

RETRY_ATTEMPTS = 5
RUN_TIMES = 1
FILE_POLL_SECONDS = 2

TEX_BIN = Path("/Library/TeX/texbin")

PROMPTS_DIR = PROJECT_ROOT / "prompts"
PROMPT_MASTER_AUTOCALC = PROMPTS_DIR / "fin_prompt_master_anal_autocalc.md"
PROMPT_PF_NOI = PROMPTS_DIR / "fin_pf_noi.md"
PROMPT_FORMATTING = PROMPTS_DIR / "fin_formatting.md"
PROMPT_AGENT_REVIEW_COMMON = PROMPTS_DIR / "fin_agent_review_common.md"
PROMPT_AGENT_REVIEW_FINANCIAL = PROMPTS_DIR / "fin_agent_review_financial.md"
PROMPT_AGENT_REVIEW_MARKET = PROMPTS_DIR / "fin_agent_review_market.md"
PROMPT_AGENT_REVIEW_INVESTMENT = PROMPTS_DIR / "fin_agent_review_investment.md"
PROMPT_SENIOR_REVISION = PROMPTS_DIR / "fin_senior_underwriting_revision.md"
PROMPT_AGENT_REVIEW_DEBATE = PROMPTS_DIR / "fin_agent_review_debate.md"


def active_model(default: str | None = None) -> str:
    """Return the model selected for this run, or the process default."""
    chosen = _SELECTED_MODEL.get()
    if chosen:
        return chosen
    if default is not None:
        return default
    return MODEL


@contextmanager
def use_model(name: str) -> Iterator[None]:
    """Use one model for this run, including work started on copied contexts."""
    token = _SELECTED_MODEL.set(name)
    try:
        yield
    finally:
        _SELECTED_MODEL.reset(token)
    return None


def load_prompt(path: Path) -> str:
    """Read a prompt file as UTF-8 text."""
    return path.read_text(encoding="utf-8")


def append_formatting(prompt: str) -> str:
    """Append the shared report-formatting rules to a model prompt."""
    formatting = load_prompt(PROMPT_FORMATTING).strip()
    return f"{prompt.rstrip()}\n\n{formatting}\n"


_SMALL_COUNTS = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
)


def _count_word(count: int) -> str:
    """Return a word for a small count, or digits when it is larger."""
    if 0 <= count < len(_SMALL_COUNTS):
        return _SMALL_COUNTS[count]
    return str(count)


def _noi_forecast_years() -> int:
    """Return ``NOI_FORECAST_YEARS`` after checking it is a usable count."""
    years = NOI_FORECAST_YEARS
    if isinstance(years, bool) or not isinstance(years, int) or years < 1:
        raise ValueError("NOI_FORECAST_YEARS must be an integer of at least 1")
    return years


def _noi_horizon(years: int) -> str:
    """Return ``Year 1`` or ``Years 1 through N``."""
    if years == 1:
        return "Year 1"
    return f"Years 1 through {years}"


def noi_forecast_label() -> str:
    """Return the NOI horizon for the page label and the prompt."""
    return _noi_horizon(_noi_forecast_years())


def _noi_prompt_fields(years: int) -> dict[str, str]:
    """Fill the year count, horizon, and comparison table in ``fin_pf_noi.md``."""
    # Latest actual, then broker and analyst for each forecast year.
    amount_columns = 1 + (2 * years)
    # Those amounts plus the line item, commentary, and diligence columns.
    column_count = amount_columns + 3
    headers = ["Line Item", "Latest Actual USD"]
    for year in range(1, years + 1):
        headers.append(f"Broker Year {year} USD")
        headers.append(f"Analyst Year {year} USD")
    headers.extend(["Analyst Commentary", "Further Diligence Required"])
    table = "| " + " | ".join(headers) + " |\n| "
    table += " | ".join("---" for _header in headers) + " |"
    return {
        "noi_forecast_years": str(years),
        "noi_year_word": "year" if years == 1 else "years",
        "noi_horizon": _noi_horizon(years),
        "noi_amount_columns": _count_word(amount_columns),
        "noi_column_count": _count_word(column_count),
        "noi_table": table,
    }


def append_year1_noi(prompt: str) -> str:
    """Append the independent NOI section to a final-report prompt.

    The section forecasts ``NOI_FORECAST_YEARS`` years, starting at Year 1.
    Dollar amounts come from the offering memorandum.
    """
    section = load_prompt(PROMPT_PF_NOI).strip().format(
        **_noi_prompt_fields(_noi_forecast_years())
    )
    return f"{prompt.rstrip()}\n\n{section}\n"
