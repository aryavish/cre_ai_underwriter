"""Unit tests for pipeline logic that does not call the Gemini API."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from pydantic_ai.messages import (
    ModelResponse,
    TextPart,
    ToolCallPart,
    UploadedFile,
)
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.usage import RequestUsage

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from src.agent_review import (
    comment_agent,
    opening_agent,
    review_prompt,
    run_agent_reviews,
)
from src.llm_client import estimate_token_cost, track_tokens
from src.report import replace_dataset_labels
from src.schemas import UnderwritingAudit
from src.seasonality import compute_seasonal_tables
from src.senior_revision import (
    execute_python_analysis,
    revision_prompt,
    run_senior_revision,
    senior_agent,
)
from src.sandbox_exec import RUNNER_SOURCE, build_payload
from src.sandbox_runner import execute_payload
from src.underwriting import (
    autocalc_agent,
    report_agent,
    run_underwriting,
)


def _run_snippet_locally(code, prior_results=None):
    """Run the sandbox payload here. Unit tests do not start Docker."""
    return execute_payload(build_payload(code, prior_results))


def setUpModule() -> None:
    """Replace the container call and block live model requests."""
    global _SANDBOX
    os.environ.setdefault("GEMINI_API_KEY", "test-key")
    import pydantic_ai.models as models

    models.ALLOW_MODEL_REQUESTS = False
    _SANDBOX = patch(
        "src.sandbox_exec.run_in_sandbox",
        _run_snippet_locally,
    )
    _SANDBOX.start()
    return None


def tearDownModule() -> None:
    """Restore the container call after this module."""
    _SANDBOX.stop()
    return None


def _seasonal_cell(frame: pd.DataFrame, month: str, column: str):
    """Return one cell from a seasonal table."""
    row = frame.loc[frame["Month"] == month].iloc[0]
    return row[column]


def _usage() -> RequestUsage:
    """Return a small usage record for FunctionModel replies."""
    return RequestUsage(input_tokens=3, output_tokens=2, cache_read_tokens=0)


def _text(content: str) -> ModelResponse:
    """Return a text model response."""
    return ModelResponse(parts=[TextPart(content)], usage=_usage())


def _tool(name: str, args: dict, call_id: str) -> ModelResponse:
    """Return one tool-call model response."""
    return ModelResponse(
        parts=[ToolCallPart(tool_name=name, args=args, tool_call_id=call_id)],
        usage=_usage(),
    )


def _prompt_text(messages) -> str:
    """Join user-visible text and uploaded file ids from a request."""
    chunks: list[str] = []
    for message in messages:
        for part in getattr(message, "parts", []):
            content = getattr(part, "content", None)
            if isinstance(content, str):
                chunks.append(content)
            elif isinstance(content, list):
                for item in content:
                    if isinstance(item, str):
                        chunks.append(item)
                    elif isinstance(item, UploadedFile):
                        chunks.append(item.file_id)
                    elif hasattr(item, "content"):
                        chunks.append(str(item.content))
    return "\n".join(chunks)


def _uploaded() -> UploadedFile:
    """Return a fake memorandum upload."""
    return UploadedFile(
        file_id="files/memo",
        provider_name="google",
        media_type="application/pdf",
    )


def sample_audit() -> dict:
    """Return one auditor payload with a single finding."""
    return {
        "adequacy_score": 3,
        "score_rationale": "The margin bridge is thin.",
        "findings": [
            {
                "report_section": "Operating expenses",
                "deficiency_type": "analytical_omission",
                "original_conclusion": "Margins are stable.",
                "deficiency": "Repairs are not normalized.",
                "rationale": "The decline may be underinvestment.",
                "supporting_evidence": ["Repairs fell while occupancy held."],
                "materiality": "high",
                "recommended_analysis": "Normalize repairs.",
                "additional_data_required": [],
                "resolution_type": "revise_interpretation",
            }
        ],
        "computation_notes": [
            {
                "report_section": "Room revenue",
                "reported_figure": "The occupancy effect is $120,000.",
                "concern": "The report's split does not mention available rooms.",
            }
        ],
    }


class SeasonalIndexTests(unittest.TestCase):
    def test_january_index_is_month_over_baseline(self) -> None:
        monthly = pd.DataFrame(
            [
                {
                    "property": "subject",
                    "month": "January",
                    "occupancy": 35.0,
                    "adr": 80.0,
                    "revpar": 40.0,
                },
                {
                    "property": "subject",
                    "month": "February",
                    "occupancy": 65.0,
                    "adr": 120.0,
                    "revpar": 80.0,
                },
            ]
        )
        subject, comp = compute_seasonal_tables(monthly)
        self.assertAlmostEqual(
            _seasonal_cell(subject, "January", "Occ. Index"),
            70.0,
        )
        self.assertAlmostEqual(
            _seasonal_cell(subject, "January", "ADR Index"),
            80.0,
        )
        self.assertAlmostEqual(
            _seasonal_cell(subject, "January", "RevPAR Index"),
            40.0 / 60.0 * 100,
        )
        self.assertTrue(
            pd.isna(_seasonal_cell(comp, "January", "Occ. Index"))
        )
        return None

    def test_repeated_month_is_averaged_before_the_baseline(self) -> None:
        monthly = pd.DataFrame(
            {
                "property": ["subject", "subject", "subject"],
                "month": [1, 1, 2],
                "occupancy": [30.0, 40.0, 80.0],
                "adr": [100.0, 100.0, 100.0],
                "revpar": [50.0, 50.0, 50.0],
            }
        )
        subject, _comp = compute_seasonal_tables(monthly)
        self.assertAlmostEqual(
            _seasonal_cell(subject, "January", "Avg. Occ."),
            35.0,
        )
        self.assertAlmostEqual(
            _seasonal_cell(subject, "January", "Occ. Index"),
            70.0,
        )
        return None

    def test_subject_and_comp_keep_separate_baselines(self) -> None:
        monthly = pd.DataFrame(
            {
                "property": ["subject", "subject", "comp", "comp"],
                "month": [1, 2, 1, 2],
                "occupancy": [35.0, 65.0, 40.0, 40.0],
                "adr": [100.0, 100.0, 90.0, 110.0],
                "revpar": [40.0, 60.0, 30.0, 50.0],
            }
        )
        subject, comp = compute_seasonal_tables(monthly)
        self.assertAlmostEqual(
            _seasonal_cell(subject, "January", "Occ. Index"),
            70.0,
        )
        self.assertAlmostEqual(
            _seasonal_cell(comp, "January", "Occ. Index"),
            100.0,
        )
        self.assertAlmostEqual(
            _seasonal_cell(comp, "Historical baseline", "Avg. Occ."),
            40.0,
        )
        return None

    def test_baseline_row_follows_december(self) -> None:
        monthly = pd.DataFrame(
            {
                "property": ["subject", "subject"],
                "month": [1, 2],
                "occupancy": [35.0, 65.0],
                "adr": [80.0, 120.0],
                "revpar": [40.0, 80.0],
            }
        )
        subject, _comp = compute_seasonal_tables(monthly)
        self.assertEqual(list(subject["Month"])[-2:], [
            "December",
            "Historical baseline",
        ])
        self.assertEqual(subject["Month"].iloc[0], "January")
        self.assertEqual(len(subject), 13)
        self.assertAlmostEqual(
            _seasonal_cell(subject, "Historical baseline", "Avg. Occ."),
            50.0,
        )
        self.assertAlmostEqual(
            _seasonal_cell(subject, "Historical baseline", "Occ. Index"),
            100.0,
        )
        self.assertAlmostEqual(
            _seasonal_cell(subject, "Historical baseline", "ADR Index"),
            100.0,
        )
        self.assertAlmostEqual(
            _seasonal_cell(subject, "Historical baseline", "RevPAR Index"),
            100.0,
        )
        return None

    def test_blank_month_and_blank_cell_stay_blank(self) -> None:
        monthly = pd.DataFrame(
            {
                "property": ["subject", "subject", "subject"],
                "month": [1, 1, 2],
                "occupancy": [float("nan"), 40.0, 60.0],
                "adr": [100.0, 100.0, 100.0],
                "revpar": [40.0, 40.0, 60.0],
            }
        )
        subject, _comp = compute_seasonal_tables(monthly)
        self.assertAlmostEqual(
            _seasonal_cell(subject, "January", "Avg. Occ."),
            40.0,
        )
        self.assertAlmostEqual(
            _seasonal_cell(subject, "January", "Occ. Index"),
            80.0,
        )
        self.assertTrue(
            pd.isna(_seasonal_cell(subject, "March", "Avg. Occ."))
        )
        self.assertTrue(
            pd.isna(_seasonal_cell(subject, "March", "Occ. Index"))
        )
        return None

    def test_missing_revpar_uses_occupancy_as_a_fraction(self) -> None:
        monthly = pd.DataFrame(
            {
                "property": ["subject", "subject"],
                "month": [1, 1],
                "occupancy": [50.0, 50.0],
                "adr": [200.0, 100.0],
                "revpar": [float("nan"), 80.0],
            }
        )
        subject, _comp = compute_seasonal_tables(monthly)
        self.assertAlmostEqual(
            _seasonal_cell(subject, "January", "Avg. RevPAR"),
            90.0,
        )
        return None

    def test_seasonal_call_writes_the_audit_csvs(self) -> None:
        code = (
            "monthly = pd.DataFrame({\n"
            "'property': ['subject', 'subject'],\n"
            "'month': [1, 2],\n"
            "'occupancy': [35.0, 65.0],\n"
            "'adr': [80.0, 120.0],\n"
            "'revpar': [40.0, 80.0],\n"
            "})\n"
            "compute_seasonal_tables(monthly)\n"
            "result = 'called'\n"
        )
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            outcome = execute_python_analysis(
                code,
                output_dir=directory,
            )
            subject = pd.read_csv(directory / "calc_seasonal_subject.csv")
            comp = pd.read_csv(directory / "calc_seasonal_comp.csv")
        self.assertTrue(outcome["success"])
        self.assertAlmostEqual(
            _seasonal_cell(subject, "January", "Occ. Index"),
            70.0,
        )
        self.assertEqual(len(comp), 13)
        return None

    def test_snippet_can_call_the_seasonal_function(self) -> None:
        code = "result = compute_seasonal_tables.__name__"
        outcome = execute_python_analysis(code)
        self.assertEqual(outcome["result"], "compute_seasonal_tables")
        return None


class ModelSelectionTests(unittest.TestCase):
    def test_default_model_stays_standard_until_a_run_selects_cheap(self) -> None:
        self.assertEqual(config.CHEAP_MODEL, "gemini-3.1-flash-lite")
        self.assertEqual(config.active_model(), config.MODEL)
        with config.use_model(config.CHEAP_MODEL):
            self.assertEqual(config.active_model(), config.CHEAP_MODEL)
        self.assertEqual(config.active_model(), config.MODEL)
        return None


class PromptTests(unittest.TestCase):
    def test_live_prompts_keep_the_autocalc_and_noi_rules(self) -> None:
        formatting = config.load_prompt(config.PROMPT_FORMATTING)
        self.assertIn("MATHEMATICAL FORMATTING", formatting)
        self.assertIn("PDF EXPORT COMPATIBILITY", formatting)
        appended = config.append_formatting("stage instructions")
        self.assertTrue(appended.startswith("stage instructions\n\n"))
        self.assertIn("TABLE FORMATTING REQUIREMENTS", appended)
        noi = config.append_year1_noi("final report")
        self.assertTrue(noi.startswith("final report\n\n"))
        label = config.noi_forecast_label()
        year_word = "year" if config.NOI_FORECAST_YEARS == 1 else "years"
        self.assertIn(f"Independent {label} NOI Forecast", noi)
        self.assertIn(f"for {config.NOI_FORECAST_YEARS} {year_word}.", noi)
        self.assertIn(f"| Broker Year {config.NOI_FORECAST_YEARS} USD |", noi)
        self.assertNotIn(f"Broker Year {config.NOI_FORECAST_YEARS + 1}", noi)
        self.assertIn("Further Diligence Required", noi)
        self.assertIn("offering memorandum already supplied", noi)
        self.assertNotIn("\n# DATASET: df_fin\n", noi)
        autocalc = config.load_prompt(config.PROMPT_MASTER_AUTOCALC)
        self.assertIn("execute_python_analysis", autocalc)
        self.assertIn("any calculation", autocalc)
        self.assertIn("reply READY", autocalc)
        self.assertIn("result of that call", autocalc)
        self.assertIn("earlier lines stay in the request", autocalc)
        self.assertIn("Do not import pandas or numpy", autocalc)
        self.assertIn("An import statement is refused", autocalc)
        self.assertIn("1 through 12", autocalc)
        self.assertIn("2025-01", autocalc)
        self.assertIn(
            "A successful earlier calculation is defined under its "
            "`analysis_name`",
            autocalc,
        )
        self.assertIn("A failed calculation is not defined", autocalc)
        self.assertIn("str_report_inventory", autocalc)
        self.assertNotIn("inspect_data_schema", autocalc)
        self.assertNotIn("returns every row", autocalc)
        self.assertNotIn("df_fin", autocalc)
        self.assertNotIn("df_str", autocalc)
        self.assertNotIn("df_char", autocalc)
        senior = config.load_prompt(config.PROMPT_SENIOR_REVISION)
        self.assertIn("missing commercial versus leisure mix", senior)
        self.assertIn("missing weekday versus weekend mix", senior)
        self.assertNotIn("inspect_data_schema", senior)
        return None

    def test_noi_forecast_years_sets_the_prompt_horizon(self) -> None:
        original = config.NOI_FORECAST_YEARS
        config.NOI_FORECAST_YEARS = 2
        try:
            text = config.append_year1_noi("report")
        finally:
            config.NOI_FORECAST_YEARS = original
        self.assertIn("Independent Years 1 through 2 NOI Forecast", text)
        self.assertIn("for 2 years.", text)
        self.assertIn("| Broker Year 2 USD |", text)
        self.assertIn("| Analyst Year 2 USD |", text)
        self.assertIn("exactly eight columns", text)
        self.assertNotIn("Year 3", text)
        return None


class ReportLabelTests(unittest.TestCase):
    def test_dataset_names_are_replaced(self) -> None:
        text = replace_dataset_labels("use df_fin, df_str, and df_char")
        self.assertEqual(
            text,
            "use [financials], [STR Report], and [SubjProp Report]",
        )
        return None

    def test_escaped_names_use_the_published_labels(self) -> None:
        text = replace_dataset_labels(r"df\_fin df\_str df\_char")
        self.assertEqual(
            text,
            "[financials] [STR Report] [SubjProp Report]",
        )
        return None


class TokenCostTests(unittest.TestCase):
    def test_repeated_calls_are_summed_at_the_configured_rates(self) -> None:
        class Usage:
            def __init__(self, input_tokens: int, output_tokens: int) -> None:
                self.input_tokens = input_tokens
                self.output_tokens = output_tokens
                self.cache_read_tokens = 0
                return None

        class Response:
            def __init__(self, input_tokens: int, output_tokens: int) -> None:
                self.usage = Usage(input_tokens, output_tokens)
                return None

        usage: dict = {}
        with self.assertLogs("src.llm_client", level="INFO") as logged:
            track_tokens(usage, Response(1_000_000, 0), "page")
            track_tokens(usage, Response(1_000_000, 2_000_000), "page")
        self.assertIn(
            "LLM call page input tokens: 1000000 cached tokens: 0 "
            "output tokens: 0 estimated cost: $0.7500",
            logged.output[0],
        )
        self.assertIn(
            "LLM call page input tokens: 1000000 cached tokens: 0 "
            "output tokens: 2000000 estimated cost: $8.2500",
            logged.output[1],
        )
        input_tokens, output_tokens, cost = estimate_token_cost(usage)
        self.assertEqual(input_tokens, 2_000_000)
        self.assertEqual(output_tokens, 2_000_000)
        self.assertAlmostEqual(cost, 2 * config.INPUT_RATE + 2 * config.OUTPUT_RATE)
        return None

    def test_cached_input_uses_the_cache_rate(self) -> None:
        class Usage:
            def __init__(self) -> None:
                self.input_tokens = 1_000_000
                self.output_tokens = 0
                self.cache_read_tokens = 400_000
                return None

        class Response:
            def __init__(self) -> None:
                self.usage = Usage()
                return None

        usage: dict = {}
        track_tokens(usage, Response(), "page")
        _input_tokens, _output_tokens, cost = estimate_token_cost(usage)
        expected = (600_000 / 1_000_000) * config.INPUT_RATE + (
            400_000 / 1_000_000
        ) * config.CACHE_INPUT_RATE
        self.assertAlmostEqual(cost, expected)
        self.assertAlmostEqual(config.CACHE_INPUT_RATE, 0.075)
        return None


class AutocalcTests(unittest.TestCase):
    def test_agents_expose_the_python_tool_and_a_toolless_report(self) -> None:
        seen: dict = {}

        def calc(messages, info):
            seen["calc_tools"] = [tool.name for tool in info.function_tools]
            seen["calc_prompt"] = _prompt_text(messages)
            return _text("READY")

        def report(messages, info):
            seen["report_tools"] = [tool.name for tool in info.function_tools]
            seen["report_prompt"] = _prompt_text(messages)
            return _text("report-body")

        with (
            autocalc_agent.override(model=FunctionModel(calc)),
            report_agent.override(model=FunctionModel(report)),
            patch("src.underwriting.upload_pdf", return_value=_uploaded()),
        ):
            reports = run_underwriting({}, uploaded=_uploaded())
        self.assertEqual(reports, ["READY\n"])
        self.assertEqual(seen["calc_tools"], ["execute_python_analysis"])
        self.assertIn("files/memo", seen["calc_prompt"])
        self.assertIn("execute_python_analysis", seen["calc_prompt"])
        self.assertNotIn("report_tools", seen)
        return None

    def test_autocalc_sends_the_pdf_and_the_noi_section(self) -> None:
        seen: dict = {}

        def calc(messages, info):
            seen["prompt"] = _prompt_text(messages)
            seen["tools"] = [tool.name for tool in info.function_tools]
            return _text("report-body")

        with (
            autocalc_agent.override(model=FunctionModel(calc)),
            patch("src.underwriting.upload_pdf", return_value=_uploaded()) as upload,
        ):
            reports = run_underwriting(
                {},
                include_pf_noi=True,
                source_pdf=Path("memo.pdf"),
            )
        self.assertEqual(reports, ["report-body\n"])
        upload.assert_called_once()
        self.assertEqual(seen["tools"], ["execute_python_analysis"])
        self.assertIn("files/memo", seen["prompt"])
        self.assertIn("Independent Year 1 NOI Forecast", seen["prompt"])
        self.assertIn("offering memorandum already supplied", seen["prompt"])
        return None

    def test_stored_calculations_are_sent_to_the_report_agent(self) -> None:
        first = "917337"
        second = "864201"
        calc_calls = {"n": 0}
        report_prompt: list[str] = []

        def calc(messages, info):
            calc_calls["n"] += 1
            count = calc_calls["n"]
            if count == 1:
                return _tool(
                    "execute_python_analysis",
                    {"code": f"result = {first}", "analysis_name": "occupancy_effect"},
                    "one",
                )
            if count == 2:
                return _tool(
                    "execute_python_analysis",
                    {"code": f"result = {first}", "analysis_name": "occupancy_effect"},
                    "two",
                )
            if count == 3:
                return _tool(
                    "execute_python_analysis",
                    {"code": f"result = {second}", "analysis_name": "adr_gap"},
                    "three",
                )
            return _text("READY")

        def report(messages, info):
            report_prompt.append(_prompt_text(messages))
            self.assertEqual(info.function_tools, [])
            return _text("report-body")

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            with (
                autocalc_agent.override(model=FunctionModel(calc)),
                report_agent.override(model=FunctionModel(report)),
                self.assertLogs("src.senior_revision", level="INFO") as captured,
            ):
                reports = run_underwriting(
                    {},
                    output_dir=directory,
                    uploaded=_uploaded(),
                )
            audit = pd.read_csv(directory / "calc_audits_full.csv", dtype=str)
        self.assertEqual(reports, ["report-body\n"])
        self.assertEqual(len(report_prompt), 1)
        self.assertIn(first, report_prompt[0])
        self.assertIn(second, report_prompt[0])
        self.assertIn("occupancy_effect", report_prompt[0])
        self.assertIn("adr_gap", report_prompt[0])
        self.assertIn("Write the full report", report_prompt[0])
        starts = [
            message
            for message in captured.output
            if "Analysis calculation:" in message
        ]
        self.assertEqual(len(starts), 2)
        self.assertEqual(
            list(audit.columns),
            ["analysis_name", "status", "result_snippet"],
        )
        self.assertEqual(
            audit["analysis_name"].tolist(),
            ["occupancy_effect", "occupancy_effect", "adr_gap"],
        )
        self.assertEqual(audit["status"].tolist(), ["pass", "pass", "pass"])
        return None

    def test_autocalc_defines_a_stored_name_in_the_next_snippet(self) -> None:
        calc_calls = {"n": 0}

        def calc(messages, info):
            calc_calls["n"] += 1
            if calc_calls["n"] == 1:
                return _tool(
                    "execute_python_analysis",
                    {
                        "code": "result = {'seasonal_subject': 7}\n",
                        "analysis_name": "fix_seasonal_tables",
                    },
                    "one",
                )
            if calc_calls["n"] == 2:
                return _tool(
                    "execute_python_analysis",
                    {
                        "code": (
                            "result = fix_seasonal_tables['seasonal_subject']\n"
                        ),
                        "analysis_name": "copied",
                    },
                    "two",
                )
            return _text("READY")

        def report(messages, info):
            text = _prompt_text(messages)
            self.assertIn('"copied": 7', text)
            return _text("report-body")

        with (
            autocalc_agent.override(model=FunctionModel(calc)),
            report_agent.override(model=FunctionModel(report)),
        ):
            reports = run_underwriting({}, uploaded=_uploaded())
        self.assertEqual(reports, ["report-body\n"])
        return None

    def test_autocalc_logs_each_str_report(self) -> None:
        calc_calls = {"n": 0}

        def calc(messages, info):
            calc_calls["n"] += 1
            if calc_calls["n"] == 1:
                return _tool(
                    "execute_python_analysis",
                    {
                        "code": (
                            "result = ["
                            "{'report': 'Day of Week', 'page': 24, "
                            "'period': 'Running 12 Months'}"
                            "]\n"
                        ),
                        "analysis_name": "str_report_inventory",
                    },
                    "inventory",
                )
            return _text("READY")

        def report(messages, info):
            return _text("report-body")

        with (
            autocalc_agent.override(model=FunctionModel(calc)),
            report_agent.override(model=FunctionModel(report)),
            self.assertLogs("src.underwriting", level="INFO") as captured,
        ):
            reports = run_underwriting({}, uploaded=_uploaded())
        self.assertEqual(reports, ["report-body\n"])
        self.assertTrue(
            any(
                "STR report found: Day of Week page 24 period Running 12 Months"
                in message
                for message in captured.output
            )
        )
        return None


class AgentReviewTests(unittest.TestCase):
    def test_board_posts_in_order_and_writes_the_last_audits(self) -> None:
        opening_audit = sample_audit()
        final_audit = sample_audit()
        final_audit["adequacy_score"] = 4
        opening_body = {
            "opinions": [
                {
                    "section": "Operating expenses",
                    "claim": "Margins are stable.",
                    "argument": "Repairs fell while occupancy held.",
                }
            ],
            "audit": opening_audit,
        }
        created: list[str] = []
        comment_calls = {"n": 0}

        def opening(messages, info):
            created.append(_prompt_text(messages))
            self.assertEqual(info.function_tools, [])
            return _text(json.dumps(opening_body))

        def comment(messages, info):
            created.append(_prompt_text(messages))
            reply_to = "market_1" if comment_calls["n"] == 0 else "financial_1"
            comment_calls["n"] += 1
            body = {
                "comments": [
                    {
                        "reply_to": reply_to,
                        "stance": "agree",
                        "rationale": (
                            "The repair decline is not explained by occupancy."
                        ),
                    }
                ],
                "audit": final_audit,
            }
            return _text(json.dumps(body))

        report = "Rooms revenue grew. Unique report sentence."
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            with (
                opening_agent.override(model=FunctionModel(opening)),
                comment_agent.override(model=FunctionModel(comment)),
            ):
                run_agent_reviews(
                    report,
                    {"_lock": threading.Lock()},
                    directory,
                )
            self.assertEqual(len(created), 6)
            for index, text in enumerate(created):
                self.assertIn(report, text)
                self.assertIn("PRELIMINARY UNDERWRITING REPORT", text)
                after = text.split("AUDIT BOARD\n", 1)[1]
                raw = after.split(
                    "\n\nPRELIMINARY UNDERWRITING REPORT",
                    1,
                )[0]
                board = json.loads(raw)
                self.assertEqual(len(board["posts"]), index)
            joined = "\n".join(created)
            self.assertIn("ROLE: FINANCIAL UNDERWRITING AUDITOR", joined)
            self.assertIn("ROLE: MARKET AND STR UNDERWRITING AUDITOR", joined)
            self.assertIn("ROLE: INVESTMENT UNDERWRITING AUDITOR", joined)
            self.assertIn("This is a comment turn.", joined)
            saved_board = json.loads(
                (directory / config.AUDIT_BOARD_NAME).read_text(encoding="utf-8")
            )
            self.assertEqual(len(saved_board["posts"]), 6)
            self.assertEqual(
                [post["turn"] for post in saved_board["posts"]],
                ["opening", "opening", "opening", "comment", "comment", "comment"],
            )
            self.assertEqual(
                [post["agent"] for post in saved_board["posts"]],
                [
                    "financial",
                    "market",
                    "investment",
                    "financial",
                    "market",
                    "investment",
                ],
            )
            self.assertTrue(saved_board["consensus"]["accepted"])
            for agent_type in ("financial", "market", "investment"):
                path = directory / f"audit_agent_{agent_type}_anal.txt"
                saved = UnderwritingAudit.model_validate_json(
                    path.read_text(encoding="utf-8")
                )
                self.assertEqual(saved.adequacy_score, 4)
        return None

    def test_empty_sources_omit_the_dataset_block(self) -> None:
        text = review_prompt(
            config.PROMPT_AGENT_REVIEW_FINANCIAL,
            "Report only.",
        )
        self.assertIn("ROLE: FINANCIAL UNDERWRITING AUDITOR", text)
        self.assertIn("PRELIMINARY UNDERWRITING REPORT\nReport only.", text)
        self.assertNotIn("# DATASET: df_fin", text)
        self.assertNotIn("# OM MARKDOWN", text)
        self.assertIn("Do not compute a metric", text)
        self.assertIn("computation note", text)
        return None

    def test_audit_agents_use_structured_outputs(self) -> None:
        from src.schemas import CommentTurn, OpeningTurn

        self.assertIs(opening_agent.output_type.outputs, OpeningTurn)
        self.assertIs(comment_agent.output_type.outputs, CommentTurn)
        return None


class SeniorRevisionTests(unittest.TestCase):
    def test_calculation_is_logged(self) -> None:
        code = (
            "frame = pd.DataFrame({'value': [1, 2]})\n"
            "result = int(frame['value'].iloc[0]) + "
            "int(frame['value'].iloc[1])\n"
        )
        with self.assertLogs("src.senior_revision", level="INFO") as captured:
            outcome = execute_python_analysis(code)
        self.assertTrue(outcome["success"])
        self.assertEqual(outcome["result"], 3)
        self.assertTrue(any(code in message for message in captured.output))
        return None

    def test_shell_and_file_snippets_are_refused(self) -> None:
        for code in (
            "import subprocess\nresult = 1\n",
            "import pandas as pd\nresult = 1\n",
            "import numpy as np\nresult = 1\n",
            "import inspect\nresult = 1\n",
            "open('local.txt', 'w')\nresult = 1\n",
            "import os\nos.remove('local.txt')\nresult = 1\n",
            "from os import remove\nresult = 1\n",
            "result = 1; import os\n",
        ):
            outcome = execute_python_analysis(code)
            self.assertFalse(outcome["success"])
            self.assertIn("Refused", outcome["error"])
        self.assertFalse(Path("local.txt").exists())
        refused = execute_python_analysis(
            "frame = pd.DataFrame({'value': [1]})\n"
            "result = frame.to_csv(index=False)\n",
        )
        self.assertFalse(refused["success"])
        self.assertIn(".to_csv", refused["error"])
        allowed = execute_python_analysis(
            "# No import statements - pandas is already available\n"
            "frame = pd.DataFrame({'value': [1]})\n"
            "result = int(frame['value'].iloc[0])\n",
        )
        self.assertTrue(allowed["success"])
        self.assertEqual(allowed["result"], 1)
        return None

    def test_failed_snippet_returns_the_error(self) -> None:
        outcome = execute_python_analysis("result = 1 / 0\n")
        self.assertFalse(outcome["success"])
        self.assertIn("ZeroDivisionError", outcome["error"])
        missing = execute_python_analysis(
            "result = fix_seasonal_tables['seasonal_subject']\n",
        )
        self.assertFalse(missing["success"])
        self.assertIn("NameError", missing["error"])
        bound = execute_python_analysis(
            "result = fix_seasonal_tables['seasonal_subject']\n",
            prior_results={"fix_seasonal_tables": {"seasonal_subject": 7}},
        )
        self.assertTrue(bound["success"])
        self.assertEqual(bound["result"], 7)
        return None

    def test_prompt_includes_the_audits_and_the_report(self) -> None:
        text = revision_prompt(
            "Preliminary report.",
            {
                "financial": "Fee ratio is thin.",
                "market": "Demand is concentrated.",
                "investment": "Year 1 margin is untested.",
            },
            {
                "accepted": [
                    {
                        "section": "Key Risks",
                        "claim": "Follow-up items are missing.",
                        "stance": "agree",
                    }
                ],
                "disputed": [],
            },
        )
        self.assertIn("ROLE: SENIOR INSTITUTIONAL HOTEL UNDERWRITER", text)
        self.assertIn("FINANCIAL AUDIT\nFee ratio is thin.", text)
        self.assertIn("MARKET AUDIT\nDemand is concentrated.", text)
        self.assertIn("INVESTMENT AUDIT\nYear 1 margin is untested.", text)
        self.assertIn(
            "PRELIMINARY UNDERWRITING REPORT\nPreliminary report.",
            text,
        )
        self.assertIn("Appendix 1. Calculation Concerns", text)
        self.assertIn("Follow-up Items for the Broker", text)
        self.assertIn("AUDIT CONSENSUS", text)
        self.assertIn("Follow-up items are missing.", text)
        self.assertIn("execute_python_analysis", text)
        self.assertIn(
            "Do not introduce new numerical estimates, numerical ranges",
            text,
        )
        self.assertIn(
            "Every conclusion and every analysis must cite the original "
            "offering",
            text,
        )
        self.assertIn("Do not invent an assumption.", text)
        self.assertIn("leave the conclusion unstated", text)
        self.assertIn("to Follow-up Items for the Broker.", text)
        self.assertNotIn("AUDIT BOARD", text)
        return None

    def test_named_dataframe_is_saved(self) -> None:
        code = (
            "result = pd.DataFrame(\n"
            "    {'line': ['rooms', 'other'], 'value': [4, 6]}\n"
            ")\n"
        )
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            with self.assertLogs(
                "src.senior_revision",
                level="INFO",
            ) as captured:
                outcome = execute_python_analysis(
                    code,
                    analysis_name="room_revenue_split",
                    output_dir=directory,
                )
            saved = directory / "calc_room_revenue_split.csv"
            self.assertTrue(saved.is_file())
            frame = pd.read_csv(saved)
            records = execute_python_analysis(
                "result = [{'line': 'tax', 'metric': 'pct_revenue'}]\n",
                analysis_name="expense_metrics",
                output_dir=directory,
            )
            record_frame = pd.read_csv(
                directory / "calc_expense_metrics.csv"
            )
            detail = execute_python_analysis(
                "result = {'period': '2024', 'value': 3}\n",
                analysis_name="year1_proforma",
                output_dir=directory,
            )
            detail_frame = pd.read_csv(directory / "calc_year1_proforma.csv")
        self.assertTrue(outcome["success"])
        self.assertEqual(outcome["saved_as"], "calc_room_revenue_split.csv")
        self.assertEqual(frame["value"].tolist(), [4, 6])
        self.assertTrue(any(code in message for message in captured.output))
        self.assertEqual(records["saved_as"], "calc_expense_metrics.csv")
        self.assertEqual(record_frame["metric"].tolist(), ["pct_revenue"])
        self.assertEqual(detail["saved_as"], "calc_year1_proforma.csv")
        self.assertEqual(list(detail_frame.columns), ["period", "value"])
        self.assertEqual(detail_frame["value"].tolist(), [3])
        return None

    def test_calc_audit_records_pass_fail_and_a_snippet(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            passed = execute_python_analysis(
                'result = "A" * 600\n',
                analysis_name="wide_result",
                output_dir=directory,
            )
            failed = execute_python_analysis(
                "import os\nresult = 1\n",
                analysis_name="blocked",
                output_dir=directory,
            )
            audit = pd.read_csv(directory / "calc_audits_full.csv")
        self.assertTrue(passed["success"])
        self.assertFalse(failed["success"])
        self.assertEqual(
            list(audit.columns),
            ["analysis_name", "status", "result_snippet"],
        )
        self.assertEqual(audit["analysis_name"].tolist(), ["wide_result", "blocked"])
        self.assertEqual(audit["status"].tolist(), ["pass", "fail"])
        self.assertEqual(len(audit.loc[0, "result_snippet"]), 500)
        self.assertTrue(audit.loc[0, "result_snippet"].startswith("A" * 20))
        self.assertIn("import", audit.loc[1, "result_snippet"])
        self.assertLessEqual(len(audit.loc[1, "result_snippet"]), 500)
        return None

    def test_snippet_is_sent_to_the_sandbox_container(self) -> None:
        code = (
            "frame = pd.DataFrame({'value': [1]})\n"
            "result = int(frame['value'].iloc[0])\n"
        )
        body = json.dumps(
            {
                "success": True,
                "result": 1,
                "stdout": "",
                "seasonal_subject": None,
                "seasonal_comp": None,
            }
        )
        completed = subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout=body,
            stderr="",
        )
        _SANDBOX.stop()
        try:
            with (
                patch("src.sandbox_exec.ensure_sandbox", return_value=None),
                patch(
                    "src.sandbox_exec.subprocess.run",
                    return_value=completed,
                ) as run,
                self.assertLogs("src.sandbox_exec", level="INFO") as captured,
            ):
                outcome = execute_python_analysis(code)
        finally:
            _SANDBOX.start()
        self.assertTrue(
            any(
                message.endswith(
                    "Running snippet in sandbox container sandbox"
                )
                for message in captured.output
            )
        )
        self.assertTrue(
            any(
                message.endswith("Sandbox container sandbox concluded")
                for message in captured.output
            )
        )
        argv = run.call_args.args[0]
        self.assertEqual(
            argv[:8],
            [
                "docker",
                "exec",
                "-i",
                "-u",
                "sandbox",
                "sandbox",
                "python",
                "-c",
            ],
        )
        self.assertEqual(argv[8], RUNNER_SOURCE)
        sent = json.loads(run.call_args.kwargs["input"])
        self.assertEqual(sent["code"], code)
        self.assertNotIn("df_fin", sent)
        self.assertNotIn("df_str", sent)
        self.assertNotIn("property_info", sent)
        self.assertTrue(outcome["success"])
        self.assertEqual(outcome["result"], 1)
        return None

    def test_a_loose_sandbox_container_is_refused(self) -> None:
        image_id = "sha256:expected"
        info = [
            {
                "Image": image_id,
                "State": {"Running": True},
                "HostConfig": {"NetworkMode": "bridge"},
                "Config": {"User": "root"},
                "Mounts": [],
            }
        ]

        def fake_run(args, **kwargs):
            if args[1:3] == ("image", "inspect"):
                return subprocess.CompletedProcess(
                    args,
                    0,
                    stdout=image_id + "\n",
                    stderr="",
                )
            if args[1] == "inspect":
                return subprocess.CompletedProcess(
                    args,
                    0,
                    stdout=json.dumps(info),
                    stderr="",
                )
            raise AssertionError(args)

        _SANDBOX.stop()
        try:
            with (
                patch("src.sandbox_exec._run", side_effect=fake_run),
                patch(
                    "src.sandbox_exec.subprocess.run",
                    side_effect=AssertionError("exec"),
                ),
            ):
                outcome = execute_python_analysis("result = 1\n")
        finally:
            _SANDBOX.start()
        self.assertFalse(outcome["success"])
        self.assertIn("not locked down", outcome["error"])
        return None

    def test_revision_sends_consensus_and_tools(self) -> None:
        seen: dict = {}

        def senior(messages, info):
            seen["prompt"] = _prompt_text(messages)
            seen["tools"] = [tool.name for tool in info.function_tools]
            return _text("Revised report body")

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            for role in ("financial", "market", "investment"):
                (directory / f"audit_agent_{role}_anal.txt").write_text(
                    f"{role} audit\n",
                    encoding="utf-8",
                )
            (directory / config.AUDIT_BOARD_NAME).write_text(
                json.dumps(
                    {
                        "posts": [
                            {
                                "key": "financial_1",
                                "claim": "Unique debate post sentence.",
                            }
                        ],
                        "consensus": {
                            "accepted": [
                                {
                                    "claim": "Accepted consensus claim.",
                                    "stance": "agree",
                                }
                            ],
                            "disputed": [],
                        },
                    }
                ),
                encoding="utf-8",
            )
            with senior_agent.override(model=FunctionModel(senior)):
                text = run_senior_revision(
                    "Preliminary report.",
                    {},
                    directory,
                )
        self.assertEqual(text, "Revised report body")
        self.assertEqual(
            seen["tools"],
            ["execute_python_analysis"],
        )
        self.assertIn(
            "PRELIMINARY UNDERWRITING REPORT\nPreliminary report.",
            seen["prompt"],
        )
        self.assertIn("FINANCIAL AUDIT", seen["prompt"])
        self.assertIn("AUDIT CONSENSUS", seen["prompt"])
        self.assertIn("Accepted consensus claim.", seen["prompt"])
        self.assertNotIn("Unique debate post sentence.", seen["prompt"])
        return None

    def test_revision_logs_a_tool_correction(self) -> None:
        calls = {"n": 0}

        def senior(messages, info):
            calls["n"] += 1
            if calls["n"] == 1:
                return _tool(
                    "execute_python_analysis",
                    {
                        "code": "result = int(pd.Series([4, 6]).sum())\n",
                        "analysis_name": "correction_room_revenue",
                        "issue": (
                            "Room revenue change does not match the "
                            "historical table.\n"
                            + ("x" * 200)
                        ),
                    },
                    "senior-1",
                )
            return _text("Revised report body")

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            for role in ("financial", "market", "investment"):
                (directory / f"audit_agent_{role}_anal.txt").write_text(
                    f"{role} audit\n",
                    encoding="utf-8",
                )
            (directory / config.AUDIT_BOARD_NAME).write_text(
                json.dumps(
                    {
                        "posts": [],
                        "consensus": {"accepted": [], "disputed": []},
                    }
                ),
                encoding="utf-8",
            )
            with (
                senior_agent.override(model=FunctionModel(senior)),
                self.assertLogs(
                    "src.senior_revision",
                    level="INFO",
                ) as captured,
            ):
                text = run_senior_revision(
                    "Preliminary report.",
                    {},
                    directory,
                )
            saved = list(directory.glob("calc_*.csv"))
        self.assertEqual(text, "Revised report body")
        self.assertEqual(calls["n"], 2)
        self.assertTrue(
            any(
                "Senior calculation correction correction_room_revenue"
                in message
                and "status=pass" in message
                for message in captured.output
            )
        )
        issue_lines = [
            message.split("Senior correction: ", 1)[1]
            for message in captured.output
            if "Senior correction: " in message
        ]
        self.assertEqual(len(issue_lines), 1)
        self.assertLessEqual(len(issue_lines[0]), 160)
        self.assertNotIn("\n", issue_lines[0])
        self.assertTrue(
            issue_lines[0].startswith(
                "Room revenue change does not match the historical table."
            )
        )
        self.assertEqual(saved, [])
        return None


class LiveModelGuardTests(unittest.TestCase):
    def test_live_model_requests_are_blocked(self) -> None:
        import pydantic_ai.models as models

        self.assertFalse(models.ALLOW_MODEL_REQUESTS)
        return None


if __name__ == "__main__":
    unittest.main()
