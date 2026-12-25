"""Frontend and pipeline-contract tests that do not call Gemini."""

from __future__ import annotations

import logging
import os
import queue
import shutil
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from pypdf import PdfWriter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from app import (
    RUN_TOKEN,
    RunLogHandler,
    should_reset_page,
)
from main import PIPELINE_STAGES, PipelineResult, run_pipeline


def setUpModule() -> None:
    """Block live model requests for this module."""
    os.environ.setdefault("GEMINI_API_KEY", "test-key")
    import pydantic_ai.models as models

    models.ALLOW_MODEL_REQUESTS = False
    return None


def blank_pdf(path: Path) -> None:
    """Write a one-page PDF without touching a language model."""
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    with path.open("wb") as handle:
        writer.write(handle)
    return None


def remember_tokens(token_usage: dict, input_tokens: int, output_tokens: int) -> None:
    """Append one fake model call to the ledger."""
    lock = token_usage.get("_lock")

    def record() -> None:
        token_usage.setdefault("_ledger", []).append((input_tokens, output_tokens))
        return None

    if lock is None:
        record()
        return None
    with lock:
        record()
    return None


class PageResetTests(unittest.TestCase):
    def test_reload_clears_a_finished_run(self) -> None:
        self.assertTrue(
            should_reset_page(
                page_token="reload-1",
                stored_token=None,
                has_activity=True,
            )
        )
        return None

    def test_widget_rerun_keeps_the_run(self) -> None:
        self.assertFalse(
            should_reset_page(
                page_token="reload-1",
                stored_token="reload-1",
                has_activity=True,
            )
        )
        return None

    def test_blank_form_is_not_cleared_again(self) -> None:
        self.assertFalse(
            should_reset_page(
                page_token="reload-1",
                stored_token=None,
                has_activity=False,
            )
        )
        return None

    def test_first_load_does_not_reset(self) -> None:
        self.assertFalse(
            should_reset_page(
                page_token=None,
                stored_token=None,
                has_activity=False,
            )
        )
        return None


class WorkerLogTests(unittest.TestCase):
    def test_worker_log_waits_for_the_caller_thread(self) -> None:
        lines: list[str] = []
        line_queue: queue.Queue[str] = queue.Queue()
        with tempfile.TemporaryDirectory() as temporary:
            handler = RunLogHandler(
                "run-token",
                Path(temporary) / "pipeline.log",
                lines.append,
                line_queue,
                threading.get_ident(),
            )
            handler.setFormatter(logging.Formatter("%(message)s"))

            def emit(message: str) -> None:
                token = RUN_TOKEN.set("run-token")
                try:
                    handler.emit(
                        logging.LogRecord(
                            "src.underwriting",
                            logging.INFO,
                            __file__,
                            1,
                            message,
                            (),
                            None,
                        )
                    )
                finally:
                    RUN_TOKEN.reset(token)
                return None

            worker = threading.Thread(
                target=emit,
                args=("Wrote the master analysis",),
            )
            worker.start()
            worker.join()
            emit("Starting pipeline")
        self.assertEqual(lines, ["Starting pipeline"])
        self.assertEqual(line_queue.get_nowait(), "Wrote the master analysis")
        return None


class PipelineContractTests(unittest.TestCase):
    def test_output_dir_and_stage_order_without_api_calls(self) -> None:
        events: list[tuple[str, str]] = []
        caller = threading.get_ident()
        progress_threads: list[int] = []
        tick_threads: list[int] = []
        underwriting_entered = threading.Event()
        underwriting_ticked = threading.Event()
        seen: dict = {}

        def on_progress(stage_id: str, status: str, message: str) -> None:
            progress_threads.append(threading.get_ident())
            events.append((stage_id, status))
            return None

        def on_tick() -> None:
            tick_threads.append(threading.get_ident())
            if underwriting_entered.is_set():
                underwriting_ticked.set()
            return None

        def underwrite(token_usage, output_dir, include_pf_noi, source_pdf):
            seen["underwrite"] = {
                "include_pf_noi": include_pf_noi,
                "source_pdf": source_pdf,
                "output_dir": output_dir,
            }
            remember_tokens(token_usage, 20, 15)
            underwriting_entered.set()
            if not underwriting_ticked.wait(timeout=2):
                raise AssertionError("elapsed clock did not tick during underwriting")
            return ["See df_fin, df_str, and df_char."]

        def review(report, token_usage, output_dir, data_prompt="", om_prompt=""):
            seen["review"] = {
                "report": report,
                "data_prompt": data_prompt,
                "om_prompt": om_prompt,
            }
            remember_tokens(token_usage, 4, 2)
            return None

        def revise(
            report,
            token_usage,
            output_dir,
            data_prompt="",
            om_prompt="",
        ):
            seen["revise"] = {
                "report": report,
                "data_prompt": data_prompt,
                "om_prompt": om_prompt,
            }
            remember_tokens(token_usage, 6, 3)
            return "Revised from the audits."

        def write_report(
            reports,
            source_pdf,
            run_number,
            output_dir=None,
            name_suffixes=None,
        ):
            seen["written"] = list(reports)
            seen["suffixes"] = name_suffixes
            directory = config.PROJECT_ROOT if output_dir is None else output_dir
            paths = []
            for suffix in name_suffixes or [""]:
                label = f"_{suffix}" if suffix else ""
                path = directory / f"{source_pdf.stem}_{run_number}{label}.pdf"
                path.write_bytes(b"%PDF-1.4\n")
                paths.append(path)
            return paths

        with tempfile.TemporaryDirectory() as temporary:
            work_dir = Path(temporary)
            pdf_path = work_dir / "contract_memo.pdf"
            blank_pdf(pdf_path)
            output_dir = work_dir / "out"
            output_dir.mkdir()
            with (
                patch("main.run_underwriting", side_effect=underwrite),
                patch("main.run_agent_reviews", side_effect=review),
                patch("main.run_senior_revision", side_effect=revise),
                patch("main.write_reports", side_effect=write_report),
            ):
                results = run_pipeline(
                    pdf_path,
                    1,
                    on_progress=on_progress,
                    output_dir=output_dir,
                    on_tick=on_tick,
                    include_pf_noi=True,
                )

            completed = [
                stage_id for stage_id, status in events if status == "completed"
            ]
            self.assertEqual(completed, list(PIPELINE_STAGES))
            self.assertTrue(progress_threads)
            self.assertTrue(tick_threads)
            self.assertTrue(all(ident == caller for ident in progress_threads))
            self.assertTrue(all(ident == caller for ident in tick_threads))

            def event_index(stage_id: str, status: str) -> int:
                for index, event in enumerate(events):
                    if event == (stage_id, status):
                        return index
                raise AssertionError(f"missing {(stage_id, status)}")

            self.assertLess(
                event_index("initialization", "completed"),
                event_index("underwriting", "running"),
            )
            self.assertLess(
                event_index("underwriting", "completed"),
                event_index("report_markdown", "running"),
            )
            self.assertLess(
                event_index("report_markdown", "completed"),
                event_index("audit", "running"),
            )
            self.assertLess(
                event_index("audit", "completed"),
                event_index("revision", "running"),
            )
            self.assertLess(
                event_index("revision", "completed"),
                event_index("report_pdf", "running"),
            )
            self.assertEqual(len(results), 1)
            result = results[0]
            self.assertEqual(result.analysis_mode, "autocalc")
            self.assertEqual(result.report_markdown, "Revised from the audits.")
            self.assertEqual(
                result.preliminary_report_path,
                output_dir / "contract_memo_1_preliminary.pdf",
            )
            self.assertEqual(
                result.report_path,
                output_dir / "contract_memo_1_senior.pdf",
            )
            self.assertTrue(result.report_path.is_file())
            self.assertEqual(result.input_tokens, 30)
            self.assertEqual(result.output_tokens, 20)
            self.assertGreater(result.cost, 0)
            self.assertTrue(seen["underwrite"]["include_pf_noi"])
            self.assertEqual(seen["underwrite"]["source_pdf"], pdf_path)
            self.assertIn("[financials]", seen["review"]["report"])
            self.assertEqual(seen["review"]["data_prompt"], "")
            self.assertEqual(seen["review"]["om_prompt"], "")
            self.assertEqual(seen["suffixes"], ["preliminary", "senior"])
            self.assertEqual(seen["written"][1], "Revised from the audits.")
            self.assertEqual(seen["revise"]["report"], seen["review"]["report"])
            self.assertEqual(seen["revise"]["data_prompt"], "")
            self.assertEqual(seen["revise"]["om_prompt"], "")
            self.assertFalse((config.PROJECT_ROOT / "contract_memo_1.pdf").exists())
        return None

    def test_failed_stage_is_reported_and_reraised(self) -> None:
        events: list[tuple[str, str]] = []

        def on_progress(stage_id: str, status: str, message: str) -> None:
            events.append((stage_id, status))
            return None

        with tempfile.TemporaryDirectory() as temporary:
            pdf_path = Path(temporary) / "broken.pdf"
            blank_pdf(pdf_path)
            output_dir = Path(temporary) / "out"
            output_dir.mkdir()
            with patch(
                "main.run_underwriting",
                side_effect=RuntimeError("autocalc down"),
            ):
                with self.assertRaisesRegex(RuntimeError, "autocalc down"):
                    run_pipeline(
                        pdf_path,
                        1,
                        on_progress=on_progress,
                        output_dir=output_dir,
                    )
        self.assertIn(("initialization", "completed"), events)
        self.assertIn(("underwriting", "running"), events)
        self.assertIn(("underwriting", "failed"), events)
        self.assertNotIn(("audit", "running"), events)
        return None


def sample_result(output_dir: Path, source_name: str) -> PipelineResult:
    """Build a finished run without calling the pipeline."""
    report_path = output_dir / "memo_1_senior.pdf"
    preliminary = output_dir / "memo_1_preliminary.pdf"
    report_path.write_bytes(b"%PDF-1.4\n")
    preliminary.write_bytes(b"%PDF-1.4\n")
    return PipelineResult(
        run_number=1,
        report_markdown=f"# Report for {source_name}",
        report_path=report_path,
        input_tokens=12,
        output_tokens=8,
        cost=0.01,
        elapsed_seconds=3.5,
        output_dir=output_dir,
        analysis_mode="autocalc",
        preliminary_report_path=preliminary,
    )


class StreamlitAppTests(unittest.TestCase):
    def setUp(self) -> None:
        from streamlit.testing.v1 import AppTest

        self.app_test_cls = AppTest
        self.created: list[Path] = []
        return None

    def tearDown(self) -> None:
        for directory in self.created:
            shutil.rmtree(directory, ignore_errors=True)
        return None

    def _fake_pipeline(self, calls: dict, fail: bool = False):
        def fake(
            pdf_path,
            run_times,
            on_progress=None,
            output_dir=None,
            on_tick=None,
            include_pf_noi=False,
        ):
            calls["include_pf_noi"] = include_pf_noi
            calls["n"] += 1
            self.created.append(output_dir)
            if fail:
                if on_progress is not None:
                    on_progress("underwriting", "running", "Running analysis")
                    on_progress("underwriting", "failed", "autocalc down")
                raise RuntimeError("autocalc down")
            if on_progress is not None:
                for stage_id in PIPELINE_STAGES:
                    on_progress(stage_id, "running", stage_id)
                    on_progress(stage_id, "completed", stage_id)
            return [sample_result(output_dir, pdf_path.name)]

        return fake

    def _run_upload(self, at, filename: str):
        at.file_uploader[0].upload(filename, b"%PDF-1.4\n", "application/pdf")
        at.run()
        at.button[0].click()
        at.run()
        return at

    def test_generate_uses_pipeline_once_and_shows_results(self) -> None:
        calls = {"n": 0}
        with patch("main.run_pipeline", self._fake_pipeline(calls)):
            at = self.app_test_cls.from_file(str(ROOT / "app.py"), default_timeout=30)
            at.run()
            self.assertEqual(at.title[0].value, "Hotel Underwriting Engine")
            self.assertFalse(at.file_uploader[0].disabled)
            self.assertTrue(at.button[0].disabled)
            self.assertEqual(at.progress[0].value, 0)
            self.assertEqual(at.progress[0].text, "Estimated 0% complete")
            self.assertEqual(len(at.toggle), 1)
            self.assertEqual(len(at.segmented_control), 1)
            self.assertEqual(calls["n"], 0)

            self._run_upload(at, "memo.pdf")
            self.assertEqual(calls["n"], 1)
            self.assertEqual(list(at.exception), [])
            labels = [tab.label for tab in at.tabs]
            self.assertEqual(
                labels,
                ["Underwriting Report", "Processing Summary"],
            )
            self.assertEqual(list(at.dataframe), [])
            download_labels = [button.label for button in at.download_button]
            self.assertIn("Download senior PDF", download_labels)
            self.assertIn("Download preliminary PDF", download_labels)
            self.assertIn("Download Markdown report", download_labels)
            self.assertNotIn("Download financial CSV", download_labels)
            report_text = " ".join(item.value for item in at.markdown)
            self.assertIn("Report for memo.pdf", report_text)
            self.assertIn("Input tokens: 12", report_text)
            self.assertIn("✅ **Audit agents** — Completed · 18%", report_text)
            self.assertIn("✅ **Senior revision** — Completed · 16%", report_text)
            stage_lines = [
                item.value
                for item in at.markdown
                if "PDF upload and initialization" in item.value
            ]
            self.assertEqual(len(stage_lines), 2)
            self.assertIn(
                "PDF upload and initialization** — Completed · 4%\n\n",
                stage_lines[0],
            )
            bordered = [
                node
                for node in at
                if getattr(node, "type", None) == "flex_container"
                and node.proto.flex_container.border
            ]
            self.assertEqual(len(bordered), 1)
            bordered_text = " ".join(
                getattr(child, "value", "")
                for child in bordered[0]
                if child is not bordered[0]
            )
            self.assertIn("PDF upload and initialization", bordered_text)
            self.assertIn("Audit agents", bordered_text)
            self.assertIn("Senior revision", bordered_text)
            self.assertIn("PDF report generation", bordered_text)
            self.assertNotIn("OCR processing", bordered_text)
            self.assertEqual(at.progress[0].value, 100)
            self.assertEqual(at.progress[0].text, "Estimated 100% complete")
            self.assertTrue(at.button[0].disabled)

            at.run()
            self.assertEqual(calls["n"], 1)
            at.query_params["page"] = "reload-1"
            at.run()
            self.assertEqual(calls["n"], 1)
            self.assertEqual(list(at.tabs), [])
            self.assertEqual(at.progress[0].value, 0)
            self.assertEqual(at.progress[0].text, "Estimated 0% complete")
            self.assertFalse(at.file_uploader[0].disabled)
            self.assertTrue(at.button[0].disabled)
            at.file_uploader[0].upload("memo.pdf", b"%PDF-1.4\n", "application/pdf")
            at.run()
            self.assertFalse(at.button[0].disabled)
            at.button[0].click()
            at.run()
            self.assertEqual(calls["n"], 2)
            self.assertTrue(at.button[0].disabled)
        return None

    def test_pipeline_failure_is_shown(self) -> None:
        calls = {"n": 0}
        with patch("main.run_pipeline", self._fake_pipeline(calls, fail=True)):
            at = self.app_test_cls.from_file(str(ROOT / "app.py"), default_timeout=30)
            at.run()
            self._run_upload(at, "memo.pdf")
            self.assertEqual(calls["n"], 1)
            self.assertEqual(list(at.exception), [])
            self.assertIn("autocalc down", at.error[0].value)
            self.assertTrue(at.button[0].disabled)
            self.assertEqual(calls["n"], 1)
            self.assertEqual(list(at.tabs), [])
        return None

    def test_two_sessions_do_not_share_reports(self) -> None:
        calls = {"n": 0}
        with patch("main.run_pipeline", self._fake_pipeline(calls)):
            first = self.app_test_cls.from_file(str(ROOT / "app.py"), default_timeout=30)
            second = self.app_test_cls.from_file(str(ROOT / "app.py"), default_timeout=30)
            first.run()
            second.run()
            self._run_upload(first, "alpha.pdf")
            self._run_upload(second, "beta.pdf")
            first_text = " ".join(item.value for item in first.markdown)
            second_text = " ".join(item.value for item in second.markdown)
            self.assertIn("Report for alpha.pdf", first_text)
            self.assertNotIn("Report for beta.pdf", first_text)
            self.assertIn("Report for beta.pdf", second_text)
            self.assertNotIn("Report for alpha.pdf", second_text)
        return None

    def test_year1_noi_toggle_is_sent_with_the_run(self) -> None:
        calls = {"n": 0}
        with patch("main.run_pipeline", self._fake_pipeline(calls)):
            at = self.app_test_cls.from_file(str(ROOT / "app.py"), default_timeout=30)
            at.run()
            self.assertEqual(
                at.toggle[0].label,
                f"Include {config.noi_forecast_label()} NOI forecast",
            )
            self.assertFalse(at.toggle[0].value)
            at.file_uploader[0].upload("memo.pdf", b"%PDF-1.4\n", "application/pdf")
            at.run()
            at.toggle[0].set_value(True).run()
            at.button[0].click()
            at.run()
        self.assertEqual(calls["n"], 1)
        self.assertTrue(calls["include_pf_noi"])
        page = " ".join(item.value for item in at.markdown)
        self.assertNotIn("Autocalc from the memorandum", page)
        self.assertNotIn("Master consolidated", page)
        return None


if __name__ == "__main__":
    unittest.main()
