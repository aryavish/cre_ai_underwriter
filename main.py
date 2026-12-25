"""Run the hotel offering-memorandum underwriting pipeline.

The command-line path and the Streamlit app both send the whole
memorandum through autocalc, then the three auditors, then the
senior writer, then the final report.
"""

from __future__ import annotations

import argparse
import contextvars
import logging
import os
import queue
import sys
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import config
from src.agent_review import run_agent_reviews
from src.llm_client import estimate_token_cost, log_token_usage
from src.report import replace_dataset_labels, write_reports
from src.senior_revision import run_senior_revision
from src.underwriting import run_underwriting

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[str, str, str], None]
TickCallback = Callable[[], None]

PIPELINE_STAGES: tuple[str, ...] = (
    "initialization",
    "underwriting",
    "report_markdown",
    "audit",
    "revision",
    "report_pdf",
)


@dataclass
class PipelineResult:
    """Outputs from one full underwriting pass.

    ``analysis_mode`` is ``autocalc``.
    """

    run_number: int
    report_markdown: str
    report_path: Path | None
    input_tokens: int
    output_tokens: int
    cost: float
    elapsed_seconds: float
    output_dir: Path
    analysis_mode: str = "autocalc"
    preliminary_report_path: Path | None = None


def configure_logging() -> None:
    """Send each run's log to ``hotel_om.log`` and to the console.

    The log file is overwritten at the start of the run.
    """
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()
    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    file_handler = logging.FileHandler(config.LOG_PATH, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    root.addHandler(file_handler)
    root.addHandler(stream_handler)
    return None


def callable_name(fn) -> str:
    """Return a function name that is safe to write in the audit log."""
    try:
        name = fn.__name__
    except Exception:
        name = None
    if isinstance(name, str) and name:
        return name
    return type(fn).__name__


def call_timed(fn, *args, kind: str = "Function"):
    """Call ``fn`` and log its runtime in minutes for an audit."""
    started = time.perf_counter()
    try:
        return fn(*args)
    finally:
        minutes = (time.perf_counter() - started) / 60
        logger.info(
            "%s %s runtime: %.2f minutes",
            kind,
            callable_name(fn),
            minutes,
        )


def run_times_argument(value: str) -> int:
    """Accept a full-pipeline run count from 1 through 10."""
    try:
        count = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "run_times must be an integer from 1 to 10"
        ) from exc
    if count < 1 or count > 10:
        raise argparse.ArgumentTypeError("run_times must be from 1 to 10")
    return count


def run_pipeline(
    pdf_path: Path,
    run_times: int,
    on_progress: ProgressCallback | None = None,
    output_dir: Path | None = None,
    on_tick: TickCallback | None = None,
    include_pf_noi: bool = False,
) -> list[PipelineResult]:
    """Run the full underwriting pipeline ``run_times`` times.

    Each run sends the whole memorandum to autocalc, writes the
    preliminary report, runs the three auditors and the senior
    writer, then writes the final report. ``output_dir`` defaults to
    the project root, which is the command-line behavior. A directory
    keeps that run's files together.

    Args:
        pdf_path: Offering memorandum PDF.
        run_times: How many times to run the full pipeline. Integer from 1 to 10.
        on_progress: Optional ``(stage_id, status, message)`` callback.
            Status is ``running``, ``completed``, or ``failed``. Worker threads
            queue these calls so the callback runs on the caller thread.
        output_dir: Directory for the report and audit files.
            ``None`` writes to the project root.
        on_tick: Optional callback from the caller thread while work is
            still in flight. The command line omits it.
        include_pf_noi: When true, the autocalc report prompt also asks for
            the independent Year 1 NOI forecast.

    Returns:
        One result per completed pass, in run order.

    Raises:
        FileNotFoundError: If the PDF does not exist.
    """
    started = time.perf_counter()
    run_started = started
    work_dir = config.PROJECT_ROOT if output_dir is None else output_dir
    # Remember the thread that called run_pipeline. Streamlit can be
    # updated only on that thread.
    caller_ident = threading.get_ident()
    # Workers leave stage updates here instead of touching the UI themselves.
    progress_queue: queue.Queue[tuple[str, str, str]] = queue.Queue()

    def notify(stage_id: str, status: str, message: str) -> None:
        # This thread is the caller, so the progress callback may run now.
        if threading.get_ident() == caller_ident:
            if on_progress is not None:
                on_progress(stage_id, status, message)
            return None
        # A worker cannot update Streamlit, so hand the update to the caller.
        progress_queue.put((stage_id, status, message))
        return None

    def drain() -> None:
        """Deliver queued stage updates, then let the caller repaint."""
        while True:
            try:
                # Do not wait. An empty queue means the workers are quiet.
                stage_id, status, message = progress_queue.get_nowait()
            except queue.Empty:
                break
            if on_progress is not None:
                on_progress(stage_id, status, message)
        if on_tick is not None:
            # Repaint logs and the clock while work is still going.
            on_tick()
        return None

    @contextmanager
    def stage(stage_id: str, message: str):
        """Mark one pipeline stage running, then completed or failed.

        The body does the work. This wrapper only reports status. A
        failure is reported and then re-raised.
        """
        notify(stage_id, "running", message)
        try:
            yield
        except Exception as exc:
            notify(stage_id, "failed", str(exc))
            raise
        notify(stage_id, "completed", message)
        return None

    results: list[PipelineResult] = []
    with stage("initialization", f"Starting pipeline for {pdf_path.name}"):
        if not pdf_path.is_file():
            raise FileNotFoundError(
                f"Offering memorandum PDF not found: {pdf_path}"
            )
        # Pandoc's PDF step needs xelatex. Put its bin directory first.
        os.environ["PATH"] = (
            str(config.TEX_BIN) + os.pathsep + os.environ.get("PATH", "")
        )

    combined_usage: dict = {"_ledger": []}
    for run_number in range(1, run_times + 1):
        token_usage: dict = {"_lock": threading.Lock()}
        logger.info(
            "Starting underwriting pipeline run %s of %s, for file: %s",
            run_number,
            run_times,
            pdf_path.name,
        )

        def wait_for_call(fn, /, *args):
            """Run ``fn`` and keep repainting until it returns.

            Underwriting is one model path. The caller thread waits and
            ticks so the elapsed clock keeps moving.
            """
            if on_tick is None:
                return fn(*args)
            # The worker must see the selected model and the run-log token.
            ctx = contextvars.copy_context()
            outcome: dict = {}

            def run() -> None:
                try:
                    outcome["value"] = fn(*args)
                except BaseException as exc:
                    outcome["error"] = exc
                return None

            # Model work stays off the caller thread so the clock can move.
            worker = threading.Thread(target=ctx.run, args=(run,))
            worker.start()
            try:
                while worker.is_alive():
                    # Wake about every 50ms, then deliver queued updates.
                    worker.join(timeout=0.05)
                    drain()
            finally:
                worker.join()
            drain()
            if "error" in outcome:
                raise outcome["error"]
            return outcome.get("value")

        with stage("underwriting", "Running the master analysis"):
            reports = wait_for_call(
                run_underwriting,
                token_usage,
                work_dir,
                include_pf_noi,
                pdf_path,
            )

        with stage("report_markdown", "Preparing the Markdown report"):
            report_markdown = "\n\n".join(
                replace_dataset_labels(report) for report in reports
            )
        preliminary_markdown = report_markdown
        with stage("audit", "Auditing the report"):
            wait_for_call(
                run_agent_reviews,
                report_markdown,
                token_usage,
                work_dir,
                "",
                "",
            )
        with stage("revision", "Revising the report"):
            revised = wait_for_call(
                run_senior_revision,
                report_markdown,
                token_usage,
                work_dir,
            )
            report_markdown = replace_dataset_labels(revised)
            reports = [preliminary_markdown, revised]

        with stage("report_pdf", "Writing the PDF report"):
            written = write_reports(
                reports,
                pdf_path,
                run_number,
                work_dir,
                name_suffixes=["preliminary", "senior"],
            )

        log_token_usage(token_usage)
        combined_usage["_ledger"].extend(token_usage.get("_ledger", []))
        input_tokens, output_tokens, run_cost = estimate_token_cost(token_usage)
        preliminary_report_path = written[0] if written else None
        report_path = written[1] if len(written) > 1 else (
            written[-1] if written else None
        )
        results.append(
            PipelineResult(
                run_number=run_number,
                report_markdown=report_markdown,
                report_path=report_path,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost=run_cost,
                elapsed_seconds=time.perf_counter() - run_started,
                output_dir=work_dir,
                preliminary_report_path=preliminary_report_path,
            )
        )
        run_started = time.perf_counter()
        logger.info("completed run %s of %s", run_number, run_times)

    cost = estimate_token_cost(combined_usage)[2]
    elapsed_minutes = (time.perf_counter() - started) / 60
    logger.info("completed %s", pdf_path.name)
    logger.info(
        "Total run time: %.2f minutes. Estimated token cost: $%.2f",
        elapsed_minutes,
        cost,
    )
    return results


def main(argv: list[str] | None = None) -> None:
    """Parse arguments and run the pipeline."""
    configure_logging()
    parser = argparse.ArgumentParser(
        description="Run the hotel offering-memorandum underwriting pipeline."
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        default=config.PDF_PATH,
        help="Offering memorandum PDF. Defaults to OM/vegas_mainstay.pdf.",
    )
    parser.add_argument(
        "--run-times",
        type=run_times_argument,
        default=config.RUN_TIMES,
        help="How many times to run the full pipeline. Integer from 1 to 10. Default is 1. Each run writes {pdf stem}_N.pdf.",
    )
    parser.add_argument(
        "--include-pf-noi",
        action="store_true",
        help="Add the independent Year 1 NOI forecast to the autocalc report.",
    )
    args = parser.parse_args(argv)
    try:
        run_pipeline(
            args.pdf,
            args.run_times,
            include_pf_noi=args.include_pf_noi,
        )
    except Exception:
        logger.exception("Pipeline failed with args: %s", args)
        raise
    return None


if __name__ == "__main__":
    main()
    print("Pipeline completed. Exiting...")
