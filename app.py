"""Streamlit frontend for the hotel underwriting pipeline."""

from __future__ import annotations

import contextvars
import logging
import queue
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st

import config
import main
from main import PIPELINE_STAGES, PipelineResult

logger = logging.getLogger("app")

UPLOADER_KEY = "offering_memorandum"
MODEL_OPTIONS = {
    "Standard 3.8": config.MODEL,
    "Cheap 3.1 Flash Lite": config.CHEAP_MODEL,
}

RUN_TOKEN: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "hotel_om_run_log",
    default=None,
)

STAGE_LABELS: dict[str, str] = {
    "initialization": "PDF upload and initialization",
    "underwriting": "LLM underwriting analysis",
    "report_markdown": "Markdown report generation",
    "audit": "Audit agents",
    "revision": "Senior revision",
    "report_pdf": "PDF report generation",
}

STATUS_LABELS = {
    "running": "Running",
    "completed": "Completed",
    "failed": "Failed",
}

# Share of a typical run, totaling 100. Heavier model steps count for more
# than local setup and the final file write.
STAGE_WEIGHTS: dict[str, int] = {
    "initialization": 4,
    "underwriting": 52,
    "report_markdown": 4,
    "audit": 18,
    "revision": 16,
    "report_pdf": 6,
}


class RunLogHandler(logging.Handler):
    """Append one run's pipeline log lines without mixing in another session."""

    def __init__(
        self,
        token: str,
        log_path: Path,
        on_line,
        line_queue: queue.Queue[str] | None = None,
        caller_ident: int | None = None,
    ) -> None:
        super().__init__()
        self.token = token
        self.log_path = log_path
        self.on_line = on_line
        self.line_queue = line_queue
        self.caller_ident = caller_ident
        self._emitting = False
        return None

    def emit(self, record: logging.LogRecord) -> None:
        if self._emitting or RUN_TOKEN.get() != self.token:
            return None
        self._emitting = True
        try:
            message = self.format(record)
            with self.log_path.open("a", encoding="utf-8") as handle:
                handle.write(message + "\n")
            # Session state belongs to the Streamlit thread. A worker only queues.
            if (
                self.line_queue is not None
                and threading.get_ident() != self.caller_ident
            ):
                self.line_queue.put(message)
                return None
            self.on_line(message)
        finally:
            self._emitting = False
        return None


def init_session() -> None:
    """Create the per-browser session keys once."""
    defaults = {
        "processing": False,
        "result": None,
        "error": None,
        "log_lines": [],
        "stages": {stage_id: "Pending" for stage_id in PIPELINE_STAGES},
        "status_message": "Upload an offering memorandum and generate a report.",
        "elapsed_seconds": 0.0,
        "page_token": None,
        "generate_armed": False,
        "report_started": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    return None


def browser_has_activity() -> bool:
    """Return whether this session is showing a run instead of a blank form."""
    if st.session_state.processing or st.session_state.result is not None:
        return True
    if st.session_state.error or st.session_state.log_lines:
        return True
    return any(
        status != "Pending" for status in st.session_state.stages.values()
    )


def query_token(name: str) -> str | None:
    """Return one query parameter, or None when it is absent."""
    value = st.query_params.get(name)
    if isinstance(value, list):
        value = value[0] if value else None
    if value is None or value == "":
        return None
    return str(value)


def should_reset_page(
    page_token: str | None,
    stored_token: str | None,
    has_activity: bool,
) -> bool:
    """Return whether this browser load should clear a finished run.

    A reload replaces the page token. Tabs, downloads, and other widget
    clicks keep the token already stored for this document. A blank form
    has nothing to clear, including the first load of the app.
    """
    if not has_activity or not page_token:
        return False
    return page_token != stored_token


def blank_session() -> None:
    """Return the page to the empty upload form."""
    st.session_state.processing = False
    st.session_state.result = None
    st.session_state.error = None
    st.session_state.log_lines = []
    st.session_state.stages = {
        stage_id: "Pending" for stage_id in PIPELINE_STAGES
    }
    st.session_state.status_message = (
        "Upload an offering memorandum and generate a report."
    )
    st.session_state.elapsed_seconds = 0.0
    st.session_state.generate_armed = False
    st.session_state.report_started = False
    st.session_state.pop(UPLOADER_KEY, None)
    return None


def apply_page_reset() -> None:
    """Clear a finished run when the browser reloads the page."""
    page_token = query_token("page")
    if should_reset_page(
        page_token,
        st.session_state.get("page_token"),
        browser_has_activity(),
    ):
        blank_session()
    if page_token:
        st.session_state.page_token = page_token
    return None


def install_reload_hook() -> None:
    """Mark a real browser reload with a new page token.

    The hook reads the parent document's navigation type. A refresh assigns
    a new token once. Opening the app and clicking widgets do not.
    """
    st.iframe(
        """
        <!DOCTYPE html>
        <html>
        <body>
        <script>
        (function () {
          try {
            var parentWin = window.parent;
            if (!parentWin || parentWin === window) return;
            var params = new URLSearchParams(parentWin.location.search);
            if (params.get("reload_from") === "1") {
              params.delete("reload_from");
              var query = params.toString();
              var cleaned = parentWin.location.pathname
                + (query ? "?" + query : "")
                + parentWin.location.hash;
              parentWin.history.replaceState(null, "", cleaned);
              return;
            }
            var entries = parentWin.performance.getEntriesByType("navigation");
            var nav = entries && entries.length ? entries[0] : null;
            if (!nav || nav.type !== "reload") return;
            params.set("page", String(Date.now()));
            params.set("reload_from", "1");
            parentWin.location.search = params.toString();
          } catch (error) {
            return;
          }
        })();
        </script>
        </body>
        </html>
        """,
        width=1,
        height=1,
        tab_index=-1,
        alt="Page reload handler",
    )
    return None


def reset_run_state() -> None:
    """Clear the previous run so a click cannot reuse its dataframes."""
    st.session_state.processing = True
    st.session_state.result = None
    st.session_state.error = None
    st.session_state.log_lines = []
    st.session_state.stages = {
        stage_id: "Pending" for stage_id in PIPELINE_STAGES
    }
    st.session_state.status_message = "Saving the uploaded PDF."
    st.session_state.elapsed_seconds = 0.0
    return None


def run_directory(upload_name: str) -> Path:
    """Create a new directory that belongs to this click only."""
    stem = Path(upload_name).stem
    safe = "".join(
        character if character.isalnum() or character in "-_" else "_"
        for character in stem
    )
    safe = safe or "memorandum"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    directory = config.PROJECT_ROOT / "runs" / f"{stamp}_{safe}"
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def stage_fraction() -> float:
    """Estimate completion from each stage's share of a typical run.

    A finished stage contributes its full share. A stage that is still
    running contributes half, so the bar moves when that work starts.
    """
    earned = 0.0
    for stage_id in PIPELINE_STAGES:
        status = st.session_state.stages.get(stage_id, "Pending")
        weight = STAGE_WEIGHTS[stage_id]
        if status == "Completed":
            earned += weight
        elif status == "Running":
            earned += weight * 0.5
    return earned / sum(STAGE_WEIGHTS[stage_id] for stage_id in PIPELINE_STAGES)


def percent_label() -> str:
    """Return the estimated completion text shown on the progress bar."""
    return f"Estimated {stage_fraction() * 100:.0f}% complete"


def stage_mark(status: str) -> str:
    """Use a green check once a stage has finished."""
    if status == "Completed":
        return "✅"
    if status == "Failed":
        return "❌"
    return "•"


def stage_board() -> str:
    """Render each stage, its status, and its share of the full run."""
    lines = []
    for stage_id in PIPELINE_STAGES:
        status = st.session_state.stages.get(stage_id, "Pending")
        weight = STAGE_WEIGHTS[stage_id]
        lines.append(
            f"{stage_mark(status)} **{STAGE_LABELS[stage_id]}** — "
            f"{status} · {weight}%"
        )
    return "\n\n".join(lines)


def persist_result_files(result: PipelineResult) -> None:
    """Write the Markdown report into the run directory."""
    directory = result.output_dir
    (directory / "report.md").write_text(result.report_markdown, encoding="utf-8")
    return None


@contextmanager
def capture_run_log(run_dir: Path, on_line, line_queue, caller_ident: int):
    """Record pipeline logs for this run, then detach the handler."""
    run_id = uuid.uuid4().hex
    handler = RunLogHandler(
        run_id,
        run_dir / "pipeline.log",
        on_line,
        line_queue,
        caller_ident,
    )
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    )
    loggers = [logging.getLogger(name) for name in ("main", "src", "app")]
    previous_levels = [item.level for item in loggers]
    for item in loggers:
        item.setLevel(logging.INFO)
        item.addHandler(handler)
    token = RUN_TOKEN.set(run_id)
    try:
        yield
    finally:
        RUN_TOKEN.reset(token)
        for item, level in zip(loggers, previous_levels, strict=True):
            item.removeHandler(handler)
            item.setLevel(level)
    return None


def execute_run(uploaded, paint, started: float) -> None:
    """Save the upload and call the existing pipeline once."""
    reset_run_state()
    paint()
    run_dir = run_directory(uploaded.name)
    pdf_path = run_dir / Path(uploaded.name).name
    pdf_path.write_bytes(uploaded.getvalue())

    def on_progress(stage_id: str, status: str, message: str) -> None:
        st.session_state.stages[stage_id] = STATUS_LABELS.get(status, status)
        st.session_state.status_message = (
            f"{STAGE_LABELS.get(stage_id, stage_id)} — "
            f"{st.session_state.stages[stage_id]}. {message}"
        )
        st.session_state.elapsed_seconds = time.perf_counter() - started
        paint()
        return None

    log_queue: queue.Queue[str] = queue.Queue()
    caller_ident = threading.get_ident()

    def on_line(message: str) -> None:
        # Only the Streamlit thread reaches this. Workers queue instead.
        st.session_state.log_lines.append(message)
        return None

    def take_queued_lines() -> None:
        while True:
            try:
                st.session_state.log_lines.append(log_queue.get_nowait())
            except queue.Empty:
                return None

    def on_tick() -> None:
        # The pipeline calls this on the main thread while underwriting is running.
        take_queued_lines()
        st.session_state.elapsed_seconds = time.perf_counter() - started
        paint()
        return None

    try:
        with capture_run_log(run_dir, on_line, log_queue, caller_ident):
            try:
                selected_model = MODEL_OPTIONS.get(
                    st.session_state.get("model_choice"),
                    config.MODEL,
                )
                logger.info("Using model %s", selected_model)
                with config.use_model(selected_model):
                    results = main.run_pipeline(
                        pdf_path,
                        1,
                        on_progress=on_progress,
                        output_dir=run_dir,
                        on_tick=on_tick,
                        include_pf_noi=bool(
                            st.session_state.get("include_pf_noi")
                        ),
                    )
            except Exception:
                logger.exception("Underwriting run failed")
                raise
        result = results[0]
        persist_result_files(result)
        st.session_state.result = result
        st.session_state.error = None
        st.session_state.status_message = (
            f"Underwriting report ready for {pdf_path.name}."
        )
    except Exception as exc:
        st.session_state.result = None
        st.session_state.error = str(exc)
        st.session_state.status_message = "Underwriting run failed."
    finally:
        take_queued_lines()
        st.session_state.elapsed_seconds = time.perf_counter() - started
        st.session_state.processing = False
        paint()
    return None


def pdf_download(column, label: str, path: Path | None, key: str) -> None:
    """Offer one PDF when the file was written."""
    if path is not None and path.suffix == ".pdf" and path.is_file():
        column.download_button(
            label,
            path.read_bytes(),
            file_name=path.name,
            mime="application/pdf",
            key=key,
        )
        return None
    if path is not None and path.suffix == ".md":
        st.warning(
            "PDF conversion failed. The Markdown report is available "
            "for download."
        )
    return None


def render_downloads(result: PipelineResult) -> None:
    """Offer the senior and preliminary reports from this session's result."""
    preliminary = result.preliminary_report_path
    senior_label = (
        "Download PDF report" if preliminary is None else "Download senior PDF"
    )
    width = 3 if preliminary else 2
    columns = st.columns(width)
    pdf_download(columns[0], senior_label, result.report_path, "download_pdf")
    if preliminary is not None:
        pdf_download(
            columns[1],
            "Download preliminary PDF",
            preliminary,
            "download_preliminary_pdf",
        )
    columns[-1].download_button(
        "Download Markdown report",
        result.report_markdown.encode("utf-8"),
        file_name="report.md",
        mime="text/markdown",
        key="download_markdown",
    )
    return None


def render_result(result: PipelineResult) -> None:
    """Show the report and run summary."""
    render_downloads(result)
    report_tab, summary_tab = st.tabs(
        ["Underwriting Report", "Processing Summary"]
    )
    with report_tab:
        st.markdown(result.report_markdown or "The report was empty.")
    with summary_tab:
        st.write(
            f"Execution time: {result.elapsed_seconds / 60:.2f} minutes "
            f"({result.elapsed_seconds:.1f} seconds)"
        )
        st.markdown(stage_board())
        st.write(f"Input tokens: {result.input_tokens}")
        st.write(f"Output tokens: {result.output_tokens}")
        st.write(f"Estimated cost: ${result.cost:.2f}")
    return None


def main_view() -> None:
    """Draw the underwriting page and run the pipeline only after a click."""
    st.set_page_config(page_title="Hotel Underwriting Engine", layout="wide")
    init_session()
    apply_page_reset()
    st.title("Hotel Underwriting Engine")
    uploaded = st.file_uploader(
        "Offering memorandum",
        type=["pdf"],
        help="Upload the hotel offering memorandum PDF.",
        key=UPLOADER_KEY,
        disabled=False,
    )
    if uploaded is not None:
        st.write(f"{uploaded.name} · {uploaded.size / 1024:.1f} KB")
    controls_locked = (
        st.session_state.generate_armed
        or st.session_state.report_started
        or st.session_state.processing
    )
    noi_label = config.noi_forecast_label()
    st.toggle(
        f"Include {noi_label} NOI forecast",
        value=False,
        key="include_pf_noi",
        help=(
            f"Add an independent {noi_label} NOI forecast to the "
            "underwriting report. Dollar amounts come from the memorandum."
        ),
        disabled=controls_locked,
    )
    st.segmented_control(
        "Model",
        list(MODEL_OPTIONS),
        default="Standard 3.8",
        key="model_choice",
        help="Choose the Gemini model for this run before generating the report.",
        disabled=controls_locked,
    )

    def arm_generate() -> None:
        """Remember the click before the button is drawn again."""
        st.session_state.generate_armed = True
        return None

    st.button(
        "Generate Underwriting Report",
        disabled=(
            st.session_state.generate_armed
            or st.session_state.report_started
            or st.session_state.processing
            or uploaded is None
        ),
        on_click=arm_generate,
        type="primary",
    )
    if (
        st.session_state.generate_armed
        and uploaded is not None
        and not st.session_state.report_started
    ):
        st.session_state.report_started = True
        st.session_state.generate_armed = False
        st.rerun()

    progress_bar = st.progress(stage_fraction(), text=percent_label())
    status_slot = st.empty()
    elapsed_slot = st.empty()
    with st.container(border=True):
        stage_slot = st.empty()
    with st.expander(
        "Processing log",
        expanded=bool(st.session_state.log_lines or st.session_state.error),
    ):
        log_slot = st.empty()

    def paint() -> None:
        progress_bar.progress(stage_fraction(), text=percent_label())
        status_slot.markdown(st.session_state.status_message)
        elapsed_slot.markdown(
            f"Elapsed: {st.session_state.elapsed_seconds:.1f} seconds"
        )
        stage_slot.markdown(stage_board())
        log_text = (
            "\n".join(list(st.session_state.log_lines)) or "No log messages yet."
        )
        log_slot.code(log_text, language="text")
        return None

    paint()
    if (
        st.session_state.report_started
        and uploaded is not None
        and st.session_state.result is None
        and st.session_state.error is None
        and not st.session_state.processing
    ):
        execute_run(uploaded, paint, time.perf_counter())

    if st.session_state.error:
        st.error(st.session_state.error)
    result = st.session_state.result
    if result is not None:
        render_result(result)
    install_reload_hook()
    return None


if __name__ == "__main__":
    main_view()
