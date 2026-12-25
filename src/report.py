"""Replace dataset labels and write the underwriting report.

The published report says ``[financials]``, ``[STR Report]``, and
``[SubjProp Report]``. Pandoc writes the PDF. A conversion failure
keeps the same text as Markdown.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pypandoc

import config

logger = logging.getLogger(__name__)


def replace_dataset_labels(report: str) -> str:
    """Replace dataset names with the labels used in the published report.

    The model often escapes the underscore, so ``df\\_fin`` is replaced
    as well as ``df_fin``.
    """
    labeled = report
    # Escaped names come first. Replacing ``df_fin`` earlier would leave
    # the backslash from a Markdown ``df\_fin`` in the published label.
    for name, label in (
        ("df\\_fin", "[financials]"),
        ("df\\_str", "[STR Report]"),
        ("df\\_char", "[SubjProp Report]"),
        ("df_fin", "[financials]"),
        ("df_str", "[STR Report]"),
        ("df_char", "[SubjProp Report]"),
    ):
        labeled = labeled.replace(name, label)
    return labeled


def write_reports(
    reports: list[str],
    source_pdf: Path,
    run_number: int,
    output_dir: Path | None = None,
    name_suffixes: list[str] | None = None,
) -> list[Path]:
    """Write each report to PDF, or to Markdown if pandoc conversion fails.

    The file name is ``{hotel}_{run_number}.pdf``. A suffix, when
    given, is added before the extension, as in
    ``{hotel}_{run_number}_preliminary.pdf``.

    Args:
        reports: Final report texts from this pipeline run.
        source_pdf: Offering memorandum that produced the reports.
            Its stem is the hotel name in the file name.
        run_number: Pipeline run number, used as the file suffix.
        output_dir: Directory for the report. Defaults to the project root.
        name_suffixes: One label per report. ``None`` keeps the
            unsuffixed name.

    Returns:
        Paths of the PDF or Markdown files that were written.

    Raises:
        ValueError: If ``name_suffixes`` does not match ``reports``.
    """
    if name_suffixes is not None and len(name_suffixes) != len(reports):
        raise ValueError("name_suffixes must have one entry per report")
    directory = config.PROJECT_ROOT if output_dir is None else output_dir
    written: list[Path] = []
    for index, report in enumerate(reports):
        final_report = replace_dataset_labels(report)
        suffix = ""
        if name_suffixes is not None:
            suffix = f"_{name_suffixes[index]}"
        output_stem = directory / f"{source_pdf.stem}_{run_number}{suffix}"
        pdf_path = output_stem.with_suffix(".pdf")
        try:
            # Landscape, small type, and the math extensions the prompts use.
            pypandoc.convert_text(
                final_report,
                to="pdf",
                format=(
                    "markdown"
                    "+raw_tex"
                    "+tex_math_dollars"
                    "+tex_math_single_backslash"
                ),
                outputfile=str(pdf_path),
                extra_args=[
                    "--standalone",
                    "--pdf-engine=xelatex",
                    "-V",
                    "geometry:landscape,margin=0.3in",
                    "-V",
                    "fontsize=9pt",
                    "--wrap=auto",
                ],
            )
        except Exception as exc:
            logger.info(
                "Error found, converting to markdown instead:\n%s",
                exc,
            )
            markdown_path = output_stem.with_suffix(".md")
            markdown_path.write_text(final_report, encoding="utf-8")
            logger.info("Wrote report %s", markdown_path)
            written.append(markdown_path)
            continue
        logger.info("Wrote report %s", pdf_path)
        written.append(pdf_path)
    return written
