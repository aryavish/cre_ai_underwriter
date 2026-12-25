# Hotel underwriting

Reads a hotel offering memorandum PDF and writes an underwriting report.

The only live path is autocalc from the memorandum, then the three auditors, then the senior writer, then the final report. There is no page classification, OCR, or table extraction. Year 1 NOI is optional.

## Architecture

`main.run_pipeline` is the shared entry point for the command line and Streamlit. Each run uploads the whole PDF once and then walks these stages:

1. **Underwriting** (`src/underwriting.py`). The autocalc agent reads the PDF and may call `execute_python_analysis`. Each successful calculation is stored by name. A second report agent writes the preliminary report from those stored lines and has no tools.
2. **Markdown**. Dataset labels in the preliminary text are rewritten for publication.
3. **Audit** (`src/agent_review.py`). Financial, market, and investment auditors post to a shared board, then comment in that same order. Structured outputs are the Pydantic models in `src/schemas.py`. The host writes `audit_board.json` and one audit file per agent.
4. **Revision** (`src/senior_revision.py`). The senior writer reads the preliminary report, the three audits, and the consensus section of the board. It may run Python only to correct a calculation error it accepts.
5. **PDF** (`src/report.py`). Pandoc writes the preliminary and senior reports. If conversion fails, the same text is kept as Markdown.

Every model call goes through `src/llm_client.py`: a pydantic-ai `GoogleModel`, Gemini file upload, `run_sync()`, token ledger, and retries. The pipeline itself stays synchronous. Streamlit uses a worker thread only so the elapsed clock can keep moving.

Python snippets run in the Docker container `sandbox` from the image `python-sandbox:latest`. The container has no network and no host mounts. Snippets receive `pd`, `np`, `compute_seasonal_tables`, and earlier stored results. They do not receive extracted tables.

`config.py` holds model names, token rates, prompt paths, and the NOI horizon.

## Prompts

Prompts in this repo are currently hidden by author.



## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Put `GEMINI_API_KEY` in `.env`. Docker must be running, and the `python-sandbox:latest` image must already exist. PDF export needs Pandoc and XeLaTeX.

## Run

```bash
python main.py --pdf path/to/memorandum.pdf
```

`--run-times N` runs the full pipeline N times (1 to 10, default 1). `--include-pf-noi` adds the independent Year 1 NOI forecast. The command line writes `{pdf stem}_N_preliminary.pdf` and `{pdf stem}_N_senior.pdf` in the project root. The log is `hotel_om.log`.

## Streamlit

```bash
streamlit run app.py
```

Open the local URL, upload an offering memorandum PDF, optionally turn on the Year 1 NOI forecast, choose the Gemini model, and choose **Generate Underwriting Report**. Each browser session keeps its own results. Each click writes its files under `runs/`, including the preliminary and senior reports, calculation CSVs, and audit files. `python main.py` uses the same pipeline.

## Tests

```bash
python -m pytest
```

The unit tests do not call Gemini. They stub the sandbox and block live model requests.
