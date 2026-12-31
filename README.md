# Autolysis

An LLM-powered script that analyzes any CSV file and produces a short report with charts and a narrated `README.md`.

Given a CSV, `autolysis.py` profiles the data, asks Gemini which analyses suit it best, runs them locally (correlation, outliers, clustering, time series, category breakdowns), renders charts, and has the LLM write a story around the findings.

## Setup

1. Install [uv](https://github.com/astral-sh/uv) if you don't already have it.
2. Get a free Gemini API key at https://aistudio.google.com/apikey.
3. Export the key:

   ```bash
   export GEMINI_API_KEY=your_key_here
   ```

   (`GOOGLE_API_KEY` also works.)

## Run

```bash
uv run autolysis.py path/to/dataset.csv
```

For example:

```bash
uv run autolysis.py goodreads.csv
```

## Output

A folder named after the CSV is created in the current directory. It contains:

- Up to 3 charts (`.png`)
- `README.md` — the LLM-written report embedding those charts

Example: running on `happiness.csv` creates `happiness/` with the charts and report inside.

## Optional

Switch the model by setting `GEMINI_MODEL` (default: `gemini-2.5-flash-lite`):

```bash
export GEMINI_MODEL=gemini-2.5-flash
```
