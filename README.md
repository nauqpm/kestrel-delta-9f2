# kestrel-delta-9f2

Scrapes a Help Center into clean Markdown and uploads articles to a Google Gemini File Search Store via the Python API. Runs as a daily delta sync so only newly added or updated articles are indexed.

## Setup

Create `.env` from `.env.sample` (`cp .env.sample .env` or `Copy-Item .env.sample .env`) and configure the main variables:

- `SOURCE_BASE_URL` – Help Center base URL (Zendesk Help Center v2 API compatible).
- `GEMINI_API_KEY` – Gemini API key (`API_KEY` is also accepted for Docker runs).
- `MAX_UPLOAD_ARTICLES` – Upload cap for Gemini Free Tier safety (default `50`; `0` = all).
- `PINNED_ARTICLE_IDS` – Optional comma-separated article IDs always included in the sync set.

**Never commit `.env` or API keys.**

## Run Locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python main.py                                    # Scrape -> delta sync -> Gemini store
python -m src.ask "How do I add a YouTube video?" # Query the synced store
python -m unittest discover -s tests -v           # Run unit tests
```

## Run with Docker

```bash
docker build -t kestrel-delta-9f2 .
docker run --rm -e API_KEY="$GEMINI_API_KEY" -e SOURCE_BASE_URL="$SOURCE_BASE_URL" kestrel-delta-9f2 main.py
```

- On Windows PowerShell, pass env vars using `$env:GEMINI_API_KEY` and `$env:SOURCE_BASE_URL` (e.g. `-e API_KEY="$env:GEMINI_API_KEY" -e SOURCE_BASE_URL="$env:SOURCE_BASE_URL"`).
- Python 3.12 chosen for dependency compatibility (`python:3.12-slim`).
- Runs a single sync cycle and exits with code `0`.

## Sync Scope, Chunking & Delta Logic

- **Scope:** Scrapes all 399 published articles (`MAX_ARTICLES=0`, sorted by `updated_at desc`), but uploads only the 50 most recently updated articles plus `PINNED_ARTICLE_IDS` to stay within Gemini Free Tier limits.
- **Chunking:** Uses Gemini `white_space_config` with max `300` tokens per chunk and `40` overlap tokens. Because the Gemini API does not return per-file chunk counts, `estimated_chunks_embedded` is **ESTIMATED** as `1 + ceil((words - 300) / (300 - 40))` (words used as a proxy for tokens) when `words > 300` (`1` for `1..300`, `0` if empty).
- **Delta logic:** Computes SHA-256 over normalized Markdown to classify articles as `added`, `updated`, or `skipped`. Updated articles delete the old remote document (`force=True`) before re-uploading. If local state (`state/sync_state.json`) is missing, the uploader reconciles against `article_id` and `content_hash` metadata in the remote store (`recovered_from_remote`) so unchanged files are not uploaded twice; GitHub Actions cache is strictly an optimization while the remote store remains the source of truth.

## Daily Job

- GitHub Actions workflow: [.github/workflows/daily-sync.yml](.github/workflows/daily-sync.yml) (`cron: "0 2 * * *"` + `workflow_dispatch`); the same `src.ask` check also runs in the workflow (see run summary).
- Run log: https://github.com/nauqpm/kestrel-delta-9f2/actions/runs/50764794868
- Note: GitHub masks the source URL as `***` in logs because it is stored as a secret.
- Note: GitHub disables scheduled `cron` workflows on public repositories after 60 days of inactivity.

## Assistant Verification

- **Retrieval (`python -m src.ask`):** Verifies end-to-end File Search retrieval and citations against the API-populated Gemini File Search Store.
- **Sync (GitHub Actions logs):** Verifies scheduled and manual delta sync runs (`added`/`updated`/`skipped`), chunk estimates, and run artifacts.
- **Prompt & content (Google AI Studio):** Verifies only the system prompt and answer content (with the Markdown file attached directly), because the AI Studio Tools panel does not offer File Search for API-created stores.

**1. Terminal sanity check (`python -m src.ask`, API File Search Store):**

![Terminal sanity check via src.ask against the API File Search Store](docs/assistant-screenshot.png)

- The `Article URL:` lines at the bottom are printed by the script from File Search metadata; the model's reply sometimes uses Markdown links instead (measured over 5 runs: 2/5 included literal `Article URL:` lines, 5/5 cited the right article).
- The `grounded segments` count comes from Gemini's grounding attribution and varies across runs.

**2. Google AI Studio (prompt & content check with directly attached file):**

![Google AI Studio verification with directly attached Markdown file](docs/assistant-screenshot-aistudio.jpg)

## What I Cut / Trade-offs

- **50-article upload cap (+ pinned) instead of indexing all 399 articles:** Avoids Gemini Free Tier rate/quota limits while still scraping the full corpus locally (`MAX_UPLOAD_ARTICLES=0` removes the cap).
- **No remote deletion of unpublished articles & no web UI:** Focuses on idempotent `added`/`updated`/`skipped` sync and CLI verification (`src.ask`) rather than full corpus pruning or a frontend.
- **Estimated chunk metrics & flat JSON state:** Uses a local white-space formula (since Gemini hides exact server-side chunks) and remote-reconciled JSON state instead of a database.
