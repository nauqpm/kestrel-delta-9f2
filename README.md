# kestrel-delta-9f2

One-shot knowledge-base delta sync job: scrapes support articles to clean Markdown, tracks SHA-256 content hashes, and idempotently uploads only new/updated docs to a Google Gemini File Search Store via Python API.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.sample .env
```
Set `SOURCE_BASE_URL` and `GEMINI_API_KEY` in `.env` (never commit `.env`). Verbatim assistant prompt is committed at [prompts/system_prompt.txt](prompts/system_prompt.txt).

## Run Locally & Docker

```powershell
# Offline scrape + delta dry run (no remote upload)
$env:DRY_RUN="true"; python main.py

# Full sync (scrape all -> SHA-256 delta -> Gemini File Search Store)
$env:DRY_RUN="false"; python main.py

# Sanity-check query using prompts/system_prompt.txt against the synced store
python -m src.ask "How do I add a YouTube video?"

# Run unit tests
python -m unittest discover -s tests -v

# Docker one-shot run (python:3.12-slim, exits 0)
docker build -t kestrel-delta-9f2 .
docker run --rm -e API_KEY="$env:GEMINI_API_KEY" -e SOURCE_BASE_URL="$env:SOURCE_BASE_URL" kestrel-delta-9f2 main.py
```

## Scraping, Chunking & Idempotent Delta Strategy

- **Scrape & Selection (`src/scraper.py`, `src/main.py`):** Paginates the Help Center API sorted by `updated_at desc` (`MAX_ARTICLES=0` scrapes all published articles), strips nav/scripts/ads, preserves headings/code blocks/relative links, and prepends `Article URL: <url>`. To stay safely within Gemini Free Tier rate limits, `MAX_UPLOAD_ARTICLES` defaults to `50` most recently updated articles (set `0` to sync the full corpus) plus optional `PINNED_ARTICLE_IDS` for core FAQ docs. Because scraping sorts by `updated_at desc`, edits to older articles bubble to the top and are detected as `updated`.
- **Chunking & Estimated Chunks (`src/uploader.py`):** Configures Gemini `file_search_stores` with `white_space_config` (`max_tokens_per_chunk=300`, `max_overlap_tokens=40`). Because Gemini performs chunking server-side and does not return an exact per-file chunk count, `estimated_chunks_embedded` is explicitly **estimated** via `1 + ceil((words - 300) / 260)` (when `words > 300`), logged alongside the store's `active_documents_count`.
- **Idempotent Delta State (`src/state.py`, `src/uploader.py`):** Uses SHA-256 over normalized Markdown. Each uploaded document is tagged with deterministic `display_name` (`<article_id>__<slug>.md`) and `custom_metadata` (`article_id`, `article_url`, `content_hash`). The remote store is the **source of truth**: even if GitHub Actions cache (`state/sync_state.json`) is evicted, unchanged articles are reconciled from remote metadata without duplicate uploads, and changed articles delete stale remote docs (`force=True`) before re-uploading.

## Daily Job Logs

- Workflow: [.github/workflows/daily-sync.yml](.github/workflows/daily-sync.yml) (runs daily at `02:00 UTC` via Docker; note GitHub disables scheduled crons on public repos after 60 days of inactivity).
- Latest Job Logs / Artifact: `[TODO: paste public GitHub Actions run URL]`

## Assistant Verification Screenshot

- Because Gemini `file_search_stores` created via API are not listed in an AI Studio Playground sidebar, verification runs `python -m src.ask` directly against the API-populated store with [prompts/system_prompt.txt](prompts/system_prompt.txt) _(optional AI Studio UI screenshot may also be added alongside it)_.
- Sample query: *"How do I add a YouTube video?"*
- Screenshot: `![Assistant citation screenshot](docs/assistant-screenshot.png)` _(TODO: add screenshot)_
