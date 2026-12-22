"""Orchestrator entrypoint for a single scrape -> delta -> upload job run."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from src.scraper import Article, fetch_articles, save_markdown_files
from src.state import (
    ArticleState,
    compute_content_hash,
    compute_delta,
    load_state,
    load_store_name,
    save_state,
)
from src.uploader import GeminiFileSearchUploader, VectorStoreUploader

logger = logging.getLogger(__name__)


def configure_logging() -> None:
    """Configure structured console logging based on LOG_LEVEL."""
    level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _parse_csv_env(*names: str) -> tuple[str, ...]:
    seen: set[str] = set()
    values: list[str] = []
    for name in names:
        raw = os.getenv(name, "")
        for item in raw.split(","):
            cleaned = item.strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                values.append(cleaned)
    return tuple(values)


def _write_run_report(report_path: Path, report: dict[str, Any]) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _resolve_api_key() -> str:
    return (os.getenv("GEMINI_API_KEY") or os.getenv("API_KEY") or "").strip()


def select_articles_for_sync(
    articles: Sequence[Article],
    *,
    max_upload_articles: int = 0,
    pinned_ids: Sequence[str] = (),
) -> list[Article]:
    """Select which scraped articles to sync into the vector store.

    When `max_upload_articles <= 0`, all scraped articles are synced.
    When `max_upload_articles > 0`, the top `max_upload_articles` most recently
    updated articles are synced, plus any explicitly pinned article IDs.
    """
    if max_upload_articles <= 0 or len(articles) <= max_upload_articles:
        return list(articles)

    selected: list[Article] = list(articles[:max_upload_articles])
    selected_ids = {article.article_id for article in selected}

    if pinned_ids:
        by_id = {article.article_id: article for article in articles}
        for pinned_id in pinned_ids:
            if pinned_id not in selected_ids and pinned_id in by_id:
                selected.append(by_id[pinned_id])
                selected_ids.add(pinned_id)

    return selected


def run_sync_job(*, uploader: VectorStoreUploader | None = None) -> int:
    """Execute one scrape -> delta -> upload -> persist cycle and return exit code."""
    load_dotenv()

    source_base_url = os.getenv("SOURCE_BASE_URL", "").strip()
    if not source_base_url:
        logger.error("SOURCE_BASE_URL is not set. Configure it in .env or environment variables.")
        return 1

    locale = os.getenv("SOURCE_LOCALE", "en-us").strip() or "en-us"
    # MAX_ARTICLES=0 scrapes the entire published help center via pagination (fast & complete).
    max_scrape_articles = int(os.getenv("MAX_ARTICLES", "0"))
    # MAX_UPLOAD_ARTICLES caps indexed articles for Free Tier quota safety (0 = sync all).
    max_upload_articles = int(os.getenv("MAX_UPLOAD_ARTICLES", "50"))
    pinned_article_ids = _parse_csv_env("PINNED_ARTICLE_IDS", "EXTRA_ARTICLE_IDS")

    output_dir = Path(os.getenv("OUTPUT_DIR", "./data/articles"))
    state_path = Path(os.getenv("STATE_PATH", "./state/sync_state.json"))
    report_path = Path(os.getenv("REPORT_PATH", "./artifacts/last_run.json"))
    dry_run = _env_bool("DRY_RUN", default=False)

    scraped_articles = fetch_articles(
        source_base_url,
        locale=locale,
        max_articles=max_scrape_articles,
        extra_article_ids=pinned_article_ids,
    )
    file_paths = save_markdown_files(scraped_articles, output_dir)

    sync_articles = select_articles_for_sync(
        scraped_articles,
        max_upload_articles=max_upload_articles,
        pinned_ids=pinned_article_ids,
    )
    if len(sync_articles) != len(scraped_articles):
        logger.info(
            "Selected %d of %d scraped articles for vector-store sync "
            "(MAX_UPLOAD_ARTICLES=%d, pinned=%d).",
            len(sync_articles),
            len(scraped_articles),
            max_upload_articles,
            len(pinned_article_ids),
        )

    previous_state = load_state(state_path)
    persisted_store_name = load_store_name(state_path)
    delta = compute_delta(sync_articles, previous_state)
    content_hashes = {
        article.article_id: compute_content_hash(article.markdown) for article in sync_articles
    }

    if dry_run:
        logger.info(
            "DRY_RUN=true — skipping remote upload and state mutation. "
            "Summary: added=%d updated=%d skipped=%d",
            len(delta.added),
            len(delta.updated),
            len(delta.skipped),
        )
        _write_run_report(
            report_path,
            {
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "mode": "dry_run",
                "store_name": persisted_store_name,
                "total_scraped": len(scraped_articles),
                "total_selected_for_sync": len(sync_articles),
                "added": len(delta.added),
                "updated": len(delta.updated),
                "skipped": len(delta.skipped),
                "uploaded_files": 0,
                "estimated_chunks_embedded": 0,
            },
        )
        return 0

    active_uploader = uploader
    if active_uploader is None:
        api_key = _resolve_api_key()
        if not api_key:
            logger.error(
                "GEMINI_API_KEY (or API_KEY) is not set. "
                "Set it in .env/environment or run with DRY_RUN=true."
            )
            return 1

        configured_store = os.getenv("FILE_SEARCH_STORE_NAME", "").strip() or persisted_store_name
        store_display_name = os.getenv("FILE_SEARCH_STORE_DISPLAY_NAME", "kb-delta-store").strip()
        chunk_max = int(os.getenv("CHUNK_MAX_TOKENS", "300"))
        chunk_overlap = int(os.getenv("CHUNK_OVERLAP_TOKENS", "40"))
        upload_delay = float(os.getenv("UPLOAD_DELAY_SECONDS", "1.0"))

        active_uploader = GeminiFileSearchUploader(
            api_key=api_key,
            store_name=configured_store,
            store_display_name=store_display_name or "kb-delta-store",
            max_tokens_per_chunk=chunk_max,
            max_overlap_tokens=chunk_overlap,
            upload_delay_seconds=upload_delay,
        )

    existing_doc_names = {
        article_id: entry.remote_document_name for article_id, entry in previous_state.items()
    }

    summary = active_uploader.sync_delta(
        added=delta.added,
        updated=delta.updated,
        skipped_count=len(delta.skipped),
        file_paths=file_paths,
        existing_document_names=existing_doc_names,
        content_hashes=content_hashes,
    )

    next_state = dict(previous_state)
    for article in (*delta.added, *delta.updated):
        upload_item = summary.uploaded_items.get(article.article_id)
        remote_doc_name = (
            upload_item.remote_document_name
            if upload_item is not None
            else existing_doc_names.get(article.article_id)
        )
        next_state[article.article_id] = ArticleState(
            article_id=article.article_id,
            slug=article.slug,
            url=article.url,
            content_hash=content_hashes[article.article_id],
            updated_at=article.updated_at,
            remote_document_name=remote_doc_name,
        )

    save_state(state_path, next_state, store_name=summary.store_name)

    report = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "mode": "live",
        "store_name": summary.store_name,
        "store_active_documents": summary.store_active_documents,
        "total_scraped": len(scraped_articles),
        "total_selected_for_sync": len(sync_articles),
        "added": summary.files_added,
        "updated": summary.files_updated,
        "skipped": summary.files_skipped,
        "recovered_from_remote": summary.recovered_from_remote,
        "uploaded_files": summary.files_added + summary.files_updated,
        "estimated_chunks_embedded": summary.estimated_chunks_embedded,
    }
    _write_run_report(report_path, report)

    logger.info(
        "Sync complete. Summary: added=%d updated=%d skipped=%d "
        "(recovered_from_remote=%d) | uploaded_files=%d estimated_chunks_embedded=%d",
        summary.files_added,
        summary.files_updated,
        summary.files_skipped,
        summary.recovered_from_remote,
        summary.files_added + summary.files_updated,
        summary.estimated_chunks_embedded,
    )
    return 0


def main() -> int:
    """CLI entrypoint wrapper."""
    configure_logging()
    return run_sync_job()


if __name__ == "__main__":
    raise SystemExit(main())
