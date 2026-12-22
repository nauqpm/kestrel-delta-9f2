"""Programmatic, idempotent Google Gemini File Search Store uploader."""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from google import genai
from google.genai import types

from src.scraper import Article

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RemoteDocumentInfo:
    """Normalized metadata for a document currently stored in Gemini File Search."""

    name: str
    display_name: str
    article_id: str | None
    content_hash: str | None


@dataclass(frozen=True, slots=True)
class UploadItemResult:
    """Result for a single synced article (newly uploaded or reconciled from remote)."""

    article_id: str
    remote_document_name: str | None
    estimated_chunks: int


@dataclass(frozen=True, slots=True)
class UploadSummary:
    """Metrics reported after syncing a delta batch."""

    store_name: str
    files_added: int
    files_updated: int
    files_skipped: int
    estimated_chunks_embedded: int
    uploaded_items: Mapping[str, UploadItemResult]
    recovered_from_remote: int = 0
    store_active_documents: int | None = None


class VectorStoreUploader(Protocol):
    """Provider-agnostic contract for uploading delta Markdown files via API."""

    def sync_delta(
        self,
        *,
        added: Sequence[Article],
        updated: Sequence[Article],
        skipped_count: int,
        file_paths: Mapping[str, Path],
        existing_document_names: Mapping[str, str | None],
        content_hashes: Mapping[str, str],
    ) -> UploadSummary:
        """Upload added and updated articles, returning summary and remote document IDs."""
        ...


def build_remote_display_name(article: Article) -> str:
    """Deterministic display_name prefixed with article_id for remote reconciliation."""
    return f"{article.article_id}__{article.slug}.md"


def parse_remote_document(doc: Any) -> RemoteDocumentInfo:
    """Extract article_id and content_hash from a Gemini File Search Document."""
    name = str(getattr(doc, "name", "") or "")
    display_name = str(getattr(doc, "display_name", "") or "")
    metadata_map: dict[str, str] = {}

    for item in getattr(doc, "custom_metadata", None) or []:
        key = getattr(item, "key", None)
        val = getattr(item, "string_value", None)
        if isinstance(key, str) and isinstance(val, str):
            metadata_map[key] = val

    article_id = metadata_map.get("article_id")
    if not article_id and "__" in display_name:
        prefix = display_name.split("__", 1)[0].strip()
        if prefix:
            article_id = prefix

    content_hash = metadata_map.get("content_hash")
    return RemoteDocumentInfo(
        name=name,
        display_name=display_name,
        article_id=article_id,
        content_hash=content_hash,
    )


def estimate_chunk_count(
    text: str,
    *,
    max_tokens_per_chunk: int = 300,
    max_overlap_tokens: int = 40,
) -> int:
    """Estimate chunk count using a white-space sliding-window formula.

    Note: Gemini File Search performs server-side chunking and does not expose
    exact per-file chunk counts in its upload response. This estimate mirrors
    our configured `white_space_config` (`max_tokens_per_chunk`, `max_overlap_tokens`):
    `1 + ceil((words - max_tokens) / (max_tokens - overlap))` when `words > max_tokens`.
    """
    word_count = len(text.split())
    if word_count == 0:
        return 0
    if word_count <= max_tokens_per_chunk:
        return 1
    step = max(1, max_tokens_per_chunk - max_overlap_tokens)
    return 1 + math.ceil((word_count - max_tokens_per_chunk) / step)


class GeminiFileSearchUploader:
    """Idempotent uploader for Google Gemini File Search Stores via `google-genai`."""

    def __init__(
        self,
        api_key: str,
        *,
        store_name: str | None = None,
        store_display_name: str = "kb-delta-store",
        max_tokens_per_chunk: int = 300,
        max_overlap_tokens: int = 40,
        poll_interval_seconds: float = 2.0,
        upload_delay_seconds: float = 1.0,
        operation_timeout_seconds: float = 180.0,
        client: Any | None = None,
    ) -> None:
        if not api_key and client is None:
            raise ValueError("A Gemini API key is required to initialize GeminiFileSearchUploader.")
        if max_overlap_tokens >= max_tokens_per_chunk:
            raise ValueError("max_overlap_tokens must be smaller than max_tokens_per_chunk.")

        self._client = client if client is not None else genai.Client(api_key=api_key)
        self._store_name = store_name.strip() if store_name else None
        self._store_display_name = store_display_name
        self._max_tokens_per_chunk = max_tokens_per_chunk
        self._max_overlap_tokens = max_overlap_tokens
        self._poll_interval = poll_interval_seconds
        self._upload_delay = upload_delay_seconds
        self._operation_timeout = operation_timeout_seconds

    def ensure_store(self) -> str:
        """Return an existing File Search Store resource name or create one idempotently."""
        if self._store_name:
            store = self._client.file_search_stores.get(name=self._store_name)
            resolved = str(getattr(store, "name", self._store_name))
            logger.info("Using configured File Search Store: %s", resolved)
            self._store_name = resolved
            return resolved

        for store in self._client.file_search_stores.list():
            if getattr(store, "display_name", None) == self._store_display_name and getattr(
                store, "name", None
            ):
                self._store_name = str(store.name)
                logger.info(
                    "Reusing existing File Search Store '%s': %s",
                    self._store_display_name,
                    self._store_name,
                )
                return self._store_name

        created = self._client.file_search_stores.create(
            config={"display_name": self._store_display_name}
        )
        self._store_name = str(created.name)
        logger.info(
            "Created new File Search Store '%s': %s",
            self._store_display_name,
            self._store_name,
        )
        return self._store_name

    def _index_remote_documents(self, store_name: str) -> dict[str, list[RemoteDocumentInfo]]:
        """List documents currently in the store, keyed by article_id."""
        indexed: dict[str, list[RemoteDocumentInfo]] = {}
        try:
            for doc in self._client.file_search_stores.documents.list(parent=store_name):
                info = parse_remote_document(doc)
                if info.article_id:
                    indexed.setdefault(info.article_id, []).append(info)
        except Exception as exc:
            logger.warning("Could not list remote documents for %s (%s).", store_name, exc)
        return indexed

    def _delete_document_if_present(self, document_name: str | None) -> None:
        if not document_name:
            return
        try:
            self._client.file_search_stores.documents.delete(
                name=document_name,
                config={"force": True},
            )
            logger.info("Deleted stale remote document: %s", document_name)
        except Exception as exc:
            logger.warning(
                "Could not delete stale document %s (%s); continuing.", document_name, exc
            )

    def _wait_for_operation(self, operation: Any) -> Any:
        deadline = time.monotonic() + self._operation_timeout
        current = operation
        while not getattr(current, "done", False):
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Timed out waiting for indexing operation: {getattr(current, 'name', 'unknown')}"
                )
            time.sleep(self._poll_interval)
            current = self._client.operations.get(current)

        op_error = getattr(current, "error", None)
        if op_error:
            raise RuntimeError(f"File Search indexing failed: {op_error}")
        return current

    def _upload_single_article(
        self,
        store_name: str,
        article: Article,
        file_path: Path,
        *,
        content_hash: str,
    ) -> UploadItemResult:
        config = types.UploadToFileSearchStoreConfig(
            display_name=build_remote_display_name(article),
            mime_type="text/markdown",
            chunking_config=types.ChunkingConfig(
                white_space_config=types.WhiteSpaceConfig(
                    max_tokens_per_chunk=self._max_tokens_per_chunk,
                    max_overlap_tokens=self._max_overlap_tokens,
                )
            ),
            custom_metadata=[
                types.CustomMetadata(key="article_id", string_value=article.article_id),
                types.CustomMetadata(key="article_url", string_value=article.url),
                types.CustomMetadata(key="content_hash", string_value=content_hash),
            ],
        )

        last_error: Exception | None = None
        for attempt in range(1, 4):
            try:
                operation = self._client.file_search_stores.upload_to_file_search_store(
                    file_search_store_name=store_name,
                    file=str(file_path),
                    config=config,
                )
                finished = self._wait_for_operation(operation)
                response = getattr(finished, "response", None)
                doc_name = (
                    getattr(response, "document_name", None) if response is not None else None
                )
                chunks = estimate_chunk_count(
                    article.markdown,
                    max_tokens_per_chunk=self._max_tokens_per_chunk,
                    max_overlap_tokens=self._max_overlap_tokens,
                )
                return UploadItemResult(
                    article_id=article.article_id,
                    remote_document_name=str(doc_name) if doc_name else None,
                    estimated_chunks=chunks,
                )
            except Exception as exc:
                last_error = exc
                if attempt < 3:
                    backoff = attempt * 3.0
                    logger.warning(
                        "Upload failed for %s (%s); retrying in %.1fs (attempt %d/3)",
                        file_path.name,
                        exc,
                        backoff,
                        attempt,
                    )
                    time.sleep(backoff)

        if last_error is None:
            raise RuntimeError("Upload failed without captured exception")
        raise last_error

    def sync_delta(
        self,
        *,
        added: Sequence[Article],
        updated: Sequence[Article],
        skipped_count: int,
        file_paths: Mapping[str, Path],
        existing_document_names: Mapping[str, str | None],
        content_hashes: Mapping[str, str],
    ) -> UploadSummary:
        """Reconcile against remote store, upload only real deltas, and return metrics."""
        store_name = self.ensure_store()
        uploaded_items: dict[str, UploadItemResult] = {}
        total_estimated_chunks = 0
        recovered_from_remote = 0

        final_added: list[Article] = []
        final_updated: list[Article] = list(updated)
        remote_by_article: dict[str, list[RemoteDocumentInfo]] = {}

        if added or updated:
            remote_by_article = self._index_remote_documents(store_name)

        # Reconcile `added` against remote store so cache eviction never creates duplicates.
        for article in added:
            remote_docs = remote_by_article.get(article.article_id, [])
            target_hash = content_hashes[article.article_id]
            if len(remote_docs) == 1 and remote_docs[0].content_hash == target_hash:
                recovered_from_remote += 1
                uploaded_items[article.article_id] = UploadItemResult(
                    article_id=article.article_id,
                    remote_document_name=remote_docs[0].name,
                    estimated_chunks=0,
                )
            elif remote_docs:
                final_updated.append(article)
            else:
                final_added.append(article)

        if recovered_from_remote:
            logger.info(
                "Recovered %d unchanged articles from remote store (prevented duplicate uploads).",
                recovered_from_remote,
            )

        for idx, article in enumerate(final_updated):
            stale_names: list[str] = []
            local_doc_name = existing_document_names.get(article.article_id)
            if local_doc_name:
                stale_names.append(local_doc_name)
            for remote_doc in remote_by_article.get(article.article_id, []):
                if remote_doc.name and remote_doc.name not in stale_names:
                    stale_names.append(remote_doc.name)

            for doc_name in stale_names:
                self._delete_document_if_present(doc_name)

            result = self._upload_single_article(
                store_name,
                article,
                file_paths[article.article_id],
                content_hash=content_hashes[article.article_id],
            )
            uploaded_items[article.article_id] = result
            total_estimated_chunks += result.estimated_chunks
            if self._upload_delay > 0 and (idx + 1 < len(final_updated) or len(final_added) > 0):
                time.sleep(self._upload_delay)

        for idx, article in enumerate(final_added):
            result = self._upload_single_article(
                store_name,
                article,
                file_paths[article.article_id],
                content_hash=content_hashes[article.article_id],
            )
            uploaded_items[article.article_id] = result
            total_estimated_chunks += result.estimated_chunks
            if self._upload_delay > 0 and idx + 1 < len(final_added):
                time.sleep(self._upload_delay)

        active_docs: int | None = None
        try:
            refreshed = self._client.file_search_stores.get(name=store_name)
            raw_count = getattr(refreshed, "active_documents_count", None)
            active_docs = int(raw_count) if raw_count is not None else None
        except Exception as exc:
            logger.warning("Could not refresh store stats for %s (%s).", store_name, exc)

        total_files = len(final_added) + len(final_updated)
        logger.info(
            "Embedded %d files (estimated_chunks=%d via white_space_config max=%d/overlap=%d) "
            "into %s (active_docs=%s, recovered_from_remote=%d).",
            total_files,
            total_estimated_chunks,
            self._max_tokens_per_chunk,
            self._max_overlap_tokens,
            store_name,
            active_docs,
            recovered_from_remote,
        )

        return UploadSummary(
            store_name=store_name,
            files_added=len(final_added),
            files_updated=len(final_updated),
            files_skipped=skipped_count + recovered_from_remote,
            estimated_chunks_embedded=total_estimated_chunks,
            uploaded_items=uploaded_items,
            recovered_from_remote=recovered_from_remote,
            store_active_documents=active_docs,
        )
