"""Unit tests for idempotent Gemini File Search uploader and delta orchestration."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from src.main import run_sync_job, select_articles_for_sync
from src.scraper import Article
from src.state import compute_content_hash, load_state
from src.uploader import (
    GeminiFileSearchUploader,
    build_remote_display_name,
    estimate_chunk_count,
)


class _FakeDocumentsAPI:
    def __init__(self, initial_docs: list[SimpleNamespace] | None = None) -> None:
        self.docs: list[SimpleNamespace] = list(initial_docs or [])
        self.deleted: list[tuple[str, dict[str, Any]]] = []

    def list(self, *, parent: str) -> list[SimpleNamespace]:
        return [doc for doc in self.docs if doc.name.startswith(f"{parent}/documents/")]

    def delete(self, *, name: str, config: dict[str, Any]) -> None:
        self.deleted.append((name, config))
        self.docs = [doc for doc in self.docs if doc.name != name]


class _FakeStoresAPI:
    def __init__(
        self,
        existing_stores: list[SimpleNamespace] | None = None,
        initial_docs: list[SimpleNamespace] | None = None,
    ) -> None:
        self.documents = _FakeDocumentsAPI(initial_docs=initial_docs)
        self._stores = list(existing_stores or [])
        self.created: list[dict[str, Any]] = []
        self.uploaded: list[dict[str, Any]] = []
        self._counter = 0

    def list(self) -> list[SimpleNamespace]:
        return list(self._stores)

    def create(self, *, config: dict[str, Any]) -> SimpleNamespace:
        self.created.append(config)
        store = SimpleNamespace(
            name="fileSearchStores/store-1",
            display_name=config["display_name"],
            active_documents_count=0,
        )
        self._stores.append(store)
        return store

    def get(self, *, name: str) -> SimpleNamespace:
        for store in self._stores:
            if store.name == name:
                store.active_documents_count = len(self.documents.list(parent=name))
                return store
        return SimpleNamespace(
            name=name, active_documents_count=len(self.documents.list(parent=name))
        )

    def upload_to_file_search_store(
        self,
        *,
        file_search_store_name: str,
        file: str,
        config: object,
    ) -> SimpleNamespace:
        self._counter += 1
        doc_name = f"{file_search_store_name}/documents/doc-{self._counter}"
        self.uploaded.append(
            {
                "store": file_search_store_name,
                "file": file,
                "config": config,
            }
        )
        self.documents.docs.append(
            SimpleNamespace(
                name=doc_name,
                display_name=getattr(config, "display_name", ""),
                custom_metadata=getattr(config, "custom_metadata", []),
            )
        )
        return SimpleNamespace(
            name=f"operations/op-{self._counter}",
            done=True,
            error=None,
            response=SimpleNamespace(
                parent=file_search_store_name,
                document_name=doc_name,
            ),
        )


class _FakeOperationsAPI:
    def get(self, op: SimpleNamespace) -> SimpleNamespace:
        op.done = True
        return op


class _FakeGenAIClient:
    def __init__(
        self,
        existing_stores: list[SimpleNamespace] | None = None,
        initial_docs: list[SimpleNamespace] | None = None,
    ) -> None:
        self.file_search_stores = _FakeStoresAPI(
            existing_stores=existing_stores,
            initial_docs=initial_docs,
        )
        self.operations = _FakeOperationsAPI()


def _make_article(article_id: str, body: str) -> Article:
    return Article(
        article_id=article_id,
        slug=f"article-{article_id}",
        title=f"Article {article_id}",
        url=f"https://support.example.com/hc/en-us/articles/{article_id}",
        updated_at="2026-12-10T00:00:00Z",
        markdown=(
            f"# Article {article_id}\n\n"
            f"Article URL: https://support.example.com/hc/en-us/articles/{article_id}\n\n"
            f"---\n\n{body}\n"
        ),
    )


class UploaderAndOrchestrationTest(unittest.TestCase):
    """Verify chunk estimation, remote idempotency, updated branch, and selection policy."""

    def test_estimate_chunk_count_matches_sliding_window(self) -> None:
        self.assertEqual(estimate_chunk_count(""), 0)
        self.assertEqual(
            estimate_chunk_count("hello world", max_tokens_per_chunk=300, max_overlap_tokens=40),
            1,
        )
        words_560 = " ".join(["word"] * 560)
        self.assertEqual(
            estimate_chunk_count(words_560, max_tokens_per_chunk=300, max_overlap_tokens=40),
            2,
        )

    def test_select_articles_for_sync_respects_cap_and_pinned_ids(self) -> None:
        articles = [_make_article(str(i), f"Body {i}") for i in range(1, 6)]
        selected = select_articles_for_sync(articles, max_upload_articles=2, pinned_ids=("5", "2"))
        self.assertEqual([a.article_id for a in selected], ["1", "2", "5"])

        all_selected = select_articles_for_sync(articles, max_upload_articles=0, pinned_ids=("5",))
        self.assertEqual(len(all_selected), 5)

    def test_uploader_deletes_old_doc_on_update_and_uploads_added(self) -> None:
        fake_client = _FakeGenAIClient()
        uploader = GeminiFileSearchUploader(
            api_key="test-key",
            store_display_name="kb-delta-store",
            upload_delay_seconds=0.0,
            poll_interval_seconds=0.0,
            client=fake_client,
        )

        art_added = _make_article("10", "Brand new content.")
        art_updated = _make_article("20", "Updated content body.")
        hashes = {
            "10": compute_content_hash(art_added.markdown),
            "20": compute_content_hash(art_updated.markdown),
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            p10 = Path(tmpdir) / f"{art_added.slug}.md"
            p20 = Path(tmpdir) / f"{art_updated.slug}.md"
            p10.write_text(art_added.markdown, encoding="utf-8")
            p20.write_text(art_updated.markdown, encoding="utf-8")

            summary = uploader.sync_delta(
                added=[art_added],
                updated=[art_updated],
                skipped_count=3,
                file_paths={"10": p10, "20": p20},
                existing_document_names={"20": "fileSearchStores/store-1/documents/old-20"},
                content_hashes=hashes,
            )

        self.assertEqual(summary.store_name, "fileSearchStores/store-1")
        self.assertEqual(summary.files_added, 1)
        self.assertEqual(summary.files_updated, 1)
        self.assertEqual(summary.files_skipped, 3)
        self.assertGreaterEqual(summary.estimated_chunks_embedded, 2)
        self.assertEqual(
            fake_client.file_search_stores.documents.deleted,
            [("fileSearchStores/store-1/documents/old-20", {"force": True})],
        )
        self.assertEqual(len(fake_client.file_search_stores.uploaded), 2)

    def test_cold_cache_reconciles_against_remote_store_without_duplicates(self) -> None:
        art_same = _make_article("1", "Unchanged article.")
        art_changed = _make_article("2", "New revised text.")
        art_new = _make_article("3", "Brand new article.")

        existing_store = SimpleNamespace(
            name="fileSearchStores/store-1",
            display_name="kb-delta-store",
            active_documents_count=2,
        )
        remote_docs = [
            SimpleNamespace(
                name="fileSearchStores/store-1/documents/remote-1",
                display_name=build_remote_display_name(art_same),
                custom_metadata=[
                    SimpleNamespace(key="article_id", string_value="1"),
                    SimpleNamespace(
                        key="content_hash",
                        string_value=compute_content_hash(art_same.markdown),
                    ),
                ],
            ),
            SimpleNamespace(
                name="fileSearchStores/store-1/documents/remote-2-old",
                display_name=build_remote_display_name(art_changed),
                custom_metadata=[
                    SimpleNamespace(key="article_id", string_value="2"),
                    SimpleNamespace(key="content_hash", string_value="stale-hash"),
                ],
            ),
        ]

        fake_client = _FakeGenAIClient(existing_stores=[existing_store], initial_docs=remote_docs)
        uploader = GeminiFileSearchUploader(
            api_key="test-key",
            store_display_name="kb-delta-store",
            upload_delay_seconds=0.0,
            poll_interval_seconds=0.0,
            client=fake_client,
        )

        # Simulate evicted local cache: all 3 arrive as `added` with empty local state.
        hashes = {
            a.article_id: compute_content_hash(a.markdown) for a in (art_same, art_changed, art_new)
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = {}
            for art in (art_same, art_changed, art_new):
                path = Path(tmpdir) / f"{art.slug}.md"
                path.write_text(art.markdown, encoding="utf-8")
                paths[art.article_id] = path

            summary = uploader.sync_delta(
                added=[art_same, art_changed, art_new],
                updated=[],
                skipped_count=0,
                file_paths=paths,
                existing_document_names={},
                content_hashes=hashes,
            )

        self.assertEqual(summary.recovered_from_remote, 1)
        self.assertEqual(summary.files_skipped, 1)
        self.assertEqual(summary.files_updated, 1)
        self.assertEqual(summary.files_added, 1)
        self.assertEqual(
            summary.uploaded_items["1"].remote_document_name,
            "fileSearchStores/store-1/documents/remote-1",
        )
        self.assertEqual(
            fake_client.file_search_stores.documents.deleted,
            [("fileSearchStores/store-1/documents/remote-2-old", {"force": True})],
        )
        self.assertEqual(len(fake_client.file_search_stores.uploaded), 2)

    def test_three_runs_cover_added_skipped_and_updated_branches(self) -> None:
        fake_client = _FakeGenAIClient()
        uploader = GeminiFileSearchUploader(
            api_key="test-key",
            upload_delay_seconds=0.0,
            poll_interval_seconds=0.0,
            client=fake_client,
        )
        v1_articles = [
            _make_article("1", "First article."),
            _make_article("2", "Second article."),
        ]
        v2_articles = [
            _make_article("1", "First article."),
            _make_article("2", "Second article edited!"),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            env = {
                "SOURCE_BASE_URL": "https://support.example.com",
                "MAX_ARTICLES": "0",
                "MAX_UPLOAD_ARTICLES": "50",
                "OUTPUT_DIR": str(base / "articles"),
                "STATE_PATH": str(base / "state" / "sync_state.json"),
                "REPORT_PATH": str(base / "artifacts" / "last_run.json"),
                "DRY_RUN": "false",
            }
            with patch.dict(os.environ, env, clear=False), patch("src.main.load_dotenv"):
                with patch("src.main.fetch_articles", return_value=v1_articles):
                    self.assertEqual(run_sync_job(uploader=uploader), 0)
                    r1 = json.loads(
                        (base / "artifacts" / "last_run.json").read_text(encoding="utf-8")
                    )

                    self.assertEqual(run_sync_job(uploader=uploader), 0)
                    r2 = json.loads(
                        (base / "artifacts" / "last_run.json").read_text(encoding="utf-8")
                    )

                with patch("src.main.fetch_articles", return_value=v2_articles):
                    self.assertEqual(run_sync_job(uploader=uploader), 0)
                    r3 = json.loads(
                        (base / "artifacts" / "last_run.json").read_text(encoding="utf-8")
                    )
                    saved = load_state(base / "state" / "sync_state.json")

        self.assertEqual((r1["added"], r1["updated"], r1["skipped"]), (2, 0, 0))
        self.assertEqual((r2["added"], r2["updated"], r2["skipped"]), (0, 0, 2))
        self.assertEqual((r3["added"], r3["updated"], r3["skipped"]), (0, 1, 1))
        self.assertEqual(saved["2"].content_hash, compute_content_hash(v2_articles[1].markdown))
        self.assertEqual(len(fake_client.file_search_stores.documents.deleted), 1)


if __name__ == "__main__":
    unittest.main()
