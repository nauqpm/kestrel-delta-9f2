"""Core unit tests for SHA-256 hashing, delta classification, and state I/O."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.scraper import Article
from src.state import (
    ArticleState,
    compute_content_hash,
    compute_delta,
    load_state,
    load_store_name,
    save_state,
)


def _make_article(article_id: str, markdown: str) -> Article:
    return Article(
        article_id=article_id,
        slug=f"article-{article_id}",
        title=f"Article {article_id}",
        url=f"https://support.example.com/hc/en-us/articles/{article_id}",
        updated_at="2026-12-01T00:00:00Z",
        markdown=markdown,
    )


class StateDeltaTest(unittest.TestCase):
    """Verify SHA-256 delta detection and atomic state persistence."""

    def test_compute_content_hash_normalizes_line_endings(self) -> None:
        h_lf = compute_content_hash("# Title\n\nLine 1  \nLine 2\n")
        h_crlf = compute_content_hash("# Title\r\n\r\nLine 1\r\nLine 2\r\n\r\n")
        h_changed = compute_content_hash("# Title\n\nLine 1\nLine 2 updated\n")

        self.assertEqual(len(h_lf), 64)
        self.assertEqual(h_lf, h_crlf)
        self.assertNotEqual(h_lf, h_changed)

    def test_compute_delta_and_roundtrip_state_persistence(self) -> None:
        unchanged = _make_article("1", "# One\n\nBody A\n")
        modified_v1 = _make_article("2", "# Two\n\nOld body\n")
        modified_v2 = _make_article("2", "# Two\n\nNew body\n")
        brand_new = _make_article("3", "# Three\n\nFresh content\n")

        initial_state = {
            "1": ArticleState(
                article_id="1",
                slug=unchanged.slug,
                url=unchanged.url,
                content_hash=compute_content_hash(unchanged.markdown),
                updated_at=unchanged.updated_at,
                remote_document_name="fileSearchStores/demo/documents/doc1",
            ),
            "2": ArticleState(
                article_id="2",
                slug=modified_v1.slug,
                url=modified_v1.url,
                content_hash=compute_content_hash(modified_v1.markdown),
                updated_at=modified_v1.updated_at,
                remote_document_name="fileSearchStores/demo/documents/doc2",
            ),
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            state_path = Path(tmpdir) / "state" / "sync_state.json"
            save_state(state_path, initial_state, store_name="fileSearchStores/demo")
            loaded = load_state(state_path)
            self.assertEqual(load_store_name(state_path), "fileSearchStores/demo")
            self.assertEqual(loaded, initial_state)

        delta = compute_delta([unchanged, modified_v2, brand_new], loaded)
        self.assertEqual([a.article_id for a in delta.added], ["3"])
        self.assertEqual([a.article_id for a in delta.updated], ["2"])
        self.assertEqual([a.article_id for a in delta.skipped], ["1"])


if __name__ == "__main__":
    unittest.main()
