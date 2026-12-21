"""Unit tests for grounding metadata source extraction and ranking in src.ask."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from src.ask import _extract_metadata_sources


def _make_chunk(url: str | None) -> SimpleNamespace:
    metadata = []
    if url is not None:
        metadata.append(SimpleNamespace(key="article_url", string_value=url))
    return SimpleNamespace(
        retrieved_context=SimpleNamespace(custom_metadata=metadata),
    )


def _make_support(*indices: int) -> SimpleNamespace:
    return SimpleNamespace(grounding_chunk_indices=list(indices))


class AskMetadataSourcesTest(unittest.TestCase):
    """Verify grounding source ranking, tie-breaking, fallback, and empty handling."""

    def test_ranks_by_grounded_segment_count_descending(self) -> None:
        url_secondary = "https://support.example.com/articles/secondary"
        url_primary = "https://support.example.com/articles/primary"
        grounding = SimpleNamespace(
            grounding_chunks=[
                _make_chunk(url_secondary),  # index 0
                _make_chunk(url_primary),    # index 1
                _make_chunk(url_primary),    # index 2 (same URL as index 1)
            ],
            grounding_supports=[
                _make_support(0),        # secondary (1)
                _make_support(1, 2, 0),  # primary (1), secondary (2) — same URL deduped per segment
                _make_support(1),        # primary (2)
                _make_support(2),        # primary (3)
            ],
        )

        label, items = _extract_metadata_sources(grounding, max_urls=3)

        self.assertEqual(label, "Grounding Sources (ranked by supported answer segments)")
        self.assertEqual(
            items,
            [
                (url_primary, "grounded segments: 3 of 4"),
                (url_secondary, "grounded segments: 2 of 4"),
            ],
        )

    def test_tie_preserves_first_appearance_order_and_respects_max_urls(self) -> None:
        u1 = "https://support.example.com/articles/first"
        u2 = "https://support.example.com/articles/second"
        u3 = "https://support.example.com/articles/third"
        u4 = "https://support.example.com/articles/fourth"
        grounding = SimpleNamespace(
            grounding_chunks=[_make_chunk(u1), _make_chunk(u2), _make_chunk(u3), _make_chunk(u4)],
            grounding_supports=[
                _make_support(2),  # u3 seen first
                _make_support(0),  # u1 seen second
                _make_support(3),  # u4 seen third
                _make_support(1),  # u2 seen fourth
            ],
        )

        label, items = _extract_metadata_sources(grounding, max_urls=3)

        self.assertEqual(label, "Grounding Sources (ranked by supported answer segments)")
        self.assertEqual(
            items,
            [
                (u3, "grounded segments: 1 of 4"),
                (u1, "grounded segments: 1 of 4"),
                (u4, "grounded segments: 1 of 4"),
            ],
        )

    def test_empty_supports_falls_back_to_retrieved_not_necessarily_cited(self) -> None:
        u1 = "https://support.example.com/articles/a"
        u2 = "https://support.example.com/articles/b"
        grounding = SimpleNamespace(
            grounding_chunks=[_make_chunk(u1), _make_chunk(u1), _make_chunk(u2)],
            grounding_supports=[],
        )

        label, items = _extract_metadata_sources(grounding, max_urls=3)

        self.assertEqual(label, "Retrieved (not necessarily cited)")
        self.assertEqual(items, [(u1, ""), (u2, "")])

    def test_no_chunks_returns_empty_list(self) -> None:
        grounding = SimpleNamespace(grounding_chunks=[], grounding_supports=[])

        label, items = _extract_metadata_sources(grounding, max_urls=3)

        self.assertEqual(label, "Grounding Sources (ranked by supported answer segments)")
        self.assertEqual(items, [])


if __name__ == "__main__":
    unittest.main()
