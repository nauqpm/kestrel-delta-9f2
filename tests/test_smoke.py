"""Smoke tests verifying package interfaces and safe CLI error handling."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from src import main as app_main
from src import scraper, state, uploader


class ScaffoldSmokeTest(unittest.TestCase):
    """Ensure core modules expose expected interfaces cleanly."""

    def test_modules_expose_expected_interfaces(self) -> None:
        self.assertTrue(callable(scraper.fetch_articles))
        self.assertTrue(callable(state.compute_delta))
        self.assertTrue(hasattr(uploader, "VectorStoreUploader"))

    def test_main_returns_nonzero_when_source_url_missing(self) -> None:
        with (
            patch.dict(os.environ, {"SOURCE_BASE_URL": ""}, clear=False),
            patch("src.main.load_dotenv"),
        ):
            self.assertEqual(app_main.run_sync_job(), 1)


if __name__ == "__main__":
    unittest.main()
