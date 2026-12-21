"""Core unit tests for HTML-to-Markdown normalization and file saving."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.scraper import Article, html_to_markdown, save_markdown_files, slugify


class ScraperMarkdownTest(unittest.TestCase):
    """Verify Markdown cleanup preserves structure and removes noisy markup."""

    def test_html_to_markdown_preserves_structure_and_strips_noise(self) -> None:
        raw_html = """
        <nav class="navbar"><a href="/home">Home</a></nav>
        <div class="ad-banner">Buy now!</div>
        <script>console.log('tracking');</script>
        <style>.hidden { display: none; }</style>
        <h1>How to Add a Video</h1>
        <p>Follow these steps and check <a href="/hc/en-us/articles/123-guide">this guide</a>
        or jump to <a href="#settings">Settings</a>.</p>
        <h2 id="settings">Settings</h2>
        <pre><code class="language-json">{"autoplay": true}</code></pre>
        <footer>Copyright notice</footer>
        """

        md = html_to_markdown(
            raw_html,
            article_url="https://support.example.com/hc/en-us/articles/42-video",
            title="How to Add a Video",
        )

        self.assertIn("# How to Add a Video", md)
        self.assertIn("Article URL: https://support.example.com/hc/en-us/articles/42-video", md)
        self.assertIn("## Settings", md)
        self.assertIn("[this guide](/hc/en-us/articles/123-guide)", md)
        self.assertIn("[Settings](#settings)", md)
        self.assertIn('```json\n{"autoplay": true}\n```', md)
        self.assertNotIn("Buy now!", md)
        self.assertNotIn("console.log", md)
        self.assertNotIn("Copyright notice", md)
        self.assertNotIn("[Home](/home)", md)

    def test_slugify_and_save_markdown_files(self) -> None:
        slug = slugify("How to Use YouTube & Playlists!", "360051014713")
        self.assertEqual(slug, "how-to-use-youtube-playlists-360051014713")

        article = Article(
            article_id="360051014713",
            slug=slug,
            title="How to Use YouTube & Playlists!",
            url="https://support.example.com/hc/en-us/articles/360051014713",
            updated_at="2026-11-25T18:07:32Z",
            markdown="# Title\n\nArticle URL: https://support.example.com/hc/en-us/articles/360051014713\n",
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            written = save_markdown_files([article], Path(tmpdir))
            saved_path = written["360051014713"]
            self.assertEqual(saved_path.name, f"{slug}.md")
            self.assertEqual(saved_path.read_text(encoding="utf-8"), article.markdown)


if __name__ == "__main__":
    unittest.main()
