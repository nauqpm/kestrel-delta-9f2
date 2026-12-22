"""Help-center article scraper and HTML-to-Markdown normalization."""

from __future__ import annotations

import logging
import re
import time
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from bs4 import BeautifulSoup, Tag
from markdownify import MarkdownConverter

logger = logging.getLogger(__name__)

_NOISE_TAGS = (
    "script",
    "style",
    "noscript",
    "nav",
    "footer",
    "aside",
    "header",
    "form",
    "iframe",
    "svg",
    "button",
)

_NOISE_ATTR_PATTERN = re.compile(
    r"(?:^|[-_\s])(ad|ads|advert|advertisement|banner|promo|sidebar|navbar|breadcrumb|cookie|social|share|article-votes?|article-footer)(?:$|[-_\s])",
    re.IGNORECASE,
)

_LANG_CLASS_PATTERN = re.compile(r"(?:language|lang)-([a-z0-9_+#.-]+)", re.IGNORECASE)
_MULTI_BLANK_LINES = re.compile(r"\n{3,}")
_NON_SLUG_CHARS = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True, slots=True)
class Article:
    """Normalized representation of a single knowledge-base article."""

    article_id: str
    slug: str
    title: str
    url: str
    updated_at: str | None
    markdown: str


class _CleanMarkdownConverter(MarkdownConverter):
    """Markdownify converter tuned for clean documentation output."""

    def convert_pre(self, el: Tag, text: str, parent_tags: set[str]) -> str:
        del parent_tags
        if not text:
            return ""
        code_tag = el.find("code")
        language = _extract_code_language(code_tag) or _extract_code_language(el)
        raw_code = code_tag.get_text() if isinstance(code_tag, Tag) else el.get_text()
        cleaned_code = raw_code.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
        if not cleaned_code:
            return ""
        fence = "```"
        while fence in cleaned_code:
            fence += "`"
        return f"\n\n{fence}{language}\n{cleaned_code}\n{fence}\n\n"


def _extract_code_language(tag: Any) -> str:
    if not isinstance(tag, Tag):
        return ""
    raw_classes = tag.get("class")
    classes: list[str] = (
        [str(c) for c in raw_classes]
        if isinstance(raw_classes, list)
        else ([str(raw_classes)] if raw_classes else [])
    )
    for cls in classes:
        match = _LANG_CLASS_PATTERN.search(cls)
        if match:
            return match.group(1).lower()
    return ""


def slugify(title: str, article_id: str, max_length: int = 80) -> str:
    """Create a filesystem-safe, unique `<slug>-<id>` stem."""
    normalized = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode("ascii")
    slug = _NON_SLUG_CHARS.sub("-", normalized.lower()).strip("-")
    if len(slug) > max_length:
        slug = slug[:max_length].rstrip("-")
    clean_id = _NON_SLUG_CHARS.sub("", str(article_id))
    if not slug:
        return f"article-{clean_id or 'unknown'}"
    return f"{slug}-{clean_id}" if clean_id else slug


def _strip_noise_elements(soup: BeautifulSoup) -> None:
    """Remove scripts, navigation, ads, and non-content widgets in-place."""
    for tag in soup.find_all(_NOISE_TAGS):
        tag.decompose()

    for tag in list(soup.find_all(True)):
        if not isinstance(tag, Tag) or not tag.attrs:
            continue
        classes = " ".join(str(c) for c in (tag.get("class") or []))
        elem_id = str(tag.get("id") or "")
        role = str(tag.get("role") or "").lower()
        if role in {"navigation", "banner", "complementary", "contentinfo"}:
            tag.decompose()
            continue
        if (classes and _NOISE_ATTR_PATTERN.search(classes)) or (
            elem_id and _NOISE_ATTR_PATTERN.search(elem_id)
        ):
            tag.decompose()


def _normalize_whitespace(markdown: str) -> str:
    text = markdown.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in text.split("\n")]
    collapsed = _MULTI_BLANK_LINES.sub("\n\n", "\n".join(lines)).strip()
    return f"{collapsed}\n" if collapsed else ""


def html_to_markdown(html: str, *, article_url: str, title: str) -> str:
    """Convert raw article HTML into clean Markdown with an `Article URL:` header."""
    soup = BeautifulSoup(html or "", "html.parser")
    _strip_noise_elements(soup)

    converter = _CleanMarkdownConverter(
        heading_style="ATX",
        bullets="-",
        strong_em_symbol="*",
    )
    body_md = _normalize_whitespace(converter.convert_soup(soup))

    clean_title = " ".join((title or "Untitled Article").split())
    clean_url = (article_url or "").strip()

    # Avoid duplicating an identical leading H1 from the raw HTML body.
    first_line = body_md.splitlines()[0].strip() if body_md else ""
    if first_line.lower() == f"# {clean_title}".lower():
        body_md = "\n".join(body_md.splitlines()[1:]).lstrip("\n")

    header_lines = [f"# {clean_title}", ""]
    if clean_url:
        header_lines.append(f"Article URL: {clean_url}")
        header_lines.append("")
    header_lines.append("---")

    combined = "\n".join(header_lines) + "\n\n" + body_md
    return _normalize_whitespace(combined)


def _get_json_with_retry(
    client: httpx.Client,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    max_attempts: int = 3,
) -> dict[str, Any]:
    """Perform a GET request with polite retry on transient HTTP/network failures."""
    last_error: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            response = client.get(url, params=params)
            if response.status_code in {429, 500, 502, 503, 504} and attempt < max_attempts:
                retry_after = float(response.headers.get("Retry-After", attempt * 2))
                logger.warning(
                    "Transient HTTP %s for %s; retrying in %.1fs (attempt %d/%d)",
                    response.status_code,
                    url,
                    retry_after,
                    attempt,
                    max_attempts,
                )
                time.sleep(min(retry_after, 15.0))
                continue
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict):
                raise ValueError(f"Expected JSON object from {url}")
            return payload
        except (httpx.HTTPError, ValueError) as exc:
            last_error = exc
            if attempt < max_attempts:
                wait = attempt * 1.5
                logger.warning(
                    "Request error for %s (%s); retrying in %.1fs (attempt %d/%d)",
                    url,
                    exc,
                    wait,
                    attempt,
                    max_attempts,
                )
                time.sleep(wait)
    if last_error is None:
        raise RuntimeError(f"Failed to fetch {url} without captured exception")
    raise last_error


def _parse_api_article(raw: dict[str, Any]) -> Article | None:
    """Convert one Zendesk Help Center article payload into an `Article`."""
    if raw.get("draft"):
        return None
    body = raw.get("body")
    if not isinstance(body, str) or not body.strip():
        return None

    article_id = str(raw["id"])
    title = str(raw.get("title") or f"Article {article_id}").strip()
    url = str(raw.get("html_url") or "").strip()
    updated_at = raw.get("updated_at")
    markdown = html_to_markdown(body, article_url=url, title=title)
    if not markdown:
        return None

    return Article(
        article_id=article_id,
        slug=slugify(title, article_id),
        title=title,
        url=url,
        updated_at=str(updated_at) if updated_at else None,
        markdown=markdown,
    )


def fetch_articles(
    base_url: str,
    *,
    locale: str = "en-us",
    max_articles: int = 50,
    extra_article_ids: Sequence[str] = (),
    timeout: float = 30.0,
) -> list[Article]:
    """Fetch published articles from a Zendesk-compatible Help Center REST API.

    Args:
        base_url: Base help-center URL (e.g. `https://support.example.com`).
        locale: Help-center locale segment (default `en-us`).
        max_articles: Target number of recent articles (`<= 0` fetches all pages).
        extra_article_ids: Specific article IDs to always include if not already fetched.
        timeout: HTTP timeout in seconds.
    """
    clean_base = base_url.rstrip("/")
    next_url: str | None = f"{clean_base}/api/v2/help_center/{locale}/articles.json"
    params: dict[str, Any] | None = {
        "per_page": 100,
        "sort_by": "updated_at",
        "sort_order": "desc",
    }

    articles: list[Article] = []
    seen_ids: set[str] = set()

    headers = {
        "Accept": "application/json",
        "User-Agent": "kestrel-delta-sync/1.0",
    }

    with httpx.Client(headers=headers, timeout=timeout, follow_redirects=True) as client:
        while next_url:
            payload = _get_json_with_retry(client, next_url, params=params)
            params = None  # `next_page` already includes query parameters.

            for raw in payload.get("articles", []):
                article = _parse_api_article(raw)
                if article is None or article.article_id in seen_ids:
                    continue
                seen_ids.add(article.article_id)
                articles.append(article)
                if max_articles > 0 and len(articles) >= max_articles:
                    break

            if max_articles > 0 and len(articles) >= max_articles:
                break
            next_url = payload.get("next_page")

        for raw_id in extra_article_ids:
            article_id = str(raw_id).strip()
            if not article_id or article_id in seen_ids:
                continue
            item_url = f"{clean_base}/api/v2/help_center/{locale}/articles/{article_id}.json"
            payload = _get_json_with_retry(client, item_url)
            raw_article = payload.get("article")
            if isinstance(raw_article, dict):
                article = _parse_api_article(raw_article)
                if article is not None:
                    seen_ids.add(article.article_id)
                    articles.append(article)

    logger.info("Fetched and normalized %d published articles.", len(articles))
    return articles


def save_markdown_files(articles: Sequence[Article], output_dir: Path) -> dict[str, Path]:
    """Write normalized articles to `<slug>.md` files and return `{article_id: path}`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for article in articles:
        file_path = output_dir / f"{article.slug}.md"
        file_path.write_text(article.markdown, encoding="utf-8", newline="\n")
        written[article.article_id] = file_path
    logger.info("Saved %d Markdown files to %s.", len(written), output_dir)
    return written
