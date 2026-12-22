"""SHA-256 delta detection and atomic JSON state persistence."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.scraper import Article

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ArticleState:
    """Tracked metadata for a previously synced article."""

    article_id: str
    slug: str
    url: str
    content_hash: str
    updated_at: str | None = None
    remote_document_name: str | None = None


@dataclass(frozen=True, slots=True)
class DeltaPlan:
    """Partitioned set of articles to add, update, or skip."""

    added: tuple[Article, ...]
    updated: tuple[Article, ...]
    skipped: tuple[Article, ...]


def compute_content_hash(content: str) -> str:
    """Return a deterministic SHA-256 hex digest over normalized Markdown text."""
    normalized = content.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in normalized.split("\n")]
    canonical = "\n".join(lines).strip()
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _read_raw_state_payload(state_path: Path) -> dict[str, Any]:
    if not state_path.exists():
        return {}
    try:
        raw_text = state_path.read_text(encoding="utf-8").strip()
        if not raw_text:
            return {}
        data = json.loads(raw_text)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Could not read state file %s (%s); starting fresh.", state_path, exc)
        return {}


def load_store_name(state_path: Path) -> str | None:
    """Read the persisted remote vector store resource name, if recorded."""
    payload = _read_raw_state_payload(state_path)
    store_name = payload.get("store_name")
    return str(store_name).strip() if isinstance(store_name, str) and store_name.strip() else None


def load_state(state_path: Path) -> dict[str, ArticleState]:
    """Load previously persisted article state from JSON storage."""
    payload = _read_raw_state_payload(state_path)
    raw_articles = payload.get("articles") if "articles" in payload else payload
    if not isinstance(raw_articles, dict):
        return {}

    state: dict[str, ArticleState] = {}
    for article_id, entry in raw_articles.items():
        if not isinstance(entry, dict) or "content_hash" not in entry:
            continue
        state[str(article_id)] = ArticleState(
            article_id=str(entry.get("article_id", article_id)),
            slug=str(entry.get("slug", "")),
            url=str(entry.get("url", "")),
            content_hash=str(entry["content_hash"]),
            updated_at=entry.get("updated_at"),
            remote_document_name=entry.get("remote_document_name"),
        )
    return state


def compute_delta(
    articles: Sequence[Article],
    previous_state: Mapping[str, ArticleState],
) -> DeltaPlan:
    """Compare freshly scraped articles against prior state via SHA-256 content hashes."""
    added: list[Article] = []
    updated: list[Article] = []
    skipped: list[Article] = []

    for article in articles:
        current_hash = compute_content_hash(article.markdown)
        prior = previous_state.get(article.article_id)
        if prior is None:
            added.append(article)
        elif prior.content_hash != current_hash:
            updated.append(article)
        else:
            skipped.append(article)

    return DeltaPlan(
        added=tuple(added),
        updated=tuple(updated),
        skipped=tuple(skipped),
    )


def save_state(
    state_path: Path,
    state: Mapping[str, ArticleState],
    *,
    store_name: str | None = None,
) -> None:
    """Persist updated article state atomically to JSON."""
    state_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "store_name": store_name,
        "articles": {
            article_id: asdict(entry)
            for article_id, entry in sorted(state.items(), key=lambda item: item[0])
        },
    }
    tmp_path = state_path.with_suffix(f"{state_path.suffix}.tmp")
    tmp_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    os.replace(tmp_path, state_path)
    logger.info("Persisted sync state for %d articles to %s.", len(state), state_path)
