"""CLI sanity-check helper to query the uploaded Gemini File Search Store."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

from src.state import load_store_name

DEFAULT_PROMPT_PATH = Path(__file__).resolve().parent.parent / "prompts" / "system_prompt.txt"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Query the synced Gemini File Search Store and print grounded citations."
    )
    parser.add_argument(
        "question",
        nargs="?",
        default="How do I add a YouTube video?",
        help="Question to ask the assistant.",
    )
    parser.add_argument(
        "--store-name",
        default="",
        help="Override FILE_SEARCH_STORE_NAME (otherwise read from env or sync_state.json).",
    )
    parser.add_argument(
        "--model",
        default="",
        help="Override GEMINI_MODEL (default: gemini-3.5-flash-lite).",
    )
    parser.add_argument(
        "--system-prompt-file",
        default=str(DEFAULT_PROMPT_PATH),
        help="Path to the verbatim system prompt file (default: prompts/system_prompt.txt).",
    )
    return parser.parse_args(argv)


def _extract_article_url(chunk: object) -> str | None:
    ctx = getattr(chunk, "retrieved_context", None)
    for meta in (getattr(ctx, "custom_metadata", None) or []) if ctx else []:
        if getattr(meta, "key", None) == "article_url":
            url = getattr(meta, "string_value", None)
            if isinstance(url, str) and url.strip():
                return url.strip()
    return None


def _extract_metadata_sources(
    grounding: object,
    *,
    max_urls: int = 3,
) -> tuple[str, list[tuple[str, str]]]:
    chunks = list(getattr(grounding, "grounding_chunks", None) or [])
    if not chunks:
        return ("Grounding Sources (ranked by supported answer segments)", [])

    supports = list(getattr(grounding, "grounding_supports", None) or [])
    total_supports = len(supports)
    url_support_counts: dict[str, int] = {}
    first_seen_order: dict[str, int] = {}
    order_counter = 0

    for support in supports:
        urls_in_segment: set[str] = set()
        for idx in getattr(support, "grounding_chunk_indices", None) or []:
            if isinstance(idx, int) and 0 <= idx < len(chunks):
                url = _extract_article_url(chunks[idx])
                if url:
                    urls_in_segment.add(url)
                    if url not in first_seen_order:
                        first_seen_order[url] = order_counter
                        order_counter += 1
        for url in urls_in_segment:
            url_support_counts[url] = url_support_counts.get(url, 0) + 1

    if url_support_counts:
        ranked = sorted(
            url_support_counts.items(),
            key=lambda item: (-item[1], first_seen_order[item[0]]),
        )[:max_urls]
        return (
            "Grounding Sources (ranked by supported answer segments)",
            [(url, f"grounded segments: {count} of {total_supports}") for url, count in ranked],
        )

    fallback_urls: list[tuple[str, str]] = []
    seen_urls: set[str] = set()
    for chunk in chunks:
        url = _extract_article_url(chunk)
        if url and url not in seen_urls:
            seen_urls.add(url)
            fallback_urls.append((url, ""))
            if len(fallback_urls) >= max_urls:
                break
    return ("Retrieved (not necessarily cited)", fallback_urls)


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = parse_args(argv)

    api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("API_KEY") or "").strip()
    if not api_key:
        print("ERROR: Set GEMINI_API_KEY (or API_KEY) in .env or environment.", file=sys.stderr)
        return 1

    state_path = Path(os.getenv("STATE_PATH", "./state/sync_state.json"))
    store_name = (
        args.store_name.strip()
        or os.getenv("FILE_SEARCH_STORE_NAME", "").strip()
        or (load_store_name(state_path) or "")
    )
    if not store_name:
        print(
            "ERROR: No File Search Store found. Run `python main.py` first or pass --store-name.",
            file=sys.stderr,
        )
        return 1

    model = args.model.strip() or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    temperature = float(os.getenv("GEMINI_TEMPERATURE", "0").strip() or "0")
    prompt_file = Path(args.system_prompt_file)
    if prompt_file.exists():
        system_prompt = prompt_file.read_text(encoding="utf-8").strip()
    else:
        system_prompt = os.getenv("ASSISTANT_SYSTEM_PROMPT", "").strip()

    if not system_prompt:
        print(f"ERROR: System prompt file not found: {prompt_file}", file=sys.stderr)
        return 1

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model,
        contents=args.question,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temperature,
            tools=[
                types.Tool(
                    file_search=types.FileSearch(
                        file_search_store_names=[store_name],
                    )
                )
            ],
        ),
    )

    print(f"Store : {store_name}")
    print(f"Model : {model}")
    print(f"Prompt: {prompt_file.name}")
    print(f"Query : {args.question}")
    print("-" * 60)
    print(response.text or "(empty response)")
    print("-" * 60)

    candidates = getattr(response, "candidates", None) or []
    grounding = getattr(candidates[0], "grounding_metadata", None) if candidates else None
    chunks = getattr(grounding, "grounding_chunks", None) if grounding else None
    if chunks:
        print("Retrieved Grounding Sources:")
        seen: set[str] = set()
        for chunk in chunks:
            ctx = getattr(chunk, "retrieved_context", None)
            title = getattr(ctx, "title", None) if ctx else None
            if title and title not in seen:
                seen.add(title)
                print(f"  - {title}")
        source_label, source_urls = _extract_metadata_sources(grounding, max_urls=3)
        if source_urls:
            print(f"{source_label}:")
            for url, note in source_urls:
                print(f"  Article URL: {url}")
                if note:
                    print(f"    ({note})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
