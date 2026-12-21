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
            temperature=0.2,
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
