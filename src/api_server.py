"""Zero-dependency HTTP + SSE API bridge exposing the Gemini File Search Store.

Run locally:
    python -m src.api_server --port 8000
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import time
import uuid
from email.parser import BytesParser
from email.policy import default as email_policy
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types

from src.ask import DEFAULT_PROMPT_PATH, _extract_article_url, _extract_metadata_sources
from src.state import load_store_name

DATA_URL_RE = re.compile(r"^data:([^;]+);base64,(.+)$", re.DOTALL)


class AppRuntime:
    def __init__(self, store_override: str = "", model_override: str = "") -> None:
        load_dotenv()
        self.api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("API_KEY") or "").strip()
        if not self.api_key:
            raise RuntimeError("Set GEMINI_API_KEY (or API_KEY) in .env or environment.")

        state_path = Path(os.getenv("STATE_PATH", "./state/sync_state.json"))
        self.store_name = (
            store_override.strip()
            or os.getenv("FILE_SEARCH_STORE_NAME", "").strip()
            or (load_store_name(state_path) or "")
        )
        if not self.store_name:
            raise RuntimeError("No File Search Store found in env or state/sync_state.json.")

        self.model = (
            model_override.strip()
            or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
        )
        self.temperature = float(os.getenv("GEMINI_TEMPERATURE", "0").strip() or "0")

        if DEFAULT_PROMPT_PATH.exists():
            self.system_prompt = DEFAULT_PROMPT_PATH.read_text(encoding="utf-8").strip()
        else:
            self.system_prompt = os.getenv("ASSISTANT_SYSTEM_PROMPT", "").strip()

        self.feedback_path = Path("./artifacts/feedback.jsonl")
        self.client = genai.Client(api_key=self.api_key)


def _build_gemini_contents(messages: list[dict[str, Any]]) -> list[types.Content]:
    contents: list[types.Content] = []
    for msg in messages:
        role = "model" if msg.get("role") == "assistant" else "user"
        parts: list[types.Part] = []

        raw_parts = msg.get("parts")
        if isinstance(raw_parts, list):
            for part in raw_parts:
                if not isinstance(part, dict):
                    continue
                p_type = part.get("type")
                if p_type == "text" and isinstance(part.get("text"), str) and part["text"].strip():
                    parts.append(types.Part.from_text(text=part["text"]))
                elif p_type == "file" and isinstance(part.get("url"), str):
                    m = DATA_URL_RE.match(part["url"])
                    if m:
                        mime_type, b64_data = m.group(1), m.group(2)
                        parts.append(
                            types.Part.from_bytes(
                                data=base64.b64decode(b64_data),
                                mime_type=mime_type,
                            )
                        )
        elif isinstance(msg.get("content"), str) and msg["content"].strip():
            parts.append(types.Part.from_text(text=msg["content"]))

        if parts:
            contents.append(types.Content(role=role, parts=parts))
    return contents


def _collect_grounding_results(grounding: object) -> list[dict[str, str]]:
    if not grounding:
        return []
    chunks = list(getattr(grounding, "grounding_chunks", None) or [])
    if not chunks:
        return []

    url_to_title: dict[str, str] = {}
    for chunk in chunks:
        url = _extract_article_url(chunk)
        ctx = getattr(chunk, "retrieved_context", None)
        title = getattr(ctx, "title", None) if ctx else None
        if url and url not in url_to_title:
            url_to_title[url] = (title or url).strip()

    _, ranked_urls = _extract_metadata_sources(grounding, max_urls=5)
    results: list[dict[str, str]] = []
    seen: set[str] = set()
    for idx, (url, note) in enumerate(ranked_urls):
        if url in seen:
            continue
        seen.add(url)
        title = url_to_title.get(url) or url
        if note:
            title = f"{title} ({note})"
        results.append(
            {
                "id": f"src_{idx}",
                "title": title,
                "category": "help-center",
                "url": url,
            }
        )
    return results


def _parse_multipart_file(content_type: str, body: bytes) -> tuple[str, str, bytes] | None:
    raw = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8") + body
    msg = BytesParser(policy=email_policy).parsebytes(raw)
    if not msg.is_multipart():
        return None
    for part in msg.iter_parts():
        filename = part.get_filename()
        if filename:
            payload = part.get_payload(decode=True) or b""
            mime = part.get_content_type() or "application/octet-stream"
            return (filename, mime, payload)
    return None


def make_handler(runtime: AppRuntime) -> type[BaseHTTPRequestHandler]:
    class ChatAPIHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            sys.stderr.write(f"[api_server] {self.address_string()} - {format % args}\n")

        def _send_cors_headers(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

        def _send_json(self, status: int, data: Any) -> None:
            raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self._send_cors_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_body(self) -> bytes:
            length = int(self.headers.get("Content-Length", "0") or "0")
            return self.rfile.read(length) if length > 0 else b""

        def do_OPTIONS(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self._send_cors_headers()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "model": runtime.model,
                        "storeName": runtime.store_name,
                    },
                )
                return
            if self.path == "/api/chat/history":
                self._send_json(HTTPStatus.OK, [])
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:
            if self.path == "/api/chat":
                self._handle_chat()
            elif self.path == "/api/chat/feedback":
                self._handle_feedback()
            elif self.path == "/api/chat/upload-image":
                self._handle_upload_image()
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def _handle_feedback(self) -> None:
            try:
                payload = json.loads(self._read_body().decode("utf-8") or "{}")
            except json.JSONDecodeError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON"})
                return

            runtime.feedback_path.parent.mkdir(parents=True, exist_ok=True)
            entry = {
                "timestamp": int(time.time() * 1000),
                "messageId": payload.get("messageId"),
                "score": payload.get("score"),
                "comment": payload.get("comment"),
            }
            with runtime.feedback_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            self._send_json(HTTPStatus.CREATED, {"ok": True})

        def _handle_upload_image(self) -> None:
            content_type = self.headers.get("Content-Type", "")
            body = self._read_body()
            parsed = _parse_multipart_file(content_type, body)
            if not parsed:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "No file part found"})
                return
            filename, mime, raw_bytes = parsed
            if not mime.startswith("image/"):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Only image files are supported"})
                return
            if len(raw_bytes) > 5 * 1024 * 1024:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Image exceeds 5 MB limit"})
                return
            b64 = base64.b64encode(raw_bytes).decode("ascii")
            self._send_json(
                HTTPStatus.OK,
                {"filename": filename, "url": f"data:{mime};base64,{b64}"},
            )

        def _write_sse(self, event: dict[str, Any]) -> None:
            chunk = f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode("utf-8")
            self.wfile.write(chunk)
            self.wfile.flush()

        def _handle_chat(self) -> None:
            try:
                payload = json.loads(self._read_body().decode("utf-8") or "{}")
            except json.JSONDecodeError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON"})
                return

            messages = payload.get("messages") or []
            contents = _build_gemini_contents(messages)
            if not contents:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "messages is empty"})
                return

            view_ctx = payload.get("viewContext") or {}
            page_name = view_ctx.get("page")
            system_instruction = runtime.system_prompt
            if page_name:
                system_instruction += f"\n• User is currently viewing the '{page_name}' portal page."

            self.send_response(HTTPStatus.OK)
            self._send_cors_headers()
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            msg_id = f"msg_{uuid.uuid4().hex[:12]}"
            text_id = f"text_{uuid.uuid4().hex[:12]}"
            tool_call_id = f"call_{uuid.uuid4().hex[:12]}"

            try:
                self._write_sse({"type": "start", "messageId": msg_id})
                self._write_sse({"type": "start-step"})
                self._write_sse({"type": "text-start", "id": text_id})

                last_grounding = None
                stream = runtime.client.models.generate_content_stream(
                    model=runtime.model,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        temperature=runtime.temperature,
                        tools=[
                            types.Tool(
                                file_search=types.FileSearch(
                                    file_search_store_names=[runtime.store_name],
                                )
                            )
                        ],
                    ),
                )

                for chunk in stream:
                    text = getattr(chunk, "text", None)
                    if text:
                        self._write_sse({"type": "text-delta", "id": text_id, "delta": text})
                    candidates = getattr(chunk, "candidates", None) or []
                    if candidates:
                        gm = getattr(candidates[0], "grounding_metadata", None)
                        if gm and (
                            getattr(gm, "grounding_chunks", None)
                            or getattr(gm, "grounding_supports", None)
                        ):
                            last_grounding = gm

                results = _collect_grounding_results(last_grounding)
                if results:
                    self._write_sse(
                        {
                            "type": "tool-output-available",
                            "toolCallId": tool_call_id,
                            "output": {"results": results},
                        }
                    )

                self._write_sse({"type": "text-end", "id": text_id})
                self._write_sse({"type": "finish-step"})
            except (BrokenPipeError, ConnectionResetError):
                # Client clicked Stop generating
                pass
            except Exception as exc:
                try:
                    self._write_sse(
                        {
                            "type": "text-delta",
                            "id": text_id,
                            "delta": f"\n\n*(Backend error: {exc})*",
                        }
                    )
                    self._write_sse({"type": "finish-step"})
                except OSError:
                    pass

    return ChatAPIHandler


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run local HTTP/SSE chat bridge for Gemini File Search.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument("--store-name", default="", help="Override FILE_SEARCH_STORE_NAME")
    parser.add_argument("--model", default="", help="Override GEMINI_MODEL")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    runtime = AppRuntime(store_override=args.store_name, model_override=args.model)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(runtime))
    print(f"API server listening on http://{args.host}:{args.port}")
    print(f"  Model : {runtime.model}")
    print(f"  Store : {runtime.store_name}")
    sys.stdout.flush()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down API server.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
