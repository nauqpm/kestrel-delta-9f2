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
from urllib.parse import unquote, urlparse

from dotenv import load_dotenv
from google import genai
from google.genai import types

from src.ask import DEFAULT_PROMPT_PATH, _extract_article_url, _extract_metadata_sources
from src.chat_store import DEFAULT_CHAT_DB_PATH, ChatStore
from src.state import load_store_name

DATA_URL_RE = re.compile(r"^data:([^;]+);base64,(.+)$", re.DOTALL)


class AppRuntime:
    def __init__(
        self,
        store_override: str = "",
        model_override: str = "",
        *,
        chat_db_path: Path | str | None = None,
        feedback_path: Path | str | None = None,
        client: Any = None,
        system_prompt: str | None = None,
    ) -> None:
        load_dotenv()

        if client is not None:
            self.api_key = ""
            self.client = client
            self.store_name = store_override.strip() or "fileSearchStores/test-store"
        else:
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
            self.client = genai.Client(api_key=self.api_key)

        self.model = (
            model_override.strip() or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
        )
        self.temperature = float(os.getenv("GEMINI_TEMPERATURE", "0").strip() or "0")

        if system_prompt is not None:
            self.system_prompt = system_prompt
        elif DEFAULT_PROMPT_PATH.exists():
            self.system_prompt = DEFAULT_PROMPT_PATH.read_text(encoding="utf-8").strip()
        else:
            self.system_prompt = os.getenv("ASSISTANT_SYSTEM_PROMPT", "").strip()

        db_resolved = (
            Path(chat_db_path)
            if chat_db_path is not None
            else Path(os.getenv("CHAT_DB_PATH", str(DEFAULT_CHAT_DB_PATH)))
        )
        self.chat_store = ChatStore(db_resolved)
        self.feedback_path = (
            Path(feedback_path) if feedback_path is not None else Path("./artifacts/feedback.jsonl")
        )


def _extract_message_text_and_images(msg: dict[str, Any]) -> tuple[str, list[dict[str, str]]]:
    text_chunks: list[str] = []
    images: list[dict[str, str]] = []

    raw_parts = msg.get("parts")
    if isinstance(raw_parts, list):
        for idx, part in enumerate(raw_parts):
            if not isinstance(part, dict):
                continue
            p_type = part.get("type")
            if p_type == "text" and isinstance(part.get("text"), str) and part["text"].strip():
                text_chunks.append(part["text"].strip())
            elif p_type == "file" and isinstance(part.get("url"), str):
                images.append(
                    {
                        "id": str(part.get("id") or f"img_{idx}"),
                        "name": str(part.get("filename") or f"image_{idx}"),
                        "url": part["url"],
                    }
                )
    elif isinstance(msg.get("content"), str) and msg["content"].strip():
        text_chunks.append(msg["content"].strip())

    return ("\n".join(text_chunks), images)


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
    raw = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode() + body
    msg = BytesParser(policy=email_policy).parsebytes(raw)
    if not msg.is_multipart():
        return None
    for part in msg.iter_parts():
        filename = part.get_filename()
        if filename:
            raw_payload = part.get_payload(decode=True)
            payload = raw_payload if isinstance(raw_payload, bytes) else b""
            mime = part.get_content_type() or "application/octet-stream"
            return (filename, mime, payload)
    return None


def make_handler(runtime: AppRuntime, *, quiet_logs: bool = False) -> type[BaseHTTPRequestHandler]:
    class ChatAPIHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            if not quiet_logs:
                sys.stderr.write(f"[api_server] {self.address_string()} - {format % args}\n")

        def _send_cors_headers(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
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

        def _clean_path(self) -> str:
            return urlparse(self.path).path.rstrip("/") or "/"

        def do_OPTIONS(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self._send_cors_headers()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            path = self._clean_path()
            if path == "/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "model": runtime.model,
                        "storeName": runtime.store_name,
                        "conversationCount": runtime.chat_store.count_conversations(),
                    },
                )
                return

            if path == "/api/chat/history":
                self._send_json(HTTPStatus.OK, runtime.chat_store.list_conversations())
                return

            if path.startswith("/api/chat/history/"):
                conv_id = unquote(path[len("/api/chat/history/") :]).strip()
                if not conv_id:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Missing conversation id"})
                    return
                conv = runtime.chat_store.get_conversation(conv_id)
                if not conv:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Conversation not found"})
                    return
                self._send_json(HTTPStatus.OK, conv)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_DELETE(self) -> None:
            path = self._clean_path()
            if path.startswith("/api/chat/history/"):
                conv_id = unquote(path[len("/api/chat/history/") :]).strip()
                if not conv_id:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Missing conversation id"})
                    return
                deleted = runtime.chat_store.delete_conversation(conv_id)
                if not deleted:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Conversation not found"})
                    return
                self._send_json(HTTPStatus.OK, {"ok": True, "threadId": conv_id})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:
            path = self._clean_path()
            if path == "/api/chat":
                self._handle_chat()
            elif path == "/api/chat/feedback":
                self._handle_feedback()
            elif path == "/api/chat/upload-image":
                self._handle_upload_image()
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def _handle_feedback(self) -> None:
            try:
                payload = json.loads(self._read_body().decode("utf-8") or "{}")
            except json.JSONDecodeError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON"})
                return

            message_id = str(payload.get("messageId") or "").strip()
            score = payload.get("score")
            if not message_id or score not in (1, -1):
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "messageId (non-empty string) and score (1 or -1) are required"},
                )
                return

            comment = payload.get("comment")
            comment_str = (
                str(comment).strip() if isinstance(comment, str) and comment.strip() else None
            )

            saved = runtime.chat_store.save_feedback(
                message_id=message_id,
                score=int(score),
                comment=comment_str,
            )

            runtime.feedback_path.parent.mkdir(parents=True, exist_ok=True)
            with runtime.feedback_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(saved, ensure_ascii=False) + "\n")

            self._send_json(HTTPStatus.CREATED, {"ok": True, "feedback": saved})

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
            chunk = f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode()
            self.wfile.write(chunk)
            self.wfile.flush()

        def _handle_chat(self) -> None:
            try:
                payload = json.loads(self._read_body().decode("utf-8") or "{}")
            except json.JSONDecodeError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON"})
                return

            messages = payload.get("messages") or []
            if not isinstance(messages, list):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "messages must be a list"})
                return

            contents = _build_gemini_contents(messages)
            if not contents:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "messages is empty"})
                return

            conversation_id = str(payload.get("conversationId") or f"conv_{uuid.uuid4().hex[:12]}")
            latest_user = next(
                (m for m in reversed(messages) if isinstance(m, dict) and m.get("role") == "user"),
                None,
            )
            user_ts = int(time.time() * 1000)
            if latest_user is not None:
                user_text, user_images = _extract_message_text_and_images(latest_user)
                user_msg_id = str(latest_user.get("id") or f"msg_u_{uuid.uuid4().hex[:12]}")
                subject_seed = user_text or (
                    f"Image inquiry ({len(user_images)})" if user_images else "New conversation"
                )
                runtime.chat_store.upsert_conversation(conversation_id, subject_seed, user_ts)
                runtime.chat_store.append_message(
                    conversation_id,
                    user_msg_id,
                    "user",
                    user_text,
                    images=user_images or None,
                    created_at=user_ts,
                )

            view_ctx = payload.get("viewContext") or {}
            page_name = view_ctx.get("page")
            system_instruction = runtime.system_prompt
            if page_name:
                system_instruction += (
                    f"\n• User is currently viewing the '{page_name}' portal page."
                )

            self.send_response(HTTPStatus.OK)
            self._send_cors_headers()
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            msg_id = f"msg_a_{uuid.uuid4().hex[:12]}"
            text_id = f"text_{uuid.uuid4().hex[:12]}"
            tool_call_id = f"call_{uuid.uuid4().hex[:12]}"
            accumulated_text: list[str] = []
            results: list[dict[str, str]] = []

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
                        accumulated_text.append(text)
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
                err_note = f"\n\n*(Backend error: {exc})*"
                accumulated_text.append(err_note)
                try:
                    self._write_sse({"type": "text-delta", "id": text_id, "delta": err_note})
                    self._write_sse({"type": "finish-step"})
                except OSError:
                    pass
            finally:
                full_reply = "".join(accumulated_text).strip()
                if full_reply:
                    runtime.chat_store.append_message(
                        conversation_id,
                        msg_id,
                        "assistant",
                        full_reply,
                        sources=results or None,
                        created_at=max(int(time.time() * 1000), user_ts + 1),
                    )

    return ChatAPIHandler


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run local HTTP/SSE chat bridge for Gemini File Search."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument("--store-name", default="", help="Override FILE_SEARCH_STORE_NAME")
    parser.add_argument("--model", default="", help="Override GEMINI_MODEL")
    parser.add_argument("--db-path", default="", help="Override CHAT_DB_PATH (SQLite history file)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    runtime = AppRuntime(
        store_override=args.store_name,
        model_override=args.model,
        chat_db_path=args.db_path or None,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(runtime))
    print(f"API server listening on http://{args.host}:{args.port}")
    print(f"  Model   : {runtime.model}")
    print(f"  Store   : {runtime.store_name}")
    print(f"  History : {runtime.chat_store.db_path}")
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
