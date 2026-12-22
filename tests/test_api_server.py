"""Unit tests for ChatStore (SQLite) and HTTP/SSE api_server endpoints."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from collections.abc import Iterator
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from src.api_server import AppRuntime, make_handler
from src.chat_store import ChatStore


def _make_grounding_chunk(title: str, url: str) -> SimpleNamespace:
    return SimpleNamespace(
        retrieved_context=SimpleNamespace(
            title=title,
            custom_metadata=[SimpleNamespace(key="article_url", string_value=url)],
        )
    )


class _FakeGeminiModels:
    def __init__(self, chunks: list[SimpleNamespace]) -> None:
        self._chunks = chunks
        self.calls: list[dict[str, Any]] = []

    def generate_content_stream(self, **kwargs: Any) -> Iterator[SimpleNamespace]:
        self.calls.append(kwargs)
        yield from self._chunks


class _FakeGeminiClient:
    def __init__(self, chunks: list[SimpleNamespace]) -> None:
        self.models = _FakeGeminiModels(chunks)


def _http_request(
    base_url: str,
    method: str,
    path: str,
    *,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    req = Request(f"{base_url}{path}", data=body, method=method, headers=headers or {})
    try:
        with urlopen(req, timeout=5) as resp:
            return (resp.status, dict(resp.headers.items()), resp.read())
    except HTTPError as err:
        return (err.code, dict(err.headers.items()), err.read())


class ChatStoreTest(unittest.TestCase):
    def test_conversation_lifecycle_and_ordering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ChatStore(Path(tmp) / "history.db")
            self.assertEqual(store.count_conversations(), 0)

            store.upsert_conversation("conv_1", "First question about screens", timestamp_ms=1000)
            store.append_message(
                "conv_1", "u1", "user", "First question about screens", created_at=1000
            )
            store.append_message(
                "conv_1",
                "a1",
                "assistant",
                "Here is how to set up a screen.",
                sources=[{"id": "s1", "title": "Setup Guide", "url": "https://example.com/setup"}],
                created_at=1050,
            )

            store.upsert_conversation(
                "conv_2", "Second question about playlists", timestamp_ms=2000
            )
            store.append_message(
                "conv_2", "u2", "user", "Second question about playlists", created_at=2000
            )

            self.assertEqual(store.count_conversations(), 2)
            listed = store.list_conversations()
            self.assertEqual([c["threadId"] for c in listed], ["conv_2", "conv_1"])
            self.assertEqual(listed[1]["messageCount"], 2)

            detail = store.get_conversation("conv_1")
            self.assertIsNotNone(detail)
            assert detail is not None
            self.assertEqual(len(detail["messages"]), 2)
            self.assertEqual(
                detail["messages"][1]["sources"][0]["url"], "https://example.com/setup"
            )

            self.assertTrue(store.delete_conversation("conv_1"))
            self.assertFalse(store.delete_conversation("conv_1"))
            self.assertIsNone(store.get_conversation("conv_1"))
            self.assertEqual(store.count_conversations(), 1)

    def test_feedback_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ChatStore(Path(tmp) / "history.db")
            saved = store.save_feedback("msg_1", -1, "Missing step 2", created_at=5000)
            self.assertEqual(saved["messageId"], "msg_1")
            self.assertEqual(saved["score"], -1)
            rows = store.list_feedback("msg_1")
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["comment"], "Missing step 2")


class ApiServerTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        tmp_path = Path(self._tmpdir.name)
        grounding = SimpleNamespace(
            grounding_chunks=[
                _make_grounding_chunk(
                    "youtube-guide.md",
                    "https://support.example.com/articles/youtube-guide",
                )
            ],
            grounding_supports=[
                SimpleNamespace(grounding_chunk_indices=[0]),
                SimpleNamespace(grounding_chunk_indices=[0]),
            ],
        )
        self.fake_client = _FakeGeminiClient(
            chunks=[
                SimpleNamespace(text="Step 1: Open Apps. ", candidates=[]),
                SimpleNamespace(
                    text="Step 2: Paste your YouTube URL.",
                    candidates=[SimpleNamespace(grounding_metadata=grounding)],
                ),
            ]
        )
        self.runtime = AppRuntime(
            store_override="fileSearchStores/unit-test-store",
            model_override="gemini-3.5-flash-lite",
            chat_db_path=tmp_path / "chat.db",
            feedback_path=tmp_path / "feedback.jsonl",
            client=self.fake_client,
            system_prompt="You are a concise test assistant.",
        )
        self.server = ThreadingHTTPServer(
            ("127.0.0.1", 0),
            make_handler(self.runtime, quiet_logs=True),
        )
        self.base_url = f"http://127.0.0.1:{self.server.server_port}"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=2)
        self._tmpdir.cleanup()

    def test_health_and_cors_preflight(self) -> None:
        status, headers, raw = _http_request(self.base_url, "GET", "/health")
        self.assertEqual(status, 200)
        self.assertEqual(headers.get("Access-Control-Allow-Origin"), "*")
        data = json.loads(raw.decode("utf-8"))
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["model"], "gemini-3.5-flash-lite")
        self.assertEqual(data["conversationCount"], 0)

        opt_status, opt_headers, _ = _http_request(self.base_url, "OPTIONS", "/api/chat")
        self.assertEqual(opt_status, 204)
        self.assertIn("DELETE", opt_headers.get("Access-Control-Allow-Methods", ""))

    def test_chat_sse_stream_persists_history_and_grounding(self) -> None:
        payload = {
            "conversationId": "conv_e2e_1",
            "viewContext": {"page": "playlists", "route": "app/playlistManagement"},
            "messages": [
                {
                    "id": "msg_u_1",
                    "role": "user",
                    "parts": [{"type": "text", "text": "How do I add a YouTube video?"}],
                }
            ],
        }
        status, headers, raw = _http_request(
            self.base_url,
            "POST",
            "/api/chat",
            body=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(status, 200)
        self.assertIn("text/event-stream", headers.get("Content-Type", ""))

        events = [
            json.loads(line[5:].strip())
            for line in raw.decode("utf-8").splitlines()
            if line.startswith("data:")
        ]
        event_types = [e["type"] for e in events]
        self.assertIn("start", event_types)
        self.assertIn("text-delta", event_types)
        self.assertIn("tool-output-available", event_types)
        self.assertIn("finish-step", event_types)

        streamed_text = "".join(e["delta"] for e in events if e["type"] == "text-delta")
        self.assertEqual(streamed_text, "Step 1: Open Apps. Step 2: Paste your YouTube URL.")

        # Verify page context was forwarded in system_instruction
        self.assertEqual(len(self.fake_client.models.calls), 1)
        cfg = self.fake_client.models.calls[0]["config"]
        self.assertIn("playlists", cfg.system_instruction)

        # Verify GET /api/chat/history lists the saved conversation
        h_status, _, h_raw = _http_request(self.base_url, "GET", "/api/chat/history")
        self.assertEqual(h_status, 200)
        history = json.loads(h_raw.decode("utf-8"))
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["threadId"], "conv_e2e_1")
        self.assertEqual(history[0]["messageCount"], 2)

        # Verify GET /api/chat/history/<id> returns both user + assistant messages & sources
        d_status, _, d_raw = _http_request(self.base_url, "GET", "/api/chat/history/conv_e2e_1")
        self.assertEqual(d_status, 200)
        detail = json.loads(d_raw.decode("utf-8"))
        self.assertEqual(len(detail["messages"]), 2)
        self.assertEqual(detail["messages"][0]["role"], "user")
        self.assertEqual(detail["messages"][1]["role"], "assistant")
        self.assertEqual(
            detail["messages"][1]["sources"][0]["url"],
            "https://support.example.com/articles/youtube-guide",
        )

        # Verify DELETE /api/chat/history/<id> removes it
        del_status, _, _ = _http_request(self.base_url, "DELETE", "/api/chat/history/conv_e2e_1")
        self.assertEqual(del_status, 200)
        miss_status, _, _ = _http_request(self.base_url, "GET", "/api/chat/history/conv_e2e_1")
        self.assertEqual(miss_status, 404)

    def test_chat_validation_errors(self) -> None:
        bad_json_status, _, _ = _http_request(
            self.base_url,
            "POST",
            "/api/chat",
            body=b"{not-valid-json",
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(bad_json_status, 400)

        empty_status, _, _ = _http_request(
            self.base_url,
            "POST",
            "/api/chat",
            body=json.dumps({"messages": []}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(empty_status, 400)

    def test_feedback_endpoint_validation_and_persistence(self) -> None:
        bad_status, _, _ = _http_request(
            self.base_url,
            "POST",
            "/api/chat/feedback",
            body=json.dumps({"messageId": "m1", "score": 99}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(bad_status, 400)

        ok_status, _, raw = _http_request(
            self.base_url,
            "POST",
            "/api/chat/feedback",
            body=json.dumps({"messageId": "msg_a_1", "score": 1, "comment": "Clear steps"}).encode(
                "utf-8"
            ),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(ok_status, 201)
        data = json.loads(raw.decode("utf-8"))
        self.assertTrue(data["ok"])
        self.assertEqual(len(self.runtime.chat_store.list_feedback("msg_a_1")), 1)
        self.assertTrue(self.runtime.feedback_path.exists())

    def test_upload_image_multipart_valid_and_invalid(self) -> None:
        boundary = "----TestBoundary7MA4YWxkTrZu0gW"
        # Minimal 1x1 PNG header bytes
        png_bytes = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
        valid_body = (
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="file"; filename="sample.png"\r\n'
                f"Content-Type: image/png\r\n\r\n"
            ).encode()
            + png_bytes
            + f"\r\n--{boundary}--\r\n".encode()
        )

        status, _, raw = _http_request(
            self.base_url,
            "POST",
            "/api/chat/upload-image",
            body=valid_body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        self.assertEqual(status, 200)
        res = json.loads(raw.decode("utf-8"))
        self.assertEqual(res["filename"], "sample.png")
        self.assertTrue(res["url"].startswith("data:image/png;base64,"))

        # Non-image file should be rejected with 400
        text_body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="notes.txt"\r\n'
            f"Content-Type: text/plain\r\n\r\n"
            f"hello\r\n--{boundary}--\r\n"
        ).encode()
        bad_status, _, _ = _http_request(
            self.base_url,
            "POST",
            "/api/chat/upload-image",
            body=text_body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        self.assertEqual(bad_status, 400)


if __name__ == "__main__":
    unittest.main()
