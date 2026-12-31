"""Automated unit and loopback SSE tests for src.runner (Slice 2)."""

from __future__ import annotations

import http.server
import json
from pathlib import Path
import threading
import time
import unittest
from typing import Callable

from src.contracts import RunConfig
from src.runner import RunnerError, RunnerTimeoutError, run_prompt, run_warmup


class _LoopbackSSEServer:
    """Context manager running a single-purpose SSE mock server on 127.0.0.1."""

    def __init__(
        self,
        handler_fn: Callable[[http.server.BaseHTTPRequestHandler, dict], None],
    ) -> None:
        self._handler_fn = handler_fn
        self.received_bodies: list[dict] = []
        self._server: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port: int = 0

    def __enter__(self) -> _LoopbackSSEServer:
        parent = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length) if length > 0 else b"{}"
                parsed = json.loads(raw_body.decode("utf-8"))
                parent.received_bodies.append(parsed)
                parent._handler_fn(self, parsed)

            def log_message(self, format: str, *args: object) -> None:
                return

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> bool:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        return False


def _send_sse_headers(handler: http.server.BaseHTTPRequestHandler) -> None:
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream")
    handler.send_header("Cache-Control", "no-cache")
    handler.end_headers()


def _write_sse_data(handler: http.server.BaseHTTPRequestHandler, payload: dict | str) -> None:
    data = payload if isinstance(payload, str) else json.dumps(payload)
    handler.wfile.write(f"data: {data}\n\n".encode("utf-8"))
    handler.wfile.flush()


def _make_config(
    port: int,
    *,
    prompt_id: str = "bench-1",
    prompt_text: str = "Hello world",
    max_tokens: int = 16,
    request_timeout_s: float = 5.0,
) -> RunConfig:
    return RunConfig(
        model_path=Path("dummy.gguf"),
        model_label="mock-model",
        quant_label="Q4_K_M",
        n_gpu_layers=0,
        ctx_size=2048,
        host="127.0.0.1",
        port=port,
        prompt_id=prompt_id,
        prompt_text=prompt_text,
        max_tokens=max_tokens,
        request_timeout_s=request_timeout_s,
    )


class TestRunner(unittest.TestCase):
    """Tests for streaming inference, metric calculation, and error handling."""

    def test_streaming_extracts_timings_and_measures_ttft(self) -> None:
        def _handler(handler: http.server.BaseHTTPRequestHandler, body: dict) -> None:
            self.assertTrue(body["stream"])
            _send_sse_headers(handler)
            time.sleep(0.05)
            _write_sse_data(handler, {"choices": [{"delta": {"content": "Hi"}}]})
            time.sleep(0.03)
            _write_sse_data(
                handler,
                {
                    "choices": [{"delta": {"content": "!"}}],
                    "timings": {
                        "prompt_n": 18,
                        "prompt_per_second": 420.5,
                        "predicted_n": 12,
                        "predicted_per_second": 88.2,
                    },
                },
            )
            _write_sse_data(handler, "[DONE]")

        with _LoopbackSSEServer(_handler) as mock:
            result = run_prompt(_make_config(mock.port))

        self.assertEqual(result.prompt_id, "bench-1")
        self.assertEqual(result.prompt_tokens, 18)
        self.assertEqual(result.completion_tokens, 12)
        self.assertAlmostEqual(result.prompt_eval_tps, 420.5)
        self.assertAlmostEqual(result.gen_tps, 88.2)
        self.assertGreaterEqual(result.ttft_ms, 30.0)
        self.assertGreaterEqual(result.total_duration_s, result.ttft_ms / 1000.0)

    def test_reasoning_content_triggers_ttft(self) -> None:
        def _handler(handler: http.server.BaseHTTPRequestHandler, body: dict) -> None:
            _send_sse_headers(handler)
            time.sleep(0.03)
            _write_sse_data(handler, {"choices": [{"delta": {"reasoning_content": "Think"}}]})
            time.sleep(0.10)
            _write_sse_data(handler, {"choices": [{"delta": {"content": "Answer"}}]})
            _write_sse_data(handler, "[DONE]")

        with _LoopbackSSEServer(_handler) as mock:
            result = run_prompt(_make_config(mock.port))

        # TTFT should reflect the earlier reasoning token, not wait for final content.
        self.assertLess(result.ttft_ms, result.total_duration_s * 1000.0 - 50.0)
        self.assertEqual(result.completion_tokens, 2)
        self.assertGreater(result.gen_tps, 0.0)

    def test_fallback_throughput_when_timings_absent(self) -> None:
        def _handler(handler: http.server.BaseHTTPRequestHandler, body: dict) -> None:
            _send_sse_headers(handler)
            time.sleep(0.02)
            _write_sse_data(handler, {"choices": [{"delta": {"content": "one"}}]})
            time.sleep(0.04)
            _write_sse_data(
                handler,
                {
                    "choices": [{"delta": {"content": " two"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 6},
                },
            )
            _write_sse_data(handler, "[DONE]")

        with _LoopbackSSEServer(_handler) as mock:
            result = run_prompt(_make_config(mock.port))

        self.assertEqual(result.prompt_tokens, 10)
        self.assertEqual(result.completion_tokens, 6)
        self.assertGreater(result.prompt_eval_tps, 0.0)
        self.assertGreater(result.gen_tps, 0.0)

    def test_http_error_raises_runner_error(self) -> None:
        def _handler(handler: http.server.BaseHTTPRequestHandler, body: dict) -> None:
            body_bytes = json.dumps({"error": "model busy"}).encode("utf-8")
            handler.send_response(503)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Content-Length", str(len(body_bytes)))
            handler.end_headers()
            handler.wfile.write(body_bytes)

        with _LoopbackSSEServer(_handler) as mock:
            with self.assertRaises(RunnerError) as ctx:
                run_prompt(_make_config(mock.port))

        self.assertIn("503", str(ctx.exception))
        self.assertIn("model busy", str(ctx.exception))

    def test_request_timeout_raises_runner_timeout_error(self) -> None:
        def _handler(handler: http.server.BaseHTTPRequestHandler, body: dict) -> None:
            _send_sse_headers(handler)
            try:
                _write_sse_data(handler, {"choices": [{"delta": {"content": "start"}}]})
                time.sleep(1.5)
            except OSError:
                return

        with _LoopbackSSEServer(_handler) as mock:
            with self.assertRaises(RunnerTimeoutError):
                run_prompt(_make_config(mock.port, request_timeout_s=0.3))

    def test_warmup_uses_short_deterministic_prompt(self) -> None:
        def _handler(handler: http.server.BaseHTTPRequestHandler, body: dict) -> None:
            _send_sse_headers(handler)
            _write_sse_data(handler, {"choices": [{"delta": {"content": "OK"}}]})
            _write_sse_data(handler, "[DONE]")

        with _LoopbackSSEServer(_handler) as mock:
            run_warmup(_make_config(mock.port, max_tokens=128), max_tokens=4)
            self.assertEqual(len(mock.received_bodies), 1)
            sent = mock.received_bodies[0]
            self.assertEqual(sent["max_tokens"], 4)
            self.assertEqual(sent["temperature"], 0.0)


if __name__ == "__main__":
    unittest.main()
