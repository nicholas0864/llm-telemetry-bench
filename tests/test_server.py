"""Automated unit and subprocess tests for src.server (Slice 1)."""

from __future__ import annotations

import http.server
from pathlib import Path
import socket
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import psutil

from src.contracts import RunConfig
from src.server import (
    LlamaServer,
    ServerError,
    ServerStartupError,
    build_server_command,
)

MOCK_SERVER_SOURCE = """
import argparse
import http.server
import json
import os
import signal
import sys


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["healthy", "never_ready", "crash"], required=True)
    parser.add_argument("--loading-responses", type=int, default=2)
    parser.add_argument("-m", "--model", required=True)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("-ngl", type=int, required=True)
    parser.add_argument("-c", type=int, required=True)
    args = parser.parse_args()

    if args.mode == "crash":
        print("fatal: simulated CUDA OOM during load", flush=True)
        return 42

    state = {"count": 0}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path != "/health":
                self.send_response(404)
                self.end_headers()
                return
            state["count"] += 1
            if args.mode == "never_ready" or state["count"] <= args.loading_responses:
                body = json.dumps({"error": {"message": "Loading model"}}).encode("utf-8")
                self.send_response(503)
            else:
                body = json.dumps({"status": "ok"}).encode("utf-8")
                self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *msg_args: object) -> None:
            return

    server = http.server.ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"mock server listening on {args.host}:{args.port}", flush=True)

    def handle_stop(signum: int, frame: object) -> None:
        print(f"mock server received signal {signum}, exiting", flush=True)
        os._exit(0)

    signal.signal(signal.SIGTERM, handle_stop)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, handle_stop)

    try:
        server.serve_forever()
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
"""


def _find_free_port() -> int:
    """Reserve and immediately release an ephemeral loopback TCP port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _make_config(
    model_path: Path,
    port: int,
    *,
    startup_timeout_s: float = 10.0,
) -> RunConfig:
    """Build a valid RunConfig pointing at 127.0.0.1:<port>."""
    return RunConfig(
        model_path=model_path,
        model_label="mock-model",
        quant_label="Q4_K_M",
        n_gpu_layers=12,
        ctx_size=2048,
        host="127.0.0.1",
        port=port,
        prompt_id="test-prompt",
        prompt_text="Hello",
        max_tokens=16,
        startup_timeout_s=startup_timeout_s,
    )


class TestBuildServerCommand(unittest.TestCase):
    """Tests for build_server_command validation and flag construction."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.fake_bin = self.tmp_dir / "llama-server.exe"
        self.fake_model = self.tmp_dir / "model.gguf"
        self.fake_bin.write_bytes(b"")
        self.fake_model.write_bytes(b"")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_builds_expected_loopback_flags(self) -> None:
        config = _make_config(self.fake_model, 8123)
        cmd = build_server_command(self.fake_bin, config)
        self.assertEqual(
            cmd,
            [
                str(self.fake_bin),
                "-m",
                str(self.fake_model),
                "--host",
                "127.0.0.1",
                "--port",
                "8123",
                "-ngl",
                "12",
                "-c",
                "2048",
            ],
        )

    def test_rejects_missing_binary(self) -> None:
        config = _make_config(self.fake_model, 8123)
        with self.assertRaises(ServerStartupError):
            build_server_command(self.tmp_dir / "missing.exe", config)

    def test_rejects_missing_model(self) -> None:
        config = _make_config(self.tmp_dir / "missing.gguf", 8123)
        with self.assertRaises(ServerStartupError):
            build_server_command(self.fake_bin, config)


class TestLlamaServerLifecycle(unittest.TestCase):
    """Subprocess lifecycle tests using a loopback Python mock server."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.fake_bin = self.tmp_dir / "llama-server.exe"
        self.fake_model = self.tmp_dir / "model.gguf"
        self.mock_script = self.tmp_dir / "mock_server.py"
        self.fake_bin.write_bytes(b"")
        self.fake_model.write_bytes(b"")
        self.mock_script.write_text(MOCK_SERVER_SOURCE, encoding="utf-8")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _mock_command_for(
        self,
        mode: str,
        *,
        loading_responses: int = 2,
    ):
        """Create a build_server_command replacement invoking mock_server.py."""

        def _builder(_server_binary: Path, config: RunConfig) -> list[str]:
            return [
                sys.executable,
                str(self.mock_script),
                "--mode",
                mode,
                "--loading-responses",
                str(loading_responses),
                "-m",
                str(config.model_path),
                "--host",
                config.host,
                "--port",
                str(config.port),
                "-ngl",
                str(config.n_gpu_layers),
                "-c",
                str(config.ctx_size),
            ]

        return _builder

    def test_start_polls_loading_then_ready_and_stops_cleanly(self) -> None:
        port = _find_free_port()
        config = _make_config(self.fake_model, port, startup_timeout_s=10.0)
        server = LlamaServer(
            self.fake_bin,
            config,
            health_poll_interval_s=0.1,
            health_request_timeout_s=1.0,
            shutdown_timeout_s=3.0,
        )

        with patch("src.server.build_server_command", side_effect=self._mock_command_for("healthy", loading_responses=2)):
            with server:
                self.assertTrue(server.is_running)
                self.assertEqual(server.base_url, f"http://127.0.0.1:{port}")
                pid = server.pid
                self.assertIsNotNone(pid)
                ready, detail = server.check_health()
                self.assertTrue(ready, detail)

            self.assertFalse(server.is_running)
            self.assertIsNone(server.pid)
            self.assertFalse(psutil.pid_exists(pid))  # type: ignore[arg-type]
            # stop() must be idempotent.
            server.stop()

    def test_double_start_raises_server_error(self) -> None:
        port = _find_free_port()
        config = _make_config(self.fake_model, port, startup_timeout_s=10.0)
        server = LlamaServer(
            self.fake_bin,
            config,
            health_poll_interval_s=0.1,
            shutdown_timeout_s=3.0,
        )

        with patch("src.server.build_server_command", side_effect=self._mock_command_for("healthy", loading_responses=0)):
            with server:
                with self.assertRaises(ServerError):
                    server.start()

    def test_early_crash_raises_with_exit_code_and_logs(self) -> None:
        port = _find_free_port()
        config = _make_config(self.fake_model, port, startup_timeout_s=5.0)
        server = LlamaServer(
            self.fake_bin,
            config,
            health_poll_interval_s=0.1,
            shutdown_timeout_s=3.0,
        )

        with patch("src.server.build_server_command", side_effect=self._mock_command_for("crash")):
            with self.assertRaises(ServerStartupError) as ctx:
                server.start()

        message = str(ctx.exception)
        self.assertIn("42", message)
        self.assertIn("simulated CUDA OOM", message)
        self.assertFalse(server.is_running)
        self.assertIsNone(server.pid)

    def test_health_timeout_stops_process_without_orphan(self) -> None:
        port = _find_free_port()
        config = _make_config(self.fake_model, port, startup_timeout_s=1.0)
        server = LlamaServer(
            self.fake_bin,
            config,
            health_poll_interval_s=0.1,
            health_request_timeout_s=0.5,
            shutdown_timeout_s=3.0,
        )
        observed_pids: list[int] = []
        original_wait = server.wait_until_ready

        def _capture_pid_and_wait() -> None:
            if server.pid is not None:
                observed_pids.append(server.pid)
            original_wait()

        with patch("src.server.build_server_command", side_effect=self._mock_command_for("never_ready")):
            with patch.object(server, "wait_until_ready", side_effect=_capture_pid_and_wait):
                with self.assertRaises(ServerStartupError) as ctx:
                    server.start()

        self.assertIn("did not become healthy", str(ctx.exception))
        self.assertEqual(len(observed_pids), 1)
        self.assertFalse(server.is_running)
        self.assertFalse(psutil.pid_exists(observed_pids[0]))

    def test_context_manager_cleans_up_on_keyboard_interrupt(self) -> None:
        port = _find_free_port()
        config = _make_config(self.fake_model, port, startup_timeout_s=10.0)
        server = LlamaServer(
            self.fake_bin,
            config,
            health_poll_interval_s=0.1,
            shutdown_timeout_s=3.0,
        )
        pid = None

        with patch("src.server.build_server_command", side_effect=self._mock_command_for("healthy", loading_responses=0)):
            with self.assertRaises(KeyboardInterrupt):
                with server:
                    pid = server.pid
                    raise KeyboardInterrupt()

        self.assertIsNotNone(pid)
        self.assertFalse(server.is_running)
        self.assertFalse(psutil.pid_exists(pid))  # type: ignore[arg-type]

    def test_refuses_to_start_if_port_already_in_use(self) -> None:
        class _DummyHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                self.send_response(200)
                self.end_headers()

            def log_message(self, format: str, *args: object) -> None:
                return

        dummy = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _DummyHandler)
        thread = threading.Thread(target=dummy.serve_forever, daemon=True)
        thread.start()
        try:
            occupied_port = int(dummy.server_address[1])
            config = _make_config(self.fake_model, occupied_port, startup_timeout_s=2.0)
            server = LlamaServer(self.fake_bin, config)
            with self.assertRaises(ServerStartupError) as ctx:
                server.start()
            self.assertIn("already in use", str(ctx.exception))
            self.assertFalse(server.is_running)
        finally:
            dummy.shutdown()
            dummy.server_close()
            thread.join(timeout=2.0)


if __name__ == "__main__":
    unittest.main()
