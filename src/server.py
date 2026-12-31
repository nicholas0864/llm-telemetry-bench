"""Local llama-server.exe lifecycle management for llm-telemetry-bench (Slice 1).

Starts ``llama-server.exe`` bound strictly to ``127.0.0.1``, polls ``/health``
with explicit timeouts, captures a bounded tail of server output to prevent
pipe deadlocks and enrich startup errors, and guarantees clean process exit in
``try/finally`` blocks (including on ``KeyboardInterrupt``).
"""

from __future__ import annotations

import argparse
from collections import deque
import http.client
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time
from typing import IO, Optional

from src.contracts import RunConfig

LOOPBACK_HOST = "127.0.0.1"


class ServerError(RuntimeError):
    """Base error for llama-server lifecycle failures."""


class ServerStartupError(ServerError):
    """Raised when llama-server fails to launch or become healthy in time."""


class ServerShutdownError(ServerError):
    """Raised when llama-server cannot be confirmed exited after shutdown."""


def _validate_positive_float(name: str, value: float) -> None:
    """Ensure a timeout or interval argument is a finite float > 0."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not (value > 0)
        or value == float("inf")
    ):
        raise ValueError(f"{name} must be a finite number > 0, got {value!r}.")


def _is_port_in_use(host: str, port: int, timeout_s: float = 0.5) -> bool:
    """Return True if a TCP listener is already accepting connections on host:port."""
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except OSError:
        return False


def build_server_command(server_binary: Path, config: RunConfig) -> list[str]:
    """Build the command-line argument list for launching llama-server.exe.

    Enforces loopback-only binding (``127.0.0.1``) and validates that both the
    server binary and GGUF model file exist on disk.
    """
    if not isinstance(server_binary, Path) or not server_binary.is_file():
        raise ServerStartupError(
            f"server_binary does not exist or is not a file: {server_binary!r}"
        )
    if not isinstance(config.model_path, Path) or not config.model_path.is_file():
        raise ServerStartupError(
            f"model_path does not exist or is not a file: {config.model_path!r}"
        )
    if config.host != LOOPBACK_HOST:
        raise ServerStartupError(
            f"Refusing to bind llama-server to non-loopback host: {config.host!r}"
        )

    return [
        str(server_binary),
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


class LlamaServer:
    """Manage a local ``llama-server.exe`` subprocess on ``127.0.0.1``."""

    def __init__(
        self,
        server_binary: Path,
        config: RunConfig,
        *,
        health_poll_interval_s: float = 0.5,
        health_request_timeout_s: float = 2.0,
        shutdown_timeout_s: float = 10.0,
        kill_timeout_s: float = 5.0,
        max_log_lines: int = 200,
    ) -> None:
        """Initialize lifecycle settings without spawning the server process."""
        _validate_positive_float("health_poll_interval_s", health_poll_interval_s)
        _validate_positive_float("health_request_timeout_s", health_request_timeout_s)
        _validate_positive_float("shutdown_timeout_s", shutdown_timeout_s)
        _validate_positive_float("kill_timeout_s", kill_timeout_s)
        if isinstance(max_log_lines, bool) or not isinstance(max_log_lines, int) or max_log_lines < 1:
            raise ValueError(f"max_log_lines must be an int >= 1, got {max_log_lines!r}.")
        if config.host != LOOPBACK_HOST:
            raise ValueError(
                f"LlamaServer only permits host {LOOPBACK_HOST!r}, got {config.host!r}."
            )

        self.server_binary = server_binary
        self.config = config
        self._health_poll_interval_s = float(health_poll_interval_s)
        self._health_request_timeout_s = float(health_request_timeout_s)
        self._shutdown_timeout_s = float(shutdown_timeout_s)
        self._kill_timeout_s = float(kill_timeout_s)

        self._process: Optional[subprocess.Popen[str]] = None
        self._log_thread: Optional[threading.Thread] = None
        self._log_lock = threading.Lock()
        self._logs: deque[str] = deque(maxlen=max_log_lines)
        self._created_new_group = False

    @property
    def base_url(self) -> str:
        """Return the loopback HTTP base URL for this server instance."""
        return f"http://{self.config.host}:{self.config.port}"

    @property
    def pid(self) -> Optional[int]:
        """Return the subprocess PID if a process handle is active, else None."""
        return self._process.pid if self._process is not None else None

    @property
    def is_running(self) -> bool:
        """Return True if the managed subprocess is currently alive."""
        return self._process is not None and self._process.poll() is None

    def recent_logs(self) -> str:
        """Return captured tail lines of merged stdout/stderr output."""
        with self._log_lock:
            return "\n".join(self._logs)

    def _drain_output(self, stream: IO[str]) -> None:
        """Continuously drain subprocess output so OS pipes never deadlock."""
        try:
            for line in stream:
                cleaned = line.rstrip("\r\n")
                with self._log_lock:
                    self._logs.append(cleaned)
        except (OSError, ValueError):
            pass

    def _format_log_tail(self) -> str:
        """Format captured tail output for inclusion in exception messages."""
        logs = self.recent_logs()
        if not logs:
            return "(no server output captured)"
        return logs

    def start(self) -> None:
        """Launch ``llama-server.exe`` and block until ``/health`` reports ready.

        Always calls :meth:`stop` if startup fails, times out, or is
        interrupted by ``KeyboardInterrupt`` so no orphaned process remains.
        """
        if self.is_running:
            raise ServerError(f"llama-server is already running (PID {self.pid}).")
        if self._process is not None:
            # Clean up handles from an already-exited prior process before restart.
            self.stop()

        command = build_server_command(self.server_binary, self.config)

        if _is_port_in_use(self.config.host, self.config.port):
            raise ServerStartupError(
                f"Port {self.config.host}:{self.config.port} is already in use; "
                "refusing to start llama-server."
            )

        with self._log_lock:
            self._logs.clear()

        creationflags = 0
        self._created_new_group = False
        if sys.platform == "win32":
            creationflags = subprocess.CREATE_NEW_PROCESS_GROUP
            self._created_new_group = True

        try:
            self._process = subprocess.Popen(
                command,
                shell=False,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=creationflags,
            )
        except OSError as exc:
            self._created_new_group = False
            raise ServerStartupError(
                f"Failed to launch llama-server ({command[0]!r}): {exc}"
            ) from exc

        if self._process.stdout is not None:
            self._log_thread = threading.Thread(
                target=self._drain_output,
                args=(self._process.stdout,),
                name=f"llama-server-logs-{self._process.pid}",
                daemon=True,
            )
            self._log_thread.start()

        try:
            self.wait_until_ready()
        except BaseException:
            self.stop()
            raise

    def check_health(self, timeout_s: Optional[float] = None) -> tuple[bool, str]:
        """Probe ``GET /health`` once on ``127.0.0.1`` with an explicit timeout.

        Returns ``(is_ready, status_detail)``.
        """
        effective_timeout = (
            self._health_request_timeout_s if timeout_s is None else timeout_s
        )
        _validate_positive_float("timeout_s", effective_timeout)

        conn: Optional[http.client.HTTPConnection] = None
        try:
            conn = http.client.HTTPConnection(
                self.config.host,
                self.config.port,
                timeout=effective_timeout,
            )
            conn.request("GET", "/health")
            response = conn.getresponse()
            body_text = response.read(4096).decode("utf-8", errors="replace").strip()
            detail = f"HTTP {response.status}"
            if body_text:
                detail = f"{detail}: {body_text}"

            if response.status == 200:
                if body_text:
                    try:
                        payload = json.loads(body_text)
                    except json.JSONDecodeError:
                        payload = None
                    if isinstance(payload, dict):
                        status_value = payload.get("status")
                        if status_value is not None and str(status_value).lower() != "ok":
                            return False, detail
                return True, detail

            return False, detail
        except (OSError, http.client.HTTPException) as exc:
            return False, f"{type(exc).__name__}: {exc}"
        finally:
            if conn is not None:
                conn.close()

    def wait_until_ready(self) -> None:
        """Poll ``/health`` until the server is ready, crashes, or times out."""
        proc = self._process
        if proc is None:
            raise ServerError("Cannot wait for health check: server has not been started.")

        deadline = time.monotonic() + self.config.startup_timeout_s
        last_status = "no health probe executed yet"

        while True:
            return_code = proc.poll()
            if return_code is not None:
                self._join_log_thread()
                raise ServerStartupError(
                    f"llama-server exited early with code {return_code} before becoming "
                    f"healthy.\nRecent server output:\n{self._format_log_tail()}"
                )

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ServerStartupError(
                    f"llama-server did not become healthy within "
                    f"{self.config.startup_timeout_s:.1f}s (last status: {last_status}).\n"
                    f"Recent server output:\n{self._format_log_tail()}"
                )

            probe_timeout = min(self._health_request_timeout_s, remaining)
            ready, last_status = self.check_health(timeout_s=probe_timeout)
            if ready:
                return

            remaining_after_probe = deadline - time.monotonic()
            if remaining_after_probe <= 0:
                raise ServerStartupError(
                    f"llama-server did not become healthy within "
                    f"{self.config.startup_timeout_s:.1f}s (last status: {last_status}).\n"
                    f"Recent server output:\n{self._format_log_tail()}"
                )

            time.sleep(min(self._health_poll_interval_s, remaining_after_probe))

    def _join_log_thread(self, timeout_s: float = 2.0) -> None:
        """Join the background log reader thread briefly if active."""
        thread = self._log_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout_s)

    def _request_graceful_stop(self, proc: subprocess.Popen[str]) -> None:
        """Send a graceful termination signal to the server process."""
        if sys.platform == "win32" and self._created_new_group:
            try:
                os.kill(proc.pid, signal.CTRL_BREAK_EVENT)
                return
            except OSError:
                pass
        proc.terminate()

    def stop(self) -> None:
        """Terminate the managed process cleanly and verify exit (idempotent).

        Escalates from graceful signal to ``terminate()`` and finally ``kill()``
        if the process does not exit within configured timeouts. Raises
        :class:`ServerShutdownError` if exit still cannot be confirmed.
        """
        proc = self._process
        if proc is None:
            self._join_log_thread()
            self._log_thread = None
            self._created_new_group = False
            return

        pid = proc.pid
        try:
            if proc.poll() is None:
                self._request_graceful_stop(proc)
                try:
                    proc.wait(timeout=self._shutdown_timeout_s)
                except subprocess.TimeoutExpired:
                    pass

            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=self._kill_timeout_s)
                except subprocess.TimeoutExpired:
                    pass

            if proc.poll() is None:
                proc.kill()
                try:
                    proc.wait(timeout=self._kill_timeout_s)
                except subprocess.TimeoutExpired:
                    pass

            if proc.poll() is None:
                raise ServerShutdownError(
                    f"llama-server process (PID {pid}) is still running after "
                    "graceful stop, terminate(), and kill()."
                )
        finally:
            if proc.poll() is not None:
                self._join_log_thread()
                if proc.stdout is not None:
                    try:
                        proc.stdout.close()
                    except (OSError, ValueError):
                        pass
                self._process = None
                self._log_thread = None
                self._created_new_group = False

    def __enter__(self) -> LlamaServer:
        """Start the server and return this instance."""
        self.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> bool:
        """Stop the server without suppressing exceptions."""
        self.stop()
        return False


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse CLI flags for the Slice 1 standalone smoke test."""
    parser = argparse.ArgumentParser(
        description="Slice 1 smoke test: launch llama-server.exe, verify /health, and stop cleanly."
    )
    parser.add_argument(
        "--server-bin",
        type=Path,
        required=True,
        help="Path to llama-server.exe (never hardcoded in tracked files).",
    )
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Path to a local .gguf model file.",
    )
    parser.add_argument(
        "--ngl",
        type=int,
        default=0,
        help="Number of GPU layers to offload (-ngl). Default: 0.",
    )
    parser.add_argument(
        "--ctx",
        type=int,
        default=2048,
        help="Context size (-c). Default: 2048.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Loopback port on 127.0.0.1. Default: 8080.",
    )
    parser.add_argument(
        "--startup-timeout",
        type=float,
        default=120.0,
        help="Seconds to wait for /health to report ready. Default: 120.",
    )
    parser.add_argument(
        "--hold-seconds",
        type=float,
        default=5.0,
        help="Seconds to keep the server running after becoming healthy. Default: 5.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    """Run a Slice 1 lifecycle smoke test against a local llama-server.exe."""
    args = _parse_args(argv)
    if args.hold_seconds < 0:
        print("--hold-seconds must be >= 0.", file=sys.stderr)
        return 2

    config = RunConfig(
        model_path=args.model,
        model_label=args.model.stem or "model",
        quant_label="manual",
        n_gpu_layers=args.ngl,
        ctx_size=args.ctx,
        host=LOOPBACK_HOST,
        port=args.port,
        prompt_id="slice1-smoke",
        prompt_text="smoke",
        max_tokens=1,
        startup_timeout_s=args.startup_timeout,
    )

    server = LlamaServer(args.server_bin, config)
    try:
        with server:
            print(f"Healthy: {server.base_url} (PID {server.pid})")
            print(f"Holding for {args.hold_seconds:.1f}s (press Ctrl+C to stop early)...")
            time.sleep(args.hold_seconds)
    except KeyboardInterrupt:
        print("Interrupted by user; server stopped cleanly.")
        return 130
    except ServerError as exc:
        print(f"Server error: {exc}", file=sys.stderr)
        return 1

    print("Server exited cleanly (no process remaining).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
