"""Streaming prompt runner for llm-telemetry-bench (Slice 2).

Sends a single standardized prompt to a local ``llama-server.exe`` bound to
``127.0.0.1`` via ``POST /v1/chat/completions`` (SSE streaming) and returns a
validated :class:`src.contracts.InferenceResult`.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import http.client
import json
from pathlib import Path
import sys
import time
from typing import Any, Optional

from src.contracts import InferenceResult, RunConfig
from src.server import LOOPBACK_HOST, LlamaServer, ServerError

CHAT_COMPLETIONS_PATH = "/v1/chat/completions"


class RunnerError(RuntimeError):
    """Base error raised when prompt execution fails."""


class RunnerTimeoutError(RunnerError):
    """Raised when a prompt request exceeds its configured timeout."""


def _remaining_timeout(deadline: float, total_timeout_s: float) -> float:
    """Return remaining seconds before deadline or raise RunnerTimeoutError."""
    remaining = deadline - time.perf_counter()
    if remaining <= 0:
        raise RunnerTimeoutError(
            f"Prompt request timed out after {total_timeout_s:.1f}s."
        )
    return remaining


def _extract_non_empty_token_text(chunk: dict[str, Any]) -> bool:
    """Return True if an SSE chat-completion chunk carries generated token text.

    Checks both ``delta.content`` and ``delta.reasoning_content`` so thinking
    models (e.g., Qwen reasoning variants) record TTFT on the first emitted token.
    """
    choices = chunk.get("choices")
    if not isinstance(choices, list) or not choices:
        return False
    first = choices[0]
    if not isinstance(first, dict):
        return False
    delta = first.get("delta")
    if not isinstance(delta, dict):
        return False
    for key in ("content", "reasoning_content"):
        value = delta.get(key)
        if isinstance(value, str) and value:
            return True
    return False


def _as_non_negative_int(value: Any) -> Optional[int]:
    """Convert a JSON numeric value to a non-negative int, or return None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    converted = int(value)
    return converted if converted >= 0 else None


def _as_non_negative_float(value: Any) -> Optional[float]:
    """Convert a JSON numeric value to a finite non-negative float, or None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    converted = float(value)
    if not (converted >= 0.0) or converted == float("inf"):
        return None
    return converted


def _build_inference_result(
    *,
    prompt_id: str,
    start_time: float,
    end_time: float,
    first_token_time: Optional[float],
    streamed_chunks: int,
    timings: Optional[dict[str, Any]],
    usage: Optional[dict[str, Any]],
) -> InferenceResult:
    """Compute a validated InferenceResult from SSE timings and clock readings."""
    total_duration_s = max(0.0, end_time - start_time)

    if first_token_time is not None:
        ttft_ms = max(0.0, (first_token_time - start_time) * 1000.0)
    else:
        timings_prompt_ms = (
            _as_non_negative_float(timings.get("prompt_ms")) if timings else None
        )
        ttft_ms = (
            timings_prompt_ms
            if timings_prompt_ms is not None
            else total_duration_s * 1000.0
        )

    prompt_tokens = None
    completion_tokens = None
    prompt_eval_tps = None
    gen_tps = None

    if timings:
        prompt_tokens = _as_non_negative_int(timings.get("prompt_n"))
        completion_tokens = _as_non_negative_int(timings.get("predicted_n"))
        prompt_eval_tps = _as_non_negative_float(timings.get("prompt_per_second"))
        gen_tps = _as_non_negative_float(timings.get("predicted_per_second"))

    if usage:
        if prompt_tokens is None:
            prompt_tokens = _as_non_negative_int(usage.get("prompt_tokens"))
        if completion_tokens is None:
            completion_tokens = _as_non_negative_int(usage.get("completion_tokens"))

    resolved_prompt_tokens = prompt_tokens if prompt_tokens is not None else 0
    resolved_completion_tokens = (
        completion_tokens if completion_tokens is not None else streamed_chunks
    )

    if prompt_eval_tps is None:
        if resolved_prompt_tokens > 0 and ttft_ms > 0.0:
            prompt_eval_tps = resolved_prompt_tokens / (ttft_ms / 1000.0)
        else:
            prompt_eval_tps = 0.0

    if gen_tps is None:
        if resolved_completion_tokens > 0:
            if first_token_time is not None:
                gen_duration_s = max(end_time - first_token_time, 1e-6)
            else:
                gen_duration_s = max(total_duration_s, 1e-6)
            gen_tps = resolved_completion_tokens / gen_duration_s
        else:
            gen_tps = 0.0

    return InferenceResult(
        prompt_id=prompt_id,
        prompt_tokens=resolved_prompt_tokens,
        completion_tokens=resolved_completion_tokens,
        ttft_ms=ttft_ms,
        prompt_eval_tps=prompt_eval_tps,
        gen_tps=gen_tps,
        total_duration_s=total_duration_s,
    )


def run_prompt(config: RunConfig) -> InferenceResult:
    """Execute one streaming benchmark prompt against ``127.0.0.1:<port>``.

    Raises :class:`RunnerTimeoutError` if ``config.request_timeout_s`` is
    exceeded and :class:`RunnerError` on non-200 HTTP responses, malformed SSE
    chunks, or connection failures.
    """
    if config.host != LOOPBACK_HOST:
        raise RunnerError(
            f"Refusing to send prompt to non-loopback host: {config.host!r}"
        )

    payload = json.dumps(
        {
            "messages": [{"role": "user", "content": config.prompt_text}],
            "max_tokens": config.max_tokens,
            "temperature": config.temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ).encode("utf-8")

    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "Content-Length": str(len(payload)),
    }

    timeout_s = float(config.request_timeout_s)
    start_time = time.perf_counter()
    deadline = start_time + timeout_s

    first_token_time: Optional[float] = None
    streamed_chunks = 0
    timings: Optional[dict[str, Any]] = None
    usage: Optional[dict[str, Any]] = None

    conn: Optional[http.client.HTTPConnection] = None
    try:
        conn = http.client.HTTPConnection(
            config.host,
            config.port,
            timeout=_remaining_timeout(deadline, timeout_s),
        )
        conn.request("POST", CHAT_COMPLETIONS_PATH, body=payload, headers=headers)
        response = conn.getresponse()

        if response.status != 200:
            body_text = response.read(4096).decode("utf-8", errors="replace").strip()
            detail = f": {body_text}" if body_text else ""
            raise RunnerError(
                f"llama-server returned HTTP {response.status} for {CHAT_COMPLETIONS_PATH}{detail}"
            )

        while True:
            remaining = _remaining_timeout(deadline, timeout_s)
            if conn.sock is not None:
                conn.sock.settimeout(remaining)

            raw_line = response.readline()
            if not raw_line:
                break

            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue

            data_str = line[5:].lstrip()
            if data_str == "[DONE]":
                break

            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError as exc:
                raise RunnerError(
                    f"Malformed JSON in SSE chunk: {data_str[:200]!r}"
                ) from exc

            if not isinstance(chunk, dict):
                raise RunnerError(f"Expected JSON object in SSE chunk, got {type(chunk).__name__}.")

            if "error" in chunk:
                raise RunnerError(f"llama-server emitted stream error: {chunk['error']!r}")

            if _extract_non_empty_token_text(chunk):
                if first_token_time is None:
                    first_token_time = time.perf_counter()
                streamed_chunks += 1

            chunk_timings = chunk.get("timings")
            if isinstance(chunk_timings, dict):
                timings = chunk_timings

            chunk_usage = chunk.get("usage")
            if isinstance(chunk_usage, dict):
                usage = chunk_usage
    except TimeoutError as exc:
        raise RunnerTimeoutError(
            f"Prompt request timed out after {timeout_s:.1f}s."
        ) from exc
    except (OSError, http.client.HTTPException) as exc:
        raise RunnerError(
            f"HTTP failure during prompt request to {config.host}:{config.port}: {exc}"
        ) from exc
    finally:
        if conn is not None:
            conn.close()

    end_time = time.perf_counter()
    return _build_inference_result(
        prompt_id=config.prompt_id,
        start_time=start_time,
        end_time=end_time,
        first_token_time=first_token_time,
        streamed_chunks=streamed_chunks,
        timings=timings,
        usage=usage,
    )


def run_warmup(
    config: RunConfig,
    *,
    prompt_text: str = "Reply with OK.",
    max_tokens: int = 8,
    timeout_s: Optional[float] = None,
) -> None:
    """Run a short, unrecorded warmup prompt to stabilize GPU clocks and caches."""
    warmup_config = replace(
        config,
        prompt_id=f"{config.prompt_id}-warmup",
        prompt_text=prompt_text,
        max_tokens=max_tokens,
        temperature=0.0,
        request_timeout_s=config.request_timeout_s if timeout_s is None else timeout_s,
    )
    run_prompt(warmup_config)


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse CLI flags for the Slice 2 standalone prompt-runner smoke test."""
    parser = argparse.ArgumentParser(
        description="Slice 2 smoke test: launch llama-server.exe, run one prompt, print metrics."
    )
    parser.add_argument("--server-bin", type=Path, required=True, help="Path to llama-server.exe.")
    parser.add_argument("--model", type=Path, required=True, help="Path to a local .gguf model.")
    parser.add_argument("--ngl", type=int, default=0, help="GPU layers to offload (-ngl). Default: 0.")
    parser.add_argument("--ctx", type=int, default=2048, help="Context size (-c). Default: 2048.")
    parser.add_argument("--port", type=int, default=8080, help="Loopback port. Default: 8080.")
    parser.add_argument("--prompt-id", type=str, default="slice2-smoke", help="Prompt identifier.")
    parser.add_argument(
        "--prompt",
        type=str,
        default="Explain briefly why memory bandwidth matters for LLM token generation.",
        help="Prompt text to send.",
    )
    parser.add_argument("--max-tokens", type=int, default=64, help="Max completion tokens. Default: 64.")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature. Default: 0.0.")
    parser.add_argument(
        "--startup-timeout",
        type=float,
        default=120.0,
        help="Server startup timeout in seconds. Default: 120.",
    )
    parser.add_argument(
        "--request-timeout",
        type=float,
        default=300.0,
        help="Prompt request timeout in seconds. Default: 300.",
    )
    parser.add_argument(
        "--skip-warmup",
        action="store_true",
        help="Skip the unrecorded warmup prompt before measurement.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    """Run a single standardized prompt against a managed local llama-server.exe."""
    args = _parse_args(argv)
    config = RunConfig(
        model_path=args.model,
        model_label=args.model.stem or "model",
        quant_label="manual",
        n_gpu_layers=args.ngl,
        ctx_size=args.ctx,
        host=LOOPBACK_HOST,
        port=args.port,
        prompt_id=args.prompt_id,
        prompt_text=args.prompt,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        startup_timeout_s=args.startup_timeout,
        request_timeout_s=args.request_timeout,
    )

    try:
        with LlamaServer(args.server_bin, config) as server:
            print(f"Healthy: {server.base_url} (PID {server.pid})")
            if not args.skip_warmup:
                print("Running warmup prompt...")
                run_warmup(config)
            print(f"Running prompt '{config.prompt_id}' (max_tokens={config.max_tokens})...")
            result = run_prompt(config)
    except KeyboardInterrupt:
        print("Interrupted by user; server stopped cleanly.")
        return 130
    except (ServerError, RunnerError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(
        f"Result ({result.prompt_id}):\n"
        f"  prompt_tokens:     {result.prompt_tokens}\n"
        f"  completion_tokens: {result.completion_tokens}\n"
        f"  ttft_ms:           {result.ttft_ms:.2f}\n"
        f"  prompt_eval_tps:   {result.prompt_eval_tps:.2f}\n"
        f"  gen_tps:           {result.gen_tps:.2f}\n"
        f"  total_duration_s:  {result.total_duration_s:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
