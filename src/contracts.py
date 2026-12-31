"""Shared stdlib-only data contracts for llm-telemetry-bench.

All numeric fields include explicit unit suffixes (`_ms`, `_s`, `_mb`, `_w`,
`_c`, `_pct`, `_j`, `_tps`) so modules cannot mismatch units. Do not modify
these schemas without explicit approval (see AGENTS.md).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Optional


class SamplePhase(str, Enum):
    """Lifecycle phase during which a telemetry sample was captured."""

    BASELINE = "baseline"
    INFERENCE = "inference"


class RunStatus(str, Enum):
    """Terminal status of a benchmark run."""

    SUCCESS = "success"
    FAILED = "failed"
    TIMEOUT = "timeout"
    ABORTED = "aborted"


def _require_non_empty_str(name: str, value: str) -> None:
    """Validate that a string field is non-empty after stripping whitespace."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")


def _require_int_at_least(name: str, value: int, minimum: int) -> None:
    """Validate that a field is an integer (excluding bool) >= minimum."""
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an int >= {minimum}, got {value!r}.")


def _require_positive_number(name: str, value: float) -> None:
    """Validate that a numeric field is finite and strictly greater than zero."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not (value > 0)
        or value == float("inf")
    ):
        raise ValueError(f"{name} must be a finite number > 0, got {value!r}.")


def _require_non_negative_number(name: str, value: float) -> None:
    """Validate that a numeric field is finite and greater than or equal to zero."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not (value >= 0)
        or value == float("inf")
    ):
        raise ValueError(f"{name} must be a finite number >= 0, got {value!r}.")


def _require_utc_datetime(name: str, value: datetime) -> None:
    """Validate that a datetime field is timezone-aware and set to UTC."""
    if not isinstance(value, datetime):
        raise ValueError(f"{name} must be a datetime instance, got {value!r}.")
    if value.tzinfo is None or value.utcoffset() != timedelta(0):
        raise ValueError(f"{name} must be a timezone-aware UTC datetime, got {value!r}.")


@dataclass(frozen=True, kw_only=True)
class RunConfig:
    """Configuration for a single benchmark run against llama-server.exe."""

    model_path: Path
    model_label: str
    quant_label: str
    n_gpu_layers: int
    ctx_size: int
    host: str = "127.0.0.1"
    port: int = 8080
    prompt_id: str
    prompt_text: str
    max_tokens: int
    temperature: float = 0.0
    sample_interval_ms: int = 250
    baseline_duration_s: float = 5.0
    startup_timeout_s: float = 120.0
    request_timeout_s: float = 300.0

    def __post_init__(self) -> None:
        """Enforce loopback-only binding, non-empty strings, and numeric bounds."""
        if not isinstance(self.model_path, Path) or not str(self.model_path).strip():
            raise ValueError("model_path must be a non-empty pathlib.Path.")
        _require_non_empty_str("model_label", self.model_label)
        _require_non_empty_str("quant_label", self.quant_label)
        _require_non_empty_str("prompt_id", self.prompt_id)
        _require_non_empty_str("prompt_text", self.prompt_text)

        if self.host != "127.0.0.1":
            raise ValueError(
                f"host must be strictly '127.0.0.1' for local-only binding, got {self.host!r}."
            )

        _require_int_at_least("port", self.port, 1)
        if self.port > 65535:
            raise ValueError(f"port must be <= 65535, got {self.port!r}.")

        _require_int_at_least("n_gpu_layers", self.n_gpu_layers, 0)
        _require_int_at_least("ctx_size", self.ctx_size, 1)
        _require_int_at_least("max_tokens", self.max_tokens, 1)
        _require_int_at_least("sample_interval_ms", self.sample_interval_ms, 1)

        _require_non_negative_number("temperature", self.temperature)
        _require_positive_number("baseline_duration_s", self.baseline_duration_s)
        _require_positive_number("startup_timeout_s", self.startup_timeout_s)
        _require_positive_number("request_timeout_s", self.request_timeout_s)


@dataclass(frozen=True, kw_only=True)
class TelemetrySample:
    """Single point-in-time hardware telemetry reading."""

    timestamp_utc: datetime
    phase: SamplePhase
    gpu_util_pct: float
    vram_used_mb: float
    gpu_power_w: float
    gpu_temp_c: float
    gpu_throttled: bool
    cpu_util_pct: float
    ram_used_mb: float
    cpu_power_w: Optional[float] = None
    cpu_temp_c: Optional[float] = None

    def __post_init__(self) -> None:
        """Validate UTC timestamp and sample phase enum."""
        _require_utc_datetime("timestamp_utc", self.timestamp_utc)
        if not isinstance(self.phase, SamplePhase):
            raise ValueError(f"phase must be a SamplePhase, got {self.phase!r}.")


@dataclass(frozen=True, kw_only=True)
class InferenceResult:
    """Timing and throughput metrics returned by a single prompt execution."""

    prompt_id: str
    prompt_tokens: int
    completion_tokens: int
    ttft_ms: float
    prompt_eval_tps: float
    gen_tps: float
    total_duration_s: float

    def __post_init__(self) -> None:
        """Validate prompt identifier and non-negative token/timing metrics."""
        _require_non_empty_str("prompt_id", self.prompt_id)
        _require_int_at_least("prompt_tokens", self.prompt_tokens, 0)
        _require_int_at_least("completion_tokens", self.completion_tokens, 0)
        _require_non_negative_number("ttft_ms", self.ttft_ms)
        _require_non_negative_number("prompt_eval_tps", self.prompt_eval_tps)
        _require_non_negative_number("gen_tps", self.gen_tps)
        _require_non_negative_number("total_duration_s", self.total_duration_s)


@dataclass(frozen=True, kw_only=True)
class RunSummary:
    """Aggregated result and metadata for one completed or failed benchmark run."""

    run_id: str
    started_at_utc: datetime
    config: RunConfig
    status: RunStatus
    inference: Optional[InferenceResult] = None
    baseline_gpu_power_w: Optional[float] = None
    baseline_vram_mb: Optional[float] = None
    baseline_gpu_temp_c: Optional[float] = None
    peak_vram_mb: Optional[float] = None
    peak_ram_mb: Optional[float] = None
    avg_gpu_power_w: Optional[float] = None
    peak_gpu_power_w: Optional[float] = None
    avg_cpu_power_w: Optional[float] = None
    peak_cpu_power_w: Optional[float] = None
    total_gpu_energy_j: Optional[float] = None
    tokens_per_watt: Optional[float] = None
    peak_gpu_temp_c: Optional[float] = None
    peak_cpu_temp_c: Optional[float] = None
    gpu_throttled_any: bool = False
    error_message: Optional[str] = None

    def __post_init__(self) -> None:
        """Validate run identifier, UTC timestamp, config, and status enum."""
        _require_non_empty_str("run_id", self.run_id)
        _require_utc_datetime("started_at_utc", self.started_at_utc)
        if not isinstance(self.config, RunConfig):
            raise ValueError(f"config must be a RunConfig, got {self.config!r}.")
        if not isinstance(self.status, RunStatus):
            raise ValueError(f"status must be a RunStatus, got {self.status!r}.")
