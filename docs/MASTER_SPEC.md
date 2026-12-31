# `llm-telemetry-bench` — Master Specification

## 1. Objective

Measure how `.gguf` models, quantizations, GPU layer offloading (`-ngl`), and context sizes (`-c`) impact local LLM inference performance and efficiency on a Windows desktop (NVIDIA RTX GPU + AMD CPU):

- **Throughput:** Prompt evaluation and token generation speed.
- **Latency:** Time to first token (TTFT) and total request duration.
- **Memory footprint:** Peak GPU VRAM and system RAM usage.
- **Thermals & throttling:** Peak GPU/CPU temperatures and GPU thermal/power throttle flags.
- **Power & energy efficiency:** Average/peak power draw, total GPU energy (Joules), and tokens per watt.

All runtime data contracts live in `src/contracts.py`. Do not modify data shapes or SQLite schemas without explicit approval.

---

## 2. MVP Scope vs. Non-Goals

### In Scope (MVP)
- Local `llama-server.exe` lifecycle management bound strictly to `127.0.0.1`.
- OpenAI/llama.cpp-compatible local HTTP prompt runner with streaming/timing capture.
- Background hardware telemetry polling thread using `pynvml` (NVIDIA GPU) + `psutil` (CPU utilization & system RAM).
- Optional Phase 2 collector adapter for HWiNFO64 / LibreHardwareMonitor to capture AMD CPU package power and CPU temperature.
- SQLite persistence (`data/bench.db`) for both run summaries and raw time-series telemetry samples.
- CLI runner executing standardized benchmark configs from `configs/`.

### Explicit Non-Goals (MVP)
- Web dashboard, GUI, or visualization frontend.
- Auto-downloading `.gguf` model files or external network calls.
- Multi-machine, networked, or remote benchmarking.
- Non-Windows OS support (target runtime is Windows 10/11 + PowerShell).

---

## 3. Repository Layout

```text
llm-telemetry-bench/
├── AGENTS.md               # Project guardrails and workflow rules
├── .gitignore              # Excludes data/*.db*, *.gguf, configs/local.*, .venv/, __pycache__/
├── requirements.txt        # Pinned third-party MVP dependencies (nvidia-ml-py, psutil)
├── docs/
│   └── MASTER_SPEC.md      # This architecture and build specification
├── src/
│   ├── contracts.py        # Shared stdlib-only dataclasses, enums, and validation
│   ├── server.py           # Slice 1: llama-server.exe launch, /health poll, clean teardown
│   ├── runner.py           # Slice 2: Single standardized prompt -> TTFT and tok/s
│   ├── collector.py        # Slice 3: Background pynvml + psutil sampling thread
│   └── db.py               # Slice 4: SQLite schema initialization & persistence helpers
├── tests/
│   ├── test_server.py      # Slice 1 unit & loopback mock subprocess tests
│   └── test_runner.py      # Slice 2 unit & loopback mock SSE tests
├── configs/                # Benchmark config files (local machine paths gitignored as local.*)
├── data/
│   └── bench.db            # Local SQLite database (gitignored)
└── main.py                 # Slice 4: CLI entry point & multi-config sweep orchestrator
```

Local paths to `llama-server.exe` and `.gguf` files must be supplied via CLI flags or gitignored `configs/local.*` files — never hardcoded in tracked source.

---

## 4. End-to-End Run Loop (7 Steps)

```mermaid
flowchart TD
    S1["1. Load RunConfig\n(.gguf path, -ngl, -c, prompt, interval)"]
    S2["2. Launch llama-server.exe on 127.0.0.1\n& poll /health (with timeout)"]
    S3["3. Run short warmup prompt\n(stabilize GPU clocks & caches)"]
    S4["4. Record idle baseline telemetry\n(e.g., 5 s window, phase=baseline)"]
    S5["5. Start background telemetry thread\nrun benchmark prompt (phase=inference)\nstop telemetry thread"]
    S6["6. Aggregate RunSummary metrics\n& persist summary + raw samples to SQLite"]
    S7["7. Gracefully stop llama-server.exe\n& verify process exit before next config"]

    S1 --> S2 --> S3 --> S4 --> S5 --> S6 --> S7
```

1. **Load config:** Read `RunConfig` (`.gguf` path, `-ngl`, `-c`, prompt ID/text, `max_tokens`, `temperature`, sampling interval, baseline duration, timeouts) and verify `host == "127.0.0.1"`.
2. **Launch & health-check:** Start `llama-server.exe` bound to `127.0.0.1:<port>` with the configured `-m`, `-ngl`, and `-c` flags. Poll `GET http://127.0.0.1:<port>/health` until ready or until `startup_timeout_s` elapses.
3. **Warmup:** Execute a short warmup prompt (not recorded in metrics) to stabilize GPU clocks, driver caches, and allocations.
4. **Idle baseline window:** Sample telemetry with `phase = SamplePhase.BASELINE` for `baseline_duration_s` (default `5.0 s`) to record baseline GPU power, VRAM, and temperature.
5. **Timed inference + telemetry:** Start the background telemetry thread with `phase = SamplePhase.INFERENCE` at `sample_interval_ms` (default `250 ms`), execute the standardized benchmark prompt via `src/runner.py` with `request_timeout_s`, and stop/join the telemetry thread cleanly.
6. **Aggregate & persist:** Compute summary aggregates (`RunSummary`) and persist both the summary row (`runs`) and all raw samples (`telemetry_samples`) to `data/bench.db`. If a run fails, times out, or is aborted, still record the `RunSummary` with `status`, `error_message`, and `NULL` for unavailable metrics.
7. **Graceful shutdown:** In a `try/finally` block (including on `KeyboardInterrupt`), terminate `llama-server.exe`, wait for clean exit (force-kill only if grace timeout expires), and verify the process has exited before moving to the next config.

---

## 5. Metric Definitions & Units

Every numeric field in `src/contracts.py` and SQLite carries an explicit unit suffix to prevent mismatches.

| Metric / Field | Unit | Definition / Formula | Source / Notes |
| --- | --- | --- | --- |
| `prompt_eval_tps` | tok/s (`_tps`) | Prompt tokens evaluated per second | From `llama-server` timings or prompt token count / eval time |
| `gen_tps` | tok/s (`_tps`) | Completion tokens generated per second | From `llama-server` timings or completion token count / gen time |
| `ttft_ms` | ms (`_ms`) | Time from HTTP request send to first generated token | Measured via monotonic clock during streaming |
| `total_duration_s` | s (`_s`) | End-to-end duration of the benchmark prompt request | Measured via monotonic clock |
| `peak_vram_mb` | MiB/MB (`_mb`) | Max `vram_used_mb` during `inference` phase | `pynvml` memory used (1 MiB = 1024² bytes or MB — keep consistent within `collector.py` and document) |
| `peak_ram_mb` | MiB/MB (`_mb`) | Max `ram_used_mb` during `inference` phase | `psutil.virtual_memory().used` |
| `avg_gpu_power_w` | W (`_w`) | Arithmetic mean of `gpu_power_w` during `inference` | `pynvml` board power draw |
| `peak_gpu_power_w` | W (`_w`) | Max `gpu_power_w` during `inference` | `pynvml` board power draw |
| `avg_cpu_power_w` | W (`_w`) | Mean `cpu_power_w` during `inference` | Optional (`None` until Phase 2 HWiNFO64/LHM hook) |
| `peak_cpu_power_w` | W (`_w`) | Max `cpu_power_w` during `inference` | Optional (`None` until Phase 2 HWiNFO64/LHM hook) |
| `total_gpu_energy_j` | J (`_j`) | `avg_gpu_power_w * total_duration_s` | `None` if `avg_gpu_power_w` or `total_duration_s` unavailable |
| `tokens_per_watt` | tok/s/W | `gen_tps / avg_gpu_power_w` | `None` if `gen_tps` is missing or `avg_gpu_power_w <= 0` |
| `peak_gpu_temp_c` | °C (`_c`) | Max `gpu_temp_c` during `inference` | `pynvml` GPU temperature |
| `peak_cpu_temp_c` | °C (`_c`) | Max `cpu_temp_c` during `inference` | Optional (`None` until Phase 2 HWiNFO64/LHM hook) |
| `gpu_throttled` / `gpu_throttled_any` | bool | True if GPU reports thermal or power throttle flags | `pynvml` clocks event/throttle reasons; `any(...)` across `inference` samples |

Baseline summary fields (`baseline_gpu_power_w`, `baseline_vram_mb`, `baseline_gpu_temp_c`) are arithmetic means across samples captured during `SamplePhase.BASELINE`.

---

## 6. SQLite Schema Overview (`data/bench.db`)

Enable `PRAGMA foreign_keys = ON;` on every database connection. Store UTC timestamps as ISO-8601 strings and booleans as `INTEGER` (`0`/`1`).

### `runs` table
Stores one row per benchmark run (metadata, flattened `RunConfig`, `InferenceResult`, baseline averages, and aggregated metrics):

- **Identity & Status:** `run_id` (TEXT PK), `started_at_utc` (TEXT NOT NULL), `status` (TEXT NOT NULL), `error_message` (TEXT NULL)
- **Config (`RunConfig`):** `model_path` (TEXT), `model_label` (TEXT), `quant_label` (TEXT), `n_gpu_layers` (INTEGER), `ctx_size` (INTEGER), `host` (TEXT), `port` (INTEGER), `prompt_id` (TEXT), `prompt_text` (TEXT), `max_tokens` (INTEGER), `temperature` (REAL), `sample_interval_ms` (INTEGER), `baseline_duration_s` (REAL), `startup_timeout_s` (REAL), `request_timeout_s` (REAL)
- **Inference (`InferenceResult`, nullable on failure):** `prompt_tokens` (INTEGER), `completion_tokens` (INTEGER), `ttft_ms` (REAL), `prompt_eval_tps` (REAL), `gen_tps` (REAL), `total_duration_s` (REAL)
- **Baseline Averages (nullable):** `baseline_gpu_power_w` (REAL), `baseline_vram_mb` (REAL), `baseline_gpu_temp_c` (REAL)
- **Inference Aggregates (nullable except throttle flag):** `peak_vram_mb` (REAL), `peak_ram_mb` (REAL), `avg_gpu_power_w` (REAL), `peak_gpu_power_w` (REAL), `avg_cpu_power_w` (REAL), `peak_cpu_power_w` (REAL), `total_gpu_energy_j` (REAL), `tokens_per_watt` (REAL), `peak_gpu_temp_c` (REAL), `peak_cpu_temp_c` (REAL), `gpu_throttled_any` (INTEGER NOT NULL DEFAULT 0)

### `telemetry_samples` table
Stores one row per hardware sample linked to its parent run:

- `id` (INTEGER PRIMARY KEY AUTOINCREMENT)
- `run_id` (TEXT NOT NULL, FK → `runs(run_id)` ON DELETE CASCADE)
- `timestamp_utc` (TEXT NOT NULL)
- `phase` (TEXT NOT NULL — `'baseline'` or `'inference'`)
- `gpu_util_pct` (REAL NOT NULL)
- `vram_used_mb` (REAL NOT NULL)
- `gpu_power_w` (REAL NOT NULL)
- `gpu_temp_c` (REAL NOT NULL)
- `gpu_throttled` (INTEGER NOT NULL)
- `cpu_util_pct` (REAL NOT NULL)
- `ram_used_mb` (REAL NOT NULL)
- `cpu_power_w` (REAL NULL)
- `cpu_temp_c` (REAL NULL)

Recommended index: `CREATE INDEX IF NOT EXISTS idx_telemetry_run_phase ON telemetry_samples(run_id, phase);`

---

## 7. Phased Vertical Slice Plan

| Slice | Module(s) | Deliverable | Verification Goal | Status |
| --- | --- | --- | --- | --- |
| **Slice 1** | `src/server.py`, `tests/test_server.py` | Launch `llama-server.exe` on `127.0.0.1`, poll `/health` with timeout, clean `try/finally` teardown (incl. `KeyboardInterrupt`). | Server starts, reports healthy, and exits with no orphan process in Task Manager / `nvidia-smi`. | Done (verified) |
| **Slice 2** | `src/runner.py`, `tests/test_runner.py` | Send one standardized prompt to local server and return `InferenceResult` (`ttft_ms`, `prompt_eval_tps`, `gen_tps`, `total_duration_s`). | Reproducible single-prompt run returning valid non-zero metrics within timeout. | Done (unit tests verified) |
| **Slice 3** | `src/collector.py` | Background polling thread sampling `pynvml` + `psutil` into `list[TelemetrySample]`, tagged by `SamplePhase`. | Baseline + inference windows produce monotonic UTC samples and stop cleanly on exit. | Planned |
| **Slice 4** | `src/db.py`, `main.py` | SQLite persistence (`runs`, `telemetry_samples`) and CLI runner sweeping 2–3 configs from `configs/`. | End-to-end sweep writes valid rows & foreign-key-linked samples to `data/bench.db`. | Planned |
| **Slice 5** | Optional plugin | HWiNFO64 / LibreHardwareMonitor collector adapter populating `cpu_power_w` and `cpu_temp_c`. | Optional AMD CPU package power and temperature appear in samples and `RunSummary`. | Planned |
