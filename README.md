# llm-telemetry-bench

A Windows / PowerShell benchmarking harness for measuring how local `.gguf` models, quantizations, GPU layer offloading (`-ngl`), and context sizes (`-c`) affect LLM inference performance and hardware efficiency via `llama-server.exe` (NVIDIA RTX GPU + AMD CPU).

See [docs/MASTER_SPEC.md](docs/MASTER_SPEC.md) for the full architecture, metric definitions, SQLite schema, and phased build plan.

## What It Measures

- **Throughput:** Prompt evaluation (`prompt_eval_tps`) and token generation (`gen_tps`).
- **Latency:** Time to first token (`ttft_ms`) and total request duration (`total_duration_s`).
- **Memory footprint:** Peak GPU VRAM (`peak_vram_mb`) and system RAM (`peak_ram_mb`).
- **Thermals & throttling:** Peak GPU/CPU temperatures and GPU thermal/power throttle flags.
- **Power & energy efficiency:** Average/peak power draw, total GPU energy (`total_gpu_energy_j`), and `tokens_per_watt`.

All shared runtime data contracts live in [src/contracts.py](src/contracts.py) with explicit unit suffixes (`_ms`, `_s`, `_mb`, `_w`, `_c`, `_pct`, `_j`, `_tps`).

## Project Status

| Slice | Module(s) | Summary | Status |
| --- | --- | --- | --- |
| **Slice 1** | `src/server.py`, `tests/test_server.py` | Launch `llama-server.exe` on `127.0.0.1`, poll `/health` with timeouts, clean `try/finally` shutdown (incl. `KeyboardInterrupt`). | Done (verified) |
| **Slice 2** | `src/runner.py`, `tests/test_runner.py` | Single standardized prompt runner capturing `ttft_ms`, `prompt_eval_tps`, `gen_tps`, and `total_duration_s`. | Done |
| **Slice 3** | `src/collector.py` | Background `pynvml` + `psutil` sampling thread tagged by `SamplePhase`. | Planned |
| **Slice 4** | `src/db.py`, `main.py` | SQLite persistence (`data/bench.db`) and CLI sweep orchestrator. | Planned |
| **Slice 5** | Optional adapter | HWiNFO64 / LibreHardwareMonitor collector for AMD CPU power and temperature. | Planned |

## Repository Layout

```text
llm-telemetry-bench/
├── AGENTS.md               # Project guardrails and workflow rules
├── requirements.txt        # Pinned dependencies (nvidia-ml-py, psutil)
├── docs/
│   └── MASTER_SPEC.md      # Full specification, schema, and slice plan
├── src/
│   ├── contracts.py        # Shared stdlib-only dataclasses, enums, validation
│   ├── server.py           # Slice 1: llama-server.exe lifecycle manager
│   └── runner.py           # Slice 2: Streaming prompt runner (TTFT, tok/s)
├── tests/
│   ├── test_server.py      # Slice 1 unit & loopback mock subprocess tests
│   └── test_runner.py      # Slice 2 unit & loopback mock SSE tests
├── configs/                # Benchmark configs (local.* gitignored)
└── data/                   # Local SQLite database (bench.db gitignored)
```

## Setup (Windows / PowerShell)

Requirements:
- Windows 10/11 with PowerShell
- Python 3.11+
- Local `llama-server.exe` binary and `.gguf` model file(s)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Usage (Slices 1–2)

### Run Unit Tests

```powershell
python -m unittest discover -s tests -v
```

### Run the Server Lifecycle Smoke Test (Slice 1)

Starts `llama-server.exe` bound strictly to `127.0.0.1`, polls `/health`, holds for the specified duration, and exits cleanly with no orphaned process:

```powershell
python -m src.server `
  --server-bin "<path-to>\llama-server.exe" `
  --model "<path-to>\model.gguf" `
  --ngl 0 `
  --ctx 2048 `
  --port 8080 `
  --hold-seconds 5
```

Press `Ctrl+C` at any time to verify clean shutdown on `KeyboardInterrupt`.

### Run the Single-Prompt Smoke Test (Slice 2)

Starts `llama-server.exe`, executes an unrecorded warmup prompt, runs one streaming prompt via `/v1/chat/completions`, prints `InferenceResult` metrics, and shuts down cleanly:

```powershell
python -m src.runner `
  --server-bin "<path-to>\llama-server.exe" `
  --model "<path-to>\model.gguf" `
  --ngl 20 `
  --ctx 2048 `
  --max-tokens 64
```

## Guardrails

- **Loopback only:** `llama-server.exe` binds strictly to `127.0.0.1` — never `0.0.0.0` or a LAN interface.
- **Offline:** No external network calls, telemetry uploads, or auto-downloading of `.gguf` files.
- **No hardcoded local paths:** Supply `llama-server.exe` and `.gguf` paths via CLI flags or gitignored `configs/local.*` files.
- **Clean teardown:** Managed processes are always terminated inside `try/finally` blocks with explicit exit verification.

See [AGENTS.md](AGENTS.md) for the full contributor and workflow rules.
