# llm-telemetry-bench

A lightweight Windows CLI tool for benchmarking local `.gguf` LLMs with `llama-server.exe`. It measures throughput, latency (TTFT), VRAM/RAM usage, temperatures, power draw, and energy efficiency.

## Setup

Requires Windows 10/11, Python 3.11+, a local `llama-server.exe`, and a `.gguf` model file.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Usage

Run tests:

```powershell
python -m unittest discover -s tests -v
```

Test server startup/shutdown (`src/server.py`):

```powershell
python -m src.server --server-bin "<path-to>\llama-server.exe" --model "<path-to>\model.gguf" --ngl 20 --ctx 2048 --hold-seconds 5
```

Run a single timed prompt (`src/runner.py`):

```powershell
python -m src.runner --server-bin "<path-to>\llama-server.exe" --model "<path-to>\model.gguf" --ngl 20 --ctx 2048 --max-tokens 64
```

## Next Steps

- **Done:** Local `llama-server.exe` lifecycle manager (`src/server.py`) and streaming prompt runner (`src/runner.py`).
- **Next:** Background GPU/CPU telemetry sampling with `pynvml` and `psutil` (`src/collector.py`).
- **Planned:** SQLite persistence and multi-config sweep CLI (`src/db.py`, `main.py`).
- **Optional:** AMD CPU power and temperature adapter (HWiNFO64 / LibreHardwareMonitor).

## Notes

- Runs strictly on `127.0.0.1` with no external network calls.
- Local model paths, databases, and machine-specific configs stay local and gitignored.
