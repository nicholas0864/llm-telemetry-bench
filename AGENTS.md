# AGENTS.md — Guardrails & Workflow Rules

Project: `llm-telemetry-bench` (Windows / PowerShell, Python 3.11+).

## 1. Source of Truth
- Always read `docs/MASTER_SPEC.md` and `src/contracts.py` before proposing or making changes.
- **Never** alter data shapes in `src/contracts.py` or SQLite table schemas without explicit user approval.
- Keep field names, unit suffixes (`_ms`, `_s`, `_mb`, `_w`, `_c`, `_pct`, `_j`, `_tps`), and SQLite column names aligned 1:1.

## 2. Vertical Slices Only
- Implement **one vertical slice at a time** (see Slice 1–5 in `docs/MASTER_SPEC.md`).
- Before writing code for any slice, output a short plan listing:
  1. Exact files to create or edit.
  2. How the slice will be verified.
- Stop after each slice and wait for review before starting the next slice.

## 3. Permissions & Safety Guardrails
- **Ask first** before:
  - Installing new third-party dependencies (`pip install`, etc.).
  - Deleting or overwriting existing files outside the approved slice.
  - Running git history or branch operations (`commit`, `rebase`, `reset`, `checkout`, `push`).
- Bind `llama-server.exe` strictly to `127.0.0.1` — **never** `0.0.0.0` or a LAN interface.
- Never make external network calls (no telemetry uploads, no auto-downloading `.gguf` files, no update checks).
- Never hardcode machine-specific absolute paths (e.g., `C:\Users\...`) in tracked files. Read local paths (including `llama-server.exe` and `.gguf` model files) from gitignored configs (`configs/local.*`) or CLI flags.

## 4. Windows Reliability Rules
- Use `pathlib.Path` for all filesystem paths; avoid hardcoded `/` or `\` string concatenation.
- Use Windows-safe `subprocess` handling and provide PowerShell-friendly commands.
- Always enforce explicit timeouts on HTTP requests and `llama-server.exe` `/health` polling.
- Always terminate `llama-server.exe` cleanly inside `try/finally` blocks (including on `KeyboardInterrupt`) and verify process exit so orphaned processes never remain resident in VRAM.

## 5. Code Style & Verification
- Use Python 3.11+ type hints and clear docstrings on all public functions, methods, and classes.
- Keep code modular, readable, and easy to learn from — avoid unnecessary abstractions, metaprogramming, or premature frameworks.
- After completing each slice:
  1. Summarize what changed.
  2. Provide the exact PowerShell command(s) to test/verify it.
