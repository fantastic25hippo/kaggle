# Pi & T3 Code Workflow (`kgrun` Kaggle Provider)

Opt-in companion workflow for routing Pi subagent turns to a Kaggle `T4 x2` notebook through the local loopback proxy `kgrun`.

> **Pre-Q1 Status (`DOCUMENTED`)**: The `kaggle` provider and global T3 Code / OpenCode rule block are strictly opt-in and non-default (`settings.json`, `opencode.jsonc`, and default provider/model settings are never modified). Pi/T3 default wiring and live automation remain gated behind `Q1 = GO` (kill date Sat `2026-12-26 05:30 IST`).

## One-Time Setup

```bash
make install && make install-pi-provider && make install-t3-rule
```

- `make install` builds `kgrun` into `${PREFIX:-$HOME/.local}/bin/kgrun`, ensures mode `0755`, and runs a lightweight binary smoke check.
- `make install-pi-provider` runs `./scripts/install-pi-provider.sh` (zero Python, zero `jq`; uses `node`) to merge the opt-in `providers.kaggle` entry into `~/.pi/agent/models.json`, creating a `.bak.<UTC>` backup when updating an existing file. It also reads `${T3_SETTINGS_FILE:-$HOME/.t3/userdata/settings.json}` (read-only, never modified) for any Pi provider `PI_CODING_AGENT_DIR` environment entry and merges the exact same opt-in `providers.kaggle` entry into `{PI_CODING_AGENT_DIR}/models.json` with its own `.bak.<UTC>` backup, preserving existing providers (such as `opendesign`), extensions (such as `colrun-provider.js`), settings, and all other keys.
  - Override target(s) with `--models-file <path>` or `PI_MODELS_FILE` (disables T3 profile auto-registration).
- `make install-t3-rule` runs `./scripts/install-t3-rule.sh` (zero Python; uses `node`) to idempotently insert or update the sentinel-fenced `<!-- kgrun-kaggle-rule:start -->` ... `<!-- kgrun-kaggle-rule:end -->` rule block in `${XDG_CONFIG_HOME:-$HOME/.config}/opencode/AGENTS.md`, creating a `.bak.<UTC>` backup and preserving existing lines and file mode when updating.
  - Override target with `--rule-file <path>` or `KGRUN_T3_RULE_FILE`.

## Zero-Touch 2-Step Workflow

1. **Kaggle `T4 x2` notebook** — start the session and copy the notebook's `VSCode Compatible URL` to the clipboard (no manual bootstrap cell required).
2. **T3 Code** — either paste the URL into chat or say `"Kaggle GPU is up"` (when the URL is on the clipboard):
   - Pasted URL: your agent pipes it via `stdin` to `kgrun up` (`printf '%s\n' '<URL>' | kgrun up`). Never pass Kaggle URLs or tokens in CLI argv, files, logs, or commits.
   - Clipboard flow: your agent runs `kgrun up --from-clipboard` (reads the URL and **immediately clears the clipboard**).
   - `kgrun up` auto-bootstraps Kaggle (`llama-server` on loopback) if needed, starts the detached loopback proxy on `127.0.0.1:18080`, and prints JSON:
     ```json
     {"ready":true,"listen":"127.0.0.1:18080",...}
     ```
   - Once ready, your agent calls `orchestrator_capabilities({ refresh: true })`.
   - Inside T3 Code, your agent dispatches the native Pi subagent via `delegate_task` with:
     ```json
     { "providerInstanceId": "pi", "model": "kaggle/mellum", "options": { "thinking": "off" } }
     ```
     and sends follow-ups with `t3_thread_send`.
   - Outside T3 Code only (fallback), dispatch the raw CLI:
     ```bash
     pi --provider kaggle --model mellum --no-session -p "<prompt>"
     ```

## `kgrun up` Flags & Security Notes

| Flag | Purpose |
| --- | --- |
| `--listen <addr>` | Loopback listen address (default `127.0.0.1:18080`, `DOCUMENTED`). |
| `--from-clipboard` | Read the Kaggle URL from the system clipboard (`xclip`/`xsel`/`wl-paste`) and immediately clear it (`DOCUMENTED`). |
| `--skip-bootstrap` | Skip automatic Kaggle bootstrap when the remote `llama-server` is already running. |
| `--bootstrap-timeout <dur>` | Maximum time to wait for remote bootstrap and health check (default `3m`, `DOCUMENTED`). |
| `--log <path>` | Log file path for the detached proxy process. |
| `--pidfile <path>` | PID file path for the detached proxy process. |

- **Clipboard auto-clear (`DOCUMENTED`)**: When `--from-clipboard` is used, `kgrun up` overwrites/clears the clipboard immediately after reading the URL so the secret does not linger.
- **Single-line `stdin` on `kgrun serve` (`DOCUMENTED`)**: `kgrun serve` stops reading `stdin` after the first non-empty line, so pressing `Enter` interactively or piping via an open pipe returns immediately without waiting for EOF.
- **T3 cgroup escape with `systemd-run --user --scope` (`DOCUMENTED`)**: When launching `kgrun serve`, `kgrun up` uses `systemd-run --user --scope --unit=kgrun-serve-<pid> --collect -- <kgrun> serve --listen <addr>` if `systemd-run` is on `PATH` and an active user systemd bus is detected, placing the proxy in its own sibling transient `.scope` unit outside T3 per-agent `t3code-opencode-*.scope` units while still receiving the SecretURL only over a private `stdin` pipe (zero URL in argv/env/disk). If `systemd-run` is unavailable or fails to start, or `KGRUN_NO_SYSTEMD=1` is set, it falls back cleanly to a direct `setsid` launch.
- **Manual fallback**: You can still bootstrap manually in a Kaggle notebook cell (`!curl -fsSL https://raw.githubusercontent.com/fantastic25hippo/kaggle/main/kaggle/bootstrap.sh | bash`) and run `kgrun serve` (or `kgrun up --skip-bootstrap`).

## Session Expiry & Keep-Alive Notes

- Idle cutoff: `~40 min` (`MEASURED`).
- `GET /api/kernels` polling does **not** reset the idle timer (`MEASURED`).
- Jupyter WebSocket `execute_request` keep-alive remains unverified (`GAP`).
- If a session expires (`~40 min` idle / HTTP `503` with `kaggle_session_expired`), start a fresh Kaggle `T4 x2` session and copy/paste the new `VSCode Compatible URL`.

## Verified Live E2E Benchmark (`MEASURED`, 2026-12-24 15:57 IST)

| Metric / Check | Value | Label |
| --- | --- | --- |
| Decode throughput | `97.68 tok/s` | `MEASURED` |
| Prompt eval throughput | `433.86 tok/s` | `MEASURED` |
| `reasoning_content` | Valid | `MEASURED` |
| `tool_calls` | Present with `index: 0` | `MEASURED` |
| `finish_reason` | `"tool_calls"` | `MEASURED` |
| `usage` | Present | `MEASURED` |
| Stream terminator | `data: [DONE]` | `MEASURED` |
