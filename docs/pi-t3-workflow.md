# Pi & T3 Code Workflow (`kgrun` Kaggle Provider)

Opt-in companion workflow for routing Pi subagent turns to a Kaggle `T4 x2` notebook through the local loopback proxy `kgrun`.

> **Pre-Q1 Status (`DOCUMENTED`)**: The `kaggle` provider and global T3 Code / OpenCode rule block are strictly opt-in and non-default (`settings.json`, `opencode.jsonc`, and default provider/model settings are never modified). Pi/T3 default wiring and live automation remain gated behind `Q1 = GO` (kill date Sat `2026-12-26 05:30 IST`).

## Declarative Model Manifest (`kaggle/models.json`)

A single declarative manifest, `kaggle/models.json`, drives **both** sides of the workflow (`DOCUMENTED`):

- **Kaggle runtime (`llama-server`)**: engine and model URLs/SHA-256 checksums, `n_ctx` mapped to `llama-server -c <n_ctx>`, `kv_type` mapped to `-ctk f16 -ctv f16`, `extra_args` (such as `--jinja`), `cuda_visible_devices`, and `split_mode`.
- **Pi provider models**: each manifest model becomes a `providers.kaggle.models[]` entry with `contextWindow` = effective `n_ctx` and `maxTokens` = effective `max_tokens`.

Default `mellum` profile (`DOCUMENTED`): `65536` (`64K`) context window, `16384` max tokens, FP16 (`f16`) KV cache on `1x T4`, `reasoning: true`, `input: ["text"]`, `extra_args: ["--jinja"]`.

| Manifest key | Purpose | Label |
| --- | --- | --- |
| `schema_version` | Manifest schema version (`1`). | `DOCUMENTED` |
| `default_model` | Model ID used when `--model` is omitted (default `mellum`). | `DOCUMENTED` |
| `engine` | Engine archive `url`, `sha256`, and `kaggle_input_path` for local-first attachment lookup. | `DOCUMENTED` |
| `models[]` | Declared models with `id`, `name`, `gguf_url`, `gguf_sha256`, `kaggle_input_path`, `cuda_visible_devices`, `split_mode`, `n_ctx`, `max_tokens`, `kv_type`, `reasoning`, optional `input`, and `extra_args`. | `DOCUMENTED` |
| `split_mode` | Allowlist `none` (single-GPU `1x T4`) or `layer` (multi-GPU `T4 x2`, i.e. `--split-mode layer`). Any other split mode is rejected. | `DOCUMENTED` |
| `kv_type` | Must be `f16`; FP16 KV cache is mandatory on T4 `sm_75`. `q8_0` KV cache is rejected. | `DOCUMENTED` |

- **Model validation (`DOCUMENTED`)**: `install-pi-provider.sh` strictly validates the manifest (unique `id` matching `^[A-Za-z0-9._-]+$`, non-empty `name`, integer `n_ctx >= 512`, integer `1 <= max_tokens <= n_ctx`, `kv_type: "f16"`, allowlisted `split_mode`, boolean `reasoning`, and optional `input` array of non-empty strings defaulting to `["text"]`).
- **Multi-GPU entries (`DOCUMENTED`)**: add models that need two T4s in `kaggle/models.json` with `"split_mode": "layer"` and `"cuda_visible_devices": "0,1"`; FP16 (`f16`) KV cache remains mandatory on T4 `sm_75`.

## `/kaggle/input` Local-First Attachment Layout

Model and engine artifacts resolve in this order (`DOCUMENTED`):

1. **Attached Kaggle Dataset / Model under `/kaggle/input`** — attach the Dataset/Model to the notebook; `kgrun` verifies the attached artifact's SHA-256 against the manifest and passes the path directly to `llama-server -m` without copying multi-GB weights or hitting Hugging Face (`DOCUMENTED`).
2. **`/tmp/kgrun/` per-model session cache** — downloaded or extracted artifacts are reused from the per-model cache within the same Kaggle session (`DOCUMENTED`).
3. **Anonymous Hugging Face fallback** — if neither local source exists, download from the manifest `url`/`gguf_url` and verify the SHA-256 checksum before use (`DOCUMENTED`).

## One-Time Setup

```bash
make install && make install-pi-provider && make install-t3-rule
```

- `make install` builds `kgrun` into `${PREFIX:-$HOME/.local}/bin/kgrun`, ensures mode `0755`, and runs a lightweight binary smoke check.
- `make install-pi-provider` runs `./scripts/install-pi-provider.sh` (zero Python, zero `jq`; uses `node`) to read `kaggle/models.json` (override with `--manifest <path>` or `KGRUN_MANIFEST_FILE`) and merge the opt-in `providers.kaggle` entry into `~/.pi/agent/models.json`, creating a `.bak.<UTC>` backup when updating an existing file. It also reads `${T3_SETTINGS_FILE:-$HOME/.t3/userdata/settings.json}` (read-only, never modified) for any Pi provider `PI_CODING_AGENT_DIR` environment entry and merges the exact same opt-in `providers.kaggle` entry into `{PI_CODING_AGENT_DIR}/models.json` with its own `.bak.<UTC>` backup, preserving existing providers (such as `opendesign`), extensions (such as `colrun-provider.js`), settings, and all other keys.
  - Override target(s) with `--models-file <path>` or `PI_MODELS_FILE` (disables T3 profile auto-registration).
  - Override manifest path with `--manifest <path>` or `KGRUN_MANIFEST_FILE`; per-model overrides use `--model <id>`, `--ctx <n_ctx>`, `--max-tokens <n>`, and `--kv-type f16` (all flags accept both `--flag value` and `--flag=value`).
  - `--ctx <n>` clamps `maxTokens` to `Math.min(model.max_tokens, ctx)` unless `--max-tokens` is given explicitly; unknown model IDs and non-`f16` `--kv-type` values fail cleanly without modifying existing files.
- `make install-t3-rule` runs `./scripts/install-t3-rule.sh` (zero Python; uses `node`) to idempotently insert or update the sentinel-fenced `<!-- kgrun-kaggle-rule:start -->` ... `<!-- kgrun-kaggle-rule:end -->` rule block in `${XDG_CONFIG_HOME:-$HOME/.config}/opencode/AGENTS.md`, creating a `.bak.<UTC>` backup and preserving existing lines and file mode when updating.
  - Override target with `--rule-file <path>` or `KGRUN_T3_RULE_FILE`.

## Zero-Touch 2-Step Workflow

1. **Kaggle `T4 x2` notebook** — start the session and copy the notebook's `VSCode Compatible URL` to the clipboard (no manual bootstrap cell required).
2. **T3 Code** — either paste the URL into chat or say `"Kaggle GPU is up"` (when the URL is on the clipboard):
   - Pasted URL: your agent pipes it via `stdin` to `kgrun up` (`printf '%s\n' '<URL>' | kgrun up`). Never pass Kaggle URLs or tokens in CLI argv, files, logs, or commits.
   - Clipboard flow: your agent runs `kgrun up --from-clipboard` (reads the URL and **immediately clears the clipboard**).
   - `kgrun up` auto-bootstraps Kaggle (`llama-server` on loopback) if needed, starts the detached loopback proxy on `127.0.0.1:18080`, and prints JSON (`DOCUMENTED`):
     ```json
     {"ready":true,"listen":"127.0.0.1:18080",...}
     ```
   - Once ready, your agent calls `orchestrator_capabilities({ refresh: true })`.
   - Inside T3 Code, your agent dispatches the native Pi subagent via `delegate_task` with:
     ```json
     { "providerInstanceId": "pi", "model": "kaggle/mellum", "options": { "thinking": "off" } }
     ```
     (`kaggle/<id>` for models declared in `kaggle/models.json`; default `kaggle/mellum`, `DOCUMENTED`) and sends follow-ups with `t3_thread_send`.
   - Outside T3 Code only (fallback), dispatch the raw CLI:
     ```bash
     pi --provider kaggle --model <id> --no-session -p "<prompt>"
     ```
     (default `id` is `mellum`: `pi --provider kaggle --model mellum --no-session -p "<prompt>"`).

## Plug-and-Play Model & Context Reconfiguration

To switch to a model declared in `kaggle/models.json` or adjust its context window (for example `128K` = `131072` context, `DOCUMENTED`), run these steps in order (`DOCUMENTED`):

1. **Sync Pi provider models** (keeps both `~/.pi/agent/models.json` and T3 `PI_CODING_AGENT_DIR/models.json` in sync with `.bak.<UTC>` backups):
   ```bash
   ./scripts/install-pi-provider.sh --model <id> --ctx <n_ctx>
   ```
   Optional: add `--max-tokens <n>` (validated `<=` effective context window) or `--kv-type f16`.
2. **Reconfigure Kaggle runtime**:
   ```bash
   kgrun up --from-clipboard --model <id> --ctx <n_ctx>
   ```
   (or pipe the URL via `stdin`: `printf '%s\n' '<URL>' | kgrun up --model <id> --ctx <n_ctx>`).
3. **Refresh T3 discovery**:
   ```js
   orchestrator_capabilities({ refresh: true })
   ```
4. **Dispatch** `delegate_task` with `{ providerInstanceId: "pi", model: "kaggle/<id>", options: { thinking: "off" } }` (default `kaggle/mellum`), then follow up with `t3_thread_send`.

- Manifest edits to `kaggle/models.json` apply to both `llama-server` (`-c <n_ctx>`, `-ctk f16 -ctv f16`) and Pi provider models (`contextWindow` / `maxTokens`) on the next sync and reconfigure (`DOCUMENTED`).
- Use `"split_mode": "layer"` entries in `kaggle/models.json` for multi-GPU `T4 x2` models (`DOCUMENTED`); FP16 (`f16`) KV cache is mandatory on T4 `sm_75` (`DOCUMENTED`).

## `kgrun up` Flags & Security Notes

| Flag | Purpose |
| --- | --- |
| `--listen <addr>` | Loopback listen address (default `127.0.0.1:18080`, `DOCUMENTED`). |
| `--from-clipboard` | Read the Kaggle URL from the system clipboard (`xclip`/`xsel`/`wl-paste`) and immediately clear it (`DOCUMENTED`). |
| `--skip-bootstrap` | Skip automatic Kaggle bootstrap when the remote `llama-server` is already running (`DOCUMENTED`). |
| `--bootstrap-timeout <dur>` | Maximum time to wait for remote bootstrap and health check (default `3m`, `DOCUMENTED`). |
| `--model <id>` | Select a model declared in `kaggle/models.json` (default manifest `default_model` `mellum`, `DOCUMENTED`). |
| `--ctx <n_ctx>` | Override the context window (`llama-server -c <n_ctx>`) for the selected model (`DOCUMENTED`). |
| `--kv-type <type>` | KV cache type; only `f16` is accepted on T4 `sm_75` (`DOCUMENTED`). |
| `--reconfigure` | Reconfigure/re-bootstrap the Kaggle runtime even when an existing session/engine is healthy, e.g. after changing model or context (`DOCUMENTED`). |
| `--log <path>` | Log file path for the detached proxy process (`DOCUMENTED`). |
| `--pidfile <path>` | PID file path for the detached proxy process (`DOCUMENTED`). |

- **Clipboard auto-clear (`DOCUMENTED`)**: When `--from-clipboard` is used, `kgrun up` overwrites/clears the clipboard immediately after reading the URL so the secret does not linger.
- **Zero-secrets rule (`DOCUMENTED`)**: Never pass Kaggle URLs or tokens in CLI argv, files, logs, or commits; the URL travels only via `stdin` pipe or the clipboard (which is immediately cleared).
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
