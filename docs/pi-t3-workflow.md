# Pi & T3 Code Workflow (`kgrun` Kaggle Provider)

Opt-in companion workflow for routing Pi subagent turns to a Kaggle `T4 x2` notebook through the local loopback proxy `kgrun` on `127.0.0.1:18080`.

---

## 1. Pre-Q1 Opt-In Status

> **Pre-Q1 Status (`DOCUMENTED`)**: The `kaggle` provider and global T3 Code / OpenCode rule block are strictly opt-in and non-default (`settings.json`, `opencode.jsonc`, and default provider/model settings are never modified). Pi/T3 default wiring and live automation remain gated behind `Q1 = GO` (kill date Sat `2026-12-26 05:30 IST`).

- Default providers, models, Pi profile extensions (`colrun-provider.js`), and `opendesign` remain untouched (`DOCUMENTED`).
- The global rule block is installed only inside the sentinel markers `<!-- kgrun-kaggle-rule:start -->` ... `<!-- kgrun-kaggle-rule:end -->` in `${XDG_CONFIG_HOME:-$HOME/.config}/opencode/AGENTS.md` (`DOCUMENTED`).

---

## 2. One-Time Laptop Setup

```bash
make install && make install-pi-provider && make install-t3-rule
```

- `make install` builds `kgrun` into `${PREFIX:-$HOME/.local}/bin/kgrun`, ensures mode `0755`, and runs a lightweight binary smoke check.
- `make install-pi-provider` runs `./scripts/install-pi-provider.sh` (zero Python, zero `jq`; uses `node`) to read `kaggle/models.json` (override with `--manifest <path>` or `KGRUN_MANIFEST_FILE`) and merge the opt-in `providers.kaggle` entry into `~/.pi/agent/models.json`, creating a `.bak.<UTC>` backup when updating an existing file. It registers both manifest models in order—`kaggle/mellum` (`64K` / `65536` context window) and `kaggle/qwen3.6-35b-a3b` (`128K` / `131072` context window)—without changing any default provider/model (`DOCUMENTED`). It also reads `${T3_SETTINGS_FILE:-$HOME/.t3/userdata/settings.json}` (read-only, never modified) for any Pi provider `PI_CODING_AGENT_DIR` environment entry and merges the exact same opt-in `providers.kaggle` entry into `{PI_CODING_AGENT_DIR}/models.json` with its own `.bak.<UTC>` backup, preserving existing providers (such as `opendesign`), extensions (such as `colrun-provider.js`), settings, and all other keys.
  - Override target(s) with `--models-file <path>` or `PI_MODELS_FILE` (disables T3 profile auto-registration).
  - Override manifest path with `--manifest <path>` or `KGRUN_MANIFEST_FILE`; per-model overrides use `--model <id>`, `--ctx <n_ctx>`, `--max-tokens <n>`, and `--kv-type f16` (all flags accept both `--flag value` and `--flag=value`).
  - `--ctx <n>` clamps `maxTokens` to `Math.min(model.max_tokens, ctx)` unless `--max-tokens` is given explicitly; unknown model IDs and non-`f16` `--kv-type` values fail cleanly without modifying existing files.
- `make install-t3-rule` runs `./scripts/install-t3-rule.sh` (zero Python; uses `node`) to idempotently insert or update the sentinel-fenced `<!-- kgrun-kaggle-rule:start -->` ... `<!-- kgrun-kaggle-rule:end -->` rule block in `${XDG_CONFIG_HOME:-$HOME/.config}/opencode/AGENTS.md`, creating a `.bak.<UTC>` backup and preserving existing lines and file mode when updating.
  - Override target with `--rule-file <path>` or `KGRUN_T3_RULE_FILE`.

### Declarative Model Manifest (`kaggle/models.json`)

A single declarative manifest, `kaggle/models.json`, drives **both** sides of the workflow (`DOCUMENTED`):

- **Kaggle runtime (`llama-server`)**: engine and model URLs/SHA-256 checksums, `n_ctx` mapped to `llama-server -c <n_ctx>`, `kv_type` mapped to `-ctk f16 -ctv f16`, `extra_args` (such as `--jinja`), `cuda_visible_devices`, and `split_mode`.
- **Pi provider models**: each manifest model becomes a `providers.kaggle.models[]` entry with `contextWindow` = effective `n_ctx` and `maxTokens` = effective `max_tokens`.

Default `mellum` profile (`DOCUMENTED`): `65536` (`64K`) context window, `16384` max tokens, FP16 (`f16`) KV cache on `1x T4`, `reasoning: true`, `input: ["text"]`, `extra_args: ["--jinja"]`. The manifest `default_model` remains `mellum` (`DOCUMENTED`).

| Pi model id | Manifest id | Context | Max tokens | KV | Split / GPUs | Status |
| --- | --- | --- | --- | --- | --- | --- |
| `kaggle/mellum` (default) | `mellum` | `64K` (`65536`) | `16384` | `f16` | `none` / `1x T4` (`0`) | `MEASURED` live |
| `kaggle/qwen3.6-35b-a3b` | `qwen3.6-35b-a3b` | `128K` (`131072`) | `16384` | `f16` | `layer` / `2x T4` (`0,1`) | Manifest `DOCUMENTED`; staging + dual-T4 live `MEASURED` (`2026-12-24`) |

Optional `qwen3.6-35b-a3b` profile (`DOCUMENTED` manifest): `131072` (`128K`) context window, `16384` max tokens, FP16 (`f16`) KV cache, `reasoning: true`, `input: ["text"]`, `extra_args: ["--jinja", "-np", "1"]`, `split_mode: "layer"`, and `cuda_visible_devices: "0,1"`. It requires **dual T4 (`T4 x2`) with `--split-mode layer` and FP16 KV cache**; `default_model` remains `mellum`. Live `T4 x2` VRAM (`MEASURED`, `2026-12-24`): GPU 0 `12,645 MiB` + GPU 1 `12,097 MiB` = `24,742 / 30,720 MiB` (`24.16 GiB`, `5.84 GiB` headroom); model load `9.2 s` (`model_source=kaggle_input`).

| Manifest key | Purpose | Label |
| --- | --- | --- |
| `schema_version` | Manifest schema version (`1`). | `DOCUMENTED` |
| `default_model` | Model ID used when `--model` is omitted (default `mellum`). | `DOCUMENTED` |
| `engine` | Engine archive `url`, `sha256`, `kaggle_input_path` for local-first attachment lookup, and optional `kaggle_dataset` (`<owner>/<slug>`) for auto-mount fallback. | `DOCUMENTED` |
| `models[]` | Declared models with `id`, `name`, `gguf_url`, `gguf_sha256`, `kaggle_input_path`, optional `kaggle_dataset` (`<owner>/<slug>`), `cuda_visible_devices`, `split_mode`, `n_ctx`, `max_tokens`, `kv_type`, `reasoning`, optional `input`, and `extra_args`. | `DOCUMENTED` |
| `split_mode` | Allowlist `none` (single-GPU `1x T4`) or `layer` (multi-GPU `T4 x2`, i.e. `--split-mode layer`). Any other split mode is rejected. | `DOCUMENTED` |
| `kv_type` | Must be `f16`; FP16 KV cache is mandatory on T4 `sm_75`. `q8_0` KV cache is rejected. | `DOCUMENTED` |

- **Model validation (`DOCUMENTED`)**: `install-pi-provider.sh` strictly validates the manifest (unique `id` matching `^[A-Za-z0-9._-]+$`, non-empty `name`, integer `n_ctx >= 512`, integer `1 <= max_tokens <= n_ctx`, `kv_type: "f16"`, allowlisted `split_mode`, boolean `reasoning`, and optional `input` array of non-empty strings defaulting to `["text"]`).
- **Multi-GPU entries (`DOCUMENTED`)**: add models that need two T4s in `kaggle/models.json` with `"split_mode": "layer"` and `"cuda_visible_devices": "0,1"`; FP16 (`f16`) KV cache remains mandatory on T4 `sm_75`.

---

## 3. Daily End-to-End Startup

1. **Kaggle `T4 x2` notebook** — start the session and copy the notebook's `VSCode Compatible URL` to the clipboard (no manual bootstrap cell required).
2. **Local `kgrun up`** — paste the URL into chat or say `"Kaggle GPU is up"` (when the URL is on the clipboard):
   - Pasted URL (piped via `stdin`, never CLI argv):
     ```bash
     printf '%s\n' '<URL>' | kgrun up
     ```
   - Clipboard flow (reads the URL and **immediately clears** the clipboard):
     ```bash
     kgrun up --from-clipboard
     ```
   - Save-URL flow (`DOCUMENTED`): save a valid Kaggle URL from env, piped `stdin`, or clipboard into RAM-only `$XDG_RUNTIME_DIR/kgrun.url` (`0600` perms; clears the clipboard if read from clipboard; never writes to `/tmp` or `$HOME`; override path with `KGRUN_URL_FILE`):
     ```bash
     kgrun save-url
     ```
     Then `kgrun up --from-clipboard` (if the clipboard holds non-URL text such as a copied prompt, it is left untouched and falls back cleanly to `$XDG_RUNTIME_DIR/kgrun.url`) and non-clipboard `kgrun up` (when env/`stdin` are empty) automatically fall back to `$XDG_RUNTIME_DIR/kgrun.url` (`DOCUMENTED`).
   - Select the dual-T4 Qwen manifest entry explicitly (omit `--model` for the default `mellum`):
     ```bash
     kgrun up --from-clipboard --model qwen3.6-35b-a3b
     ```
   - `kgrun up` auto-bootstraps Kaggle (`llama-server` on loopback) if needed, starts the detached loopback proxy on `127.0.0.1:18080`, and prints JSON (`DOCUMENTED`):
     ```json
     {"ready":true,"listen":"127.0.0.1:18080",...}
     ```
3. **Refresh T3 discovery** — once ready, call:
   ```js
   orchestrator_capabilities({ refresh: true })
   ```
4. **Verify health and logs**:
   ```bash
   curl -fsS http://127.0.0.1:18080/health
   tail -n 20 /tmp/kgrun.log
   ```
   `/health` should return `200` with `n_ctx`, `kv_type`, and model metadata (`MEASURED`); `/tmp/kgrun.log` should end with `up_ready` and `serve_listen` entries in UTC RFC3339 (`DOCUMENTED`).
5. **Dispatch the native Pi subagent** inside T3 Code via `delegate_task`:
   ```json
   {
     "providerInstanceId": "pi",
     "model": "kaggle/mellum",
     "options": { "thinking": "off" },
     "target": { "projectId": "<matching projectId>" },
     "isolation": "shared",
     "task": "Working directory (cwd): <TARGET_DIR>\n\n<prompt>"
   }
   ```
   (`kaggle/<id>` for models declared in `kaggle/models.json`; default `kaggle/mellum`, `DOCUMENTED`; see §4 for the explicit `cwd` contract.) Follow up with `t3_thread_send`.

---

## 4. Explicit `cwd` for Kaggle-Backed Pi Subagents

**Why this matters (`DOCUMENTED`)**: T3 `delegate_task` takes `target.projectId` and has **no** `cwd` parameter, while the `pi` CLI has **no** `--cwd` flag. Omitting `target.projectId` from a `"No project"` thread lands Pi in `/home/sahil/.t3/scratch` (a temp/scratch directory), not the repo the user intended.

When the user says *"start this Kaggle Pi subagent inside `TARGET_DIR`"* (or targets a specific repo/directory), **ALWAYS**:

1. **Resolve `TARGET_DIR`** to an absolute path — default to the active repo root, never `/home/sahil/.t3/scratch` or a temp dir.
2. **Call `t3_project_list`** and pass the matching `target.projectId` in `delegate_task` (with `"isolation": "shared"` unless an isolated worktree was requested):
   ```json
   {
     "providerInstanceId": "pi",
     "model": "kaggle/mellum",
     "options": { "thinking": "off" },
     "target": { "projectId": "<projectId matching TARGET_DIR>" },
     "isolation": "shared",
     "task": "Working directory (cwd): <TARGET_DIR>\n\nVerify `pwd` / `cd <TARGET_DIR>` before reading, editing, or running commands.\n\n<prompt>"
   }
   ```
3. **Include an explicit first line in `delegate_task.task`**: `Working directory (cwd): <TARGET_DIR>` instructing the Pi subagent to verify `pwd` / `cd <TARGET_DIR>` before reading, editing, or running commands.

**Outside T3 Code only (raw `pi` CLI fallback)** — ALWAYS `cd` into the target directory explicitly, because `pi` has no `--cwd` flag:

```bash
(cd "$TARGET_DIR" && OPTMEM_RO=1 OPTMEM_SUBAGENT=1 pi --provider kaggle --model <id> --thinking off --no-session -p "<prompt>")
```

(Default `id` is `mellum`: `pi --provider kaggle --model mellum --no-session -p "<prompt>"`; for the dual-T4 manifest entry use `--model qwen3.6-35b-a3b`.)

---

## 5. Read-Only OptMem in Pi Subagents

Pi subagents MUST remain strictly **read-only** on OptMem (`AGENTS.md` Rule 6): only the main/orchestrator session owns `optmem note`, `optmem nap`, and `optmem sync` (`DOCUMENTED`).

When `TARGET_DIR` (or an ancestor) contains `.optmem`:

- Instruct the Pi subagent via `delegate_task.task` to wake read-only with:
  ```bash
  OPTMEM_RO=1 OPTMEM_SUBAGENT=1 optmem --read-only --cwd "$TARGET_DIR" wake
  ```
- Optional read-only queries (same env and `--read-only` guard every time):
  ```bash
  OPTMEM_RO=1 OPTMEM_SUBAGENT=1 optmem --read-only --cwd "$TARGET_DIR" status
  OPTMEM_RO=1 OPTMEM_SUBAGENT=1 optmem --read-only --cwd "$TARGET_DIR" recall '<regex>'
  OPTMEM_RO=1 OPTMEM_SUBAGENT=1 optmem --read-only --cwd "$TARGET_DIR" zoom <lo-hi>
  ```
- Or read the `WAKE.md` file path reported by `status` directly.
- **Never** run `optmem note`, `optmem nap`, `optmem sync`, or `optmem forget` as a Pi subagent, and never pass `--help` after a subcommand.
- Report durable facts back to the parent orchestrator in the reply; the parent decides whether to write notes, nap, or sync.

Example `delegate_task.task` prefix:

```text
Working directory (cwd): <TARGET_DIR>
OptMem is read-only: run `OPTMEM_RO=1 OPTMEM_SUBAGENT=1 optmem --read-only --cwd <TARGET_DIR> wake` first. You may run `status`, `recall <regex>`, or `zoom <lo-hi>` read-only or read the reported WAKE.md file. NEVER run optmem note, optmem nap, optmem sync, or optmem forget. Report durable facts back to the parent in your reply.
```

Existing Pi profile extensions (`colrun-provider.js`), `opendesign`, and all defaults remain untouched (`DOCUMENTED`).

---

## 6. Model Swap & Context Reconfigure (`64K` default / `128K` FP16 KV)

To switch to a model declared in `kaggle/models.json` or adjust its context window (default `64K` = `65536`; example `128K` = `131072`, `DOCUMENTED`), run these 3 steps in exact order (`DOCUMENTED`):

1. **Sync Pi provider models** (keeps both `~/.pi/agent/models.json` and T3 `PI_CODING_AGENT_DIR/models.json` in sync with `.bak.<UTC>` backups; without overrides this registers `kaggle/mellum` (`64K`) and `kaggle/qwen3.6-35b-a3b` (`128K`) while defaults remain untouched):
   ```bash
   ./scripts/install-pi-provider.sh --model <id> --ctx <n_ctx>
   ```
   Optional: add `--max-tokens <n>` (validated `<=` effective context window) or `--kv-type f16`.
2. **Reconfigure Kaggle runtime** — default `mellum` (`64K`) or dual-T4 Qwen (`128K`):
   ```bash
   kgrun up --from-clipboard --model qwen3.6-35b-a3b --ctx 131072
   ```
   (or pipe the URL via `stdin`: `printf '%s\n' '<URL>' | kgrun up --model <id> --ctx <n_ctx>`; add `--reconfigure` if an existing session/engine is already healthy).
3. **Refresh T3 discovery**:
   ```js
   orchestrator_capabilities({ refresh: true })
   ```

Then dispatch `delegate_task` with `{ providerInstanceId: "pi", model: "kaggle/<id>", options: { thinking: "off" } }` (default `kaggle/mellum`), and follow up with `t3_thread_send`.

- **T4 `sm_75` FP16 KV invariant (`DOCUMENTED`)**: `kv_type` must be `f16` (`-ctk f16 -ctv f16`); the Go CLI and installers reject `q8_0` KV cache on T4 `sm_75`.
- Manifest edits to `kaggle/models.json` apply to both `llama-server` (`-c <n_ctx>`, `-ctk f16 -ctv f16`) and Pi provider models (`contextWindow` / `maxTokens`) on the next sync and reconfigure (`DOCUMENTED`).
- Use `"split_mode": "layer"` entries in `kaggle/models.json` for multi-GPU `T4 x2` models (`DOCUMENTED`); `qwen3.6-35b-a3b` uses `cuda_visible_devices: "0,1"` and `split_mode: "layer"` with FP16 (`f16`) KV cache. Live dual-T4 `128K` FP16 KV VRAM is `12,645 + 12,097 = 24,742 / 30,720 MiB` (`24.16 GiB`, `5.84 GiB` headroom), model load `9.2 s` (`model_source=kaggle_input`), prefill `1,661.33 tok/s` on a `24,504` tok Pi prompt, decode `64.01 tok/s` @ `0.5K` / `56.58 tok/s` @ `27.9K`, `f_keep=1.000`, graph reallocs `0/0`, Pi `kaggle/qwen3.6-35b-a3b` `~9 s` PASS (`MEASURED`, `2026-12-24`).

---

## 7. Fast Startup via Private Kaggle Dataset (`~86s` -> `~5-10s`, Zero Code Changes)

Kaggle includes **`429.5 GB`** total private mountable storage (`214.75 GB` Private Datasets + `214.75 GB` Private Models, `DOCUMENTED`). Uploading the engine archive and GGUF weights once to private Kaggle Datasets lets `kgrun` start from local `/kaggle/input` instead of cold Hugging Face streaming.

Exact dataset slugs and file paths matching `kaggle/models.json` `kaggle_input_path` entries (`DOCUMENTED`):

- **Engine** (dataset `zainzulu/kgrun-engine-t4`; `engine.kaggle_dataset: zainzulu/kgrun-engine-t4`; `kaggle_input_path`: `datasets/zainzulu/kgrun-engine-t4/llama-server-t4-sm_75-cu130-7de1119f.tar.gz`; mounts at `/kaggle/input/datasets/zainzulu/kgrun-engine-t4/llama-server-t4-sm_75-cu130-7de1119f.tar.gz`; `MEASURED`, `2026-12-25`: `66.1 MB` uploaded in `<1 s` at `109 MB/s`, `0` laptop bytes, `0` GPU hours, enabling zero-HF-pull cold boots for both engine and model)
- **Model** (`mellum2-1-12b-a2-5b-thinking-gguf`): `mellum2-1-12b-a2-5b-thinking-gguf/Mellum2.1-12B-A2.5B-Thinking-Q4_K_M.gguf`
- **Model** (`qwen3.6-35b-a3b`; dataset `zainzulu/qwen3-6-35b-a3b-gguf`): `datasets/zainzulu/qwen3-6-35b-a3b-gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf` (mounts at `/kaggle/input/datasets/<owner>/<slug>/...`, i.e. `/kaggle/input/datasets/zainzulu/qwen3-6-35b-a3b-gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf`; `DOCUMENTED`)

### Zero-Laptop-Egress HF -> Private Kaggle Dataset Staging (`MEASURED`, 2026-12-24)

Other Kaggle **Upload Data** tabs do not work for `20+ GiB` Hugging Face GGUFs:

- **Link -> Remote URL**: fails on Hugging Face Xet/LFS redirects with `"Failed to access file"` (`MEASURED`, 2026-12-24).
- **File**: banned (multi-GB laptop upload violates the zero-laptop-egress workflow).
- **Notebook output**: `/kaggle/working` is capped at `19.5 GiB` (`MEASURED` in `KAGGLE_DISCOVERY_LOG.md` §2), so a `21.1 GiB` GGUF will not fit.

Verified zero-laptop-egress workflow: run a **CPU-only Kaggle Notebook** (`Accelerator: None`, `Internet: On`, `0` GPU hours, `0` laptop bytes; `kagglehub` is authenticated by default inside Kaggle notebooks). Pull the pinned HF commit with `huggingface_hub.hf_hub_download(..., token=False)` and `HF_XET_HIGH_PERFORMANCE=1` into `/tmp/hf_dl` (container `/tmp` has `57.6 GiB`, bypassing the `/kaggle/working` `19.5 GiB` cap), verify the exact SHA-256 in place, `shutil.move` only the single `.gguf` file into `/tmp/stage/` (prevents `.cache/` clutter), and push directly with `kagglehub.dataset_upload` (`DOCUMENTED`):

```python
import hashlib
import os
import shutil

os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
import kagglehub
from huggingface_hub import hf_hub_download

REPO_ID = "unsloth/Qwen3.6-35B-A3B-GGUF"
REVISION = "4a3a39659678d382ccdb388bced90e5a711cd5ea"
FILENAME = "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"
EXPECTED_SHA256 = "ac0e2c1189e055faa36eff361580e79c5bd6f8e76bffb4ce547f167d53e31a61"

path = hf_hub_download(
    repo_id=REPO_ID,
    filename=FILENAME,
    revision=REVISION,
    token=False,
    local_dir="/tmp/hf_dl",
)

digest = hashlib.sha256()
with open(path, "rb") as f:
    for chunk in iter(lambda: f.read(64 * 1024 * 1024), b""):
        digest.update(chunk)
actual = digest.hexdigest()
assert actual == EXPECTED_SHA256, f"sha256 mismatch: {actual}"

os.makedirs("/tmp/stage", exist_ok=True)
shutil.move(path, os.path.join("/tmp/stage", FILENAME))
kagglehub.dataset_upload("USERNAME/DATASET_SLUG", "/tmp/stage")
```

- **Staging result (`MEASURED`, 2026-12-24):** `zainzulu/qwen3-6-35b-a3b-gguf` (`Qwen3.6-35B-A3B-UD-Q4_K_M.gguf`, `22.1 GB` / `21.1 GiB`): HF Xet `249 MB/s` download / `184 MB/s` reconstruction, SHA-256 `ac0e2c1189e055faa36eff361580e79c5bd6f8e76bffb4ce547f167d53e31a61` verified in place, `kagglehub.dataset_upload` `101 MB/s` (`03:39`), `0` laptop bytes, `0` GPU quota.
- **Qwen3.6-35B-A3B live dual-T4 result (`MEASURED`, `2026-12-24`):** `n_ctx=131072` FP16 KV (`--split-mode layer`, `cuda_visible_devices=0,1`); GPU 0 `12,645 MiB`, GPU 1 `12,097 MiB` (`24,742 / 30,720 MiB` = `24.16 GiB`, `5.84 GiB` headroom); `9.2 s` model load (`model_source=kaggle_input`); `1,661.33 tok/s` prefill on a `24,504` tok Pi prompt; `64.01 tok/s` decode @ `0.5K` / `56.58 tok/s` @ `27.9K`; `f_keep=1.000`; graph reallocs `0/0`; Pi `kaggle/qwen3.6-35b-a3b` `~9 s` PASS.

One-time setup and daily use:

1. Create/upload those private Kaggle Dataset(s) (or Private Model(s)) with the exact slugs/paths above so they mount under `/kaggle/input/datasets/<owner>/<slug>/...` (`DOCUMENTED`). Datacenter-to-datacenter upload avoids laptop bandwidth (`MEASURED` in `KAGGLE_DISCOVERY_LOG.md` §5).
2. Attach the dataset(s) to the `T4 x2` notebook session.
3. Start the session and run `kgrun up` as usual — **zero code changes required**.

Resolution order for artifacts (`DOCUMENTED`):

1. **Attached Kaggle Dataset/Model under `/kaggle/input`** — looks up `kaggle_input_path` at `/kaggle/input/datasets/<owner>/<slug>/...` with basename fallback, verifies the attached artifact's SHA-256 in place, and passes the path directly to `llama-server -m`; logs report `engine_source=kaggle_input model_source=kaggle_input` (`DOCUMENTED`).
2. **Model-agnostic `kaggle_dataset` auto-mount fallback** — if the `/kaggle/input` lookup misses and the manifest entry has a non-empty optional `kaggle_dataset` (`<owner>/<slug>`, validated as `^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$` with no `..`) and `python3` is on `PATH`, `bootstrap.sh` runs the non-fatal `python3 -c 'import sys, kagglehub; print(kagglehub.dataset_download(sys.argv[1]))' "$handle"`; if the returned directory contains the target file (or a re-check finds it), `kgrun` verifies SHA-256 in place and uses it with source `kaggle_input`. The same generic handling applies to `engine.kaggle_dataset`; `bootstrap.sh` hardcodes no model ID, filename, or Kaggle username (`DOCUMENTED`).
3. **`/tmp/kgrun/` per-model session cache** — reused within the same Kaggle session (`DOCUMENTED`).
4. **Anonymous Hugging Face fallback** — if `kaggle_dataset` is unset or `kagglehub` auto-mount fails, download and SHA-256 verify before use without erroring (`DOCUMENTED`).

Expected impact: cold Hugging Face streaming startup is `~86s` (`MEASURED`); with verified `/kaggle/input` attachments, cold startup drops to `~5-10s` (`ESTIMATE`, mostly `llama-server` weights load only; Qwen3.6 `/kaggle/input` model load measured at `9.2 s`).

---

## 8. Local & Remote Logs + VRAM Telemetry

- **Local `/tmp/kgrun.log`** (`DOCUMENTED`) records UTC RFC3339 entries:
  - `up_start`, `up_ready`, `serve_listen` lifecycle events.
  - `bind_failed` with a scrubbed OS errno (never secret URL data).
  - Scrubbed `upstream_error` and HTTP `503` `kaggle_session_expired` events when the Kaggle session lapses.
- **Remote `/tmp/kgrun/llama-server.log` inside the Kaggle session** (`DOCUMENTED`) records:
  - `event=startup` with `model`, `n_ctx`, `kv_type`, `cuda_visible_devices`, `split_mode`, `engine_source`, and `model_source`.
  - `event=vram_snapshot` for `pre_launch` and `post_health` with GPU/VRAM MiB plus driver/CUDA versions.
  - Native `llama-server` `tok/s` and LCP prefix-hit lines.
  - `event=ready` once health passes.

Quick inspection:

```bash
tail -n 40 /tmp/kgrun.log
# Inside the Kaggle notebook terminal/session:
tail -n 60 /tmp/kgrun/llama-server.log
```

---

## 9. Verified Live Metrics & Expiry Table

| Metric / Check | Value | Label |
| --- | --- | --- |
| `64K` (`65536`) FP16 KV on `1x T4`: 97-tool `delegate_task` cold | `52,987 ms` | `MEASURED` |
| `64K` (`65536`) FP16 KV on `1x T4`: 97-tool `delegate_task` warm | `12,379 ms` | `MEASURED` |
| Warm KV prefix reuse speedup (`4.28x`) | `52,987 / 12,379 ms` | `MEASURED` |
| `llama-server` LCP prefix-hit on warm turn | `f_sim=0.999`, `f_keep=1.0`, zero HTTP `400` | `MEASURED` |
| `128K` (`131072`) FP16 KV on `1x T4` | Zero OOM | `MEASURED` |
| `128K` (`131072`) prompt throughput | `1487.8 tok/s` | `MEASURED` |
| `128K` (`131072`) decode throughput | `76.6 tok/s` | `MEASURED` |
| Cold Hugging Face streaming startup | `~86s` | `MEASURED` |
| Private Kaggle Dataset `/kaggle/input` startup | `~5-10s` (`llama-server` load only) | `ESTIMATE` |
| Session idle expiry cutoff | `~40 min` | `MEASURED` |
| `GET /api/kernels` resets idle timer? | No | `MEASURED` |
| WS `execute_request` keep-alive soak | Unverified | `GAP` |
| Live E2E smoke decode throughput (`2026-12-24 15:57 IST`) | `97.68 tok/s` | `MEASURED` |
| Live E2E smoke prompt eval throughput (`2026-12-24 15:57 IST`) | `433.86 tok/s` | `MEASURED` |
| Qwen3.6-35B-A3B (`22.1 GB` / `21.1 GiB`) HF Xet -> CPU Kaggle Notebook -> Private Dataset staging (`2026-12-24`) | `249 MB/s` download, `184 MB/s` reconstruction, `101 MB/s` upload (`03:39`), `0` laptop bytes, `0` GPU quota | `MEASURED` |
| Qwen3.6-35B-A3B live `T4 x2` `128K` (`131072`) FP16 KV memory/load (`2026-12-24`) | `--split-mode layer`, `cuda_visible_devices=0,1`; GPU 0 `12,645 MiB`, GPU 1 `12,097 MiB` = `24,742 / 30,720 MiB` (`24.16 GiB`, `5.84 GiB` headroom); model load `9.2 s` (`model_source=kaggle_input`) | `MEASURED` |
| Qwen3.6-35B-A3B live `T4 x2` throughput + Pi turn (`2026-12-24`) | Prefill `1,661.33 tok/s` on `24,504` tok Pi prompt; decode `64.01 tok/s` @ `0.5K` / `56.58 tok/s` @ `27.9K`; `f_keep=1.000`; graph reallocs `0/0`; Pi `kaggle/qwen3.6-35b-a3b` `~9 s` PASS | `MEASURED` |

- Live E2E smoke output contract (`MEASURED`, `2026-12-24 15:57 IST`): valid `reasoning_content`, `tool_calls` with `"index": 0`, `finish_reason: "tool_calls"`, `usage`, and `data: [DONE]`.
- If a session expires (`~40 min` idle / HTTP `503` with `kaggle_session_expired`), start a fresh Kaggle `T4 x2` session and copy/paste the new `VSCode Compatible URL`.

---

## `kgrun up` Flags & Security Notes

| Flag | Purpose |
| --- | --- |
| `--listen <addr>` | Loopback listen address (default `127.0.0.1:18080`, `DOCUMENTED`). |
| `--from-clipboard` | Read the Kaggle URL from the system clipboard (`xclip`/`xsel`/`wl-paste`) and immediately clear it (`DOCUMENTED`). Non-URL clipboard text (such as a copied prompt) is left untouched and falls back cleanly to `$XDG_RUNTIME_DIR/kgrun.url`. |
| `--skip-bootstrap` | Skip automatic Kaggle bootstrap when the remote `llama-server` is already running (`DOCUMENTED`). |
| `--bootstrap-timeout <dur>` | Maximum time to wait for remote bootstrap and health check (default `3m`, `DOCUMENTED`). |
| `--model <id>` | Select a model declared in `kaggle/models.json` (default manifest `default_model` `mellum`, `DOCUMENTED`). |
| `--ctx <n_ctx>` | Override the context window (`llama-server -c <n_ctx>`) for the selected model (`DOCUMENTED`). |
| `--kv-type <type>` | KV cache type; only `f16` is accepted on T4 `sm_75` (`DOCUMENTED`). |
| `--reconfigure` | Reconfigure/re-bootstrap the Kaggle runtime even when an existing session/engine is healthy, e.g. after changing model or context (`DOCUMENTED`). |
| `--log <path>` | Log file path for the detached proxy process (`DOCUMENTED`). |
| `--pidfile <path>` | PID file path for the detached proxy process (`DOCUMENTED`). |

- **Clipboard auto-clear (`DOCUMENTED`)**: When `--from-clipboard` reads a valid Kaggle URL, `kgrun up` overwrites/clears the clipboard immediately after reading so the secret does not linger. If the clipboard holds non-URL text (e.g., a copied prompt), it is left untouched and `kgrun up --from-clipboard` falls back cleanly to `$XDG_RUNTIME_DIR/kgrun.url`.
- **`kgrun save-url` & RAM-only URL file (`DOCUMENTED`)**: `kgrun save-url` saves a valid Kaggle URL from env, piped `stdin`, or the clipboard into RAM-only `$XDG_RUNTIME_DIR/kgrun.url` with `0600` permissions (clearing the clipboard if read from clipboard; never writing to `/tmp` or `$HOME`). Non-clipboard `kgrun up` also falls back to `$XDG_RUNTIME_DIR/kgrun.url` when env/`stdin` are empty. Override the URL file path with `KGRUN_URL_FILE`.
- **Zero-secrets rule (`DOCUMENTED`)**: Never pass Kaggle URLs or tokens in CLI argv, logs, commits, `/tmp`, or `$HOME`; the URL travels only via `stdin` pipe, clipboard (immediately cleared on valid URL read), or RAM-only `$XDG_RUNTIME_DIR/kgrun.url` (`0600`, or `KGRUN_URL_FILE` override).
- **Single-line `stdin` on `kgrun serve` (`DOCUMENTED`)**: `kgrun serve` stops reading `stdin` after the first non-empty line, so pressing `Enter` interactively or piping via an open pipe returns immediately without waiting for EOF.
- **T3 cgroup escape with `systemd-run --user --scope` (`DOCUMENTED`)**: When launching `kgrun serve`, `kgrun up` uses `systemd-run --user --scope --unit=kgrun-serve-<pid> --collect -- <kgrun> serve --listen <addr>` if `systemd-run` is on `PATH` and an active user systemd bus is detected, placing the proxy in its own sibling transient `.scope` unit outside T3 per-agent `t3code-opencode-*.scope` units while still receiving the SecretURL only over a private `stdin` pipe (zero URL in argv/env/disk). If `systemd-run` is unavailable or fails to start, or `KGRUN_NO_SYSTEMD=1` is set, it falls back cleanly to a direct `setsid` launch.
- **Manual fallback**: You can still bootstrap manually in a Kaggle notebook cell (`!curl -fsSL https://raw.githubusercontent.com/fantastic25hippo/kaggle/main/kaggle/bootstrap.sh | bash`) and run `kgrun serve` (or `kgrun up --skip-bootstrap`).
