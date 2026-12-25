#!/usr/bin/env bash
set -euo pipefail

RULE_FILE="${KGRUN_T3_RULE_FILE:-${XDG_CONFIG_HOME:-$HOME/.config}/opencode/AGENTS.md}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --rule-file)
      if [[ $# -lt 2 || -z "$2" ]]; then
        echo "install-t3-rule: --rule-file requires a path" >&2
        exit 1
      fi
      RULE_FILE="$2"
      shift 2
      ;;
    --rule-file=*)
      RULE_FILE="${1#--rule-file=}"
      if [[ -z "$RULE_FILE" ]]; then
        echo "install-t3-rule: --rule-file requires a path" >&2
        exit 1
      fi
      shift
      ;;
    -h|--help)
      echo "Usage: install-t3-rule.sh [--rule-file <path>]"
      echo "Idempotently installs the opt-in Kaggle GPU rule block into OpenCode/T3 Code AGENTS.md."
      exit 0
      ;;
    *)
      echo "install-t3-rule: unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

if ! command -v node >/dev/null 2>&1; then
  echo "install-t3-rule: required tool 'node' not found on PATH" >&2
  exit 1
fi

RULE_DIR="$(dirname "$RULE_FILE")"
EXISTS=0
if [[ -e "$RULE_FILE" ]]; then
  if [[ ! -f "$RULE_FILE" ]]; then
    echo "install-t3-rule: target path is not a regular file: $RULE_FILE" >&2
    exit 1
  fi
  EXISTS=1
fi

TMP_FILE=""
cleanup() {
  if [[ -n "$TMP_FILE" && -f "$TMP_FILE" ]]; then
    rm -f "$TMP_FILE"
  fi
}
trap cleanup EXIT

mkdir -p "$RULE_DIR"
TMP_FILE="$(mktemp "$RULE_DIR/.AGENTS.md.tmp.XXXXXX")"

UPDATE_STATUS=0
node - "$RULE_FILE" "$TMP_FILE" "$EXISTS" <<'EOF' || UPDATE_STATUS=$?
const fs = require('node:fs');

const START = '<!-- kgrun-kaggle-rule:start -->';
const END = '<!-- kgrun-kaggle-rule:end -->';

const BLOCK = [
  START,
  '## Kaggle GPU (`kgrun` Opt-In)',
  '- Trigger ONLY when the user pastes a `https://*.jupyter-proxy.kaggle.net/...` URL, says `"Kaggle GPU is up"`, or explicitly asks for Kaggle GPU / `mellum`. Never change default models or providers.',
  '- Never pass Kaggle URLs or tokens in CLI argv, files, logs, or commits.',
  '- If the user pasted a Kaggle URL, pipe it via `stdin`: `printf \'%s\\n\' \'<URL>\' | kgrun up`.',
  '- If the user said `"Kaggle GPU is up"` (URL on clipboard), run `kgrun up --from-clipboard` (reads & immediately clears clipboard, auto-bootstraps Kaggle if needed, starts detached proxy on `127.0.0.1:18080`).',
  '- To save a valid Kaggle URL into RAM-only `$XDG_RUNTIME_DIR/kgrun.url` (`0600` perms, never `/tmp` or `$HOME`), run `kgrun save-url` (reads from env, piped `stdin`, or clipboard; clears clipboard if read from clipboard; override path with `KGRUN_URL_FILE`).',
  '- On `kgrun up` fallback: `--from-clipboard` leaves non-URL clipboard text (such as a copied prompt) untouched and falls back cleanly to `$XDG_RUNTIME_DIR/kgrun.url`; non-clipboard `kgrun up` also falls back to `$XDG_RUNTIME_DIR/kgrun.url` when env/`stdin` are empty.',
  '- Default `mellum` runs use `64K` (`65536`) context, `16384` max tokens, and FP16 (`f16`) KV cache on `1x T4`; never use `q8_0` KV cache on T4 `sm_75`.',
  '- Opt-in manifest models: `kaggle/mellum` (`64K` / `65536` on `1x T4`) and `kaggle/qwen3.6-35b-a3b` (`128K` / `131072` on `T4 x2` with `--split-mode layer` and `cuda_visible_devices` `"0,1"`).',
  '- To boot Qwen3.6-35B-A3B on dual T4: first sync Pi via `./scripts/install-pi-provider.sh --model qwen3.6-35b-a3b --ctx 131072`, then run `kgrun up --from-clipboard --model qwen3.6-35b-a3b`.',
  '- Once JSON `{"ready":true,"listen":"127.0.0.1:18080",...}` is returned, call `orchestrator_capabilities({ refresh: true })`.',
  '- Inside T3 Code, dispatch the Pi subagent via `delegate_task` with `{ providerInstanceId: "pi", model: "kaggle/<id>", options: { thinking: "off" } }` (default `model: "kaggle/mellum"`) and send follow-ups with `t3_thread_send`.',
  '- Outside T3 Code only (fallback), dispatch raw CLI: `pi --provider kaggle --model <id> --no-session -p "<prompt>"` (default `id` is `mellum`: `pi --provider kaggle --model mellum --no-session -p "<prompt>"`).',
  '- **Explicit target working directory (`cwd`) — never land in `/home/sahil/.t3/scratch` or a temp dir:**',
  '  - T3 `delegate_task` takes `target.projectId` (no `cwd` parameter) and `pi` has no `--cwd` flag; omitting `target.projectId` from a "No project" thread lands Pi in `/home/sahil/.t3/scratch`.',
  '  - When the user says "start this Kaggle Pi subagent inside `TARGET_DIR`" (or targets a specific repo/directory), ALWAYS:',
  '    1. Resolve `TARGET_DIR` (absolute path; default to the active repo root, never `/home/sahil/.t3/scratch` or a temp dir).',
  '    2. Call `t3_project_list` and pass the matching `target.projectId` in `delegate_task` (with `isolation: "shared"` unless an isolated worktree was requested).',
  '    3. Include an explicit first line in `delegate_task.task`: `Working directory (cwd): <TARGET_DIR>` instructing the Pi subagent to verify `pwd` / `cd <TARGET_DIR>` before reading, editing, or running commands.',
  '  - Outside T3 (raw `pi` CLI fallback), ALWAYS `cd` into the target directory explicitly since `pi` has no `--cwd` flag: `(cd "$TARGET_DIR" && OPTMEM_RO=1 OPTMEM_SUBAGENT=1 pi --provider kaggle --model <id> --thinking off --no-session -p "<prompt>")`.',
  '- **Read-only OptMem inside Kaggle-backed Pi subagents:**',
  '  - Pi subagents MUST remain strictly read-only on OptMem (`AGENTS.md` Rule 6 — main/orchestrator owns `optmem note`, `optmem nap`, and `optmem sync`).',
  '  - When `TARGET_DIR` (or an ancestor) contains `.optmem`, instruct the Pi subagent in `delegate_task.task` to wake read-only via `OPTMEM_RO=1 OPTMEM_SUBAGENT=1 optmem --read-only --cwd <TARGET_DIR> wake` (and optionally `recall <regex>`, `status`, or `zoom <lo-hi>` with `OPTMEM_RO=1 OPTMEM_SUBAGENT=1 optmem --read-only --cwd <TARGET_DIR> ...`, or read the `WAKE.md` file path reported by `status`).',
  '  - Pi subagents must NEVER run `optmem note`, `optmem nap`, `optmem sync`, or `optmem forget` (and never pass `--help` after a subcommand). Report durable facts back to the parent orchestrator in the reply.',
  '  - Preserve existing Pi profile extensions (`colrun-provider.js`), `opendesign`, and all defaults untouched.',
  '- Plug-and-play model / context reconfigure (models declared in `kaggle/models.json`; e.g. `128K` = `131072` context):',
  '  1. Sync Pi provider models: `./scripts/install-pi-provider.sh --model <id> --ctx <n_ctx>` (keeps both `~/.pi/agent/models.json` and T3 `PI_CODING_AGENT_DIR/models.json` in sync).',
  '  2. Reconfigure Kaggle runtime: `kgrun up --from-clipboard --model <id> --ctx <n_ctx>` (or pipe the URL via `stdin`).',
  '  3. Refresh T3 discovery: `orchestrator_capabilities({ refresh: true })`.',
  '- If the session expires (`~40 min` idle / HTTP `503`), ask the user to start a fresh Kaggle `T4 x2` session and copy/paste the new `VSCode Compatible URL`.',
  END,
].join('\n');

const filePath = process.argv[2];
const tmpPath = process.argv[3];
const exists = process.argv[4] === '1';

let next;
if (!exists) {
  next = BLOCK + '\n';
} else {
  const raw = fs.readFileSync(filePath, 'utf8');
  const startIdx = raw.indexOf(START);
  const endIdx = raw.indexOf(END);

  if (startIdx !== -1 || endIdx !== -1) {
    if (startIdx === -1 || endIdx === -1 || endIdx < startIdx) {
      console.error('install-t3-rule: mismatched sentinel markers in existing file');
      process.exit(2);
    }
    const blockEnd = endIdx + END.length;
    const currentBlock = raw.slice(startIdx, blockEnd);
    if (currentBlock === BLOCK) {
      process.exit(10); // already up to date
    }
    next = raw.slice(0, startIdx) + BLOCK + raw.slice(blockEnd);
  } else {
    const sep = raw.length === 0 ? '' : raw.endsWith('\n\n') ? '' : raw.endsWith('\n') ? '\n' : '\n\n';
    next = raw + sep + BLOCK + '\n';
  }
}

fs.writeFileSync(tmpPath, next, 'utf8');
EOF

if [[ "$UPDATE_STATUS" -eq 10 ]]; then
  rm -f "$TMP_FILE"
  TMP_FILE=""
  echo "install-t3-rule: kgrun Kaggle rule already up to date in $RULE_FILE"
  exit 0
elif [[ "$UPDATE_STATUS" -ne 0 ]]; then
  exit 1
fi

if [[ "$EXISTS" -eq 1 ]]; then
  BACKUP_FILE="${RULE_FILE}.bak.$(date -u +%Y%m%dT%H%M%SZ)"
  cp -p "$RULE_FILE" "$BACKUP_FILE"
  chmod --reference="$RULE_FILE" "$TMP_FILE"
else
  chmod 0644 "$TMP_FILE"
fi

mv "$TMP_FILE" "$RULE_FILE"
TMP_FILE=""

if [[ "$EXISTS" -eq 1 ]]; then
  echo "install-t3-rule: updated opt-in Kaggle rule block in $RULE_FILE (backup created)"
else
  echo "install-t3-rule: created $RULE_FILE with opt-in Kaggle rule block"
fi
