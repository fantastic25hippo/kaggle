#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIFEST_FILE="${KGRUN_MANIFEST_FILE:-$REPO_ROOT/kaggle/models.json}"
MANIFEST_EXPLICIT=0
if [[ -n "${KGRUN_MANIFEST_FILE:-}" ]]; then
  MANIFEST_EXPLICIT=1
fi
CONFIGS_DIR="${KGRUN_CONFIGS_DIR:-$REPO_ROOT/configs}"
KGRUN_BIN="${KGRUN_BIN:-kgrun}"

EXPLICIT=0
MODELS_FILE=""
if [[ -n "${PI_MODELS_FILE:-}" ]]; then
  MODELS_FILE="$PI_MODELS_FILE"
  EXPLICIT=1
fi

MODEL_ID=""
CTX_OVERRIDE=""
MAX_TOKENS_OVERRIDE=""
KV_TYPE=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --models-file)
      if [[ $# -lt 2 || -z "$2" ]]; then
        echo "install-pi-provider: --models-file requires a path" >&2
        exit 1
      fi
      MODELS_FILE="$2"
      EXPLICIT=1
      shift 2
      ;;
    --models-file=*)
      MODELS_FILE="${1#--models-file=}"
      if [[ -z "$MODELS_FILE" ]]; then
        echo "install-pi-provider: --models-file requires a path" >&2
        exit 1
      fi
      EXPLICIT=1
      shift
      ;;
    --manifest)
      if [[ $# -lt 2 || -z "$2" ]]; then
        echo "install-pi-provider: --manifest requires a path" >&2
        exit 1
      fi
      MANIFEST_FILE="$2"
      MANIFEST_EXPLICIT=1
      shift 2
      ;;
    --manifest=*)
      MANIFEST_FILE="${1#--manifest=}"
      if [[ -z "$MANIFEST_FILE" ]]; then
        echo "install-pi-provider: --manifest requires a path" >&2
        exit 1
      fi
      MANIFEST_EXPLICIT=1
      shift
      ;;
    --configs-dir)
      if [[ $# -lt 2 || -z "$2" ]]; then
        echo "install-pi-provider: --configs-dir requires a path" >&2
        exit 1
      fi
      CONFIGS_DIR="$2"
      shift 2
      ;;
    --configs-dir=*)
      CONFIGS_DIR="${1#--configs-dir=}"
      if [[ -z "$CONFIGS_DIR" ]]; then
        echo "install-pi-provider: --configs-dir requires a path" >&2
        exit 1
      fi
      shift
      ;;
    --model)
      if [[ $# -lt 2 || -z "$2" ]]; then
        echo "install-pi-provider: --model requires a model id" >&2
        exit 1
      fi
      MODEL_ID="$2"
      shift 2
      ;;
    --model=*)
      MODEL_ID="${1#--model=}"
      if [[ -z "$MODEL_ID" ]]; then
        echo "install-pi-provider: --model requires a model id" >&2
        exit 1
      fi
      shift
      ;;
    --ctx)
      if [[ $# -lt 2 || -z "$2" ]]; then
        echo "install-pi-provider: --ctx requires an integer >= 512" >&2
        exit 1
      fi
      CTX_OVERRIDE="$2"
      shift 2
      ;;
    --ctx=*)
      CTX_OVERRIDE="${1#--ctx=}"
      if [[ -z "$CTX_OVERRIDE" ]]; then
        echo "install-pi-provider: --ctx requires an integer >= 512" >&2
        exit 1
      fi
      shift
      ;;
    --max-tokens)
      if [[ $# -lt 2 || -z "$2" ]]; then
        echo "install-pi-provider: --max-tokens requires an integer >= 1" >&2
        exit 1
      fi
      MAX_TOKENS_OVERRIDE="$2"
      shift 2
      ;;
    --max-tokens=*)
      MAX_TOKENS_OVERRIDE="${1#--max-tokens=}"
      if [[ -z "$MAX_TOKENS_OVERRIDE" ]]; then
        echo "install-pi-provider: --max-tokens requires an integer >= 1" >&2
        exit 1
      fi
      shift
      ;;
    --kv-type)
      if [[ $# -lt 2 || -z "$2" ]]; then
        echo "install-pi-provider: --kv-type requires a value (must be f16)" >&2
        exit 1
      fi
      KV_TYPE="$2"
      shift 2
      ;;
    --kv-type=*)
      KV_TYPE="${1#--kv-type=}"
      if [[ -z "$KV_TYPE" ]]; then
        echo "install-pi-provider: --kv-type requires a value (must be f16)" >&2
        exit 1
      fi
      shift
      ;;
    -h|--help)
      echo "Usage: install-pi-provider.sh [options]"
      echo "Merges the opt-in kaggle provider into Pi's models.json without changing defaults."
      echo "Options:"
      echo "  --models-file <path>   Target Pi models.json (also PI_MODELS_FILE; disables T3 profile auto-registration)"
      echo "  --manifest <path>      Model manifest JSON (also KGRUN_MANIFEST_FILE; default kaggle/models.json)"
      echo "  --model <id>           Model ID for --ctx/--max-tokens overrides (default manifest default_model)"
      echo "  --ctx <n>              Override contextWindow for target model (integer >= 512)"
      echo "  --max-tokens <n>       Override maxTokens for target model (integer >= 1 and <= contextWindow)"
      echo "  --kv-type <type>       Optional KV cache type validation (must be f16)"
      echo "Without --models-file/PI_MODELS_FILE, also updates any Pi PI_CODING_AGENT_DIR profiles referenced by T3 settings."
      exit 0
      ;;
    *)
      echo "install-pi-provider: unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

if [[ -n "$KV_TYPE" && "$KV_TYPE" != "f16" ]]; then
  echo "install-pi-provider: --kv-type must be f16 on T4 sm_75 (got: $KV_TYPE)" >&2
  exit 1
fi

if [[ -n "$CTX_OVERRIDE" ]]; then
  if [[ ! "$CTX_OVERRIDE" =~ ^[0-9]+$ ]] || (( 10#$CTX_OVERRIDE < 512 )); then
    echo "install-pi-provider: --ctx must be an integer >= 512 (got: $CTX_OVERRIDE)" >&2
    exit 1
  fi
fi

if [[ -n "$MAX_TOKENS_OVERRIDE" ]]; then
  if [[ ! "$MAX_TOKENS_OVERRIDE" =~ ^[0-9]+$ ]] || (( 10#$MAX_TOKENS_OVERRIDE < 1 )); then
    echo "install-pi-provider: --max-tokens must be an integer >= 1 (got: $MAX_TOKENS_OVERRIDE)" >&2
    exit 1
  fi
fi

if ! command -v node >/dev/null 2>&1; then
  echo "install-pi-provider: required tool 'node' not found on PATH" >&2
  exit 1
fi

TMP_FILE=""
PROVIDER_TMP=""
cleanup() {
  if [[ -n "$TMP_FILE" && -f "$TMP_FILE" ]]; then
    rm -f "$TMP_FILE"
  fi
  if [[ -n "$PROVIDER_TMP" && -f "$PROVIDER_TMP" ]]; then
    rm -f "$PROVIDER_TMP"
  fi
}
trap cleanup EXIT

PROVIDER_TMP="$(mktemp "${TMPDIR:-/tmp}/kgrun-provider.XXXXXX")"

if [[ "$MANIFEST_EXPLICIT" -eq 0 && -f "$CONFIGS_DIR/defaults.json" ]]; then
  if ! command -v "$KGRUN_BIN" >/dev/null 2>&1; then
    echo "install-pi-provider: required binary '$KGRUN_BIN' not found (set KGRUN_BIN or pass --manifest)" >&2
    exit 1
  fi
  "$KGRUN_BIN" models export-pi --configs-dir "$CONFIGS_DIR" > "$PROVIDER_TMP"
  if [[ -n "$MODEL_ID" || -n "$CTX_OVERRIDE" || -n "$MAX_TOKENS_OVERRIDE" ]]; then
    node - "$PROVIDER_TMP" "$MODEL_ID" "$CTX_OVERRIDE" "$MAX_TOKENS_OVERRIDE" <<'EOF'
const fs = require('node:fs');
const providerPath = process.argv[2];
const modelArg = process.argv[3];
const ctxArg = process.argv[4];
const maxArg = process.argv[5];
const fail = (msg) => { console.error('install-pi-provider: ' + msg); process.exit(2); };
const provider = JSON.parse(fs.readFileSync(providerPath, 'utf8'));
if (!Array.isArray(provider.models) || provider.models.length === 0) {
  fail('exported provider has no models');
}
const targetId = modelArg !== '' ? modelArg : provider.models[0].id;
const model = provider.models.find((m) => m.id === targetId);
if (!model) fail(`unknown model id: ${targetId}`);
if (ctxArg !== '') {
  const ctx = Number(ctxArg);
  if (!Number.isInteger(ctx) || ctx < 512) fail(`--ctx must be an integer >= 512 (got: ${ctxArg})`);
  model.contextWindow = ctx;
  if (maxArg === '') model.maxTokens = Math.min(model.maxTokens, ctx);
}
if (maxArg !== '') {
  const mx = Number(maxArg);
  if (!Number.isInteger(mx) || mx < 1 || mx > model.contextWindow) {
    fail(`--max-tokens (${maxArg}) must be an integer between 1 and ${model.contextWindow}`);
  }
  model.maxTokens = mx;
}
fs.writeFileSync(providerPath, JSON.stringify(provider), 'utf8');
EOF
  fi
else
node - "$MANIFEST_FILE" "$MODEL_ID" "$CTX_OVERRIDE" "$MAX_TOKENS_OVERRIDE" "$PROVIDER_TMP" <<'EOF'
const fs = require('node:fs');

const manifestPath = process.argv[2];
const modelArg = process.argv[3];
const ctxArg = process.argv[4];
const maxArg = process.argv[5];
const outPath = process.argv[6];

const fail = (msg) => {
  console.error('install-pi-provider: ' + msg);
  process.exit(2);
};

let raw;
try {
  raw = fs.readFileSync(manifestPath, 'utf8');
} catch (_) {
  fail('failed to read manifest: ' + manifestPath);
}

let manifest;
try {
  manifest = JSON.parse(raw);
} catch (_) {
  fail('manifest is not valid JSON: ' + manifestPath);
}

if (manifest === null || typeof manifest !== 'object' || Array.isArray(manifest)) {
  fail('manifest root must be a JSON object');
}
if (!Array.isArray(manifest.models) || manifest.models.length === 0) {
  fail('manifest must contain a non-empty models array');
}

const idPattern = /^[A-Za-z0-9._-]+$/;
const allowedSplitModes = new Set(['none', 'layer']);
const seenIds = new Set();
const models = [];

for (let i = 0; i < manifest.models.length; i++) {
  const m = manifest.models[i];
  const where = `models[${i}]`;
  if (m === null || typeof m !== 'object' || Array.isArray(m)) {
    fail(`${where} must be a JSON object`);
  }
  if (typeof m.id !== 'string' || !idPattern.test(m.id)) {
    fail(`${where}.id must match ${idPattern}`);
  }
  if (seenIds.has(m.id)) {
    fail(`duplicate model id: ${m.id}`);
  }
  seenIds.add(m.id);
  if (typeof m.name !== 'string' || m.name.trim() === '') {
    fail(`${where}.name must be a non-empty string`);
  }
  if (!Number.isInteger(m.n_ctx) || m.n_ctx < 512) {
    fail(`${where}.n_ctx must be an integer >= 512`);
  }
  if (!Number.isInteger(m.max_tokens) || m.max_tokens < 1 || m.max_tokens > m.n_ctx) {
    fail(`${where}.max_tokens must be an integer between 1 and n_ctx`);
  }
  if (m.kv_type !== 'f16') {
    fail(`${where}.kv_type must be "f16" (got ${JSON.stringify(m.kv_type)})`);
  }
  if (typeof m.split_mode !== 'string' || !allowedSplitModes.has(m.split_mode)) {
    fail(`${where}.split_mode must be "none" or "layer"`);
  }
  if (typeof m.reasoning !== 'boolean') {
    fail(`${where}.reasoning must be a boolean`);
  }
  let input = ['text'];
  if (m.input !== undefined) {
    if (!Array.isArray(m.input) || m.input.length === 0) {
      fail(`${where}.input must be a non-empty array of non-empty strings`);
    }
    for (const item of m.input) {
      if (typeof item !== 'string' || item.trim() === '') {
        fail(`${where}.input entries must be non-empty strings`);
      }
    }
    input = m.input.slice();
  }
  models.push({
    id: m.id,
    name: m.name,
    n_ctx: m.n_ctx,
    max_tokens: m.max_tokens,
    reasoning: m.reasoning,
    input,
  });
}

let defaultModel = null;
if (manifest.default_model !== undefined) {
  if (typeof manifest.default_model !== 'string' || manifest.default_model.trim() === '') {
    fail('manifest.default_model must be a non-empty string');
  }
  if (!seenIds.has(manifest.default_model)) {
    fail(`manifest.default_model refers to unknown model id: ${manifest.default_model}`);
  }
  defaultModel = manifest.default_model;
}

const hasCtx = ctxArg !== '';
const hasMax = maxArg !== '';
let targetId = modelArg !== '' ? modelArg : null;
if (targetId !== null && !seenIds.has(targetId)) {
  fail(`unknown model id: ${targetId}`);
}
if (hasCtx || hasMax || targetId !== null) {
  if (targetId === null) {
    if (!defaultModel) {
      fail('manifest default_model is required when --ctx or --max-tokens is set without --model');
    }
    targetId = defaultModel;
  }
}

let ctxOverride = null;
if (hasCtx) {
  ctxOverride = Number(ctxArg);
  if (!Number.isInteger(ctxOverride) || ctxOverride < 512) {
    fail(`--ctx must be an integer >= 512 (got: ${ctxArg})`);
  }
}
let maxOverride = null;
if (hasMax) {
  maxOverride = Number(maxArg);
  if (!Number.isInteger(maxOverride) || maxOverride < 1) {
    fail(`--max-tokens must be an integer >= 1 (got: ${maxArg})`);
  }
}

const providerModels = models.map((m) => {
  let contextWindow = m.n_ctx;
  let maxTokens = m.max_tokens;
  if (targetId === m.id) {
    if (ctxOverride !== null) {
      contextWindow = ctxOverride;
    }
    if (maxOverride !== null) {
      if (maxOverride > contextWindow) {
        fail(`--max-tokens (${maxOverride}) must be <= effective contextWindow (${contextWindow}) for model ${m.id}`);
      }
      maxTokens = maxOverride;
    } else if (ctxOverride !== null) {
      maxTokens = Math.min(m.max_tokens, contextWindow);
    }
  }
  return {
    id: m.id,
    name: m.name,
    reasoning: m.reasoning,
    input: m.input,
    contextWindow,
    maxTokens,
    cost: {
      input: 0,
      output: 0,
      cacheRead: 0,
      cacheWrite: 0,
    },
  };
});

const target = {
  baseUrl: 'http://127.0.0.1:18080/v1',
  apiKey: 'kgrun-local',
  api: 'openai-completions',
  authHeader: false,
  models: providerModels,
};

fs.writeFileSync(outPath, JSON.stringify(target), 'utf8');
EOF
fi

TARGETS=()
if [[ "$EXPLICIT" -eq 1 ]]; then
  TARGETS=("$MODELS_FILE")
else
  TARGETS=("$HOME/.pi/agent/models.json")
  T3_SETTINGS_PATH="${T3_SETTINGS_FILE:-$HOME/.t3/userdata/settings.json}"
  if [[ -f "$T3_SETTINGS_PATH" ]]; then
    while IFS= read -r profile_dir; do
      if [[ -z "$profile_dir" ]]; then
        continue
      fi
      target="${profile_dir%/}/models.json"
      dup=0
      for existing in "${TARGETS[@]}"; do
        if [[ "$existing" == "$target" ]]; then
          dup=1
          break
        fi
      done
      if [[ "$dup" -eq 0 ]]; then
        TARGETS+=("$target")
      fi
    done < <(node - "$T3_SETTINGS_PATH" <<'EOF'
const fs = require('node:fs');

const filePath = process.argv[2];
const add = (dirs, value) => {
  if (typeof value === 'string') {
    const trimmed = value.trim();
    if (trimmed !== '') dirs.add(trimmed);
  }
};
const scanEnv = (dirs, env) => {
  if (!env) return;
  if (Array.isArray(env)) {
    for (const item of env) {
      if (typeof item === 'string') {
        if (item.startsWith('PI_CODING_AGENT_DIR=')) add(dirs, item.slice('PI_CODING_AGENT_DIR='.length));
      } else if (item && typeof item === 'object' && item.name === 'PI_CODING_AGENT_DIR') {
        add(dirs, item.value);
      }
    }
  } else if (typeof env === 'object') {
    add(dirs, env.PI_CODING_AGENT_DIR);
  }
};

let doc;
try {
  doc = JSON.parse(fs.readFileSync(filePath, 'utf8'));
} catch (_) {
  console.error('install-pi-provider: warning: could not parse T3 settings; skipping Pi profile auto-registration');
  process.exit(0);
}

const dirs = new Set();
const instances = doc && typeof doc === 'object' && doc.providerInstances && typeof doc.providerInstances === 'object' ? doc.providerInstances : {};
for (const [id, inst] of Object.entries(instances)) {
  if (!inst || typeof inst !== 'object') continue;
  if (id !== 'pi' && inst.driver !== 'pi') continue;
  scanEnv(dirs, inst.environment);
  scanEnv(dirs, inst.env);
}
if (dirs.size > 0) process.stdout.write([...dirs].join('\n') + '\n');
EOF
    )
  fi
fi

merge_models_file() {
  local file="$1"
  local dir exists status tmp backup
  dir="$(dirname "$file")"
  exists=0
  if [[ -e "$file" ]]; then
    if [[ ! -f "$file" ]]; then
      echo "install-pi-provider: target path is not a regular file: $file" >&2
      exit 1
    fi
    exists=1
  fi

  if [[ "$exists" -eq 1 ]]; then
    status=0
    node - "$file" "$PROVIDER_TMP" <<'EOF' || status=$?
const fs = require('node:fs');
const assert = require('node:assert');

const filePath = process.argv[2];
const providerPath = process.argv[3];

let target;
try {
  target = JSON.parse(fs.readFileSync(providerPath, 'utf8'));
} catch (_) {
  console.error('install-pi-provider: failed to read generated provider schema');
  process.exit(2);
}

let raw;
try {
  raw = fs.readFileSync(filePath, 'utf8');
} catch (_) {
  console.error('install-pi-provider: failed to read models.json');
  process.exit(2);
}

let doc;
try {
  doc = JSON.parse(raw);
} catch (_) {
  console.error('install-pi-provider: existing models.json is not valid JSON');
  process.exit(2);
}

if (doc === null || typeof doc !== 'object' || Array.isArray(doc)) {
  console.error('install-pi-provider: existing models.json root must be a JSON object');
  process.exit(2);
}

if (doc.providers !== undefined && (doc.providers === null || typeof doc.providers !== 'object' || Array.isArray(doc.providers))) {
  console.error('install-pi-provider: existing models.json providers field must be a JSON object');
  process.exit(2);
}

if (doc.providers && Object.prototype.hasOwnProperty.call(doc.providers, 'kaggle')) {
  try {
    assert.deepStrictEqual(doc.providers.kaggle, target);
    process.exit(10); // already up to date
  } catch (_) {
    // needs update
  }
}
process.exit(0);
EOF

    if [[ "$status" -eq 10 ]]; then
      echo "install-pi-provider: kaggle provider already up to date in $file"
      return 0
    elif [[ "$status" -ne 0 ]]; then
      exit 1
    fi
  fi

  mkdir -p "$dir"
  tmp="$(mktemp "$dir/.models.json.tmp.XXXXXX")"
  TMP_FILE="$tmp"

  node - "$file" "$tmp" "$exists" "$PROVIDER_TMP" <<'EOF'
const fs = require('node:fs');

const filePath = process.argv[2];
const tmpPath = process.argv[3];
const exists = process.argv[4] === '1';
const providerPath = process.argv[5];
const target = JSON.parse(fs.readFileSync(providerPath, 'utf8'));

let doc = {};
if (exists) {
  doc = JSON.parse(fs.readFileSync(filePath, 'utf8'));
}
if (!doc.providers) {
  doc.providers = {};
}
doc.providers.kaggle = target;

fs.writeFileSync(tmpPath, JSON.stringify(doc, null, 2) + '\n', 'utf8');
EOF

  if [[ "$exists" -eq 1 ]]; then
    backup="${file}.bak.$(date -u +%Y%m%dT%H%M%SZ)"
    cp -p "$file" "$backup"
    chmod --reference="$file" "$tmp"
  else
    chmod 0600 "$tmp"
  fi

  mv "$tmp" "$file"
  TMP_FILE=""

  if [[ "$exists" -eq 1 ]]; then
    echo "install-pi-provider: updated opt-in kaggle provider in $file (backup created)"
  else
    echo "install-pi-provider: created $file with opt-in kaggle provider"
  fi
}

for target in "${TARGETS[@]}"; do
  merge_models_file "$target"
done
