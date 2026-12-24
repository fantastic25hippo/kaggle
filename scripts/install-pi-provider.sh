#!/usr/bin/env bash
set -euo pipefail

EXPLICIT=0
MODELS_FILE=""
if [[ -n "${PI_MODELS_FILE:-}" ]]; then
  MODELS_FILE="$PI_MODELS_FILE"
  EXPLICIT=1
fi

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
    -h|--help)
      echo "Usage: install-pi-provider.sh [--models-file <path>]"
      echo "Merges the opt-in kaggle provider into Pi's models.json without changing defaults."
      echo "Without --models-file/PI_MODELS_FILE, also updates any Pi PI_CODING_AGENT_DIR profiles referenced by T3 settings."
      exit 0
      ;;
    *)
      echo "install-pi-provider: unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

if ! command -v node >/dev/null 2>&1; then
  echo "install-pi-provider: required tool 'node' not found on PATH" >&2
  exit 1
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

TMP_FILE=""
cleanup() {
  if [[ -n "$TMP_FILE" && -f "$TMP_FILE" ]]; then
    rm -f "$TMP_FILE"
  fi
}
trap cleanup EXIT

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
    node - "$file" <<'EOF' || status=$?
const fs = require('node:fs');
const assert = require('node:assert');

const target = {
  baseUrl: 'http://127.0.0.1:18080/v1',
  apiKey: 'kgrun-local',
  api: 'openai-completions',
  authHeader: false,
  models: [
    {
      id: 'mellum',
      name: 'Mellum2.1-12B-A2.5B-Thinking',
      reasoning: true,
      input: ['text'],
      contextWindow: 8192,
      maxTokens: 4096,
      cost: {
        input: 0,
        output: 0,
        cacheRead: 0,
        cacheWrite: 0,
      },
    },
  ],
};

const filePath = process.argv[2];
let raw;
try {
  raw = fs.readFileSync(filePath, 'utf8');
} catch (err) {
  console.error('install-pi-provider: failed to read models.json');
  process.exit(2);
}

let doc;
try {
  doc = JSON.parse(raw);
} catch (err) {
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

  node - "$file" "$tmp" "$exists" <<'EOF'
const fs = require('node:fs');

const target = {
  baseUrl: 'http://127.0.0.1:18080/v1',
  apiKey: 'kgrun-local',
  api: 'openai-completions',
  authHeader: false,
  models: [
    {
      id: 'mellum',
      name: 'Mellum2.1-12B-A2.5B-Thinking',
      reasoning: true,
      input: ['text'],
      contextWindow: 8192,
      maxTokens: 4096,
      cost: {
        input: 0,
        output: 0,
        cacheRead: 0,
        cacheWrite: 0,
      },
    },
  ],
};

const filePath = process.argv[2];
const tmpPath = process.argv[3];
const exists = process.argv[4] === '1';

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
