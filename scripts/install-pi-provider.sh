#!/usr/bin/env bash
set -euo pipefail

MODELS_FILE="${PI_MODELS_FILE:-${PI_CODING_AGENT_DIR:-$HOME/.pi/agent}/models.json}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --models-file)
      if [[ $# -lt 2 || -z "$2" ]]; then
        echo "install-pi-provider: --models-file requires a path" >&2
        exit 1
      fi
      MODELS_FILE="$2"
      shift 2
      ;;
    --models-file=*)
      MODELS_FILE="${1#--models-file=}"
      if [[ -z "$MODELS_FILE" ]]; then
        echo "install-pi-provider: --models-file requires a path" >&2
        exit 1
      fi
      shift
      ;;
    -h|--help)
      echo "Usage: install-pi-provider.sh [--models-file <path>]"
      echo "Merges the opt-in kaggle provider into Pi's models.json without changing defaults."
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

MODELS_DIR="$(dirname "$MODELS_FILE")"
EXISTS=0
if [[ -e "$MODELS_FILE" ]]; then
  if [[ ! -f "$MODELS_FILE" ]]; then
    echo "install-pi-provider: target path is not a regular file: $MODELS_FILE" >&2
    exit 1
  fi
  EXISTS=1
fi

# Validate existing file and compute merged JSON (or report already up to date).
TMP_FILE=""
cleanup() {
  if [[ -n "$TMP_FILE" && -f "$TMP_FILE" ]]; then
    rm -f "$TMP_FILE"
  fi
}
trap cleanup EXIT

if [[ "$EXISTS" -eq 1 ]]; then
  CHECK_STATUS=0
  node - "$MODELS_FILE" <<'EOF' || CHECK_STATUS=$?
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

  if [[ "$CHECK_STATUS" -eq 10 ]]; then
    echo "install-pi-provider: kaggle provider already up to date in $MODELS_FILE"
    exit 0
  elif [[ "$CHECK_STATUS" -ne 0 ]]; then
    exit 1
  fi
fi

mkdir -p "$MODELS_DIR"
TMP_FILE="$(mktemp "$MODELS_DIR/.models.json.tmp.XXXXXX")"

node - "$MODELS_FILE" "$TMP_FILE" "$EXISTS" <<'EOF'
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

if [[ "$EXISTS" -eq 1 ]]; then
  BACKUP_FILE="${MODELS_FILE}.bak.$(date -u +%Y%m%dT%H%M%SZ)"
  cp -p "$MODELS_FILE" "$BACKUP_FILE"
  chmod --reference="$MODELS_FILE" "$TMP_FILE"
else
  chmod 0600 "$TMP_FILE"
fi

mv "$TMP_FILE" "$MODELS_FILE"
TMP_FILE=""

if [[ "$EXISTS" -eq 1 ]]; then
  echo "install-pi-provider: updated opt-in kaggle provider in $MODELS_FILE (backup created)"
else
  echo "install-pi-provider: created $MODELS_FILE with opt-in kaggle provider"
fi
