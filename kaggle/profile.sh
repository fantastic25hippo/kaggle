#!/usr/bin/env bash
set -euo pipefail

KGRUN_DIR="${KGRUN_DIR:-/tmp/kgrun}"
KGRUN_PORT="${KGRUN_PORT:-8080}"
KAGGLE_INPUT_DIR="${KAGGLE_INPUT_DIR:-/kaggle/input}"
KGRUN_HEALTH_WAIT_SECS="${KGRUN_HEALTH_WAIT_SECS:-120}"
KGRUN_MANIFEST_FILE="${KGRUN_MANIFEST_FILE:-}"

REQ_MODEL=""
MANIFEST_ARG=""
CONTEXTS_CSV="512,11000,32000"
UBATCH_CSV=""
NSYS_MODE="auto"
OUT_PATH=""
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: profile.sh [OPTIONS]

Reusable, model-agnostic hardware profiler for llama-server (pure Bash + awk).

Options:
  --model <id>            Model id from manifest (default: manifest default_model)
  --manifest <path>       Path to models.json (default: script-adjacent or $KGRUN_MANIFEST_FILE)
  --contexts <csv>        Comma-separated context lengths (default: 512,11000,32000)
  --ubatch-sweep <csv>    Optional comma-separated -ub values to sweep (e.g. 512,1024,2048)
  --nsys <auto|on|off>    Nsight Systems capture mode (default: auto)
  --out <path>            Output JSON report path (default: $KGRUN_DIR/profile_<model>.json)
  --dry-run               Validate manifest/flags and print planned matrix without launching
  -h, --help              Show this help and exit

Environment:
  KGRUN_DIR               Working directory (default: /tmp/kgrun)
  KGRUN_PORT              Local server port (default: 8080)
  KAGGLE_INPUT_DIR        Local dataset root (default: /kaggle/input)
  KGRUN_HEALTH_WAIT_SECS  Health check timeout seconds (default: 120)
  KGRUN_MANIFEST_FILE     Default manifest path if --manifest is omitted
EOF
}

die() {
  printf 'error: %s\n' "$1" >&2
  exit 1
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)
      [[ $# -ge 2 ]] || die "missing value for --model"
      REQ_MODEL="$2"
      shift 2
      ;;
    --model=*)
      REQ_MODEL="${1#*=}"
      shift
      ;;
    --manifest)
      [[ $# -ge 2 ]] || die "missing value for --manifest"
      MANIFEST_ARG="$2"
      shift 2
      ;;
    --manifest=*)
      MANIFEST_ARG="${1#*=}"
      shift
      ;;
    --contexts)
      [[ $# -ge 2 ]] || die "missing value for --contexts"
      CONTEXTS_CSV="$2"
      shift 2
      ;;
    --contexts=*)
      CONTEXTS_CSV="${1#*=}"
      shift
      ;;
    --ubatch-sweep)
      [[ $# -ge 2 ]] || die "missing value for --ubatch-sweep"
      UBATCH_CSV="$2"
      shift 2
      ;;
    --ubatch-sweep=*)
      UBATCH_CSV="${1#*=}"
      shift
      ;;
    --nsys)
      [[ $# -ge 2 ]] || die "missing value for --nsys"
      NSYS_MODE="$2"
      shift 2
      ;;
    --nsys=*)
      NSYS_MODE="${1#*=}"
      shift
      ;;
    --out)
      [[ $# -ge 2 ]] || die "missing value for --out"
      OUT_PATH="$2"
      shift 2
      ;;
    --out=*)
      OUT_PATH="${1#*=}"
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      die "unknown flag: $1"
      ;;
  esac
done

case "$NSYS_MODE" in
  auto|on|off) ;;
  *) die "invalid --nsys mode: $NSYS_MODE (expected auto, on, or off)" ;;
esac

if [[ ! "$KGRUN_PORT" =~ ^[0-9]+$ ]] || (( 10#$KGRUN_PORT < 1 || 10#$KGRUN_PORT > 65535 )); then
  die "invalid KGRUN_PORT: $KGRUN_PORT"
fi

if [[ ! "$KGRUN_HEALTH_WAIT_SECS" =~ ^[0-9]+$ ]] || (( 10#$KGRUN_HEALTH_WAIT_SECS < 1 )); then
  die "invalid KGRUN_HEALTH_WAIT_SECS: $KGRUN_HEALTH_WAIT_SECS"
fi

validate_csv_pos_ints() {
  local label="$1" csv="$2" item
  local -a out=()
  [[ -n "$csv" ]] || die "$label must not be empty"
  IFS=',' read -r -a out <<< "$csv"
  [[ ${#out[@]} -gt 0 ]] || die "$label must contain at least one positive integer"
  for item in "${out[@]}"; do
    item="${item#"${item%%[![:space:]]*}"}"
    item="${item%"${item##*[![:space:]]}"}"
    if [[ ! "$item" =~ ^[0-9]+$ ]] || (( 10#$item < 1 )); then
      die "invalid $label entry: '$item' (must be a positive integer)"
    fi
  done
}

CONTEXTS=()
validate_csv_pos_ints "--contexts" "$CONTEXTS_CSV"
IFS=',' read -r -a _raw_ctx <<< "$CONTEXTS_CSV"
for _c in "${_raw_ctx[@]}"; do
  _c="${_c#"${_c%%[![:space:]]*}"}"
  _c="${_c%"${_c##*[![:space:]]}"}"
  CONTEXTS+=("$(( 10#$_c ))")
done

UBATCHES=()
if [[ -n "$UBATCH_CSV" ]]; then
  validate_csv_pos_ints "--ubatch-sweep" "$UBATCH_CSV"
  IFS=',' read -r -a _raw_ub <<< "$UBATCH_CSV"
  for _u in "${_raw_ub[@]}"; do
    _u="${_u#"${_u%%[![:space:]]*}"}"
    _u="${_u%"${_u##*[![:space:]]}"}"
    UBATCHES+=("$(( 10#$_u ))")
  done
fi

SERVER_PID=""
DMON_PID=""
DMON_CUR_PHASE=""
DMON_CUR_ACTIVE=0
NSYS_PID=""
NSYS_PID_IS_PG=0
NSYS_SESSION=""
NSYS_SESSION_ACTIVE=0
TMP_DIR=""

stop_pid() {
  local pid="${1:-}" max_wait_iters="${2:-25}" is_pg="${3:-0}" i=0
  [[ -n "$pid" && "$pid" =~ ^[0-9]+$ ]] || return 0
  if ! kill -0 "$pid" 2>/dev/null; then
    if [[ "$is_pg" -eq 1 ]]; then
      kill -TERM -- "-$pid" 2>/dev/null || true
    fi
    wait "$pid" 2>/dev/null || true
    return 0
  fi
  if [[ "$is_pg" -eq 1 ]]; then
    kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
  else
    kill -TERM "$pid" 2>/dev/null || true
  fi
  while (( i < max_wait_iters )); do
    if ! kill -0 "$pid" 2>/dev/null; then
      wait "$pid" 2>/dev/null || true
      return 0
    fi
    sleep 0.2
    i=$((i + 1))
  done
  if [[ "$is_pg" -eq 1 ]]; then
    kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
  elif kill -0 "$pid" 2>/dev/null; then
    kill -KILL "$pid" 2>/dev/null || true
  fi
  wait "$pid" 2>/dev/null || true
  return 0
}

cleanup() {
  local rc=$?
  if [[ "${NSYS_SESSION_ACTIVE:-0}" -eq 1 && -n "${NSYS_SESSION:-}" ]]; then
    if command -v nsys >/dev/null 2>&1; then
      nsys shutdown --session="$NSYS_SESSION" --kill=sigterm >> "${NSYS_SERVER_LOG:-/dev/null}" 2>&1 || true
    fi
    NSYS_SESSION_ACTIVE=0
  fi
  stop_pid "$NSYS_PID" 25 "${NSYS_PID_IS_PG:-0}"
  NSYS_PID=""
  NSYS_PID_IS_PG=0
  stop_pid "$SERVER_PID"
  SERVER_PID=""
  stop_pid "$DMON_PID"
  DMON_PID=""
  if [[ -n "$TMP_DIR" && -d "$TMP_DIR" ]]; then
    rm -rf "$TMP_DIR"
  fi
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Resolve manifest path.
SCRIPT_DIR=""
if [[ -n "${BASH_SOURCE[0]:-}" && -f "${BASH_SOURCE[0]}" ]]; then
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi

if [[ -n "$MANIFEST_ARG" ]]; then
  MANIFEST_FILE="$MANIFEST_ARG"
elif [[ -n "$KGRUN_MANIFEST_FILE" ]]; then
  MANIFEST_FILE="$KGRUN_MANIFEST_FILE"
elif [[ -n "$SCRIPT_DIR" && -r "${SCRIPT_DIR}/models.json" ]]; then
  MANIFEST_FILE="${SCRIPT_DIR}/models.json"
else
  die "manifest not found (pass --manifest or set KGRUN_MANIFEST_FILE)"
fi

if [[ ! -f "$MANIFEST_FILE" || ! -r "$MANIFEST_FILE" ]]; then
  die "manifest file is not readable: $MANIFEST_FILE"
fi

# General pure-awk JSON tokenizer/parser (handles pretty-printed and minified JSON).
parse_json_file() {
  awk '
BEGIN { RS = "\001" }
{ src = $0 }
END {
  n = length(src)
  pos = 1
  fail = 0
  parse_value("")
  if (pos <= n) {
    skip_ws()
    if (pos <= n) die()
  }
  exit(fail ? 2 : 0)
}
function die() {
  fail = 1
  exit 2
}
function skip_ws(   c) {
  while (pos <= n) {
    c = substr(src, pos, 1)
    if (c == " " || c == "\t" || c == "\n" || c == "\r") pos++
    else return
  }
}
function expect_literal(lit,   l) {
  l = length(lit)
  if (substr(src, pos, l) != lit) die()
  pos += l
}
function parse_value(path,   c) {
  skip_ws()
  if (pos > n) die()
  c = substr(src, pos, 1)
  if (c == "{") parse_object(path)
  else if (c == "[") parse_array(path)
  else if (c == "\"") emit(path, parse_string())
  else if (c == "t") { expect_literal("true"); emit(path, "true") }
  else if (c == "f") { expect_literal("false"); emit(path, "false") }
  else if (c == "n") { expect_literal("null"); emit(path, "null") }
  else if (c == "-" || (c >= "0" && c <= "9")) emit(path, parse_number())
  else die()
}
function parse_string(   c, out, esc, h, i, cp, d) {
  if (substr(src, pos, 1) != "\"") die()
  pos++
  out = ""
  while (pos <= n) {
    c = substr(src, pos, 1)
    if (c == "\"") { pos++; return out }
    if (c == "\\") {
      pos++
      if (pos > n) die()
      esc = substr(src, pos, 1)
      if (esc == "\"") out = out "\""
      else if (esc == "\\") out = out "\\"
      else if (esc == "/") out = out "/"
      else if (esc == "b") out = out "\b"
      else if (esc == "f") out = out "\f"
      else if (esc == "n") out = out "\n"
      else if (esc == "r") out = out "\r"
      else if (esc == "t") out = out "\t"
      else if (esc == "u") {
        h = tolower(substr(src, pos + 1, 4))
        if (length(h) != 4) die()
        cp = 0
        for (i = 1; i <= 4; i++) {
          d = substr(h, i, 1)
          cp *= 16
          if (d >= "0" && d <= "9") cp += (index("0123456789", d) - 1)
          else if (d >= "a" && d <= "f") cp += (index("abcdef", d) + 9)
          else die()
        }
        if (cp < 128) out = out sprintf("%c", cp)
        else out = out "?"
        pos += 4
      } else die()
      pos++
    } else {
      out = out c
      pos++
    }
  }
  die()
}
function parse_number(   start, c) {
  start = pos
  if (substr(src, pos, 1) == "-") pos++
  while (pos <= n) {
    c = substr(src, pos, 1)
    if (c >= "0" && c <= "9") pos++
    else break
  }
  if (pos <= n && substr(src, pos, 1) == ".") {
    pos++
    while (pos <= n) {
      c = substr(src, pos, 1)
      if (c >= "0" && c <= "9") pos++
      else break
    }
  }
  if (pos <= n) {
    c = substr(src, pos, 1)
    if (c == "e" || c == "E") {
      pos++
      if (pos <= n) {
        c = substr(src, pos, 1)
        if (c == "+" || c == "-") pos++
      }
      while (pos <= n) {
        c = substr(src, pos, 1)
        if (c >= "0" && c <= "9") pos++
        else break
      }
    }
  }
  if (pos == start) die()
  return substr(src, start, pos - start)
}
function parse_object(path,   key, child, c) {
  pos++
  skip_ws()
  if (substr(src, pos, 1) == "}") { pos++; return }
  while (1) {
    skip_ws()
    if (substr(src, pos, 1) != "\"") die()
    key = parse_string()
    skip_ws()
    if (substr(src, pos, 1) != ":") die()
    pos++
    if (path == "") child = key
    else child = path "." key
    parse_value(child)
    skip_ws()
    c = substr(src, pos, 1)
    if (c == ",") { pos++; continue }
    if (c == "}") { pos++; return }
    die()
  }
}
function parse_array(path,   idx, child, c) {
  pos++
  skip_ws()
  if (substr(src, pos, 1) == "]") { pos++; return }
  idx = 0
  while (1) {
    if (path == "") child = idx ""
    else child = path "." idx
    parse_value(child)
    idx++
    skip_ws()
    c = substr(src, pos, 1)
    if (c == ",") { pos++; continue }
    if (c == "]") { pos++; return }
    die()
  }
}
function emit(path, val) {
  if (path != "") printf "%s\t%s\n", path, val
}
' "$1"
}

JSON_INDEX="$(parse_json_file "$MANIFEST_FILE")" || die "invalid manifest JSON: $MANIFEST_FILE"

json_get() {
  local idx_text="$1" key="$2"
  printf '%s\n' "$idx_text" | awk -F '\t' -v k="$key" '$1 == k { print substr($0, length($1) + 2); exit }'
}

manifest_get() {
  json_get "$JSON_INDEX" "$1"
}

manifest_has() {
  local key="$1"
  printf '%s\n' "$JSON_INDEX" | awk -F '\t' -v k="$key" '$1 == k { found = 1; exit } END { exit(found ? 0 : 1) }'
}

DEFAULT_MODEL="$(manifest_get default_model)"
[[ -n "$DEFAULT_MODEL" ]] || die "manifest missing default_model"

TARGET_MODEL="${REQ_MODEL:-$DEFAULT_MODEL}"
if [[ ! "$TARGET_MODEL" =~ ^[A-Za-z0-9._-]+$ ]] || [[ "$TARGET_MODEL" == *".."* ]]; then
  die "invalid model id: $TARGET_MODEL"
fi

TARGET_IDX="$(printf '%s\n' "$JSON_INDEX" | awk -F '\t' -v id="$TARGET_MODEL" '
  $1 ~ /^models\.[0-9]+\.id$/ {
    n = split($1, a, ".")
    if ($2 == id) { print a[2]; exit }
  }')"
[[ -n "$TARGET_IDX" ]] || die "model not found in manifest: $TARGET_MODEL"

MODEL_ID="$(manifest_get "models.${TARGET_IDX}.id")"
MODEL_NAME="$(manifest_get "models.${TARGET_IDX}.name")"
MODEL_URL="$(manifest_get "models.${TARGET_IDX}.gguf_url")"
MODEL_INPUT_PATH="$(manifest_get "models.${TARGET_IDX}.kaggle_input_path")"
CUDA_DEVS="$(manifest_get "models.${TARGET_IDX}.cuda_visible_devices")"
SPLIT_MODE="$(manifest_get "models.${TARGET_IDX}.split_mode")"
MANIFEST_CTX="$(manifest_get "models.${TARGET_IDX}.n_ctx")"
MANIFEST_KV_TYPE="$(manifest_get "models.${TARGET_IDX}.kv_type")"
ENGINE_URL="$(manifest_get "engine.url")"
ENGINE_INPUT_PATH="$(manifest_get "engine.kaggle_input_path")"
ENGINE_BINARY_PATH="$(manifest_get "engine.kaggle_binary_path")"

EXTRA_ARGS=()
extra_idx=0
while manifest_has "models.${TARGET_IDX}.extra_args.${extra_idx}"; do
  EXTRA_ARGS+=("$(manifest_get "models.${TARGET_IDX}.extra_args.${extra_idx}")")
  extra_idx=$((extra_idx + 1))
done

if [[ ! "$MANIFEST_CTX" =~ ^[0-9]+$ ]] || (( 10#$MANIFEST_CTX < 512 )); then
  die "invalid n_ctx value in manifest: $MANIFEST_CTX (must be integer >= 512)"
fi
if [[ "$MANIFEST_KV_TYPE" != "f16" ]]; then
  die "unsupported kv_type=$MANIFEST_KV_TYPE (only f16 is allowed)"
fi
if [[ "$SPLIT_MODE" != "none" && "$SPLIT_MODE" != "layer" ]]; then
  die "unsupported split_mode=$SPLIT_MODE (allowed: none, layer)"
fi

if [[ -z "$OUT_PATH" ]]; then
  OUT_PATH="${KGRUN_DIR}/profile_${MODEL_ID}.json"
fi

if [[ $DRY_RUN -eq 1 ]]; then
  printf 'dry_run: true\n'
  printf 'model_id: %s\n' "$MODEL_ID"
  printf 'model_name: %s\n' "$MODEL_NAME"
  printf 'manifest: %s\n' "$MANIFEST_FILE"
  printf 'split_mode: %s\n' "$SPLIT_MODE"
  printf 'kv_type: %s\n' "$MANIFEST_KV_TYPE"
  printf 'n_ctx: %s\n' "$MANIFEST_CTX"
  printf 'cuda_visible_devices: %s\n' "${CUDA_DEVS:-0}"
  printf 'contexts: %s\n' "$CONTEXTS_CSV"
  printf 'ubatch_sweep: %s\n' "${UBATCH_CSV:-none}"
  printf 'nsys: %s\n' "$NSYS_MODE"
  printf 'out: %s\n' "$OUT_PATH"
  exit 0
fi

if [[ "$NSYS_MODE" == "on" ]] && ! command -v nsys >/dev/null 2>&1; then
  die "--nsys on requested but nsys is not installed or not in PATH"
fi

find_file_under() {
  local root_dir="$1" rel_path="$2" url="$3" fname="" raw="" found=""
  [[ -d "$root_dir" ]] || return 1
  if [[ -n "$rel_path" && "$rel_path" != /* && "$rel_path" != *..* ]]; then
    if [[ -f "${root_dir}/${rel_path}" ]]; then
      printf '%s\n' "${root_dir}/${rel_path}"
      return 0
    fi
  fi
  if [[ -n "$rel_path" ]]; then
    fname="${rel_path##*/}"
  fi
  if [[ -z "$fname" && -n "$url" ]]; then
    raw="${url##*/}"
    fname="${raw%%[?#]*}"
  fi
  [[ -n "$fname" ]] || return 1
  found="$(find "$root_dir" -maxdepth 6 -type f -name "$fname" 2>/dev/null | awk 'NR==1')"
  if [[ -n "$found" ]]; then
    printf '%s\n' "$found"
    return 0
  fi
  return 1
}

BIN_DIR="${KGRUN_DIR%/}/bin"
LLAMA_BIN=""
if [[ -f "${BIN_DIR}/llama-server" ]]; then
  LLAMA_BIN="${BIN_DIR}/llama-server"
elif [[ -d "$BIN_DIR" ]]; then
  LLAMA_BIN="$(find "$BIN_DIR" -type f -name llama-server 2>/dev/null | awk 'NR==1')"
fi
if [[ -z "$LLAMA_BIN" && -d "$KAGGLE_INPUT_DIR" ]]; then
  LLAMA_BIN="$(find_file_under "$KAGGLE_INPUT_DIR" "$ENGINE_BINARY_PATH" "" || true)"
  if [[ -z "$LLAMA_BIN" ]]; then
    LLAMA_BIN="$(find "$KAGGLE_INPUT_DIR" -maxdepth 6 -type f -name llama-server 2>/dev/null | awk 'NR==1')"
  fi
  if [[ -z "$LLAMA_BIN" ]]; then
    ENGINE_TAR_SRC="$(find_file_under "$KAGGLE_INPUT_DIR" "$ENGINE_INPUT_PATH" "$ENGINE_URL" || true)"
    if [[ -z "$ENGINE_TAR_SRC" ]]; then
      ENGINE_TAR_SRC="$(find "$KAGGLE_INPUT_DIR" -maxdepth 6 -type f -name 'llama-server-*.tar.gz' 2>/dev/null | awk 'NR==1')"
    fi
    if [[ -n "$ENGINE_TAR_SRC" && -f "$ENGINE_TAR_SRC" ]]; then
      mkdir -p "$BIN_DIR"
      tar -xzf "$ENGINE_TAR_SRC" -C "$BIN_DIR"
      if [[ -f "${BIN_DIR}/llama-server" ]]; then
        LLAMA_BIN="${BIN_DIR}/llama-server"
      else
        LLAMA_BIN="$(find "$BIN_DIR" -type f -name llama-server 2>/dev/null | awk 'NR==1')"
      fi
    fi
  fi
fi
[[ -n "$LLAMA_BIN" && -f "$LLAMA_BIN" ]] || die "llama-server binary not found under ${BIN_DIR} or ${KAGGLE_INPUT_DIR}"
if [[ "$LLAMA_BIN" != "${BIN_DIR}/"* || ! -x "$LLAMA_BIN" ]]; then
  if [[ "$LLAMA_BIN" != "${BIN_DIR}/"* ]]; then
    mkdir -p "$BIN_DIR"
    bin_src_dir="$(dirname "$LLAMA_BIN")"
    rm -f "${BIN_DIR}/llama-server"
    cp -a "$LLAMA_BIN" "${BIN_DIR}/llama-server"
    shopt -s nullglob
    for so_file in "${bin_src_dir}"/*.so*; do
      [[ -e "$so_file" || -L "$so_file" ]] || continue
      cp -a "$so_file" "${BIN_DIR}/"
    done
    shopt -u nullglob
    chmod +x "${BIN_DIR}/llama-server"
    LLAMA_BIN="${BIN_DIR}/llama-server"
  else
    chmod +x "$LLAMA_BIN"
  fi
fi
[[ -x "$LLAMA_BIN" ]] || die "llama-server binary is not executable: $LLAMA_BIN"

MODEL_PATH=""
if [[ -f "${KGRUN_DIR}/models/${MODEL_ID}/model.gguf" ]]; then
  MODEL_PATH="${KGRUN_DIR}/models/${MODEL_ID}/model.gguf"
elif [[ -d "$KAGGLE_INPUT_DIR" ]]; then
  MODEL_PATH="$(find_file_under "$KAGGLE_INPUT_DIR" "$MODEL_INPUT_PATH" "$MODEL_URL" || true)"
fi
[[ -n "$MODEL_PATH" && -f "$MODEL_PATH" ]] || die "model GGUF not found for ${MODEL_ID} under ${KGRUN_DIR}/models or ${KAGGLE_INPUT_DIR}"

mkdir -p "$KGRUN_DIR"
mkdir -p "$(dirname "$OUT_PATH")"
TMP_DIR="$(mktemp -d "${KGRUN_DIR}/.profile.XXXXXX")"

DMON_PHASE_LOG="${TMP_DIR}/dmon_phase.log"
DMON_ACTIVE_LOG="${TMP_DIR}/dmon_active.log"
DMON_OVERALL_LOG="${TMP_DIR}/dmon_overall.log"
SERVER_LOG="${TMP_DIR}/llama-server.log"
FIRST_LOG="${TMP_DIR}/llama-server-first.log"
NSYS_SERVER_LOG="${TMP_DIR}/nsys-server.log"
METRICS_FILE="${TMP_DIR}/metrics.txt"
REQ_FILE="${TMP_DIR}/req.json"
RESP_FILE="${TMP_DIR}/resp.json"
BENCH_JSONL="${TMP_DIR}/benchmarks.jsonl"
NSYS_PREFILL_BASE="${TMP_DIR}/profile_prefill"
NSYS_PREFILL_REP="${NSYS_PREFILL_BASE}.nsys-rep"
NSYS_PREFILL_CSV="${TMP_DIR}/nsys_prefill_stats.csv"
NSYS_DECODE_BASE="${TMP_DIR}/profile_decode"
NSYS_DECODE_REP="${NSYS_DECODE_BASE}.nsys-rep"
NSYS_DECODE_CSV="${TMP_DIR}/nsys_decode_stats.csv"

: > "$DMON_PHASE_LOG"
: > "$DMON_ACTIVE_LOG"
: > "$DMON_OVERALL_LOG"
: > "$BENCH_JSONL"
: > "$FIRST_LOG"

now_ms() {
  local v
  v="$(date +%s%3N 2>/dev/null || true)"
  if [[ "$v" =~ ^[0-9]+$ ]]; then
    printf '%s\n' "$v"
    return 0
  fi
  printf '%s\n' "$(( $(date +%s) * 1000 ))"
}

elapsed_ms() {
  local start="$1" end="$2" d
  d=$(( end - start ))
  if (( d < 0 )); then
    d=0
  fi
  printf '%s\n' "$d"
}

json_escape() {
  printf '%s' "$1" | awk '
    BEGIN { ORS = "" }
    {
      if (NR > 1) printf "\\n"
      gsub(/\\/, "\\\\")
      gsub(/"/, "\\\"")
      gsub(/\t/, "\\t")
      gsub(/\r/, "\\r")
      printf "%s", $0
    }
  '
}

start_dmon_phase() {
  local phase_file="$1" is_active="${2:-0}"
  stop_dmon_phase
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    return 0
  fi
  : > "$phase_file"
  DMON_CUR_PHASE="$phase_file"
  DMON_CUR_ACTIVE="$is_active"
  if command -v stdbuf >/dev/null 2>&1; then
    stdbuf -oL nvidia-smi dmon -s pucm -d 1 > "$phase_file" 2>&1 &
  else
    nvidia-smi dmon -s pucm -d 1 > "$phase_file" 2>&1 &
  fi
  DMON_PID=$!
}

stop_dmon_phase() {
  if [[ -n "$DMON_PID" ]]; then
    stop_pid "$DMON_PID"
    DMON_PID=""
  fi
  if [[ -n "$DMON_CUR_PHASE" && -s "$DMON_CUR_PHASE" ]]; then
    cat "$DMON_CUR_PHASE" >> "$DMON_OVERALL_LOG"
    if [[ "${DMON_CUR_ACTIVE:-0}" -eq 1 ]]; then
      cat "$DMON_CUR_PHASE" >> "$DMON_ACTIVE_LOG"
    fi
  fi
  DMON_CUR_PHASE=""
  DMON_CUR_ACTIVE=0
}

capture_vram_json() {
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    printf '[]'
    return 0
  fi
  local raw
  raw="$(nvidia-smi --query-gpu=index,name,memory.used,memory.free,memory.total --format=csv,noheader,nounits 2>/dev/null || true)"
  if [[ -z "$raw" ]]; then
    printf '[]'
    return 0
  fi
  printf '%s\n' "$raw" | awk -F ',' '
    function trim(s) { gsub(/^[[:space:]]+|[[:space:]]+$/, "", s); return s }
    function esc(s) { gsub(/\\/, "\\\\", s); gsub(/"/, "\\\"", s); return s }
    BEGIN { printf "["; count = 0 }
    /^[[:space:]]*$/ { next }
    NF >= 5 {
      idx = trim($1) + 0
      name = esc(trim($2))
      used = trim($3) + 0
      free = trim($4) + 0
      total = trim($5) + 0
      if (count > 0) printf ","
      printf "{\"gpu\":%d,\"name\":\"%s\",\"memory_used_mib\":%d,\"memory_free_mib\":%d,\"memory_total_mib\":%d}", idx, name, used, free, total
      count++
    }
    END { printf "]" }
  '
}

capture_free_vram_array_json() {
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    printf '[]'
    return 0
  fi
  local raw
  raw="$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null || true)"
  if [[ -z "$raw" ]]; then
    printf '[]'
    return 0
  fi
  printf '%s\n' "$raw" | awk -F ',' '
    function trim(s) { gsub(/^[[:space:]]+|[[:space:]]+$/, "", s); return s }
    BEGIN { printf "["; count = 0 }
    /^[[:space:]]*$/ { next }
    NF >= 2 {
      free = trim($2) + 0
      if (count > 0) printf ","
      printf "%d", free
      count++
    }
    END { printf "]" }
  '
}

capture_hw_gpus_json() {
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    printf '[]'
    return 0
  fi
  local raw
  raw="$(nvidia-smi --query-gpu=index,name,pci.bus_id,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max,power.limit,power.default_limit,clocks.max.sm,clocks.max.memory,clocks.current.sm,clocks.current.memory,temperature.gpu,clocks_event_reasons.active,clocks_event_reasons.sw_power_cap,clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.hw_power_brake_slowdown --format=csv,noheader,nounits 2>/dev/null || true)"
  if [[ -z "$raw" ]]; then
    printf '[]'
    return 0
  fi
  printf '%s\n' "$raw" | awk -F ',' '
    function trim(s) { gsub(/^[[:space:]]+|[[:space:]]+$/, "", s); gsub(/\r/, "", s); return s }
    function esc(s) { gsub(/\\/, "\\\\", s); gsub(/"/, "\\\"", s); return s }
    function str_val(s,   t) {
      t = trim(s)
      if (tolower(t) ~ /^\[(n\/a|not supported)\]/) return ""
      return esc(t)
    }
    function int_val(s,   t) {
      t = trim(s)
      if (t ~ /^[0-9]+(\.[0-9]+)?$/) return int(t + 0)
      return 0
    }
    function flt_val(s,   t) {
      t = trim(s)
      if (t ~ /^[0-9]+(\.[0-9]+)?$/) return sprintf("%.2f", t + 0)
      return "0"
    }
    function bool_val(s,   t) {
      t = tolower(trim(s))
      if (t == "active" || t == "true" || t == "1") return "true"
      return "false"
    }
    BEGIN { printf "["; count = 0 }
    /^[[:space:]]*$/ { next }
    NF >= 18 {
      if (count > 0) printf ","
      printf "{\"index\":%d,\"name\":\"%s\",\"pci_bus_id\":\"%s\",\"pcie_gen_current\":%d,\"pcie_gen_max\":%d,\"pcie_width_current\":%d,\"pcie_width_max\":%d,\"power_limit_w\":%s,\"power_default_limit_w\":%s,\"clocks_max_sm_mhz\":%d,\"clocks_max_mem_mhz\":%d,\"clocks_current_sm_mhz\":%d,\"clocks_current_mem_mhz\":%d,\"temp_gpu_c\":%d,\"throttle_reasons_active\":\"%s\",\"throttle_sw_power_cap\":%s,\"throttle_hw_thermal\":%s,\"throttle_hw_power_brake\":%s}",
        int_val($1), str_val($2), str_val($3),
        int_val($4), int_val($5), int_val($6), int_val($7),
        flt_val($8), flt_val($9),
        int_val($10), int_val($11), int_val($12), int_val($13),
        int_val($14), str_val($15),
        bool_val($16), bool_val($17), bool_val($18)
      count++
    }
    END { printf "]" }
  '
}

capture_topo_json() {
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    printf '{"topo_matrix":"","topo_links":[]}'
    return 0
  fi
  local raw clean links_json matrix_esc
  raw="$(nvidia-smi topo -m 2>/dev/null || true)"
  if [[ -z "$raw" ]]; then
    printf '{"topo_matrix":"","topo_links":[]}'
    return 0
  fi
  clean="$(printf '%s\n' "$raw" | awk '{ gsub(/\033\[[0-9;]*[A-Za-z]/, ""); gsub(/\r/, ""); print }')"
  links_json="$(printf '%s\n' "$clean" | awk '
    BEGIN { printf "["; hdr = 0; count = 0; ng = 0 }
    /^Legend:/ { exit }
    {
      if (!hdr) {
        found = 0
        for (i = 1; i <= NF; i++) {
          if ($i ~ /^GPU[0-9]+$/) {
            found = 1
          }
        }
        if (found) {
          hdr = 1
          for (i = 1; i <= NF; i++) {
            if ($i ~ /^GPU[0-9]+$/) {
              ng++
              gcol[ng] = i + 1
              idx = $i
              sub(/^GPU/, "", idx)
              gidx[ng] = idx + 0
            }
          }
        }
        next
      }
      if ($1 ~ /^GPU[0-9]+$/) {
        src_idx = $1
        sub(/^GPU/, "", src_idx)
        src_idx = src_idx + 0
        for (k = 1; k <= ng; k++) {
          if (gidx[k] > src_idx && gcol[k] <= NF) {
            lk = $(gcol[k])
            if (lk != "" && lk != "X") {
              gsub(/\\/, "\\\\", lk)
              gsub(/"/, "\\\"", lk)
              if (count > 0) printf ","
              printf "{\"gpu_a\":%d,\"gpu_b\":%d,\"link\":\"%s\"}", src_idx, gidx[k], lk
              count++
            }
          }
        }
      }
    }
    END { printf "]" }
  ')"
  matrix_esc="$(json_escape "$clean")"
  printf '{"topo_matrix":"%s","topo_links":%s}' "$matrix_esc" "$links_json"
}

capture_host_json() {
  local cpu_model="" cpu_cores=0 ram_total_mib=0 ram_avail_mib=0
  if [[ -r /proc/cpuinfo ]]; then
    cpu_model="$(awk -F ':' '/^model name[[:space:]]*:/ { sub(/^[[:space:]]+/, "", $2); print $2; exit }' /proc/cpuinfo 2>/dev/null || true)"
  fi
  if command -v nproc >/dev/null 2>&1; then
    cpu_cores="$(nproc 2>/dev/null || echo 0)"
  fi
  if [[ ! "$cpu_cores" =~ ^[0-9]+$ || "$cpu_cores" -eq 0 ]] && [[ -r /proc/cpuinfo ]]; then
    cpu_cores="$(awk '/^processor[[:space:]]*:/ { c++ } END { print c + 0 }' /proc/cpuinfo 2>/dev/null || echo 0)"
  fi
  [[ "$cpu_cores" =~ ^[0-9]+$ ]] || cpu_cores=0
  if [[ -r /proc/meminfo ]]; then
    ram_total_mib="$(awk '/^MemTotal:/ { print int(($2 + 0) / 1024); exit }' /proc/meminfo 2>/dev/null || echo 0)"
    ram_avail_mib="$(awk '/^MemAvailable:/ { print int(($2 + 0) / 1024); exit }' /proc/meminfo 2>/dev/null || echo 0)"
  fi
  [[ "$ram_total_mib" =~ ^[0-9]+$ ]] || ram_total_mib=0
  [[ "$ram_avail_mib" =~ ^[0-9]+$ ]] || ram_avail_mib=0
  printf '{"cpu_model":"%s","cpu_cores":%d,"ram_total_mib":%d,"ram_available_mib":%d}' \
    "$(json_escape "$cpu_model")" "$cpu_cores" "$ram_total_mib" "$ram_avail_mib"
}

HEALTH_URL="http://127.0.0.1:${KGRUN_PORT}/health"
CHAT_URL="http://127.0.0.1:${KGRUN_PORT}/v1/chat/completions"
METRICS_URL="http://127.0.0.1:${KGRUN_PORT}/metrics"

health_ok() {
  curl -fsS --max-time 2 "$HEALTH_URL" >/dev/null 2>&1
}

export LD_LIBRARY_PATH="$(dirname "$LLAMA_BIN")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

SERVER_ARGS=()
build_server_args() {
  local ub="${1:-}" has_metrics=0 has_verbosity=0 arg
  SERVER_ARGS=(
    --host 127.0.0.1
    --port "$KGRUN_PORT"
    -m "$MODEL_PATH"
    -ngl 99
    -c "$MANIFEST_CTX"
    -ctk "$MANIFEST_KV_TYPE"
    -ctv "$MANIFEST_KV_TYPE"
  )
  if [[ "$SPLIT_MODE" == "layer" ]]; then
    SERVER_ARGS+=(--split-mode layer)
  fi
  if [[ -n "$ub" ]]; then
    SERVER_ARGS+=(-ub "$ub")
  fi
  if (( ${#EXTRA_ARGS[@]} > 0 )); then
    for arg in "${EXTRA_ARGS[@]}"; do
      if [[ "$arg" == "--metrics" ]]; then
        has_metrics=1
      fi
      case "$arg" in
        -lv|--verbosity|--log-verbosity|-lv=*|--verbosity=*|--log-verbosity=*|-v|--verbose|--log-verbose)
          has_verbosity=1
          ;;
      esac
      SERVER_ARGS+=("$arg")
    done
  fi
  if [[ $has_metrics -eq 0 ]]; then
    SERVER_ARGS+=(--metrics)
  fi
  if [[ $has_verbosity -eq 0 ]]; then
    SERVER_ARGS+=(-lv 4)
  fi
}

wait_for_health() {
  local watch_pid="$1" log_file="$2" max_iters iter=0
  max_iters=$(( KGRUN_HEALTH_WAIT_SECS * 5 ))
  while (( iter < max_iters )); do
    if ! kill -0 "$watch_pid" 2>/dev/null; then
      printf 'error: process exited early before /health became ready (pid=%s)\n' "$watch_pid" >&2
      tail -n 30 "$log_file" >&2 || true
      return 1
    fi
    if health_ok; then
      return 0
    fi
    sleep 0.2
    iter=$((iter + 1))
  done
  printf 'error: timed out waiting for %s after %ss\n' "$HEALTH_URL" "$KGRUN_HEALTH_WAIT_SECS" >&2
  tail -n 30 "$log_file" >&2 || true
  return 1
}

start_server() {
  local ub="${1:-}" log_file="$2"
  build_server_args "$ub"
  : > "$log_file"
  env CUDA_VISIBLE_DEVICES="${CUDA_DEVS:-0}" "$LLAMA_BIN" "${SERVER_ARGS[@]}" </dev/null >> "$log_file" 2>&1 &
  SERVER_PID=$!
  wait_for_health "$SERVER_PID" "$log_file"
}

stop_server() {
  stop_pid "$SERVER_PID"
  SERVER_PID=""
}

read_spec_metrics() {
  curl -fsS --max-time 3 "$METRICS_URL" > "$METRICS_FILE" 2>/dev/null || : > "$METRICS_FILE"
  awk '
    BEGIN { draft = 0; acc = 0 }
    /^[[:space:]]*#/ || /^[[:space:]]*$/ { next }
    {
      name = $1
      sub(/\{.*$/, "", name)
      val = $NF + 0
      if (name == "llamacpp:spec_decode_num_draft_tokens_total" || name == "llamacpp:draft_tokens_total" || name == "draft_n") draft = val
      else if (name == "llamacpp:spec_decode_num_accepted_tokens_total" || name == "llamacpp:draft_tokens_accepted_total" || name == "draft_n_accepted") acc = val
    }
    END { printf "%d\t%d\n", draft, acc }
  ' "$METRICS_FILE"
}

write_prompt_payload() {
  local target_ctx="$1" max_tokens="$2" out_file="$3" cache_prompt="${4:-true}"
  local cp_json="true"
  if [[ "$cache_prompt" == "false" || "$cache_prompt" == "0" ]]; then
    cp_json="false"
  fi
  awk -v model="$MODEL_ID" -v ctx="$target_ctx" -v max_tok="$max_tokens" -v cp="$cp_json" '
    function esc(s) { gsub(/\\/, "\\\\", s); gsub(/"/, "\\\"", s); return s }
    BEGIN {
      snippet = "func sumInts(xs []int) int { total := 0; for _, v := range xs { total += v }; return total } "
      target_bytes = ctx * 4
      if (target_bytes > 131072) target_bytes = 131072
      if (target_bytes < 128) target_bytes = 128
      prompt = "Review the following Go helper functions and summarize their behavior concisely:\n"
      while (length(prompt) < target_bytes) {
        prompt = prompt snippet
      }
      if (length(prompt) > target_bytes) {
        prompt = substr(prompt, 1, target_bytes)
      }
      printf "{\"model\":\"%s\",\"messages\":[{\"role\":\"user\",\"content\":\"%s\"}],\"temperature\":0,\"seed\":42,\"cache_prompt\":%s,\"max_tokens\":%d}\n",
        esc(model), esc(prompt), cp, max_tok
    }
  ' > "$out_file"
}

STARTUP_VRAM_JSON="[]"
HW_PRE_GPUS_JSON="[]"
HW_POST_GPUS_JSON="[]"
FIRST_CAPTURE_DONE=0

run_context_point() {
  local ctx="$1" ub="$2"
  local m_before m_after d_before a_before d_after a_after d_delta a_delta
  local t0 t1 wall_ms resp_idx pp_tok_s tg_tok_s vram_free_json ub_json

  IFS=$'\t' read -r d_before a_before <<< "$(read_spec_metrics)"
  write_prompt_payload "$ctx" 64 "$REQ_FILE"

  t0="$(now_ms)"
  if ! curl -fsS --max-time 120 -H "Content-Type: application/json" -d @"$REQ_FILE" "$CHAT_URL" > "$RESP_FILE"; then
    die "benchmark request failed for context=${ctx} ubatch=${ub:-default}"
  fi
  t1="$(now_ms)"
  wall_ms="$(elapsed_ms "$t0" "$t1")"

  resp_idx="$(parse_json_file "$RESP_FILE")" || die "invalid JSON response from chat endpoint for context=${ctx}"
  pp_tok_s="$(json_get "$resp_idx" "timings.prompt_per_second")"
  tg_tok_s="$(json_get "$resp_idx" "timings.predicted_per_second")"
  [[ "$pp_tok_s" =~ ^-?[0-9]+(\.[0-9]+)?$ ]] || pp_tok_s="0"
  [[ "$tg_tok_s" =~ ^-?[0-9]+(\.[0-9]+)?$ ]] || tg_tok_s="0"

  IFS=$'\t' read -r d_after a_after <<< "$(read_spec_metrics)"
  d_before="${d_before:-0}"
  a_before="${a_before:-0}"
  d_after="${d_after:-0}"
  a_after="${a_after:-0}"
  if (( d_after >= d_before )); then d_delta=$((d_after - d_before)); else d_delta="$d_after"; fi
  if (( a_after >= a_before )); then a_delta=$((a_after - a_before)); else a_delta="$a_after"; fi

  vram_free_json="$(capture_free_vram_array_json)"
  if [[ -n "$ub" ]]; then
    ub_json="$ub"
  else
    ub_json="null"
  fi

  printf '{"context_tokens":%d,"ubatch":%s,"pp_tok_s":%s,"tg_tok_s":%s,"wall_ms":%d,"draft_tokens":%d,"draft_tokens_accepted":%d,"peak_free_vram_mib":%s}\n' \
    "$ctx" "$ub_json" "$pp_tok_s" "$tg_tok_s" "$wall_ms" "$d_delta" "$a_delta" "$vram_free_json" >> "$BENCH_JSONL"
}

if [[ ${#UBATCHES[@]} -eq 0 ]]; then
  start_dmon_phase "$DMON_PHASE_LOG" 0
  start_server "" "$SERVER_LOG"
  stop_dmon_phase
  STARTUP_VRAM_JSON="$(capture_vram_json)"
  HW_PRE_GPUS_JSON="$(capture_hw_gpus_json)"
  start_dmon_phase "$DMON_PHASE_LOG" 1
  for ctx in "${CONTEXTS[@]}"; do
    run_context_point "$ctx" ""
  done
  stop_dmon_phase
  HW_POST_GPUS_JSON="$(capture_hw_gpus_json)"
  stop_server
  cp "$SERVER_LOG" "$FIRST_LOG"
  FIRST_CAPTURE_DONE=1
else
  for ub in "${UBATCHES[@]}"; do
    start_dmon_phase "$DMON_PHASE_LOG" 0
    start_server "$ub" "$SERVER_LOG"
    stop_dmon_phase
    if [[ $FIRST_CAPTURE_DONE -eq 0 ]]; then
      STARTUP_VRAM_JSON="$(capture_vram_json)"
      HW_PRE_GPUS_JSON="$(capture_hw_gpus_json)"
    fi
    start_dmon_phase "$DMON_PHASE_LOG" 1
    for ctx in "${CONTEXTS[@]}"; do
      run_context_point "$ctx" "$ub"
    done
    stop_dmon_phase
    HW_POST_GPUS_JSON="$(capture_hw_gpus_json)"
    stop_server
    if [[ $FIRST_CAPTURE_DONE -eq 0 ]]; then
      cp "$SERVER_LOG" "$FIRST_LOG"
      FIRST_CAPTURE_DONE=1
    fi
  done
fi

parse_log_hints_json() {
  local log_file="$1"
  awk -v extra_fa="$(printf '%s ' "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}")" '
    function trim(s) { gsub(/^[[:space:]]+|[[:space:]]+$/, "", s); return s }
    function esc(s) { gsub(/\\/, "\\\\", s); gsub(/"/, "\\\"", s); return s }
    BEGIN {
      fa = "false"
      spec_cli = ""
      raw_n = split(trim(extra_fa), rtoks, /[[:space:]]+/)
      n_toks = split(tolower(trim(extra_fa)), toks, /[[:space:]]+/)
      for (i = 1; i <= n_toks; i++) {
        t = toks[i]
        rt = rtoks[i]
        if (t == "--flash-attn" || t == "-fa") {
          nxt = (i < n_toks ? toks[i + 1] : "")
          if (nxt == "off" || nxt == "0" || nxt == "false" || nxt == "disabled") {
            fa = "false"
            i++
          } else {
            fa = "true"
            if (nxt == "on" || nxt == "1" || nxt == "true" || nxt == "enabled") i++
          }
        } else if (t ~ /^(--flash-attn|-fa)=/) {
          val = substr(t, index(t, "=") + 1)
          if (val == "off" || val == "0" || val == "false" || val == "disabled") fa = "false"
          else fa = "true"
        } else if (t == "--spec-type") {
          rnxt = (i < raw_n ? rtoks[i + 1] : "")
          if (rnxt != "") {
            spec_cli = "cli:--spec-type=" rnxt
            i++
          }
        } else if (t ~ /^--spec-type=/) {
          rval = substr(rt, index(rt, "=") + 1)
          if (rval != "") spec_cli = "cli:--spec-type=" rval
        }
      }
      kv = ""; kv_cnt = 0
      ls = ""; ls_cnt = 0
      spec = ""; spec_cnt = 0
      cg = ""; cg_cnt = 0
    }
    {
      line = trim($0)
      if (line == "") next
      low = tolower(line)
      if (low ~ /flash[_ -]?attn/) {
        if (low ~ /flash[_ -]?attn(_type)?[[:space:]]*[:=][[:space:]]*(1|true|on|enabled|auto[[:space:]]*\(enabled\))/) fa = "true"
        else if (low ~ /flash[_ -]?attn(_type)?[[:space:]]*[:=][[:space:]]*(0|false|off|disabled|auto[[:space:]]*\(disabled\))/) fa = "false"
      }
      if (kv_cnt < 4 && low ~ /(kv buffer|kv_cache|kv cache|cache_type|-ctk|type_k[[:space:]]*=|llama_memory_hybrid|llama_memory_recurrent|llama_memory_breakdown_print|rs buffer|kv self)/) {
        kv = (kv == "" ? line : kv " | " line)
        kv_cnt++
      }
      if (ls_cnt < 4 && low ~ /(split[-_ ]mode|layer split|offloaded|pipeline|model buffer size|ggml_cuda_init: found|device [0-9]+:)/) {
        ls = (ls == "" ? line : ls " | " line)
        ls_cnt++
      }
      if (spec_cnt < 2 && low ~ /(speculative|spec_type|ngram[-_ ]mod|ngram[-_ ]cache|draft|nextn|mtp)/) {
        spec = (spec == "" ? line : spec " | " line)
        spec_cnt++
      }
      if (cg_cnt < 2 && low ~ /(cuda[_ ]graph|use_graphs|graph_reserve|compute buffer size)/) {
        cg = (cg == "" ? line : cg " | " line)
        cg_cnt++
      }
    }
    END {
      if (spec == "" && spec_cli != "") spec = spec_cli
      printf "{\"flash_attn\":%s,\"kv_cache\":\"%s\",\"layer_split\":\"%s\",\"speculative_init\":\"%s\",\"cuda_graphs\":\"%s\"}",
        fa, esc(kv), esc(ls), esc(spec), esc(cg)
    }
  ' "$log_file"
}

LOG_HINTS_JSON="$(parse_log_hints_json "$FIRST_LOG")"

read_timings_tokens() {
  local resp_file="$1" idx pn cn
  if [[ ! -s "$resp_file" ]]; then
    printf '0\t0\n'
    return 0
  fi
  idx="$(parse_json_file "$resp_file" 2>/dev/null || true)"
  if [[ -z "$idx" ]]; then
    printf '0\t0\n'
    return 0
  fi
  pn="$(json_get "$idx" "timings.prompt_n")"
  cn="$(json_get "$idx" "timings.cache_n")"
  [[ "$pn" =~ ^[0-9]+$ ]] || pn=0
  [[ "$cn" =~ ^[0-9]+$ ]] || cn=0
  printf '%d\t%d\n' "$pn" "$cn"
}

# Parse nsys stats CSV output with pure awk.
parse_nsys_csv_json() {
  local csv_file="$1" rep_path="$2" wall_ms="${3:-1}" prompt_n="${4:-0}" cache_n="${5:-0}"
  [[ "$wall_ms" =~ ^[0-9]+$ ]] || wall_ms=1
  if (( wall_ms < 1 )); then wall_ms=1; fi
  [[ "$prompt_n" =~ ^[0-9]+$ ]] || prompt_n=0
  [[ "$cache_n" =~ ^[0-9]+$ ]] || cache_n=0
  local kernels_tsv="${TMP_DIR}/nsys_kernels.tsv"
  local meta_file="${TMP_DIR}/nsys_meta.tsv"
  : > "$kernels_tsv"
  : > "$meta_file"

  awk -v kout="$kernels_tsv" -v mout="$meta_file" '
    function csv_split(line, arr,   i, n, len, c, inq, fld) {
      delete arr
      n = 0
      len = length(line)
      inq = 0
      fld = ""
      for (i = 1; i <= len; i++) {
        c = substr(line, i, 1)
        if (inq) {
          if (c == "\"") {
            if (i < len && substr(line, i + 1, 1) == "\"") {
              fld = fld "\""
              i++
            } else {
              inq = 0
            }
          } else {
            fld = fld c
          }
        } else {
          if (c == "\"") {
            inq = 1
          } else if (c == ",") {
            n++
            arr[n] = fld
            fld = ""
          } else {
            fld = fld c
          }
        }
      }
      n++
      arr[n] = fld
      return n
    }
    function trim(s) {
      gsub(/^[[:space:]]+|[[:space:]]+$/, "", s)
      gsub(/\r/, "", s)
      return s
    }
    BEGIN {
      section = ""
      col_pct = 0; col_tot = 0; col_inst = 0; col_name = 0; col_op = 0
      htod = 0; dtoh = 0; dtod = 0
      graph_calls = 0; launch_calls = 0
      kern_sum = 0
    }
    {
      line = $0
      gsub(/\r/, "", line)
      if (trim(line) == "") { next }
      nf = csv_split(line, f)
      for (i = 1; i <= nf; i++) f[i] = trim(f[i])

      # Detect section headers by column names
      if (f[1] == "Time (%)") {
        section = ""
        col_pct = 1; col_tot = 0; col_inst = 0; col_name = 0; col_op = 0
        for (i = 1; i <= nf; i++) {
          if (f[i] ~ /^Total Time/) col_tot = i
          else if (f[i] == "Instances" || f[i] == "Num Calls" || f[i] == "Count") col_inst = i
          else if (f[i] == "Name") col_name = i
          else if (f[i] == "Operation") col_op = i
        }
        if (col_op > 0) section = "mem"
        else if (col_inst > 0 && f[col_inst] == "Instances") section = "kern"
        else if (col_inst > 0 && f[col_inst] == "Num Calls") section = "api"
        else if (prev_section != "") section = prev_section
        else if (col_name > 0) section = "kern"
        next
      }
      if (line ~ /cuda_gpu_kern_sum/) { prev_section = "kern"; next }
      if (line ~ /cuda_gpu_mem_time_sum/) { prev_section = "mem"; next }
      if (line ~ /cuda_api_sum/) { prev_section = "api"; next }

      if (section == "" || col_tot == 0) next
      if (f[1] !~ /^[0-9]+(\.[0-9]+)?$/) next

      pct = f[col_pct] + 0
      tot = f[col_tot] + 0
      inst = (col_inst > 0 ? f[col_inst] + 0 : 0)

      if (section == "kern" && col_name > 0) {
        name = f[col_name]
        gsub(/\t/, " ", name)
        kern_sum += tot
        printf "%.0f\t%.2f\t%.0f\t%s\n", tot, pct, inst, name > kout
      } else if (section == "mem" && col_op > 0) {
        op = tolower(f[col_op])
        if (op ~ /htod|host to device|host-to-device/) htod += tot
        else if (op ~ /dtoh|device to host|device-to-host/) dtoh += tot
        else if (op ~ /dtod|device to device|device-to-device/) dtod += tot
      } else if (section == "api" && col_name > 0) {
        aname = f[col_name]
        if (aname ~ /^cudaGraphLaunch/) graph_calls += inst
        else if (aname ~ /^cudaLaunchKernel/) launch_calls += inst
      }
    }
    END {
      printf "%.0f\t%.0f\t%.0f\t%.0f\t%.0f\t%.0f\n", htod, dtoh, dtod, graph_calls, launch_calls, kern_sum > mout
    }
  ' "$csv_file"

  local htod dtoh dtod graph_calls launch_calls kern_sum ratio kw_ratio eager top_kernels_json
  IFS=$'\t' read -r htod dtoh dtod graph_calls launch_calls kern_sum < "$meta_file"
  htod="${htod:-0}"
  dtoh="${dtoh:-0}"
  dtod="${dtod:-0}"
  graph_calls="${graph_calls:-0}"
  launch_calls="${launch_calls:-0}"
  kern_sum="${kern_sum:-0}"

  if (( launch_calls > 0 )); then
    ratio="$(awk -v g="$graph_calls" -v l="$launch_calls" 'BEGIN { printf "%.4f", g / l }')"
  else
    ratio="0"
  fi
  kw_ratio="$(awk -v k="$kern_sum" -v w="$wall_ms" 'BEGIN { printf "%.4f", k / (w * 1000000.0) }')"
  if (( graph_calls == 0 && launch_calls > 0 )); then
    eager="true"
  else
    eager="false"
  fi

  if [[ -s "$kernels_tsv" ]]; then
    top_kernels_json="$(sort -t$'\t' -k1,1nr "$kernels_tsv" | head -n 15 | awk -F '\t' '
      function esc(s) { gsub(/\\/, "\\\\", s); gsub(/"/, "\\\"", s); return s }
      BEGIN { printf "["; c = 0 }
      NF >= 4 {
        if (c > 0) printf ","
        printf "{\"name\":\"%s\",\"total_ns\":%s,\"pct_time\":%s,\"instances\":%s}", esc($4), $1, $2, $3
        c++
      }
      END { printf "]" }
    ')"
  else
    top_kernels_json="[]"
  fi

  printf '{"enabled":true,"report_path":"%s","capture_wall_ms":%s,"gpu_kernel_sum_ns":%s,"kernel_to_wall_ratio":%s,"prompt_n":%d,"cache_n":%d,"top_kernels":%s,"memory_transfers":{"htod_ns":%s,"dtoh_ns":%s,"dtod_ns":%s},"cuda_graphs":{"cuda_graph_launch_calls":%s,"cuda_launch_kernel_calls":%s,"graph_to_kernel_ratio":%s,"eager_fallback":%s}}' \
    "$(json_escape "$rep_path")" "$wall_ms" "$kern_sum" "$kw_ratio" "$prompt_n" "$cache_n" "$top_kernels_json" "$htod" "$dtoh" "$dtod" "$graph_calls" "$launch_calls" "$ratio" "$eager"
}

NSYS_JSON=""
run_nsys=0
nsys_skip_reason=""
case "$NSYS_MODE" in
  on)
    run_nsys=1
    ;;
  off)
    run_nsys=0
    nsys_skip_reason="disabled_by_flag"
    ;;
  auto)
    if command -v nsys >/dev/null 2>&1 && command -v nvidia-smi >/dev/null 2>&1; then
      run_nsys=1
    else
      run_nsys=0
      nsys_skip_reason="nsys_or_nvidia_smi_missing"
    fi
    ;;
esac

if [[ $run_nsys -eq 1 ]]; then
  stop_server
  start_dmon_phase "$DMON_PHASE_LOG" 0
  nsys_ub=""
  if [[ ${#UBATCHES[@]} -gt 0 ]]; then
    nsys_ub="${UBATCHES[0]}"
  fi
  build_server_args "$nsys_ub"
  : > "$NSYS_SERVER_LOG"
  NSYS_SESSION="kgrun-prof-$$"
  NSYS_SESSION_ACTIVE=1
  if command -v setsid >/dev/null 2>&1; then
    setsid env CUDA_VISIBLE_DEVICES="${CUDA_DEVS:-0}" \
      nsys launch --trace=cuda --cuda-graph-trace=node --session-new="$NSYS_SESSION" \
      "$LLAMA_BIN" "${SERVER_ARGS[@]}" </dev/null >> "$NSYS_SERVER_LOG" 2>&1 &
    NSYS_PID=$!
    NSYS_PID_IS_PG=1
  else
    env CUDA_VISIBLE_DEVICES="${CUDA_DEVS:-0}" \
      nsys launch --trace=cuda --cuda-graph-trace=node --session-new="$NSYS_SESSION" \
      "$LLAMA_BIN" "${SERVER_ARGS[@]}" </dev/null >> "$NSYS_SERVER_LOG" 2>&1 &
    NSYS_PID=$!
    NSYS_PID_IS_PG=0
  fi

  prefill_wall_ms=1
  decode_wall_ms=1
  prefill_prompt_n=0
  prefill_cache_n=0
  decode_prompt_n=0
  decode_cache_n=0
  prefill_err=""
  decode_err=""
  if wait_for_health "$NSYS_PID" "$NSYS_SERVER_LOG"; then
    # Warmup excludes model load and CUDA graph capture from subsequent nsys windows.
    write_prompt_payload 128 4 "$REQ_FILE" "true"
    : > "$RESP_FILE"
    curl -fsS --max-time 120 -H "Content-Type: application/json" -d @"$REQ_FILE" "$CHAT_URL" > "$RESP_FILE" 2>> "$NSYS_SERVER_LOG" || true

    # Isolated prefill capture (uncached prompt, 1 output token).
    write_prompt_payload 512 1 "$REQ_FILE" "false"
    : > "$RESP_FILE"
    if nsys start --session="$NSYS_SESSION" --force-overwrite=true -o "$NSYS_PREFILL_BASE" >> "$NSYS_SERVER_LOG" 2>&1; then
      p_t0="$(now_ms)"
      if ! curl -fsS --max-time 120 -H "Content-Type: application/json" -d @"$REQ_FILE" "$CHAT_URL" > "$RESP_FILE" 2>> "$NSYS_SERVER_LOG"; then
        prefill_err="nsys_request_failed"
      fi
      p_t1="$(now_ms)"
      prefill_wall_ms="$(elapsed_ms "$p_t0" "$p_t1")"
      if (( prefill_wall_ms < 1 )); then prefill_wall_ms=1; fi
      IFS=$'\t' read -r prefill_prompt_n prefill_cache_n <<< "$(read_timings_tokens "$RESP_FILE")"
      if ! nsys stop --session="$NSYS_SESSION" >> "$NSYS_SERVER_LOG" 2>&1; then
        if [[ -z "$prefill_err" ]]; then prefill_err="nsys_stop_failed"; fi
      fi
    else
      prefill_err="nsys_start_failed"
    fi

    # Isolated decode capture (cached prompt, 32 output tokens).
    write_prompt_payload 512 32 "$REQ_FILE" "true"
    : > "$RESP_FILE"
    if nsys start --session="$NSYS_SESSION" --force-overwrite=true -o "$NSYS_DECODE_BASE" >> "$NSYS_SERVER_LOG" 2>&1; then
      d_t0="$(now_ms)"
      if ! curl -fsS --max-time 120 -H "Content-Type: application/json" -d @"$REQ_FILE" "$CHAT_URL" > "$RESP_FILE" 2>> "$NSYS_SERVER_LOG"; then
        decode_err="nsys_request_failed"
      fi
      d_t1="$(now_ms)"
      decode_wall_ms="$(elapsed_ms "$d_t0" "$d_t1")"
      if (( decode_wall_ms < 1 )); then decode_wall_ms=1; fi
      IFS=$'\t' read -r decode_prompt_n decode_cache_n <<< "$(read_timings_tokens "$RESP_FILE")"
      if ! nsys stop --session="$NSYS_SESSION" >> "$NSYS_SERVER_LOG" 2>&1; then
        if [[ -z "$decode_err" ]]; then decode_err="nsys_stop_failed"; fi
      fi
    else
      decode_err="nsys_start_failed"
    fi
  else
    prefill_err="nsys_health_failed"
    decode_err="nsys_health_failed"
  fi

  nsys shutdown --session="$NSYS_SESSION" --kill=sigterm >> "$NSYS_SERVER_LOG" 2>&1 || true
  NSYS_SESSION_ACTIVE=0
  stop_pid "$NSYS_PID" 250 "$NSYS_PID_IS_PG"
  NSYS_PID=""
  NSYS_PID_IS_PG=0
  stop_dmon_phase

  prefill_ok=0
  if [[ -n "$prefill_err" ]]; then
    prefill_json="$(printf '{"enabled":false,"reason":"%s","prompt_n":%d,"cache_n":%d}' "$(json_escape "$prefill_err")" "$prefill_prompt_n" "$prefill_cache_n")"
    tail -n 20 "$NSYS_SERVER_LOG" >&2 || true
  elif [[ -f "$NSYS_PREFILL_REP" ]]; then
    if nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum --format csv "$NSYS_PREFILL_REP" > "$NSYS_PREFILL_CSV" 2>> "$NSYS_SERVER_LOG"; then
      prefill_json="$(parse_nsys_csv_json "$NSYS_PREFILL_CSV" "$NSYS_PREFILL_REP" "$prefill_wall_ms" "$prefill_prompt_n" "$prefill_cache_n")"
      prefill_ok=1
    else
      prefill_json="$(printf '{"enabled":false,"reason":"nsys_stats_failed","prompt_n":%d,"cache_n":%d}' "$prefill_prompt_n" "$prefill_cache_n")"
      tail -n 20 "$NSYS_SERVER_LOG" >&2 || true
    fi
  else
    prefill_json="$(printf '{"enabled":false,"reason":"nsys_report_missing","prompt_n":%d,"cache_n":%d}' "$prefill_prompt_n" "$prefill_cache_n")"
    tail -n 20 "$NSYS_SERVER_LOG" >&2 || true
  fi

  decode_ok=0
  if [[ -n "$decode_err" ]]; then
    decode_json="$(printf '{"enabled":false,"reason":"%s","prompt_n":%d,"cache_n":%d}' "$(json_escape "$decode_err")" "$decode_prompt_n" "$decode_cache_n")"
    tail -n 20 "$NSYS_SERVER_LOG" >&2 || true
  elif [[ -f "$NSYS_DECODE_REP" ]]; then
    if nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum --format csv "$NSYS_DECODE_REP" > "$NSYS_DECODE_CSV" 2>> "$NSYS_SERVER_LOG"; then
      decode_json="$(parse_nsys_csv_json "$NSYS_DECODE_CSV" "$NSYS_DECODE_REP" "$decode_wall_ms" "$decode_prompt_n" "$decode_cache_n")"
      decode_ok=1
    else
      decode_json="$(printf '{"enabled":false,"reason":"nsys_stats_failed","prompt_n":%d,"cache_n":%d}' "$decode_prompt_n" "$decode_cache_n")"
      tail -n 20 "$NSYS_SERVER_LOG" >&2 || true
    fi
  else
    decode_json="$(printf '{"enabled":false,"reason":"nsys_report_missing","prompt_n":%d,"cache_n":%d}' "$decode_prompt_n" "$decode_cache_n")"
    tail -n 20 "$NSYS_SERVER_LOG" >&2 || true
  fi

  if [[ $decode_ok -eq 1 ]]; then
    primary_inner="${decode_json#\{}"
    primary_inner="${primary_inner%\}}"
    NSYS_JSON="$(printf '{"capture_mode":"interactive_isolated",%s,"prefill":%s,"decode":%s}' "$primary_inner" "$prefill_json" "$decode_json")"
  elif [[ $prefill_ok -eq 1 ]]; then
    primary_inner="${prefill_json#\{}"
    primary_inner="${primary_inner%\}}"
    NSYS_JSON="$(printf '{"capture_mode":"interactive_isolated",%s,"prefill":%s,"decode":%s}' "$primary_inner" "$prefill_json" "$decode_json")"
  else
    fail_reason="${decode_err:-${prefill_err:-nsys_report_missing}}"
    NSYS_JSON="$(printf '{"enabled":false,"capture_mode":"interactive_isolated","reason":"%s","prefill":%s,"decode":%s}' "$(json_escape "$fail_reason")" "$prefill_json" "$decode_json")"
  fi
else
  NSYS_JSON="$(printf '{"enabled":false,"capture_mode":"interactive_isolated","reason":"%s"}' "$(json_escape "$nsys_skip_reason")")"
fi

stop_dmon_phase

parse_dmon_json() {
  local dfile="$1"
  if [[ ! -s "$dfile" ]]; then
    printf '[]'
    return 0
  fi
  awk '
    BEGIN {
      col_gpu = 1; col_pwr = 2; col_gtemp = 3; col_sm = 5; col_mem = 6; col_mclk = 11; col_clk = 12
    }
    /^[[:space:]]*#/ {
      hdr = $0
      sub(/^[[:space:]]*#+[[:space:]]*/, "", hdr)
      gsub(/^[[:space:]]+|[[:space:]]+$/, "", hdr)
      if (tolower(hdr) ~ /(^|[[:space:]])gpu[[:space:]]+/) {
        nh = split(tolower(hdr), hcols, /[[:space:]]+/)
        cg = 0; cp = 0; ct = 0; cs = 0; cm = 0; cmc = 0; cc = 0
        for (i = 1; i <= nh; i++) {
          if (hcols[i] == "gpu") cg = i
          else if (hcols[i] == "pwr") cp = i
          else if (hcols[i] == "gtemp") ct = i
          else if (hcols[i] == "sm") cs = i
          else if (hcols[i] == "mem") cm = i
          else if (hcols[i] == "mclk") cmc = i
          else if (hcols[i] == "pclk") cc = i
        }
        if (cg > 0) col_gpu = cg
        if (cp > 0) col_pwr = cp
        if (ct > 0) col_gtemp = ct
        if (cs > 0) col_sm = cs
        if (cm > 0) col_mem = cm
        if (cmc > 0) col_mclk = cmc
        if (cc > 0) col_clk = cc
      }
      next
    }
    /^[[:space:]]*$/ { next }
    NF >= col_gpu && $(col_gpu) ~ /^[0-9]+$/ {
      g = $(col_gpu) + 0
      pwr  = (col_pwr   <= NF && $(col_pwr)   ~ /^[0-9]+(\.[0-9]+)?$/ ? $(col_pwr)   + 0 : -1)
      gt   = (col_gtemp <= NF && $(col_gtemp) ~ /^[0-9]+(\.[0-9]+)?$/ ? $(col_gtemp) + 0 : -1)
      sm   = (col_sm    <= NF && $(col_sm)    ~ /^[0-9]+(\.[0-9]+)?$/ ? $(col_sm)    + 0 : -1)
      mem  = (col_mem   <= NF && $(col_mem)   ~ /^[0-9]+(\.[0-9]+)?$/ ? $(col_mem)   + 0 : -1)
      mclk = (col_mclk  <= NF && $(col_mclk)  ~ /^[0-9]+(\.[0-9]+)?$/ ? $(col_mclk)  + 0 : -1)
      clk  = (col_clk   <= NF && $(col_clk)   ~ /^[0-9]+(\.[0-9]+)?$/ ? $(col_clk)   + 0 : -1)
      seen[g] = 1
      cnt[g]++
      if (sm >= 0) {
        sm_sum[g] += sm; sm_cnt[g]++
        if (sm > 0) sm_act[g]++
        if (!sm_has[g] || sm > sm_pk[g]) { sm_pk[g] = sm; sm_has[g] = 1 }
      }
      if (mem >= 0) {
        mem_sum[g] += mem; mem_cnt[g]++
        if (!mem_has[g] || mem > mem_pk[g]) { mem_pk[g] = mem; mem_has[g] = 1 }
      }
      if (pwr >= 0) {
        pwr_sum[g] += pwr; pwr_cnt[g]++
        if (!pwr_has[g] || pwr > pwr_pk[g]) { pwr_pk[g] = pwr; pwr_has[g] = 1 }
      }
      if (clk >= 0) {
        clk_sum[g] += clk; clk_cnt[g]++
        if (!clk_has[g] || clk > clk_pk[g]) { clk_pk[g] = clk; clk_has[g] = 1 }
      }
      if (gt >= 0) {
        gt_sum[g] += gt; gt_cnt[g]++
        if (!gt_has[g] || gt > gt_pk[g]) { gt_pk[g] = gt; gt_has[g] = 1 }
      }
      if (mclk >= 0) {
        mclk_sum[g] += mclk; mclk_cnt[g]++
        if (!mclk_has[g] || mclk > mclk_pk[g]) { mclk_pk[g] = mclk; mclk_has[g] = 1 }
      }
    }
    END {
      n = 0
      for (g in seen) { n++; gpus[n] = g + 0 }
      # Simple insertion sort by GPU index
      for (i = 2; i <= n; i++) {
        key = gpus[i]; j = i - 1
        while (j >= 1 && gpus[j] > key) { gpus[j + 1] = gpus[j]; j-- }
        gpus[j + 1] = key
      }
      printf "["
      for (i = 1; i <= n; i++) {
        g = gpus[i]
        if (i > 1) printf ","
        sm_avg = (sm_cnt[g] > 0 ? sm_sum[g] / sm_cnt[g] : 0)
        mem_avg = (mem_cnt[g] > 0 ? mem_sum[g] / mem_cnt[g] : 0)
        pwr_avg = (pwr_cnt[g] > 0 ? pwr_sum[g] / pwr_cnt[g] : 0)
        clk_avg = (clk_cnt[g] > 0 ? clk_sum[g] / clk_cnt[g] : 0)
        gt_avg = (gt_cnt[g] > 0 ? gt_sum[g] / gt_cnt[g] : 0)
        mclk_avg = (mclk_cnt[g] > 0 ? mclk_sum[g] / mclk_cnt[g] : 0)
        act_cnt = sm_act[g] + 0
        act_duty = (cnt[g] > 0 ? (100.0 * act_cnt / cnt[g]) : 0)
        printf "{\"gpu\":%d,\"sm_avg_pct\":%.2f,\"sm_peak_pct\":%.2f,\"mem_avg_pct\":%.2f,\"mem_peak_pct\":%.2f,\"power_avg_w\":%.2f,\"power_peak_w\":%.2f,\"sm_clock_avg_mhz\":%.2f,\"sm_clock_peak_mhz\":%.2f,\"gtemp_avg_c\":%.2f,\"gtemp_peak_c\":%.2f,\"mclk_avg_mhz\":%.2f,\"mclk_peak_mhz\":%.2f,\"active_samples\":%d,\"active_duty_pct\":%.2f,\"samples\":%d}",
          g, sm_avg, sm_pk[g] + 0, mem_avg, mem_pk[g] + 0, pwr_avg, pwr_pk[g] + 0, clk_avg, clk_pk[g] + 0, gt_avg, gt_pk[g] + 0, mclk_avg, mclk_pk[g] + 0, act_cnt, act_duty, cnt[g]
      }
      printf "]"
    }
  ' "$dfile"
}

DMON_ACTIVE_JSON="$(parse_dmon_json "$DMON_ACTIVE_LOG")"
DMON_OVERALL_JSON="$(parse_dmon_json "$DMON_OVERALL_LOG")"
if [[ "$DMON_ACTIVE_JSON" != "[]" ]]; then
  DMON_JSON="$DMON_ACTIVE_JSON"
else
  DMON_JSON="$DMON_OVERALL_JSON"
fi

NVSMI_AVAIL="false"
if command -v nvidia-smi >/dev/null 2>&1; then
  NVSMI_AVAIL="true"
fi
TOPO_JSON="$(capture_topo_json)"
HOST_JSON="$(capture_host_json)"
TOPO_INNER="${TOPO_JSON#\{}"
TOPO_INNER="${TOPO_INNER%\}}"
HARDWARE_PROFILE_JSON="$(printf '{"nvidia_smi_available":%s,%s,"gpus":%s,"host":%s,"pre_bench":%s,"post_bench":%s}' \
  "$NVSMI_AVAIL" "$TOPO_INNER" "$HW_PRE_GPUS_JSON" "$HOST_JSON" "$HW_PRE_GPUS_JSON" "$HW_POST_GPUS_JSON")"

BENCH_ARRAY_JSON="$(awk '
  BEGIN { printf "["; c = 0 }
  NF > 0 {
    if (c > 0) printf ","
    printf "%s", $0
    c++
  }
  END { printf "]" }
' "$BENCH_JSONL")"

TIMESTAMP_UTC="$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
OUT_TMP="${OUT_PATH}.tmp.$$"
printf '{"timestamp_utc":"%s","model_id":"%s","model_name":"%s","split_mode":"%s","kv_type":"%s","n_ctx":%s,"cuda_visible_devices":"%s","startup_vram":%s,"log_hints":%s,"benchmarks":%s,"nsys":%s,"dmon":%s,"dmon_active":%s,"dmon_overall":%s,"hardware_profile":%s}\n' \
  "$TIMESTAMP_UTC" \
  "$(json_escape "$MODEL_ID")" \
  "$(json_escape "$MODEL_NAME")" \
  "$(json_escape "$SPLIT_MODE")" \
  "$(json_escape "$MANIFEST_KV_TYPE")" \
  "$MANIFEST_CTX" \
  "$(json_escape "${CUDA_DEVS:-0}")" \
  "$STARTUP_VRAM_JSON" \
  "$LOG_HINTS_JSON" \
  "$BENCH_ARRAY_JSON" \
  "$NSYS_JSON" \
  "$DMON_JSON" \
  "$DMON_ACTIVE_JSON" \
  "$DMON_OVERALL_JSON" \
  "$HARDWARE_PROFILE_JSON" > "$OUT_TMP"
mv -f "$OUT_TMP" "$OUT_PATH"

printf 'Profile complete: model=%s out=%s\n' "$MODEL_ID" "$OUT_PATH"
printf '%-10s %-8s %-12s %-12s %-10s\n' 'CONTEXT' 'UBATCH' 'PP_TOK_S' 'TG_TOK_S' 'WALL_MS'
awk -F '[:,}]' '
  {
    ctx = ""; ub = "default"; pp = ""; tg = ""; wall = ""
    for (i = 1; i <= NF; i++) {
      if ($i ~ /"context_tokens"/) ctx = $(i + 1)
      else if ($i ~ /"ubatch"/) ub = $(i + 1)
      else if ($i ~ /"pp_tok_s"/) pp = $(i + 1)
      else if ($i ~ /"tg_tok_s"/) tg = $(i + 1)
      else if ($i ~ /"wall_ms"/) wall = $(i + 1)
    }
    if (ub == "null") ub = "default"
    printf "%-10s %-8s %-12s %-12s %-10s\n", ctx, ub, pp, tg, wall
  }
' "$BENCH_JSONL"
