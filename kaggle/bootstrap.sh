#!/usr/bin/env bash
set -euo pipefail

KGRUN_DIR="${KGRUN_DIR:-/tmp/kgrun}"
KGRUN_PORT="${KGRUN_PORT:-8080}"
KGRUN_HEALTH_WAIT_SECS="${KGRUN_HEALTH_WAIT_SECS:-120}"
KAGGLE_INPUT_DIR="${KAGGLE_INPUT_DIR:-/kaggle/input}"
KGRUN_REF="${KGRUN_REF:-main}"
KGRUN_MANIFEST_FILE="${KGRUN_MANIFEST_FILE:-}"
KGRUN_MANIFEST_URL="${KGRUN_MANIFEST_URL:-https://raw.githubusercontent.com/fantastic25hippo/kaggle/${KGRUN_REF}/kaggle/models.json}"
KGRUN_MODEL="${KGRUN_MODEL:-}"
KGRUN_CTX="${KGRUN_CTX:-}"
KGRUN_KV_TYPE="${KGRUN_KV_TYPE:-}"
KGRUN_STRICT_LOCAL_SHA="${KGRUN_STRICT_LOCAL_SHA:-0}"
KGRUN_TELEMETRY="${KGRUN_TELEMETRY:-0}"

mkdir -p "$KGRUN_DIR"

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

T_START_MS="$(now_ms)"

HEALTH_URL="http://127.0.0.1:${KGRUN_PORT}/health"
ACTIVE_FILE="${KGRUN_DIR}/active.env"
BIN_DIR="${KGRUN_DIR}/bin"
UNPACK_MARKER="${BIN_DIR}/.engine.unpacked"
ENGINE_TAR="${KGRUN_DIR}/engine.tar.gz"
ENGINE_MARKER="${KGRUN_DIR}/engine.tar.gz.sha256"
LOG_FILE="${KGRUN_DIR}/llama-server.log"
TELEMETRY_BOOT_FILE="${KGRUN_DIR}/telemetry_boot.json"
DMON_CSV="${KGRUN_DIR}/dmon.csv"
DMON_PID_FILE="${KGRUN_DIR}/dmon.pid"
DMON_ROTATOR_PID_FILE="${KGRUN_DIR}/dmon-rotator.pid"
DMON_FIFO="${KGRUN_DIR}/.dmon.fifo"
DMON_MAX_BYTES="${KGRUN_DMON_MAX_BYTES:-5242880}"
if [[ ! "$DMON_MAX_BYTES" =~ ^[0-9]+$ ]] || (( 10#$DMON_MAX_BYTES <= 0 )); then
  DMON_MAX_BYTES=5242880
fi

TMP_MANIFEST=""
cleanup() {
  if [[ -n "$TMP_MANIFEST" ]]; then
    rm -f "$TMP_MANIFEST"
  fi
}
trap cleanup EXIT

# Load manifest: explicit file, then script-adjacent file, then remote fetch (curl | bash).
SCRIPT_DIR=""
if [[ -n "${BASH_SOURCE[0]:-}" && -f "${BASH_SOURCE[0]}" ]]; then
  SCRIPT_DIR="$(dirname "${BASH_SOURCE[0]}")"
fi

if [[ -n "$KGRUN_MANIFEST_FILE" ]]; then
  if [[ ! -f "$KGRUN_MANIFEST_FILE" || ! -r "$KGRUN_MANIFEST_FILE" ]]; then
    printf 'error: manifest file is not readable: %s\n' "$KGRUN_MANIFEST_FILE" >&2
    exit 1
  fi
  MANIFEST_FILE="$KGRUN_MANIFEST_FILE"
elif [[ -n "$SCRIPT_DIR" && -r "${SCRIPT_DIR}/models.json" ]]; then
  MANIFEST_FILE="${SCRIPT_DIR}/models.json"
else
  TMP_MANIFEST="$(mktemp "${KGRUN_DIR}/.models.json.XXXXXX")"
  if ! curl -fsSL --retry 3 "$KGRUN_MANIFEST_URL" -o "$TMP_MANIFEST"; then
    printf 'error: failed to fetch manifest from %s\n' "$KGRUN_MANIFEST_URL" >&2
    exit 1
  fi
  MANIFEST_FILE="$TMP_MANIFEST"
fi

# General pure-awk JSON tokenizer/parser (handles pretty-printed and minified JSON).
JSON_INDEX="$(awk '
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
' "$MANIFEST_FILE")" || {
  printf 'error: invalid manifest JSON: %s\n' "$MANIFEST_FILE" >&2
  exit 1
}

manifest_get() {
  local key="$1"
  printf '%s\n' "$JSON_INDEX" | awk -F '\t' -v k="$key" '$1 == k { print substr($0, length($1) + 2); exit }'
}

manifest_has() {
  local key="$1"
  printf '%s\n' "$JSON_INDEX" | awk -F '\t' -v k="$key" '$1 == k { found = 1; exit } END { exit(found ? 0 : 1) }'
}

DEFAULT_MODEL="$(manifest_get default_model)"
if [[ -z "$DEFAULT_MODEL" ]]; then
  printf 'error: manifest missing default_model\n' >&2
  exit 1
fi
REQ_MODEL="${KGRUN_MODEL:-$DEFAULT_MODEL}"
if [[ ! "$REQ_MODEL" =~ ^[A-Za-z0-9._-]+$ ]] || [[ "$REQ_MODEL" == *".."* ]]; then
  printf 'error: invalid model id: %s\n' "$REQ_MODEL" >&2
  exit 1
fi
TARGET_IDX="$(printf '%s\n' "$JSON_INDEX" | awk -F '\t' -v id="$REQ_MODEL" '
  $1 ~ /^models\.[0-9]+\.id$/ {
    n = split($1, a, ".")
    if ($2 == id) { print a[2]; exit }
  }')"
if [[ -z "$TARGET_IDX" ]]; then
  printf 'error: model not found in manifest: %s\n' "$REQ_MODEL" >&2
  exit 1
fi

MODEL_ID="$(manifest_get "models.${TARGET_IDX}.id")"
MODEL_NAME="$(manifest_get "models.${TARGET_IDX}.name")"
MODEL_URL="$(manifest_get "models.${TARGET_IDX}.gguf_url")"
MODEL_SHA256="$(manifest_get "models.${TARGET_IDX}.gguf_sha256")"
MODEL_SIZE_BYTES="$(manifest_get "models.${TARGET_IDX}.gguf_size_bytes")"
MODEL_INPUT_PATH="$(manifest_get "models.${TARGET_IDX}.kaggle_input_path")"
MODEL_KAGGLE_DATASET="$(manifest_get "models.${TARGET_IDX}.kaggle_dataset")"
CUDA_DEVS="$(manifest_get "models.${TARGET_IDX}.cuda_visible_devices")"
SPLIT_MODE="$(manifest_get "models.${TARGET_IDX}.split_mode")"
MANIFEST_CTX="$(manifest_get "models.${TARGET_IDX}.n_ctx")"
MANIFEST_KV_TYPE="$(manifest_get "models.${TARGET_IDX}.kv_type")"

ENGINE_URL="$(manifest_get engine.url)"
ENGINE_SHA256="$(manifest_get engine.sha256)"
ENGINE_BINARY_SHA256="$(manifest_get engine.binary_sha256)"
ENGINE_INPUT_PATH="$(manifest_get engine.kaggle_input_path)"
ENGINE_BINARY_PATH="$(manifest_get engine.kaggle_binary_path)"
ENGINE_KAGGLE_DATASET="$(manifest_get engine.kaggle_dataset)"

EXTRA_ARGS=()
extra_idx=0
while manifest_has "models.${TARGET_IDX}.extra_args.${extra_idx}"; do
  EXTRA_ARGS+=("$(manifest_get "models.${TARGET_IDX}.extra_args.${extra_idx}")")
  extra_idx=$((extra_idx + 1))
done

EFFECTIVE_CTX="${KGRUN_CTX:-$MANIFEST_CTX}"
if [[ ! "$EFFECTIVE_CTX" =~ ^[0-9]+$ ]]; then
  printf 'error: invalid ctx value: %s (must be an integer >= 512)\n' "$EFFECTIVE_CTX" >&2
  exit 1
fi
if (( 10#$EFFECTIVE_CTX < 512 )); then
  printf 'error: invalid ctx value: %s (must be >= 512)\n' "$EFFECTIVE_CTX" >&2
  exit 1
fi
EFFECTIVE_KV="${KGRUN_KV_TYPE:-$MANIFEST_KV_TYPE}"
if [[ "$EFFECTIVE_KV" != "f16" ]]; then
  printf 'error: unsupported kv_type=%s (only f16 is allowed)\n' "$EFFECTIVE_KV" >&2
  exit 1
fi
if [[ "$SPLIT_MODE" != "none" && "$SPLIT_MODE" != "layer" ]]; then
  printf 'error: unsupported split_mode=%s (allowed: none, layer)\n' "$SPLIT_MODE" >&2
  exit 1
fi
if [[ -z "$ENGINE_URL" || -z "$ENGINE_SHA256" || -z "$MODEL_URL" || -z "$MODEL_SHA256" ]]; then
  printf 'error: manifest missing required engine/model url or sha256\n' >&2
  exit 1
fi

health_ok() {
  curl -fsS --max-time 2 "$HEALTH_URL" >/dev/null 2>&1
}

utc_now() {
  date -u '+%Y-%m-%dT%H:%M:%SZ'
}

json_escape() {
  local s="$1"
  s="${s//\\/\\\\}"
  s="${s//\"/\\\"}"
  s="${s//$'\r'/\\r}"
  s="${s//$'\n'/\\n}"
  s="${s//$'\t'/\\t}"
  printf '%s' "$s"
}

json_num_or_zero() {
  local v="$1"
  if [[ "$v" =~ ^[0-9]+$ ]]; then
    printf '%s' "$v"
  else
    printf '0'
  fi
}

LAST_GPUS_JSON="[]"

log_vram_snapshot() {
  local stage="$1"
  local ts cuda raw idx name used total driver free
  local gpus_json="" sep="" idx_num used_num free_num total_num name_esc driver_esc cuda_esc
  LAST_GPUS_JSON="[]"
  ts="$(utc_now)"

  if ! command -v nvidia-smi >/dev/null 2>&1; then
    printf '[kgrun-bootstrap] ts=%s event=vram_snapshot stage=%s status=skipped reason=nvidia_smi_absent\n' "$ts" "$stage" >> "$LOG_FILE"
    return 0
  fi

  cuda="$(nvidia-smi 2>/dev/null | awk '/CUDA Version:/ {for (i=1;i<=NF;i++) if ($i=="Version:" && $(i-1)=="CUDA") {print $(i+1); exit}}' || true)"
  if [[ -z "$cuda" ]]; then
    cuda="unknown"
  fi

  raw="$(nvidia-smi --query-gpu=index,name,memory.used,memory.total,driver_version,memory.free --format=csv,noheader,nounits 2>/dev/null || true)"
  if [[ -z "$raw" ]]; then
    printf '[kgrun-bootstrap] ts=%s event=vram_snapshot stage=%s status=unavailable\n' "$ts" "$stage" >> "$LOG_FILE"
    return 0
  fi

  cuda_esc="$(json_escape "$cuda")"
  while IFS=$'\037' read -r idx name used total driver free; do
    [[ -n "${idx}${name}${used}${total}${driver}" ]] || continue
    if [[ -z "$free" && "$used" =~ ^[0-9]+$ && "$total" =~ ^[0-9]+$ ]]; then
      free=$(( total - used ))
      if (( free < 0 )); then
        free=0
      fi
    fi
    printf '[kgrun-bootstrap] ts=%s event=vram_snapshot stage=%s gpu=%s name="%s" vram_used_mib=%s vram_total_mib=%s driver=%s cuda=%s\n' \
      "$ts" "$stage" "$idx" "$name" "$used" "$total" "$driver" "$cuda" >> "$LOG_FILE"
    idx_num="$(json_num_or_zero "$idx")"
    used_num="$(json_num_or_zero "$used")"
    free_num="$(json_num_or_zero "$free")"
    total_num="$(json_num_or_zero "$total")"
    name_esc="$(json_escape "$name")"
    driver_esc="$(json_escape "$driver")"
    gpus_json="${gpus_json}${sep}{\"index\":${idx_num},\"name\":\"${name_esc}\",\"vram_used_mib\":${used_num},\"vram_free_mib\":${free_num},\"vram_total_mib\":${total_num},\"driver\":\"${driver_esc}\",\"cuda\":\"${cuda_esc}\"}"
    sep=","
  done < <(printf '%s\n' "$raw" | awk -F ',' '
    /^[[:space:]]*$/ { next }
    NF >= 5 {
      for (i = 1; i <= NF; i++) gsub(/^[[:space:]]+|[[:space:]]+$/, "", $i)
      free = (NF >= 6 && $6 != "") ? $6 : ""
      printf "%s\037%s\037%s\037%s\037%s\037%s\n", $1, $2, $3, $4, $5, free
    }')
  LAST_GPUS_JSON="[${gpus_json}]"
  return 0
}

LAST_HARDWARE_PROFILE_JSON='{"nvidia_smi_available":false,"topo_matrix":"","topo_links":[],"gpus":[],"host":{"cpu_cores":0,"cpu_model":"","ram_total_mib":0,"ram_available_mib":0}}'

capture_hardware_profile_json() {
  local cpu_cores=0 cpu_model="" mem_total_mib=0 mem_avail_mib=0
  local host_json topo_raw topo_clean topo_esc topo_links hw_raw hw_gpus

  if [[ -r /proc/cpuinfo ]]; then
    cpu_model="$(awk -F ':' '/^model name[[:space:]]*:/ { v=$2; sub(/^[[:space:]]+/, "", v); sub(/[[:space:]]+$/, "", v); print v; exit }' /proc/cpuinfo 2>/dev/null || true)"
  fi
  cpu_cores="$(nproc 2>/dev/null || true)"
  if [[ ! "$cpu_cores" =~ ^[0-9]+$ ]] && [[ -r /proc/cpuinfo ]]; then
    cpu_cores="$(awk '/^processor[[:space:]]*:/ { c++ } END { print c+0 }' /proc/cpuinfo 2>/dev/null || printf '0')"
  fi
  cpu_cores="$(json_num_or_zero "$cpu_cores")"

  if [[ -r /proc/meminfo ]]; then
    mem_total_mib="$(awk '/^MemTotal:/ { printf "%d", int($2 / 1024); exit }' /proc/meminfo 2>/dev/null || printf '0')"
    mem_avail_mib="$(awk '/^MemAvailable:/ { printf "%d", int($2 / 1024); exit }' /proc/meminfo 2>/dev/null || printf '0')"
  fi
  mem_total_mib="$(json_num_or_zero "$mem_total_mib")"
  mem_avail_mib="$(json_num_or_zero "$mem_avail_mib")"

  host_json="{\"cpu_cores\":${cpu_cores},\"cpu_model\":\"$(json_escape "$cpu_model")\",\"ram_total_mib\":${mem_total_mib},\"ram_available_mib\":${mem_avail_mib}}"

  if ! command -v nvidia-smi >/dev/null 2>&1; then
    LAST_HARDWARE_PROFILE_JSON="{\"nvidia_smi_available\":false,\"topo_matrix\":\"\",\"topo_links\":[],\"gpus\":[],\"host\":${host_json}}"
    return 0
  fi

  topo_raw="$(nvidia-smi topo -m 2>/dev/null || true)"
  topo_clean="$(printf '%s' "$topo_raw" | awk '{ gsub(/\033\[[0-9;]*[A-Za-z]/, ""); gsub(/\r/, ""); print }')"
  topo_esc="$(json_escape "$topo_clean")"

  topo_links="$(printf '%s\n' "$topo_clean" | awk '
    /^Legend:/ { exit }
    {
      if (!saw_header && $1 ~ /^GPU[0-9]+$/) {
        if (NF >= 2 && $2 ~ /^GPU[0-9]+$/) {
          saw_header = 1
          for (i = 1; i <= NF; i++) {
            if ($i ~ /^GPU[0-9]+$/) {
              col_gpu[i + 1] = substr($i, 4) + 0
            }
          }
          next
        } else if (NF == 1) {
          next
        }
      }
      if ($1 ~ /^GPU[0-9]+$/) {
        row_idx = substr($1, 4) + 0
        for (i = 2; i <= NF; i++) {
          if (i in col_gpu) {
            col_idx = col_gpu[i]
            if (col_idx > row_idx) {
              link = $i
              gsub(/^[[:space:]]+|[[:space:]]+$/, "", link)
              if (link != "" && link != "X") {
                gsub(/\\/, "\\\\", link)
                gsub(/"/, "\\\"", link)
                printf "%s{\"gpu_a\":%d,\"gpu_b\":%d,\"link\":\"%s\"}", sep, row_idx, col_idx, link
                sep = ","
              }
            }
          }
        }
      }
    }')"

  hw_raw="$(nvidia-smi --query-gpu=index,name,pci.bus_id,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max,power.limit,power.default_limit,clocks.max.sm,clocks.max.mem,clocks.current.sm,clocks.current.mem,temperature.gpu,clocks_throttle_reasons.active,clocks_throttle_reasons.sw_power_cap,clocks_throttle_reasons.hw_thermal_slowdown,clocks_throttle_reasons.hw_power_brake_slowdown --format=csv,noheader,nounits 2>/dev/null || true)"

  hw_gpus="$(printf '%s\n' "$hw_raw" | awk -F ',' '
    function trim(s) {
      gsub(/^[[:space:]]+|[[:space:]]+$/, "", s)
      return s
    }
    function num_or_zero(v) {
      if (v ~ /^-?[0-9]+(\.[0-9]+)?$/) return v
      return "0"
    }
    function bool_active(v) {
      if (tolower(v) == "active") return "true"
      return "false"
    }
    function json_str(v) {
      if (v == "[N/A]" || v == "[Not Supported]" || v == "N/A") return ""
      gsub(/\\/, "\\\\", v)
      gsub(/"/, "\\\"", v)
      gsub(/\r/, "\\r", v)
      gsub(/\t/, "\\t", v)
      return v
    }
    /^[[:space:]]*$/ { next }
    NF >= 18 {
      for (i = 1; i <= 18; i++) f[i] = trim($i)
      printf "%s{\"index\":%s,\"name\":\"%s\",\"pci_bus_id\":\"%s\",\"pcie_gen_current\":%s,\"pcie_gen_max\":%s,\"pcie_width_current\":%s,\"pcie_width_max\":%s,\"power_limit_w\":%s,\"power_default_limit_w\":%s,\"clocks_max_sm_mhz\":%s,\"clocks_max_mem_mhz\":%s,\"clocks_current_sm_mhz\":%s,\"clocks_current_mem_mhz\":%s,\"temp_gpu_c\":%s,\"throttle_reasons_active\":\"%s\",\"throttle_sw_power_cap\":%s,\"throttle_hw_thermal\":%s,\"throttle_hw_power_brake\":%s}",
        sep,
        num_or_zero(f[1]),
        json_str(f[2]),
        json_str(f[3]),
        num_or_zero(f[4]),
        num_or_zero(f[5]),
        num_or_zero(f[6]),
        num_or_zero(f[7]),
        num_or_zero(f[8]),
        num_or_zero(f[9]),
        num_or_zero(f[10]),
        num_or_zero(f[11]),
        num_or_zero(f[12]),
        num_or_zero(f[13]),
        num_or_zero(f[14]),
        json_str(f[15]),
        bool_active(f[16]),
        bool_active(f[17]),
        bool_active(f[18])
      sep = ","
    }')"

  LAST_HARDWARE_PROFILE_JSON="{\"nvidia_smi_available\":true,\"topo_matrix\":\"${topo_esc}\",\"topo_links\":[${topo_links}],\"gpus\":[${hw_gpus}],\"host\":${host_json}}"
  return 0
}


is_dmon_pid() {
  local pid="$1" cmdline comm
  [[ "$pid" =~ ^[0-9]+$ ]] || return 1
  kill -0 "$pid" 2>/dev/null || return 1
  cmdline=""
  comm=""
  if [[ -r "/proc/$pid/cmdline" ]]; then
    cmdline="$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)"
  fi
  if [[ -r "/proc/$pid/comm" ]]; then
    comm="$(cat "/proc/$pid/comm" 2>/dev/null || true)"
  fi
  [[ "$cmdline" == *nvidia-smi* || "$comm" == *nvidia-smi* ]]
}

is_dmon_rotator_pid() {
  local pid="$1" cmdline
  [[ "$pid" =~ ^[0-9]+$ ]] || return 1
  kill -0 "$pid" 2>/dev/null || return 1
  cmdline=""
  if [[ -r "/proc/$pid/cmdline" ]]; then
    cmdline="$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)"
  fi
  [[ "$cmdline" == *kgrun-dmon-rotator* ]]
}

stop_dmon_logger() {
  local dpid="" rpid="" i
  if [[ -f "$DMON_PID_FILE" ]]; then
    dpid="$(cat "$DMON_PID_FILE" 2>/dev/null || true)"
    dpid="${dpid//[[:space:]]/}"
    if [[ -n "$dpid" ]] && is_dmon_pid "$dpid"; then
      kill -TERM "$dpid" 2>/dev/null || true
      i=0
      while (( i < 25 )); do
        if ! is_dmon_pid "$dpid"; then
          break
        fi
        sleep 0.1
        i=$((i + 1))
      done
      if is_dmon_pid "$dpid"; then
        kill -KILL "$dpid" 2>/dev/null || true
      fi
    fi
    rm -f "$DMON_PID_FILE"
  fi
  if [[ -f "$DMON_ROTATOR_PID_FILE" ]]; then
    rpid="$(cat "$DMON_ROTATOR_PID_FILE" 2>/dev/null || true)"
    rpid="${rpid//[[:space:]]/}"
    if [[ -n "$rpid" ]] && is_dmon_rotator_pid "$rpid"; then
      kill -TERM "$rpid" 2>/dev/null || true
      i=0
      while (( i < 25 )); do
        if ! is_dmon_rotator_pid "$rpid"; then
          break
        fi
        sleep 0.1
        i=$((i + 1))
      done
      if is_dmon_rotator_pid "$rpid"; then
        kill -KILL "$rpid" 2>/dev/null || true
      fi
    fi
    rm -f "$DMON_ROTATOR_PID_FILE"
  fi
  rm -f "$DMON_FIFO"
}

start_dmon_logger() {
  [[ "$KGRUN_TELEMETRY" == "1" ]] || return 0
  command -v nvidia-smi >/dev/null 2>&1 || return 0
  stop_dmon_logger
  local size=0 init_bytes=0 tmp_pid tmp_rpid
  if [[ -f "$DMON_CSV" ]]; then
    size="$(stat -Lc '%s' "$DMON_CSV" 2>/dev/null || true)"
    if [[ "$size" =~ ^[0-9]+$ ]] && (( size >= DMON_MAX_BYTES )); then
      mv -f "$DMON_CSV" "${DMON_CSV}.1"
    elif [[ "$size" =~ ^[0-9]+$ ]]; then
      init_bytes="$size"
    fi
  fi
  rm -f "$DMON_FIFO"
  mkfifo "$DMON_FIFO"
  nohup bash -c '
    out="$1"; rot="$2"; maxb="$3"; bytes="$4"; fifo="$5"
    while IFS= read -r line || [[ -n "$line" ]]; do
      printf "%s\n" "$line" >> "$out"
      bytes=$(( bytes + ${#line} + 1 ))
      if (( bytes >= maxb )); then
        mv -f "$out" "$rot"
        bytes=0
      fi
    done < "$fifo"
  ' kgrun-dmon-rotator "$DMON_CSV" "${DMON_CSV}.1" "$DMON_MAX_BYTES" "$init_bytes" "$DMON_FIFO" </dev/null >/dev/null 2>&1 &
  tmp_rpid="${KGRUN_DIR}/.dmon-rotator.pid.tmp.$$"
  printf '%s\n' "$!" > "$tmp_rpid"
  mv -f "$tmp_rpid" "$DMON_ROTATOR_PID_FILE"
  nohup nvidia-smi dmon -s pucm -d 1 -o DT </dev/null > "$DMON_FIFO" 2>/dev/null &
  tmp_pid="${KGRUN_DIR}/.dmon.pid.tmp.$$"
  printf '%s\n' "$!" > "$tmp_pid"
  mv -f "$tmp_pid" "$DMON_PID_FILE"
}

is_llama_pid() {
  local pid="$1" cmdline comm
  [[ "$pid" =~ ^[0-9]+$ ]] || return 1
  kill -0 "$pid" 2>/dev/null || return 1
  cmdline=""
  comm=""
  if [[ -r "/proc/$pid/cmdline" ]]; then
    cmdline="$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)"
  fi
  if [[ -r "/proc/$pid/comm" ]]; then
    comm="$(cat "/proc/$pid/comm" 2>/dev/null || true)"
  fi
  [[ "$cmdline" == *llama-server* || "$comm" == *llama-server* ]]
}

ACTIVE_PID=""
ACTIVE_MODEL=""
ACTIVE_CTX=""
ACTIVE_KV_TYPE=""
ACTIVE_SPLIT_MODE=""
ACTIVE_CUDA=""
ACTIVE_PORT=""
ACTIVE_ENGINE_SHA=""
ACTIVE_MODEL_SHA=""

load_active() {
  ACTIVE_PID=""
  ACTIVE_MODEL=""
  ACTIVE_CTX=""
  ACTIVE_KV_TYPE=""
  ACTIVE_SPLIT_MODE=""
  ACTIVE_CUDA=""
  ACTIVE_PORT=""
  ACTIVE_ENGINE_SHA=""
  ACTIVE_MODEL_SHA=""
  [[ -f "$ACTIVE_FILE" ]] || return 0
  local key val
  while IFS='=' read -r key val || [[ -n "$key" ]]; do
    case "$key" in
      PID) ACTIVE_PID="$val" ;;
      MODEL) ACTIVE_MODEL="$val" ;;
      CTX) ACTIVE_CTX="$val" ;;
      KV_TYPE) ACTIVE_KV_TYPE="$val" ;;
      SPLIT_MODE) ACTIVE_SPLIT_MODE="$val" ;;
      CUDA_VISIBLE_DEVICES) ACTIVE_CUDA="$val" ;;
      PORT) ACTIVE_PORT="$val" ;;
      ENGINE_SHA256) ACTIVE_ENGINE_SHA="$val" ;;
      MODEL_SHA256) ACTIVE_MODEL_SHA="$val" ;;
    esac
  done < "$ACTIVE_FILE"
}

active_matches() {
  [[ "$ACTIVE_MODEL" == "$MODEL_ID" ]] || return 1
  [[ "$ACTIVE_CTX" == "$EFFECTIVE_CTX" ]] || return 1
  [[ "$ACTIVE_KV_TYPE" == "$EFFECTIVE_KV" ]] || return 1
  [[ "$ACTIVE_SPLIT_MODE" == "$SPLIT_MODE" ]] || return 1
  [[ "$ACTIVE_CUDA" == "$CUDA_DEVS" ]] || return 1
  [[ "$ACTIVE_PORT" == "$KGRUN_PORT" ]] || return 1
  [[ "$ACTIVE_ENGINE_SHA" == "$ENGINE_SHA256" ]] || return 1
  [[ "$ACTIVE_MODEL_SHA" == "$MODEL_SHA256" ]] || return 1
  return 0
}

stop_active_server() {
  stop_dmon_logger
  local pid="$ACTIVE_PID" i
  if [[ -n "$pid" ]] && is_llama_pid "$pid"; then
    kill -TERM "$pid" 2>/dev/null || true
    i=0
    while (( i < 50 )); do
      if ! is_llama_pid "$pid"; then
        break
      fi
      sleep 0.2
      i=$((i + 1))
    done
    if is_llama_pid "$pid"; then
      kill -KILL "$pid" 2>/dev/null || true
    fi
  fi
  i=0
  while health_ok && (( i < 25 )); do
    sleep 0.2
    i=$((i + 1))
  done
}

if health_ok; then
  load_active
  if active_matches; then
    exit 0
  fi
  stop_active_server
  rm -f "$ACTIVE_FILE"
fi

mkdir -p "$KGRUN_DIR"

LAST_FETCH_SOURCE=""

fetch_verified() {
  local url="$1"
  local dest="$2"
  local expected_sha="$3"
  local marker="$4"
  LAST_FETCH_SOURCE=""

  if [[ -f "$marker" && -f "$dest" ]]; then
    local cached_sha
    cached_sha="$(awk 'NR==1 {print $1}' "$marker")"
    if [[ "$cached_sha" == "$expected_sha" ]]; then
      LAST_FETCH_SOURCE="cache"
      return 0
    fi
  fi

  local tmp_dir fifo tmp_dest hash_file hash_pid dl_rc hash_rc actual_sha
  tmp_dir="$(mktemp -d "${KGRUN_DIR}/.fetch.XXXXXX")"
  fifo="${tmp_dir}/stream.fifo"
  tmp_dest="${tmp_dir}/payload.part"
  hash_file="${tmp_dir}/sha256.out"

  mkfifo "$fifo"

  (sha256sum < "$fifo" | awk 'NR==1 {print $1}' > "$hash_file") &
  hash_pid=$!

  set +e
  curl -fL --retry 3 --silent --show-error "$url" | tee "$fifo" > "$tmp_dest"
  dl_rc=$?
  wait "$hash_pid"
  hash_rc=$?
  set -e

  rm -f "$fifo"

  if [[ $dl_rc -ne 0 || $hash_rc -ne 0 ]]; then
    rm -rf "$tmp_dir"
    printf 'error: download or hash failed for %s (dl_rc=%d hash_rc=%d)\n' "$dest" "$dl_rc" "$hash_rc" >&2
    exit 1
  fi

  actual_sha="$(awk 'NR==1 {print $1}' "$hash_file")"
  if [[ "$actual_sha" != "$expected_sha" ]]; then
    rm -rf "$tmp_dir"
    printf 'error: sha256 mismatch for %s (expected=%s actual=%s)\n' "$dest" "$expected_sha" "$actual_sha" >&2
    exit 1
  fi

  mv -f "$tmp_dest" "$dest"
  printf '%s\n' "$expected_sha" > "$marker"
  rm -rf "$tmp_dir"
  LAST_FETCH_SOURCE="hf"
}

valid_kaggle_handle() {
  local handle="$1"
  [[ "$handle" =~ ^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$ ]] || return 1
  [[ "$handle" != *".."* ]] || return 1
  return 0
}

automount_kaggle_dataset() {
  local handle="$1" dl_dir=""
  valid_kaggle_handle "$handle" || return 1
  command -v python3 >/dev/null 2>&1 || return 1
  dl_dir="$(python3 -c 'import sys, kagglehub; print(kagglehub.dataset_download(sys.argv[1]))' "$handle" 2>/dev/null || true)"
  if [[ -z "$dl_dir" || ! -d "$dl_dir" ]]; then
    return 1
  fi
  printf '%s\n' "$dl_dir"
}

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

find_kaggle_input() {
  find_file_under "$KAGGLE_INPUT_DIR" "$1" "$2"
}

resolve_local_input() {
  local rel_path="$1" url="$2" dataset="$3" found="" mounted=""
  found="$(find_kaggle_input "$rel_path" "$url" || true)"
  if [[ -n "$found" ]]; then
    printf '%s\n' "$found"
    return 0
  fi
  if [[ -n "$dataset" ]]; then
    mounted="$(automount_kaggle_dataset "$dataset" || true)"
    if [[ -n "$mounted" ]]; then
      found="$(find_file_under "$mounted" "$rel_path" "$url" || true)"
      if [[ -n "$found" ]]; then
        printf '%s\n' "$found"
        return 0
      fi
    fi
    found="$(find_kaggle_input "$rel_path" "$url" || true)"
    if [[ -n "$found" ]]; then
      printf '%s\n' "$found"
      return 0
    fi
  fi
  return 1
}

LOCAL_ENGINE_KIND=""
LOCAL_ENGINE_PATH=""

resolve_local_engine() {
  LOCAL_ENGINE_KIND=""
  LOCAL_ENGINE_PATH=""
  local found="" mounted=""

  if [[ -n "$ENGINE_INPUT_PATH" || -n "$ENGINE_URL" ]]; then
    found="$(find_kaggle_input "$ENGINE_INPUT_PATH" "$ENGINE_URL" || true)"
    if [[ -n "$found" ]]; then
      LOCAL_ENGINE_KIND="tarball"
      LOCAL_ENGINE_PATH="$found"
      return 0
    fi
  fi

  if [[ -n "$ENGINE_BINARY_PATH" ]]; then
    found="$(find_kaggle_input "$ENGINE_BINARY_PATH" "" || true)"
    if [[ -n "$found" ]]; then
      LOCAL_ENGINE_KIND="binary"
      LOCAL_ENGINE_PATH="$found"
      return 0
    fi
  fi

  if [[ -n "$ENGINE_KAGGLE_DATASET" ]]; then
    mounted="$(automount_kaggle_dataset "$ENGINE_KAGGLE_DATASET" || true)"
    if [[ -n "$mounted" ]]; then
      if [[ -n "$ENGINE_INPUT_PATH" || -n "$ENGINE_URL" ]]; then
        found="$(find_file_under "$mounted" "$ENGINE_INPUT_PATH" "$ENGINE_URL" || true)"
        if [[ -n "$found" ]]; then
          LOCAL_ENGINE_KIND="tarball"
          LOCAL_ENGINE_PATH="$found"
          return 0
        fi
      fi
      if [[ -n "$ENGINE_BINARY_PATH" ]]; then
        found="$(find_file_under "$mounted" "$ENGINE_BINARY_PATH" "" || true)"
        if [[ -n "$found" ]]; then
          LOCAL_ENGINE_KIND="binary"
          LOCAL_ENGINE_PATH="$found"
          return 0
        fi
      fi
    fi

    if [[ -n "$ENGINE_INPUT_PATH" || -n "$ENGINE_URL" ]]; then
      found="$(find_kaggle_input "$ENGINE_INPUT_PATH" "$ENGINE_URL" || true)"
      if [[ -n "$found" ]]; then
        LOCAL_ENGINE_KIND="tarball"
        LOCAL_ENGINE_PATH="$found"
        return 0
      fi
    fi
    if [[ -n "$ENGINE_BINARY_PATH" ]]; then
      found="$(find_kaggle_input "$ENGINE_BINARY_PATH" "" || true)"
      if [[ -n "$found" ]]; then
        LOCAL_ENGINE_KIND="binary"
        LOCAL_ENGINE_PATH="$found"
        return 0
      fi
    fi
  fi

  return 1
}

verify_local_file() {
  local src_path="$1" expected_sha="$2" marker="$3"
  local stat_sig marker_existing actual_sha
  stat_sig="$(stat -Lc '%s:%Y' "$src_path" 2>/dev/null || true)"
  if [[ -f "$marker" ]]; then
    marker_existing="$(cat "$marker" 2>/dev/null || true)"
    if [[ "$marker_existing" == "${expected_sha} ${stat_sig} ${src_path}" ]]; then
      return 0
    fi
  fi
  actual_sha="$(sha256sum < "$src_path" | awk 'NR==1 {print $1}')"
  if [[ "$actual_sha" != "$expected_sha" ]]; then
    printf 'error: sha256 mismatch for %s (expected=%s actual=%s)\n' "$src_path" "$expected_sha" "$actual_sha" >&2
    exit 1
  fi
  mkdir -p "$(dirname "$marker")"
  printf '%s %s %s\n' "$expected_sha" "$stat_sig" "$src_path" > "$marker"
}

verify_local_gguf_fast() {
  local src_path="$1" expected_size="$2" marker="$3"
  local actual_size magic_hex stat_sig

  if [[ -n "$expected_size" ]]; then
    if [[ ! "$expected_size" =~ ^[0-9]+$ ]]; then
      printf 'error: invalid gguf_size_bytes value in manifest: %s\n' "$expected_size" >&2
      exit 1
    fi
    actual_size="$(stat -Lc '%s' "$src_path" 2>/dev/null || true)"
    if [[ -z "$actual_size" || "$actual_size" != "$expected_size" ]]; then
      printf 'error: size mismatch for %s (expected=%s actual=%s)\n' "$src_path" "$expected_size" "${actual_size:-unknown}" >&2
      exit 1
    fi
  fi

  if ! magic_hex="$(od -An -tx1 -N4 "$src_path" 2>/dev/null | tr -d ' \t\r\n')"; then
    printf 'error: failed to read magic header for %s\n' "$src_path" >&2
    exit 1
  fi
  if [[ "$magic_hex" != "47475546" ]]; then
    printf 'error: invalid GGUF magic header for %s (got=%s)\n' "$src_path" "${magic_hex:-empty}" >&2
    exit 1
  fi

  stat_sig="$(stat -Lc '%s:%Y' "$src_path" 2>/dev/null || true)"
  mkdir -p "$(dirname "$marker")"
  printf '%s %s %s fast\n' "$MODEL_SHA256" "$stat_sig" "$src_path" > "$marker"
}

MODEL_CACHE_DIR="${KGRUN_DIR}/models/${MODEL_ID}"
MODEL_CACHE_PATH="${MODEL_CACHE_DIR}/model.gguf"
MODEL_FETCH_MARKER="${MODEL_CACHE_DIR}/model.gguf.sha256"
MODEL_INPUT_MARKER="${MODEL_CACHE_DIR}/input.verified"

T_ENGINE_START_MS="$(now_ms)"
ENGINE_SOURCE=""
need_unpack=1
if [[ -f "$UNPACK_MARKER" && -d "$BIN_DIR" ]]; then
  unpacked_sha="$(awk 'NR==1 {print $1}' "$UNPACK_MARKER")"
  existing_bin="$(find "$BIN_DIR" -type f -name llama-server | awk 'NR==1')"
  if [[ -n "$existing_bin" ]] && { [[ "$unpacked_sha" == "$ENGINE_SHA256" ]] || { [[ -n "$ENGINE_BINARY_SHA256" ]] && [[ "$unpacked_sha" == "$ENGINE_BINARY_SHA256" ]]; }; }; then
    need_unpack=0
    ENGINE_SOURCE="cache"
  fi
fi

if [[ $need_unpack -eq 1 ]]; then
  ENGINE_TAR_SRC=""
  resolve_local_engine || true
  if [[ "$LOCAL_ENGINE_KIND" == "tarball" && -n "$LOCAL_ENGINE_PATH" ]]; then
    mkdir -p "$KGRUN_DIR"
    verify_local_file "$LOCAL_ENGINE_PATH" "$ENGINE_SHA256" "${KGRUN_DIR}/engine.local.verified"
    ENGINE_TAR_SRC="$LOCAL_ENGINE_PATH"
    ENGINE_SOURCE="kaggle_input"
    rm -rf "$BIN_DIR"
    mkdir -p "$BIN_DIR"
    tar -xzf "$ENGINE_TAR_SRC" -C "$BIN_DIR"
    printf '%s\n' "$ENGINE_SHA256" > "$UNPACK_MARKER"
  elif [[ "$LOCAL_ENGINE_KIND" == "binary" && -n "$LOCAL_ENGINE_PATH" ]]; then
    if [[ -z "$ENGINE_BINARY_SHA256" ]]; then
      printf 'error: manifest missing engine.binary_sha256 for unpacked binary %s\n' "$LOCAL_ENGINE_PATH" >&2
      exit 1
    fi
    mkdir -p "$KGRUN_DIR"
    verify_local_file "$LOCAL_ENGINE_PATH" "$ENGINE_BINARY_SHA256" "${KGRUN_DIR}/engine.binary.local.verified"
    rm -rf "$BIN_DIR"
    mkdir -p "$BIN_DIR"
    bin_src_dir="$(dirname "$LOCAL_ENGINE_PATH")"
    cp -a "$LOCAL_ENGINE_PATH" "${BIN_DIR}/llama-server"
    shopt -s nullglob
    for so_file in "${bin_src_dir}"/*.so*; do
      [[ -e "$so_file" || -L "$so_file" ]] || continue
      cp -a "$so_file" "${BIN_DIR}/"
    done
    shopt -u nullglob
    chmod +x "${BIN_DIR}/llama-server"
    printf '%s\n' "$ENGINE_BINARY_SHA256" > "$UNPACK_MARKER"
    ENGINE_SOURCE="kaggle_input"
  else
    fetch_verified "$ENGINE_URL" "$ENGINE_TAR" "$ENGINE_SHA256" "$ENGINE_MARKER"
    ENGINE_TAR_SRC="$ENGINE_TAR"
    ENGINE_SOURCE="$LAST_FETCH_SOURCE"
    rm -rf "$BIN_DIR"
    mkdir -p "$BIN_DIR"
    tar -xzf "$ENGINE_TAR_SRC" -C "$BIN_DIR"
    printf '%s\n' "$ENGINE_SHA256" > "$UNPACK_MARKER"
  fi
fi

LLAMA_BIN="$(find "$BIN_DIR" -type f -name llama-server | awk 'NR==1')"
if [[ -z "$LLAMA_BIN" ]]; then
  printf 'error: llama-server binary not found under %s\n' "$BIN_DIR" >&2
  exit 1
fi
chmod +x "$LLAMA_BIN"
T_ENGINE_END_MS="$(now_ms)"
ENGINE_MS="$(elapsed_ms "$T_ENGINE_START_MS" "$T_ENGINE_END_MS")"

mkdir -p "$MODEL_CACHE_DIR"
MODEL_SOURCE=""
T_MODEL_RESOLVE_START_MS="$(now_ms)"
local_model="$(resolve_local_input "$MODEL_INPUT_PATH" "$MODEL_URL" "$MODEL_KAGGLE_DATASET" || true)"
T_MODEL_RESOLVE_END_MS="$(now_ms)"
MODEL_RESOLVE_MS="$(elapsed_ms "$T_MODEL_RESOLVE_START_MS" "$T_MODEL_RESOLVE_END_MS")"

T_MODEL_VERIFY_START_MS="$(now_ms)"
if [[ -n "$local_model" ]]; then
  if [[ "$KGRUN_STRICT_LOCAL_SHA" == "1" ]]; then
    verify_local_file "$local_model" "$MODEL_SHA256" "$MODEL_INPUT_MARKER"
  else
    verify_local_gguf_fast "$local_model" "$MODEL_SIZE_BYTES" "$MODEL_INPUT_MARKER"
  fi
  MODEL_PATH="$local_model"
  MODEL_SOURCE="kaggle_input"
else
  fetch_verified "$MODEL_URL" "$MODEL_CACHE_PATH" "$MODEL_SHA256" "$MODEL_FETCH_MARKER"
  MODEL_PATH="$MODEL_CACHE_PATH"
  MODEL_SOURCE="$LAST_FETCH_SOURCE"
fi
T_MODEL_VERIFY_END_MS="$(now_ms)"
MODEL_VERIFY_MS="$(elapsed_ms "$T_MODEL_VERIFY_START_MS" "$T_MODEL_VERIFY_END_MS")"

export LD_LIBRARY_PATH="$(dirname "$LLAMA_BIN")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

SERVER_ARGS=(
  --host 127.0.0.1
  --port "$KGRUN_PORT"
  -m "$MODEL_PATH"
  -ngl 99
  -c "$EFFECTIVE_CTX"
  -ctk "$EFFECTIVE_KV"
  -ctv "$EFFECTIVE_KV"
)
if [[ "$SPLIT_MODE" == "layer" ]]; then
  SERVER_ARGS+=(--split-mode layer)
fi
has_metrics=0
if (( ${#EXTRA_ARGS[@]} > 0 )); then
  for arg in "${EXTRA_ARGS[@]}"; do
    if [[ "$arg" == "--metrics" ]]; then
      if [[ $has_metrics -eq 1 ]]; then
        continue
      fi
      has_metrics=1
    fi
    SERVER_ARGS+=("$arg")
  done
fi
if [[ $has_metrics -eq 0 ]]; then
  SERVER_ARGS+=(--metrics)
fi

parse_server_telemetry_flags() {
  FLASH_ATTN=""
  SPEC_TYPE="none"
  local i=0 n=${#SERVER_ARGS[@]} a next
  while (( i < n )); do
    a="${SERVER_ARGS[$i]}"
    case "$a" in
      --flash-attn|-fa)
        if (( i + 1 < n )); then
          next="${SERVER_ARGS[$((i + 1))]}"
          if [[ "$next" != -* ]]; then
            FLASH_ATTN="$next"
            i=$((i + 2))
            continue
          fi
        fi
        FLASH_ATTN="on"
        ;;
      --flash-attn=*)
        FLASH_ATTN="${a#--flash-attn=}"
        ;;
      -fa=*)
        FLASH_ATTN="${a#-fa=}"
        ;;
      --spec-type)
        if (( i + 1 < n )); then
          SPEC_TYPE="${SERVER_ARGS[$((i + 1))]}"
          i=$((i + 2))
          continue
        fi
        ;;
      --spec-type=*)
        SPEC_TYPE="${a#--spec-type=}"
        ;;
    esac
    i=$((i + 1))
  done
  if [[ -z "$FLASH_ATTN" ]]; then
    FLASH_ATTN="$(awk '
      {
        line = tolower($0)
        if (line ~ /flash[_ -]?attn(_type)?[[:space:]]*[:=][[:space:]]*(0|false|off|disabled)([^a-z0-9]|$)/) {
          print "off"; found = 1; exit
        }
        if (line ~ /flash[_ -]?attn(_type)?[[:space:]]*[:=][[:space:]]*auto[[:space:]]*\(disabled\)([^a-z0-9]|$)/) {
          print "off"; found = 1; exit
        }
        if (line ~ /flash[_ -]?attn(_type)?[[:space:]]*[:=][[:space:]]*(1|true|on|enabled|auto)([^a-z0-9]|$)/) {
          print "on"; found = 1; exit
        }
      }
      END { if (!found) print "auto" }
    ' "$LOG_FILE" 2>/dev/null || printf 'auto')"
    if [[ -z "$FLASH_ATTN" ]]; then
      FLASH_ATTN="auto"
    fi
  fi
}

write_telemetry_boot() {
  local ts="$1"
  local tmp="${KGRUN_DIR}/.telemetry_boot.json.tmp.$$"
  local hw_fallback='{"nvidia_smi_available":false,"topo_matrix":"","topo_links":[],"gpus":[],"host":{"cpu_cores":0,"cpu_model":"","ram_total_mib":0,"ram_available_mib":0}}'
  parse_server_telemetry_flags
  capture_hardware_profile_json
  printf '{"ts_utc":"%s","model_id":"%s","n_ctx":%s,"kv_type":"%s","split_mode":"%s","cuda_visible_devices":"%s","engine_source":"%s","model_source":"%s","engine_ms":%s,"model_resolve_ms":%s,"model_verify_ms":%s,"llama_ready_ms":%s,"total_ms":%s,"flash_attn":"%s","spec_type":"%s","metrics_enabled":true,"gpus":%s,"hardware_profile":%s}\n' \
    "$(json_escape "$ts")" \
    "$(json_escape "$MODEL_ID")" \
    "$(json_num_or_zero "$EFFECTIVE_CTX")" \
    "$(json_escape "$EFFECTIVE_KV")" \
    "$(json_escape "$SPLIT_MODE")" \
    "$(json_escape "$CUDA_DEVS")" \
    "$(json_escape "$ENGINE_SOURCE")" \
    "$(json_escape "$MODEL_SOURCE")" \
    "$(json_num_or_zero "$ENGINE_MS")" \
    "$(json_num_or_zero "$MODEL_RESOLVE_MS")" \
    "$(json_num_or_zero "$MODEL_VERIFY_MS")" \
    "$(json_num_or_zero "$LLAMA_READY_MS")" \
    "$(json_num_or_zero "$TOTAL_MS")" \
    "$(json_escape "$FLASH_ATTN")" \
    "$(json_escape "$SPEC_TYPE")" \
    "${LAST_GPUS_JSON:-[]}" \
    "${LAST_HARDWARE_PROFILE_JSON:-$hw_fallback}" > "$tmp"
  mv -f "$tmp" "$TELEMETRY_BOOT_FILE"
}

: > "$LOG_FILE"
printf '[kgrun-bootstrap] ts=%s event=startup model=%s n_ctx=%s kv_type=%s cuda_visible_devices=%s split_mode=%s engine_source=%s model_source=%s\n' \
  "$(utc_now)" "$MODEL_ID" "$EFFECTIVE_CTX" "$EFFECTIVE_KV" "$CUDA_DEVS" "$SPLIT_MODE" "$ENGINE_SOURCE" "$MODEL_SOURCE" >> "$LOG_FILE"
log_vram_snapshot pre_launch

T_LLAMA_START_MS="$(now_ms)"
nohup env CUDA_VISIBLE_DEVICES="$CUDA_DEVS" "$LLAMA_BIN" "${SERVER_ARGS[@]}" </dev/null >> "$LOG_FILE" 2>&1 &
SERVER_PID=$!

write_active() {
  local pid="$1"
  local tmp="${KGRUN_DIR}/.active.env.tmp.$$"
  {
    printf 'PID=%s\n' "$pid"
    printf 'MODEL=%s\n' "$MODEL_ID"
    printf 'CTX=%s\n' "$EFFECTIVE_CTX"
    printf 'KV_TYPE=%s\n' "$EFFECTIVE_KV"
    printf 'SPLIT_MODE=%s\n' "$SPLIT_MODE"
    printf 'CUDA_VISIBLE_DEVICES=%s\n' "$CUDA_DEVS"
    printf 'PORT=%s\n' "$KGRUN_PORT"
    printf 'ENGINE_SHA256=%s\n' "$ENGINE_SHA256"
    printf 'MODEL_SHA256=%s\n' "$MODEL_SHA256"
  } > "$tmp"
  mv -f "$tmp" "$ACTIVE_FILE"
}

elapsed=0
while [[ $elapsed -lt $KGRUN_HEALTH_WAIT_SECS ]]; do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    printf 'error: llama-server exited early (pid=%d)\n' "$SERVER_PID" >&2
    tail -n 40 "$LOG_FILE" >&2 || true
    exit 1
  fi
  if health_ok; then
    T_READY_MS="$(now_ms)"
    LLAMA_READY_MS="$(elapsed_ms "$T_LLAMA_START_MS" "$T_READY_MS")"
    TOTAL_MS="$(elapsed_ms "$T_START_MS" "$T_READY_MS")"
    READY_TS="$(utc_now)"
    write_active "$SERVER_PID"
    log_vram_snapshot post_health
    write_telemetry_boot "$READY_TS"
    start_dmon_logger
    printf '[kgrun-bootstrap] ts=%s event=ready model=%s n_ctx=%s kv_type=%s engine_source=%s model_source=%s engine_ms=%s model_resolve_ms=%s model_verify_ms=%s llama_ready_ms=%s total_ms=%s\n' \
      "$READY_TS" "$MODEL_ID" "$EFFECTIVE_CTX" "$EFFECTIVE_KV" "$ENGINE_SOURCE" "$MODEL_SOURCE" "$ENGINE_MS" "$MODEL_RESOLVE_MS" "$MODEL_VERIFY_MS" "$LLAMA_READY_MS" "$TOTAL_MS" >> "$LOG_FILE"
    exit 0
  fi
  sleep 1
  elapsed=$((elapsed + 1))
done

printf 'error: timed out waiting for health endpoint %s after %ds\n' "$HEALTH_URL" "$KGRUN_HEALTH_WAIT_SECS" >&2
tail -n 40 "$LOG_FILE" >&2 || true
exit 1
