#!/usr/bin/env bash
set -euo pipefail
BASE_DIR="${KGRUN_REMOTE_DIR:-/tmp/kgrun}"
STATE_DIR="${BASE_DIR}/state"
CACHE_DIR="${BASE_DIR}/cache"
PLAN_ENV="${BASE_DIR}/plan.env"
ARGV_FILE="${BASE_DIR}/argv"
BOOT_JSON="${STATE_DIR}/boot.json"
LOCK_FILE="${STATE_DIR}/supervisor.lock"
ENGINE_OUT="${STATE_DIR}/engine.stdout.log"
ENGINE_ERR="${STATE_DIR}/engine.stderr.log"
DMON_LOG="${STATE_DIR}/dmon.log"
DMON_PID_FILE="${STATE_DIR}/dmon.pid"
mkdir -p "$STATE_DIR" "$CACHE_DIR/engine" "$CACHE_DIR/models"
CMD="${1:-start}"
if [[ "$CMD" == "status" ]]; then
  [[ -f "$BOOT_JSON" ]] && { cat "$BOOT_JSON"; exit 0; }
  printf '{"state":"IDLE","stderr_sink":"file"}\n'; exit 0
fi
exec 9>"$LOCK_FILE"; flock -x 9
if [[ ! -f "$PLAN_ENV" || ! -f "$ARGV_FILE" ]]; then
  printf 'missing plan.env or argv in %s\n' "$BASE_DIR" >&2
  exit 2
fi
# shellcheck disable=SC1090
source "$PLAN_ENV"
HEALTH_PATH="${HEALTH_PATH:-/health}"; HEALTH_TIMEOUT_S="${HEALTH_TIMEOUT_S:-120}"; ENGINE_PORT="${ENGINE_PORT:-8080}"
MODEL_VERIFY_MODE="${MODEL_VERIFY_MODE:-sha256}"; MODEL_SIZE_BYTES="${MODEL_SIZE_BYTES:-0}"
BOOT_ID="$(date -u +%Y%m%dT%H%M%SZ)-$$"; START_MS="$(date +%s%3N)"
T_PROBE_MS=0; T_STAGE_MS=0; T_PREWARM_MS=0; T_START_MS=0
ENGINE_SOURCE="unknown"; MODEL_SOURCE="unknown"; VRAM_PRE="[]"; VRAM_POST="[]"
PID=0; PGID=0; PID_STARTTIME=""; CMDLINE_MATCH=""; DMON_PID=0; DMON_STARTTIME=""; DMON_CMDLINE_MATCH=""; LAST_ERR=""; FAILING=0
now_ms() { date +%s%3N; }
json_esc() {
  local s="${1-}"; s="${s//\\/\\\\}"; s="${s//\"/\\\"}"; s="${s//$'\n'/\\n}"; s="${s//$'\r'/\\r}"; s="${s//$'\t'/\\t}"
  printf '%s' "$s"
}
collect_stderr_tail() {
  [[ -f "$ENGINE_ERR" ]] || return 0
  local diag tail_txt out
  diag="$(grep -iE 'n_threads|flash|\bfa\b|quant|fallback|error|warn|fail|split|tensor|layer|nccl|graph|reused|offload' "$ENGINE_ERR" 2>/dev/null | head -n 40 | head -c 1024 || true)"
  tail_txt="$(tail -c 3000 "$ENGINE_ERR" 2>/dev/null || true)"
  out="$tail_txt"
  [[ -n "$diag" && "$tail_txt" != *"$diag"* ]] && out="${diag}"$'\n...\n'"${tail_txt}"
  printf '%s' "$out" | sed -E 's#/k/[0-9A-Za-z_-]+/[^/[:space:]"'\'']+#/k/[REDACTED]/[REDACTED]#g; s/(ghp_|github_pat_)[A-Za-z0-9_]+/[REDACTED]/g' | head -c 4096 || true
}
query_vram_json() {
  command -v nvidia-smi >/dev/null 2>&1 || { printf '[]'; return 0; }
  local raw out=""
  raw="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null || true)"
  while IFS= read -r line; do
    line="${line//[[:space:]]/}"
    [[ "$line" =~ ^[0-9]+$ ]] || continue
    [[ -n "$out" ]] && out+=","
    out+="$line"
  done <<< "$raw"
  printf '[%s]' "$out"
}
write_boot_json() {
  local state="$1" err_tail="${2:-}"
  local total_ms; total_ms=$(( $(now_ms) - START_MS ))
  [[ -z "$err_tail" && ( "$state" == "READY" || "$state" == "FAILED" ) && -f "$ENGINE_ERR" ]] && err_tail="$(collect_stderr_tail)"
  local tmp
  tmp="$(mktemp "${STATE_DIR}/.boot.json.XXXXXX")"
  printf '{"state":"%s","plan_sha256":"%s","hardware_id":"%s","engine_id":"%s","engine_version":"%s","model_id":"%s","engine_source":"%s","model_source":"%s","verify_mode":"%s","model_size_bytes":%d,"stderr_sink":"file","boot_id":"%s","pid":%d,"pgid":%d,"pid_starttime":"%s","cmdline_match":"%s","dmon_pid":%d,"dmon_starttime":"%s","dmon_cmdline_match":"%s","vram_pre_mib":%s,"vram_post_mib":%s,"timings_ms":{"probe":%d,"stage":%d,"prewarm":%d,"launch_to_ready":%d,"total":%d},"error":"%s","stderr_tail":"%s"}\n' \
    "$(json_esc "$state")" "$(json_esc "${PLAN_SHA256:-}")" "$(json_esc "${HARDWARE_ID:-}")" \
    "$(json_esc "${ENGINE_ID:-}")" "$(json_esc "${ENGINE_VERSION:-}")" "$(json_esc "${MODEL_ID:-}")" \
    "$(json_esc "$ENGINE_SOURCE")" "$(json_esc "$MODEL_SOURCE")" "$(json_esc "$MODEL_VERIFY_MODE")" \
    "${MODEL_SIZE_BYTES:-0}" "$(json_esc "$BOOT_ID")" "$PID" "$PGID" "$(json_esc "$PID_STARTTIME")" "$(json_esc "$CMDLINE_MATCH")" \
    "$DMON_PID" "$(json_esc "$DMON_STARTTIME")" "$(json_esc "$DMON_CMDLINE_MATCH")" "$VRAM_PRE" "$VRAM_POST" \
    "$T_PROBE_MS" "$T_STAGE_MS" "$T_PREWARM_MS" "$T_START_MS" "$total_ms" \
    "$(json_esc "$LAST_ERR")" "$(json_esc "$err_tail")" > "$tmp"
  chmod 0600 "$tmp"
  mv -f "$tmp" "$BOOT_JSON"
}
stop_guarded() {
  local p="$1" pg="$2" st="$3" cmd="$4" grp="${5:-0}" rest cur_cmd tgt
  local -a flds=()
  [[ "$p" =~ ^[0-9]+$ && "$p" -gt 1 && -n "$st" && -n "$cmd" && -r "/proc/${p}/stat" ]] || return 0
  rest="$(sed 's/.*) //' "/proc/${p}/stat" 2>/dev/null || true)"
  read -r -a flds <<< "$rest" || true
  if (( ${#flds[@]} < 20 )) || [[ "${flds[19]}" != "$st" ]]; then return 0; fi
  if [[ "$grp" == "1" ]]; then [[ "$pg" =~ ^[0-9]+$ && "$pg" -gt 1 && "${flds[2]}" == "$pg" ]] || return 0; fi
  cur_cmd="$(tr '\0' ' ' < "/proc/${p}/cmdline" 2>/dev/null || true)"
  [[ "$cur_cmd" == *"$cmd"* ]] || return 0
  tgt="$p"; [[ "$grp" == "1" ]] && tgt="-$pg"
  kill -TERM "$tgt" 2>/dev/null || kill -TERM "$p" 2>/dev/null || true
  for _ in 1 2 3 4 5; do kill -0 "$p" 2>/dev/null || break; sleep 0.1; done
  if kill -0 "$p" 2>/dev/null; then kill -KILL "$tgt" 2>/dev/null || kill -KILL "$p" 2>/dev/null || true; sleep 0.05; fi
}
fail_boot() {
  (( FAILING )) && return 0; FAILING=1; trap '' TERM INT
  LAST_ERR="$1"
  local err_tail=""; [[ -f "$ENGINE_ERR" ]] && err_tail="$(collect_stderr_tail)"
  stop_guarded "$PID" "$PGID" "$PID_STARTTIME" "$CMDLINE_MATCH" 1
  if [[ "$DMON_PID" =~ ^[0-9]+$ && "$DMON_PID" -gt 1 ]]; then
    stop_guarded "$DMON_PID" 0 "$DMON_STARTTIME" "$DMON_CMDLINE_MATCH" 0; rm -f "$DMON_PID_FILE"
  fi
  VRAM_POST="$(query_vram_json)"
  write_boot_json "FAILED" "$err_tail"
  cat "$BOOT_JSON"
  exit 1
}
on_signal() { (( FAILING )) && return 0; fail_boot "supervisor interrupted by $1"; }
trap 'on_signal SIGTERM' TERM; trap 'on_signal SIGINT' INT
read_pid_starttime() {
  local p="$1" rest
  if [[ -r "/proc/${p}/stat" ]]; then
    rest="$(sed 's/.*) //' "/proc/${p}/stat" 2>/dev/null || true)"
    read -r -a flds <<< "$rest"
    (( ${#flds[@]} >= 20 )) && printf '%s' "${flds[19]}"
  fi
}
verify_sha256() {
  local path="$1" want="$2"
  [[ -z "$want" ]] && return 0
  local got
  got="$(sha256sum "$path" | cut -d' ' -f1)"
  [[ "${got,,}" == "${want,,}" ]]
}
verify_model() {
  local path="$1"
  [[ -f "$path" ]] || return 1
  if [[ "$MODEL_VERIFY_MODE" == "fast_size_magic" ]]; then
    if [[ -n "${MODEL_SIZE_BYTES:-}" && "${MODEL_SIZE_BYTES}" != "0" ]]; then
      local sz
      sz="$(stat -c %s "$path" 2>/dev/null || echo 0)"
      [[ "$sz" == "$MODEL_SIZE_BYTES" ]] || return 1
    fi
    if [[ -n "${MODEL_MAGIC_HEX:-}" ]]; then
      local got_hex
      got_hex="$(od -An -tx1 -N4 "$path" | tr -d ' \n')"
      [[ "${got_hex,,}" == "${MODEL_MAGIC_HEX,,}" ]] || return 1
    fi
    return 0
  fi
  verify_sha256 "$path" "${MODEL_SHA256:-}"
}
resolve_engine() {
  local bin_name="${ENGINE_BIN_NAME:-engine}"
  local in_bin="/kaggle/input/${ENGINE_INPUT_BIN:-}"
  local in_arc="/kaggle/input/${ENGINE_INPUT_ARCHIVE:-}"
  local cached_bin="${CACHE_DIR}/engine/${bin_name}"
  local cached_arc="${CACHE_DIR}/engine/archive.tar.gz"
  if [[ -n "${ENGINE_INPUT_BIN:-}" && -f "$in_bin" ]]; then
    if [[ ! -x "$cached_bin" ]] || ! verify_sha256 "$cached_bin" "${ENGINE_BINARY_SHA256:-}"; then
      cp "$in_bin" "$cached_bin" || fail_boot "engine binary copy failed"
      chmod +x "$cached_bin" || fail_boot "engine binary chmod failed"
    fi
    cp "$(dirname "$in_bin")"/*.so* "${CACHE_DIR}/engine/" 2>/dev/null || true; for so in "${CACHE_DIR}/engine"/*.so.*.*; do [[ -s "$so" ]] || continue; ln -sf "$(basename "$so")" "${so%.*.*}"; ln -sf "$(basename "$so")" "${so%.so.*}.so"; done
    verify_sha256 "$cached_bin" "${ENGINE_BINARY_SHA256:-}" || fail_boot "engine binary sha256 mismatch"
    ENGINE_SOURCE="kaggle_input"
    ENGINE_BIN="$cached_bin"
    return 0
  fi
  if [[ -n "${ENGINE_INPUT_ARCHIVE:-}" && -r "$in_arc" ]]; then
    ENGINE_SOURCE="kaggle_input"
    verify_sha256 "$in_arc" "${ENGINE_ARCHIVE_SHA256:-}" || fail_boot "engine archive sha256 mismatch"
    tar -xzf "$in_arc" -C "${CACHE_DIR}/engine" || fail_boot "engine archive extract failed"
    ENGINE_BIN="$cached_bin"
    [[ -x "$ENGINE_BIN" ]] || ENGINE_BIN="$(find "${CACHE_DIR}/engine" -maxdepth 3 -type f -name "$bin_name" | head -n 1 || true)"
    [[ -x "$ENGINE_BIN" ]] || fail_boot "engine binary missing after extract"
    return 0
  fi
  if [[ -x "$cached_bin" ]]; then
    ENGINE_SOURCE="cache"
    verify_sha256 "$cached_bin" "${ENGINE_BINARY_SHA256:-}" || fail_boot "cached engine sha256 mismatch"
    ENGINE_BIN="$cached_bin"
    return 0
  fi
  if [[ -n "${ENGINE_HF_URL:-}" ]]; then
    ENGINE_SOURCE="hf"
    curl -fsSL --retry 2 -o "$cached_arc" "$ENGINE_HF_URL" || fail_boot "engine download failed"
    verify_sha256 "$cached_arc" "${ENGINE_ARCHIVE_SHA256:-}" || fail_boot "downloaded engine archive sha256 mismatch"
    tar -xzf "$cached_arc" -C "${CACHE_DIR}/engine" || fail_boot "downloaded engine archive extract failed"
    ENGINE_BIN="$cached_bin"
    [[ -x "$ENGINE_BIN" ]] || ENGINE_BIN="$(find "${CACHE_DIR}/engine" -maxdepth 3 -type f -name "$bin_name" | head -n 1 || true)"
    [[ -x "$ENGINE_BIN" ]] || fail_boot "engine binary missing after download"
    return 0
  fi
  fail_boot "no engine artifact source available"
}
resolve_model() {
  local fname="${MODEL_FILE_NAME:-model.bin}"
  local in_path="/kaggle/input/${MODEL_INPUT_PATH:-}"
  local cached="${CACHE_DIR}/models/${fname}"
  if [[ -n "${MODEL_INPUT_PATH:-}" && -r "$in_path" ]]; then
    MODEL_SOURCE="kaggle_input"
    verify_model "$in_path" || fail_boot "model verification failed on kaggle_input"
    MODEL_PATH="$in_path"
    return 0
  fi
  if [[ -r "$cached" ]]; then
    MODEL_SOURCE="cache"
    verify_model "$cached" || fail_boot "model verification failed on cache"
    MODEL_PATH="$cached"
    return 0
  fi
  if [[ -n "${MODEL_HF_URL:-}" ]]; then
    MODEL_SOURCE="hf"
    curl -fsSL --retry 2 -o "$cached" "$MODEL_HF_URL" || fail_boot "model download failed"
    verify_model "$cached" || fail_boot "model verification failed after download"
    MODEL_PATH="$cached"
    return 0
  fi
  fail_boot "no model artifact source available"
}
if [[ -f "$BOOT_JSON" ]]; then
  old_pid="$(sed -n 's/.*"pid":\([0-9]*\).*/\1/p' "$BOOT_JSON" | head -n1)"; old_pgid="$(sed -n 's/.*"pgid":\([0-9]*\).*/\1/p' "$BOOT_JSON" | head -n1)"
  old_st="$(sed -n 's/.*"pid_starttime":"\([^"]*\)".*/\1/p' "$BOOT_JSON" | head -n1)"; old_cmd="$(sed -n 's/.*"cmdline_match":"\([^"]*\)".*/\1/p' "$BOOT_JSON" | head -n1)"
  old_dpid="$(sed -n 's/.*"dmon_pid":\([0-9]*\).*/\1/p' "$BOOT_JSON" | head -n1)"; old_dst="$(sed -n 's/.*"dmon_starttime":"\([^"]*\)".*/\1/p' "$BOOT_JSON" | head -n1)"; old_dcmd="$(sed -n 's/.*"dmon_cmdline_match":"\([^"]*\)".*/\1/p' "$BOOT_JSON" | head -n1)"
  stop_guarded "$old_pid" "$old_pgid" "$old_st" "$old_cmd" 1
  stop_guarded "$old_dpid" 0 "$old_dst" "$old_dcmd" 0
fi
write_boot_json "PROBING"
t0="$(now_ms)"
VRAM_PRE="$(query_vram_json)"
T_PROBE_MS=$(( $(now_ms) - t0 ))
write_boot_json "STAGING"
t0="$(now_ms)"
resolve_engine
resolve_model
if [[ ( -z "${MODEL_SIZE_BYTES:-}" || "$MODEL_SIZE_BYTES" == "0" ) && -f "${MODEL_PATH:-}" ]]; then MODEL_SIZE_BYTES="$(stat -c %s "$MODEL_PATH" 2>/dev/null || echo 0)"; fi
T_STAGE_MS=$(( $(now_ms) - t0 ))
if [[ "$MODEL_SOURCE" == "kaggle_input" ]]; then
  tp0="$(now_ms)"
  if [[ -n "${KGRUN_VM_BIN:-}" && -x "$KGRUN_VM_BIN" ]]; then "$KGRUN_VM_BIN" prewarm "$MODEL_PATH" >/dev/null 2>&1 || true; fi
  T_PREWARM_MS=$(( $(now_ms) - tp0 ))
fi
t0="$(now_ms)"
mapfile -t RAW_ARGV < "$ARGV_FILE"
ENGINE_ARGV=()
for a in "${RAW_ARGV[@]}"; do
  a="${a//__MODEL_PATH__/$MODEL_PATH}"
  ENGINE_ARGV+=("$a")
done
: > "$ENGINE_OUT"
: > "$ENGINE_ERR"
rm -f "$DMON_PID_FILE"
: > "$DMON_LOG"
if command -v nvidia-smi >/dev/null 2>&1; then
  nohup nvidia-smi dmon -s puctm -d 1 </dev/null >>"$DMON_LOG" 2>&1 9>&- &
  DMON_PID=$!
  echo "$DMON_PID" > "$DMON_PID_FILE"
fi
case ":${LD_LIBRARY_PATH:-}:" in *:/usr/local/nvidia/lib64:*) ;; *) export LD_LIBRARY_PATH="/usr/local/nvidia/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;; esac
# File-backed stderr invariant: NEVER attach engine stderr to a PIPE.
setsid "$ENGINE_BIN" "${ENGINE_ARGV[@]}" </dev/null >>"$ENGINE_OUT" 2>>"$ENGINE_ERR" 9>&- &
PID=$!
sleep 0.05
PGID="$(ps -o pgid= -p "$PID" 2>/dev/null | tr -d '[:space:]' || echo "$PID")"
PID_STARTTIME="$(read_pid_starttime "$PID")"; CMDLINE_MATCH="${ENGINE_BIN##*/}"
if (( DMON_PID > 0 )); then
  DMON_STARTTIME="$(read_pid_starttime "$DMON_PID")"; DMON_CMDLINE_MATCH="nvidia-smi"
  [[ -z "$DMON_STARTTIME" ]] && DMON_PID=0
fi
write_boot_json "STARTING"
health_ok() { if [[ -n "${KGRUN_VM_BIN:-}" && -x "$KGRUN_VM_BIN" ]]; then "$KGRUN_VM_BIN" health-check "http://127.0.0.1:${ENGINE_PORT}${HEALTH_PATH}" "$PID"; else curl -fsS --max-time 2 "http://127.0.0.1:${ENGINE_PORT}${HEALTH_PATH}" >/dev/null 2>&1; fi; }
deadline=$(( $(date +%s) + HEALTH_TIMEOUT_S ))
while (( $(date +%s) < deadline )); do
  if ! kill -0 "$PID" 2>/dev/null; then
    fail_boot "engine exited before health became ready"
  fi
  if health_ok; then
    T_START_MS=$(( $(now_ms) - t0 ))
    VRAM_POST="$(query_vram_json)"
    write_boot_json "READY"
    cat "$BOOT_JSON"
    exit 0
  fi
  sleep 0.2
done
fail_boot "timed out waiting for engine health"
