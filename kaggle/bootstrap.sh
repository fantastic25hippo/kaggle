#!/usr/bin/env bash
set -euo pipefail

KGRUN_DIR="${KGRUN_DIR:-/tmp/kgrun}"
KGRUN_PORT="${KGRUN_PORT:-8080}"
KGRUN_HEALTH_WAIT_SECS="${KGRUN_HEALTH_WAIT_SECS:-120}"

readonly ENGINE_URL="https://huggingface.co/avgrocketman/colab-compile-cache/resolve/165e20b760de22163de47254fe7f63515e57f23e/cpp/llamacpp/7de1119f/t4-sm_75-cu130/llama-server-t4-sm_75-cu130-7de1119f.tar.gz"
readonly ENGINE_SHA256="83d7c9d3e5573cdd4f9f95fb008a881c49b95aa0fa4741fc21f40d68a8850867"
readonly MODEL_URL="https://huggingface.co/avgrocketman/Mellum2.1-12B-A2.5B-Thinking-GGUF/resolve/c5575f4ff6969b858a1c1c80b78a32c987aa99d9/Mellum2.1-12B-A2.5B-Thinking-Q4_K_M.gguf"
readonly MODEL_SHA256="ecc4d5b8107fc219e23c494b2d107552137637b6c6002ee713e0ba8af7fa2755"

HEALTH_URL="http://127.0.0.1:${KGRUN_PORT}/health"

if curl -fsS --max-time 2 "$HEALTH_URL" >/dev/null 2>&1; then
  exit 0
fi

mkdir -p "$KGRUN_DIR"

fetch_verified() {
  local url="$1"
  local dest="$2"
  local expected_sha="$3"
  local marker="$4"

  if [[ -f "$marker" && -f "$dest" ]]; then
    local cached_sha
    cached_sha="$(awk 'NR==1 {print $1}' "$marker")"
    if [[ "$cached_sha" == "$expected_sha" ]]; then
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
}

ENGINE_TAR="${KGRUN_DIR}/engine.tar.gz"
ENGINE_MARKER="${KGRUN_DIR}/engine.tar.gz.sha256"
MODEL_PATH="${KGRUN_DIR}/model.gguf"
MODEL_MARKER="${KGRUN_DIR}/model.gguf.sha256"
BIN_DIR="${KGRUN_DIR}/bin"
UNPACK_MARKER="${BIN_DIR}/.engine.unpacked"
LOG_FILE="${KGRUN_DIR}/llama-server.log"

fetch_verified "$ENGINE_URL" "$ENGINE_TAR" "$ENGINE_SHA256" "$ENGINE_MARKER"
fetch_verified "$MODEL_URL" "$MODEL_PATH" "$MODEL_SHA256" "$MODEL_MARKER"

need_unpack=1
if [[ -f "$UNPACK_MARKER" && -d "$BIN_DIR" ]]; then
  unpacked_sha="$(awk 'NR==1 {print $1}' "$UNPACK_MARKER")"
  existing_bin="$(find "$BIN_DIR" -type f -name llama-server | awk 'NR==1')"
  if [[ "$unpacked_sha" == "$ENGINE_SHA256" && -n "$existing_bin" ]]; then
    need_unpack=0
  fi
fi

if [[ $need_unpack -eq 1 ]]; then
  rm -rf "$BIN_DIR"
  mkdir -p "$BIN_DIR"
  tar -xzf "$ENGINE_TAR" -C "$BIN_DIR"
  printf '%s\n' "$ENGINE_SHA256" > "$UNPACK_MARKER"
fi

LLAMA_BIN="$(find "$BIN_DIR" -type f -name llama-server | awk 'NR==1')"
if [[ -z "$LLAMA_BIN" ]]; then
  printf 'error: llama-server binary not found under %s\n' "$BIN_DIR" >&2
  exit 1
fi
chmod +x "$LLAMA_BIN"

export LD_LIBRARY_PATH="$(dirname "$LLAMA_BIN")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

nohup env CUDA_VISIBLE_DEVICES=0 "$LLAMA_BIN" --host 127.0.0.1 --port "$KGRUN_PORT" -m "$MODEL_PATH" -ngl 99 -c 8192 --jinja </dev/null > "$LOG_FILE" 2>&1 &
SERVER_PID=$!

elapsed=0
while [[ $elapsed -lt $KGRUN_HEALTH_WAIT_SECS ]]; do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    printf 'error: llama-server exited early (pid=%d)\n' "$SERVER_PID" >&2
    tail -n 40 "$LOG_FILE" >&2 || true
    exit 1
  fi
  if curl -fsS --max-time 2 "$HEALTH_URL" >/dev/null 2>&1; then
    exit 0
  fi
  sleep 1
  elapsed=$((elapsed + 1))
done

printf 'error: timed out waiting for health endpoint %s after %ds\n' "$HEALTH_URL" "$KGRUN_HEALTH_WAIT_SECS" >&2
tail -n 40 "$LOG_FILE" >&2 || true
exit 1
