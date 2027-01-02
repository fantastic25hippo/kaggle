#!/usr/bin/env bash
# Execution-backed test harness for persist_build_dataset.sh using a stubbed
# kaggle CLI and a stubbed zstd binary on PATH.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET="$SCRIPT_DIR/persist_build_dataset.sh"

bash -n "$TARGET"

TMP_ROOT="$(mktemp -d)"
trap 'rm -rf "$TMP_ROOT"' EXIT

STUB_BIN="$TMP_ROOT/bin"
mkdir -p "$STUB_BIN"

# Stub zstd on PATH: must NOT be called when default .tar.gz is emitted.
cat > "$STUB_BIN/zstd" <<'EOF'
#!/usr/bin/env bash
echo "ERROR: zstd should not be invoked for default .tar.gz archive" >&2
exit 99
EOF
chmod +x "$STUB_BIN/zstd"

# Stub kaggle CLI controlled by KAGGLE_STUB_* environment variables.
cat > "$STUB_BIN/kaggle" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
echo "$*" >> "$KAGGLE_STUB_LOG"

sub="${1:-}"
action="${2:-}"
if [ "$sub" != "datasets" ]; then
    echo "unexpected kaggle command: $*" >&2
    exit 2
fi

case "$action" in
    status)
        count=0
        if [ -f "$KAGGLE_STUB_STATUS_COUNT" ]; then
            count="$(cat "$KAGGLE_STUB_STATUS_COUNT")"
        fi
        count=$((count + 1))
        echo "$count" > "$KAGGLE_STUB_STATUS_COUNT"
        if [ "$count" -eq 1 ]; then
            printf '%s\n' "${KAGGLE_STUB_INITIAL_STATUS_OUT:-}" >&2
            exit "${KAGGLE_STUB_INITIAL_STATUS_RC:-0}"
        fi
        if [ "$count" -eq 2 ] && [ -n "${KAGGLE_STUB_POLL1_OUT:-}" ]; then
            printf '%s\n' "$KAGGLE_STUB_POLL1_OUT"
            exit "${KAGGLE_STUB_POLL1_RC:-0}"
        fi
        printf '%s\n' "${KAGGLE_STUB_POLL_OUT:-ready}"
        exit "${KAGGLE_STUB_POLL_RC:-0}"
        ;;
    create)
        if [ -n "${KAGGLE_STUB_STAGE_PERMS_OUT:-}" ]; then
            stage_arg=""
            shift 2
            while [ "$#" -gt 0 ]; do
                if [ "$1" = "-p" ]; then
                    stage_arg="${2:-}"
                    shift 2
                else
                    shift
                fi
            done
            if [ -n "$stage_arg" ]; then
                stat -c %a "$stage_arg" > "$KAGGLE_STUB_STAGE_PERMS_OUT"
            fi
        fi
        exit "${KAGGLE_STUB_CREATE_RC:-0}"
        ;;
    version)
        exit "${KAGGLE_STUB_VERSION_RC:-0}"
        ;;
    files)
        printf '%s\n' "${KAGGLE_STUB_FILES_OUT:-}"
        exit "${KAGGLE_STUB_FILES_RC:-0}"
        ;;
    metadata)
        # kaggle datasets metadata <dataset> -p <dir>
        out_dir=""
        shift 2
        while [ "$#" -gt 0 ]; do
            if [ "$1" = "-p" ]; then
                out_dir="${2:-}"
                shift 2
            else
                shift
            fi
        done
        if [ "${KAGGLE_STUB_META_RC:-0}" -ne 0 ]; then
            printf '%s\n' "${KAGGLE_STUB_META_ERR:-403 Forbidden}" >&2
            exit "${KAGGLE_STUB_META_RC}"
        fi
        if [ -n "$out_dir" ]; then
            printf '%s\n' "${KAGGLE_STUB_META_JSON:-}" > "$out_dir/dataset-metadata.json"
        fi
        exit 0
        ;;
    *)
        echo "unexpected kaggle datasets action: $action" >&2
        exit 2
        ;;
esac
EOF
chmod +x "$STUB_BIN/kaggle"

# Create a minimal valid build tree.
BUILD_DIR="$TMP_ROOT/build"
mkdir -p "$BUILD_DIR/bin" "$BUILD_DIR/CMakeFiles"
printf '#!/usr/bin/env bash\necho ok\n' > "$BUILD_DIR/bin/llama-server"
chmod +x "$BUILD_DIR/bin/llama-server"
printf 'ninja_required_version = 1.5\n' > "$BUILD_DIR/build.ninja"
printf 'CMAKE_BUILD_TYPE:STRING=Release\n' > "$BUILD_DIR/CMakeCache.txt"
printf 'obj' > "$BUILD_DIR/foo.o"

DATASET="testowner/t4x2-llamacpp-7635c1fd-sm75"
SLUG="t4x2-llamacpp-7635c1fd-sm75"

run_case() {
    local name="$1"
    local stage="$TMP_ROOT/stage-$name"
    local log="$TMP_ROOT/log-$name"
    local cnt="$TMP_ROOT/cnt-$name"
    rm -f "$log" "$cnt"
    PATH="$STUB_BIN:$PATH" \
    KAGGLE_STUB_LOG="$log" \
    KAGGLE_STUB_STATUS_COUNT="$cnt" \
    T4X2_VERIFY_MAX_ATTEMPTS="${CASE_MAX_ATTEMPTS:-3}" \
    T4X2_VERIFY_POLL_SECS=0 \
        bash "$TARGET" "$BUILD_DIR" "$DATASET" "$stage"
}

fail() {
    echo "FAIL: $*" >&2
    exit 1
}

# Case 1: HTTP 403 on initial status must abort non-zero without calling create or printing done.
OUT=""
RC=0
OUT="$(
    KAGGLE_STUB_INITIAL_STATUS_OUT="403 - Forbidden" \
    KAGGLE_STUB_INITIAL_STATUS_RC=1 \
    run_case "http403" 2>&1
)" || RC=$?
[ "$RC" -ne 0 ] || fail "http403: expected non-zero exit, got 0 (out=$OUT)"
! grep -q "datasets create" "$TMP_ROOT/log-http403" || fail "http403: must not call kaggle datasets create"
! grep -q "datasets version" "$TMP_ROOT/log-http403" || fail "http403: must not call kaggle datasets version"
! printf '%s\n' "$OUT" | grep -q "persist_build_dataset: done" || fail "http403: must not print done"

# Case 2: Unknown error (HTTP 500) on initial status must abort non-zero without calling create.
OUT=""
RC=0
OUT="$(
    KAGGLE_STUB_INITIAL_STATUS_OUT="500 - Internal Server Error" \
    KAGGLE_STUB_INITIAL_STATUS_RC=1 \
    run_case "http500" 2>&1
)" || RC=$?
[ "$RC" -ne 0 ] || fail "http500: expected non-zero exit, got 0"
! grep -q "datasets create" "$TMP_ROOT/log-http500" || fail "http500: must not call kaggle datasets create"
! printf '%s\n' "$OUT" | grep -q "persist_build_dataset: done" || fail "http500: must not print done"

# Case 3: HTTP 404 creates dataset, emits .tar.gz even with zstd on PATH, polls pending->ready, verifies files & isPrivate.
OUT=""
RC=0
OUT="$(
    KAGGLE_STUB_INITIAL_STATUS_OUT="404 - Not Found" \
    KAGGLE_STUB_INITIAL_STATUS_RC=1 \
    KAGGLE_STUB_POLL1_OUT="pending" \
    KAGGLE_STUB_POLL1_RC=0 \
    KAGGLE_STUB_POLL_OUT="ready" \
    KAGGLE_STUB_POLL_RC=0 \
    KAGGLE_STUB_FILES_OUT="${SLUG}.tar.gz  1234  2026-12-31
SHA256SUMS.txt  99  2026-12-31" \
    KAGGLE_STUB_META_JSON='{"id":"'"$DATASET"'","isPrivate":true}' \
    run_case "http404_ok" 2>&1
)" || RC=$?
[ "$RC" -eq 0 ] || fail "http404_ok: expected exit 0, got $RC (out=$OUT)"
[ -f "$TMP_ROOT/stage-http404_ok/${SLUG}.tar.gz" ] || fail "http404_ok: expected .tar.gz archive"
[ ! -f "$TMP_ROOT/stage-http404_ok/${SLUG}.tar.zst" ] || fail "http404_ok: unexpected .tar.zst archive"
grep -q "datasets create" "$TMP_ROOT/log-http404_ok" || fail "http404_ok: expected kaggle datasets create"
grep -q "datasets files" "$TMP_ROOT/log-http404_ok" || fail "http404_ok: expected kaggle datasets files"
grep -q "datasets metadata" "$TMP_ROOT/log-http404_ok" || fail "http404_ok: expected kaggle datasets metadata"
(cd "$TMP_ROOT/stage-http404_ok" && sha256sum -c SHA256SUMS.txt >/dev/null) || fail "http404_ok: SHA256SUMS.txt mismatch"
printf '%s\n' "$OUT" | grep -q "persist_build_dataset: done" || fail "http404_ok: expected done marker"

# Case 4: Existing dataset (initial status rc=0) calls version and verifies readback.
OUT=""
RC=0
OUT="$(
    KAGGLE_STUB_INITIAL_STATUS_OUT="ready" \
    KAGGLE_STUB_INITIAL_STATUS_RC=0 \
    KAGGLE_STUB_POLL_OUT="ready" \
    KAGGLE_STUB_POLL_RC=0 \
    KAGGLE_STUB_FILES_OUT="${SLUG}.tar.gz  1234
SHA256SUMS.txt  99" \
    KAGGLE_STUB_META_JSON='{"id":"'"$DATASET"'","isPrivate":true}' \
    run_case "version_ok" 2>&1
)" || RC=$?
[ "$RC" -eq 0 ] || fail "version_ok: expected exit 0, got $RC (out=$OUT)"
grep -q "datasets version" "$TMP_ROOT/log-version_ok" || fail "version_ok: expected kaggle datasets version"
! grep -q "datasets create" "$TMP_ROOT/log-version_ok" || fail "version_ok: must not call create"
printf '%s\n' "$OUT" | grep -q "persist_build_dataset: done" || fail "version_ok: expected done marker"

# Case 5: Post-upload status never reaches ready -> must fail non-zero without done.
OUT=""
RC=0
OUT="$(
    CASE_MAX_ATTEMPTS=2 \
    KAGGLE_STUB_INITIAL_STATUS_OUT="404 - Not Found" \
    KAGGLE_STUB_INITIAL_STATUS_RC=1 \
    KAGGLE_STUB_POLL1_OUT="pending" \
    KAGGLE_STUB_POLL_OUT="pending" \
    run_case "never_ready" 2>&1
)" || RC=$?
[ "$RC" -ne 0 ] || fail "never_ready: expected non-zero exit"
! printf '%s\n' "$OUT" | grep -q "persist_build_dataset: done" || fail "never_ready: must not print done"

# Case 6: Post-upload files missing SHA256SUMS.txt -> must fail non-zero without done.
OUT=""
RC=0
OUT="$(
    KAGGLE_STUB_INITIAL_STATUS_OUT="404 - Not Found" \
    KAGGLE_STUB_INITIAL_STATUS_RC=1 \
    KAGGLE_STUB_POLL_OUT="ready" \
    KAGGLE_STUB_FILES_OUT="${SLUG}.tar.gz  1234" \
    KAGGLE_STUB_META_JSON='{"id":"'"$DATASET"'","isPrivate":true}' \
    run_case "missing_sha256sums" 2>&1
)" || RC=$?
[ "$RC" -ne 0 ] || fail "missing_sha256sums: expected non-zero exit"
! printf '%s\n' "$OUT" | grep -q "persist_build_dataset: done" || fail "missing_sha256sums: must not print done"

# Case 7: Post-upload metadata reports isPrivate=false -> must fail non-zero without done.
OUT=""
RC=0
OUT="$(
    KAGGLE_STUB_INITIAL_STATUS_OUT="404 - Not Found" \
    KAGGLE_STUB_INITIAL_STATUS_RC=1 \
    KAGGLE_STUB_POLL_OUT="ready" \
    KAGGLE_STUB_FILES_OUT="${SLUG}.tar.gz  1234
SHA256SUMS.txt  99" \
    KAGGLE_STUB_META_JSON='{"id":"'"$DATASET"'","isPrivate":false}' \
    run_case "not_private" 2>&1
)" || RC=$?
[ "$RC" -ne 0 ] || fail "not_private: expected non-zero exit"
! printf '%s\n' "$OUT" | grep -q "persist_build_dataset: done" || fail "not_private: must not print done"

# Case 8: Post-upload status returns 403 -> must fail non-zero without done.
OUT=""
RC=0
OUT="$(
    KAGGLE_STUB_INITIAL_STATUS_OUT="404 - Not Found" \
    KAGGLE_STUB_INITIAL_STATUS_RC=1 \
    KAGGLE_STUB_POLL1_OUT="403 - Forbidden" \
    KAGGLE_STUB_POLL1_RC=1 \
    run_case "post_403" 2>&1
)" || RC=$?
[ "$RC" -ne 0 ] || fail "post_403: expected non-zero exit"
! printf '%s\n' "$OUT" | grep -q "persist_build_dataset: done" || fail "post_403: must not print done"

# Case 9: BUILD_DIR containing pipe and space characters archives cleanly without sed breakage, and writes valid JSON metadata.
SPECIAL_BUILD_DIR="$TMP_ROOT/build|dir with spaces"
mkdir -p "$SPECIAL_BUILD_DIR/bin" "$SPECIAL_BUILD_DIR/CMakeFiles"
printf '#!/usr/bin/env bash\necho ok\n' > "$SPECIAL_BUILD_DIR/bin/llama-server"
chmod +x "$SPECIAL_BUILD_DIR/bin/llama-server"
printf 'obj' > "$SPECIAL_BUILD_DIR/foo.o"
OUT=""
RC=0
OUT="$(
    BUILD_DIR="$SPECIAL_BUILD_DIR" \
    KAGGLE_STUB_INITIAL_STATUS_OUT="404 - Not Found" \
    KAGGLE_STUB_INITIAL_STATUS_RC=1 \
    KAGGLE_STUB_POLL_OUT="ready" \
    KAGGLE_STUB_FILES_OUT="${SLUG}.tar.gz  1234
SHA256SUMS.txt  99" \
    KAGGLE_STUB_META_JSON='{"id":"'"$DATASET"'","isPrivate":true}' \
    run_case "special_dir" 2>&1
)" || RC=$?
[ "$RC" -eq 0 ] || fail "special_dir: expected exit 0, got $RC (out=$OUT)"
tar -tzf "$TMP_ROOT/stage-special_dir/${SLUG}.tar.gz" | grep -qx "bin/llama-server" || fail "special_dir: archive missing bin/llama-server"
grep -Fq "\"id\": \"$DATASET\"" "$TMP_ROOT/stage-special_dir/dataset-metadata.json" || fail "special_dir: dataset-metadata.json missing id"

# Case 10: Default staging dir (no $3 and T4X2_STAGE_DIR unset) uses private mktemp -d under TMPDIR,
# does not create /tmp/t4x2-dataset-stage, and is cleaned up on exit.
DEFAULT_TMP="$TMP_ROOT/default-tmp"
mkdir -p "$DEFAULT_TMP"
STAGE_PERMS_FILE="$TMP_ROOT/default-stage-perms"
OUT=""
RC=0
OUT="$(
    unset T4X2_STAGE_DIR
    TMPDIR="$DEFAULT_TMP" \
    PATH="$STUB_BIN:$PATH" \
    KAGGLE_STUB_LOG="$TMP_ROOT/log-default_stage" \
    KAGGLE_STUB_STATUS_COUNT="$TMP_ROOT/cnt-default_stage" \
    KAGGLE_STUB_STAGE_PERMS_OUT="$STAGE_PERMS_FILE" \
    KAGGLE_STUB_INITIAL_STATUS_OUT="404 - Not Found" \
    KAGGLE_STUB_INITIAL_STATUS_RC=1 \
    KAGGLE_STUB_POLL_OUT="ready" \
    KAGGLE_STUB_FILES_OUT="${SLUG}.tar.gz  1234
SHA256SUMS.txt  99" \
    KAGGLE_STUB_META_JSON='{"id":"'"$DATASET"'","isPrivate":true}' \
    T4X2_VERIFY_MAX_ATTEMPTS=3 \
    T4X2_VERIFY_POLL_SECS=0 \
        bash "$TARGET" "$BUILD_DIR" "$DATASET" 2>&1
)" || RC=$?
[ "$RC" -eq 0 ] || fail "default_stage: expected exit 0, got $RC (out=$OUT)"
[ ! -e "/tmp/t4x2-dataset-stage" ] || fail "default_stage: /tmp/t4x2-dataset-stage must not be created"
STAGE_USED="$(printf '%s\n' "$OUT" | sed -n 's/^dataset=.* stage=//p' | head -n 1)"
[ -n "$STAGE_USED" ] || fail "default_stage: missing stage=... in output (out=$OUT)"
case "$STAGE_USED" in
    "$DEFAULT_TMP"/t4x2-dataset-stage.*) ;;
    *) fail "default_stage: expected stage under $DEFAULT_TMP/t4x2-dataset-stage.*, got $STAGE_USED" ;;
esac
[ ! -e "$STAGE_USED" ] || fail "default_stage: auto-created stage dir was not cleaned up: $STAGE_USED"
[ "$(cat "$STAGE_PERMS_FILE")" = "700" ] || fail "default_stage: expected stage dir mode 700, got $(cat "$STAGE_PERMS_FILE")"
printf '%s\n' "$OUT" | grep -q "persist_build_dataset: done" || fail "default_stage: expected done marker"

# Case 11: Symlinked explicit STAGE_DIR (via $3 and via T4X2_STAGE_DIR) must fail closed without touching target.
SYMLINK_TARGET="$TMP_ROOT/symlink-target"
mkdir -p "$SYMLINK_TARGET"
printf 'UNTOUCHED_CANARY\n' > "$SYMLINK_TARGET/canary.txt"
SYMLINK_STAGE="$TMP_ROOT/stage-symlink"
ln -s "$SYMLINK_TARGET" "$SYMLINK_STAGE"
OUT=""
RC=0
OUT="$(
    unset T4X2_STAGE_DIR
    PATH="$STUB_BIN:$PATH" \
    KAGGLE_STUB_LOG="$TMP_ROOT/log-symlink_arg" \
    KAGGLE_STUB_STATUS_COUNT="$TMP_ROOT/cnt-symlink_arg" \
    T4X2_VERIFY_MAX_ATTEMPTS=3 \
    T4X2_VERIFY_POLL_SECS=0 \
        bash "$TARGET" "$BUILD_DIR" "$DATASET" "$SYMLINK_STAGE" 2>&1
)" || RC=$?
[ "$RC" -ne 0 ] || fail "symlink_arg: expected non-zero exit for symlinked STAGE_DIR"
[ -L "$SYMLINK_STAGE" ] || fail "symlink_arg: symlink should not have been removed"
[ "$(cat "$SYMLINK_TARGET/canary.txt")" = "UNTOUCHED_CANARY" ] || fail "symlink_arg: symlink target was modified"
! printf '%s\n' "$OUT" | grep -q "persist_build_dataset: done" || fail "symlink_arg: must not print done"

OUT=""
RC=0
OUT="$(
    T4X2_STAGE_DIR="$SYMLINK_STAGE/" \
    PATH="$STUB_BIN:$PATH" \
    KAGGLE_STUB_LOG="$TMP_ROOT/log-symlink_env" \
    KAGGLE_STUB_STATUS_COUNT="$TMP_ROOT/cnt-symlink_env" \
    T4X2_VERIFY_MAX_ATTEMPTS=3 \
    T4X2_VERIFY_POLL_SECS=0 \
        bash "$TARGET" "$BUILD_DIR" "$DATASET" 2>&1
)" || RC=$?
[ "$RC" -ne 0 ] || fail "symlink_env: expected non-zero exit for symlinked T4X2_STAGE_DIR"
[ "$(cat "$SYMLINK_TARGET/canary.txt")" = "UNTOUCHED_CANARY" ] || fail "symlink_env: symlink target was modified"
! printf '%s\n' "$OUT" | grep -q "persist_build_dataset: done" || fail "symlink_env: must not print done"

# Case 12: Explicit non-symlink STAGE_DIR is preserved on exit with 0700 permissions.
EXPLICIT_STAGE="$TMP_ROOT/stage-explicit_ok"
[ "$(stat -c %a "$TMP_ROOT/stage-http404_ok")" = "700" ] || fail "explicit_stage: expected mode 700 on explicit stage dir"
OUT=""
RC=0
OUT="$(
    T4X2_STAGE_DIR="$EXPLICIT_STAGE" \
    PATH="$STUB_BIN:$PATH" \
    KAGGLE_STUB_LOG="$TMP_ROOT/log-explicit_env" \
    KAGGLE_STUB_STATUS_COUNT="$TMP_ROOT/cnt-explicit_env" \
    KAGGLE_STUB_INITIAL_STATUS_OUT="404 - Not Found" \
    KAGGLE_STUB_INITIAL_STATUS_RC=1 \
    KAGGLE_STUB_POLL_OUT="ready" \
    KAGGLE_STUB_FILES_OUT="${SLUG}.tar.gz  1234
SHA256SUMS.txt  99" \
    KAGGLE_STUB_META_JSON='{"id":"'"$DATASET"'","isPrivate":true}' \
    T4X2_VERIFY_MAX_ATTEMPTS=3 \
    T4X2_VERIFY_POLL_SECS=0 \
        bash "$TARGET" "$BUILD_DIR" "$DATASET" 2>&1
)" || RC=$?
[ "$RC" -eq 0 ] || fail "explicit_env: expected exit 0, got $RC (out=$OUT)"
[ -d "$EXPLICIT_STAGE" ] || fail "explicit_env: explicit stage dir should remain on exit"
[ "$(stat -c %a "$EXPLICIT_STAGE")" = "700" ] || fail "explicit_env: expected mode 700, got $(stat -c %a "$EXPLICIT_STAGE")"

echo "test_persist_build_dataset: PASS (12/12 cases)"
