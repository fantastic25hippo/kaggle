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
if [ "$sub" = "kernels" ]; then
    case "$action" in
        push)
            if [ "${KAGGLE_STUB_KERNEL_PUSH_RC:-1}" -ne 0 ]; then
                printf '%s\n' "${KAGGLE_STUB_KERNEL_PUSH_OUT:-kernels push unavailable}" >&2
                exit "${KAGGLE_STUB_KERNEL_PUSH_RC:-1}"
            fi
            # Validate enable_gpu is false in kernel-metadata.json
            kdir=""
            shift 2
            while [ "$#" -gt 0 ]; do
                if [ "$1" = "-p" ]; then
                    kdir="${2:-}"
                    shift 2
                else
                    shift
                fi
            done
            if [ -n "$kdir" ] && [ -f "$kdir/kernel-metadata.json" ]; then
                if ! grep -Eq '"enable_gpu"[[:space:]]*:[[:space:]]*"false"' "$kdir/kernel-metadata.json"; then
                    echo "ERROR: expected enable_gpu=false in kernel-metadata.json" >&2
                    exit 98
                fi
            fi
            echo "Kernel version 1 successfully pushed."
            exit 0
            ;;
        status)
            printf '%s\n' "${KAGGLE_STUB_KERNEL_STATUS_OUT:-complete}"
            exit "${KAGGLE_STUB_KERNEL_STATUS_RC:-0}"
            ;;
        output)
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
            if [ -n "$out_dir" ]; then
                mkdir -p "$out_dir"
                if [ -n "${KAGGLE_STUB_KERNEL_RECEIPT:-}" ]; then
                    printf '%s\n' "$KAGGLE_STUB_KERNEL_RECEIPT" > "$out_dir/cpu_mount_verify.txt"
                elif [ -n "${KAGGLE_STUB_KERNEL_STAGE_DIR:-}" ]; then
                    actual_sha="$(sha256sum "$KAGGLE_STUB_KERNEL_STAGE_DIR/${KAGGLE_STUB_ARCHIVE_NAME}" | awk '{print $1}')"
                    printf 'T4X2_CPU_MOUNT_OK path=%s sha256=%s\n' \
                        "${KAGGLE_STUB_KERNEL_MOUNT_PATH}" "$actual_sha" > "$out_dir/cpu_mount_verify.txt"
                fi
            fi
            exit "${KAGGLE_STUB_KERNEL_OUTPUT_RC:-0}"
            ;;
        *)
            echo "unexpected kaggle kernels action: $action" >&2
            exit 2
            ;;
    esac
fi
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

# Case 10: Post-upload status HTTP 403 triggers zero-GPU headless CPU kernel mount fallback and passes on SHA-256 match.
OUT=""
RC=0
OUT="$(
    KAGGLE_STUB_INITIAL_STATUS_OUT="404 - Not Found" \
    KAGGLE_STUB_INITIAL_STATUS_RC=1 \
    KAGGLE_STUB_POLL1_OUT="403 - Forbidden" \
    KAGGLE_STUB_POLL1_RC=1 \
    KAGGLE_STUB_KERNEL_PUSH_RC=0 \
    KAGGLE_STUB_KERNEL_STATUS_OUT='testowner/t4x2-cpu-mount-verify has status "complete"' \
    KAGGLE_STUB_KERNEL_STAGE_DIR="$TMP_ROOT/stage-cpu_kernel_ok" \
    KAGGLE_STUB_ARCHIVE_NAME="${SLUG}.tar.gz" \
    KAGGLE_STUB_KERNEL_MOUNT_PATH="/kaggle/input/datasets/$DATASET/${SLUG}.tar.gz" \
    T4X2_CPU_VERIFY_MODE=kernel \
    run_case "cpu_kernel_ok" 2>&1
)" || RC=$?
[ "$RC" -eq 0 ] || fail "cpu_kernel_ok: expected exit 0, got $RC (out=$OUT)"
grep -q "kernels push" "$TMP_ROOT/log-cpu_kernel_ok" || fail "cpu_kernel_ok: expected kaggle kernels push"
grep -q "kernels output" "$TMP_ROOT/log-cpu_kernel_ok" || fail "cpu_kernel_ok: expected kaggle kernels output"
printf '%s\n' "$OUT" | grep -q "verify_dataset_cpu_mount: OK" || fail "cpu_kernel_ok: missing CPU mount OK marker"
printf '%s\n' "$OUT" | grep -q "persist_build_dataset: done.*verify=cpu-mount" || fail "cpu_kernel_ok: missing done marker"

# Case 11: Post-upload status HTTP 403 -> CPU kernel mount SHA-256 mismatch must fail closed.
OUT=""
RC=0
OUT="$(
    KAGGLE_STUB_INITIAL_STATUS_OUT="404 - Not Found" \
    KAGGLE_STUB_INITIAL_STATUS_RC=1 \
    KAGGLE_STUB_POLL1_OUT="403 - Forbidden" \
    KAGGLE_STUB_POLL1_RC=1 \
    KAGGLE_STUB_KERNEL_PUSH_RC=0 \
    KAGGLE_STUB_KERNEL_STATUS_OUT="complete" \
    KAGGLE_STUB_KERNEL_RECEIPT="T4X2_CPU_MOUNT_OK path=/kaggle/input/datasets/$DATASET/${SLUG}.tar.gz sha256=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" \
    T4X2_CPU_VERIFY_MODE=kernel \
    run_case "cpu_kernel_sha_mismatch" 2>&1
)" || RC=$?
[ "$RC" -ne 0 ] || fail "cpu_kernel_sha_mismatch: expected non-zero exit"
! printf '%s\n' "$OUT" | grep -q "persist_build_dataset: done" || fail "cpu_kernel_sha_mismatch: must not print done"
printf '%s\n' "$OUT" | grep -q "SHA-256 mismatch" || fail "cpu_kernel_sha_mismatch: expected SHA-256 mismatch diagnostic"

# Case 12: Post-upload files HTTP 403 -> JWS zero-GPU CPU session fallback via kgrun exec succeeds on fallback mount path.
JWS_INPUT_ROOT="$TMP_ROOT/fake-kaggle-input"
mkdir -p "$JWS_INPUT_ROOT/$SLUG"
cat > "$STUB_BIN/kgrun" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
if [ "${1:-}" = "exec" ]; then
    if [ -n "${KGRUN_STUB_COPY_FROM:-}" ] && [ -n "${KGRUN_STUB_COPY_TO:-}" ]; then
        mkdir -p "$(dirname "$KGRUN_STUB_COPY_TO")"
        cp "$KGRUN_STUB_COPY_FROM" "$KGRUN_STUB_COPY_TO"
    fi
    bash -s
    exit $?
fi
echo "unexpected kgrun args: $*" >&2
exit 2
EOF
chmod +x "$STUB_BIN/kgrun"

OUT=""
RC=0
OUT="$(
    KAGGLE_STUB_INITIAL_STATUS_OUT="404 - Not Found" \
    KAGGLE_STUB_INITIAL_STATUS_RC=1 \
    KAGGLE_STUB_POLL_OUT="ready" \
    KAGGLE_STUB_FILES_OUT="403 - Forbidden" \
    KAGGLE_STUB_FILES_RC=1 \
    KAGGLE_JUPYTER_URL="https://example.invalid/jws-mock" \
    T4X2_CPU_VERIFY_MODE=jws \
    T4X2_KAGGLE_INPUT_ROOT="$JWS_INPUT_ROOT" \
    KGRUN_STUB_COPY_FROM="$TMP_ROOT/stage-cpu_jws_ok/${SLUG}.tar.gz" \
    KGRUN_STUB_COPY_TO="$JWS_INPUT_ROOT/$SLUG/${SLUG}.tar.gz" \
    run_case "cpu_jws_ok" 2>&1
)" || RC=$?
[ "$RC" -eq 0 ] || fail "cpu_jws_ok: expected exit 0, got $RC (out=$OUT)"
printf '%s\n' "$OUT" | grep -q "verify_dataset_cpu_mount: OK" || fail "cpu_jws_ok: missing CPU mount OK marker"
printf '%s\n' "$OUT" | grep -q "persist_build_dataset: done.*verify=cpu-mount" || fail "cpu_jws_ok: missing done marker"

# Case 13: Post-upload files HTTP 403 -> JWS zero-GPU CPU session fallback fails closed when archive is missing.
EMPTY_INPUT_ROOT="$TMP_ROOT/empty-kaggle-input"
mkdir -p "$EMPTY_INPUT_ROOT"
OUT=""
RC=0
OUT="$(
    KAGGLE_STUB_INITIAL_STATUS_OUT="404 - Not Found" \
    KAGGLE_STUB_INITIAL_STATUS_RC=1 \
    KAGGLE_STUB_POLL_OUT="ready" \
    KAGGLE_STUB_FILES_OUT="403 - Forbidden" \
    KAGGLE_STUB_FILES_RC=1 \
    KAGGLE_JUPYTER_URL="https://example.invalid/jws-mock" \
    T4X2_CPU_VERIFY_MODE=jws \
    T4X2_KAGGLE_INPUT_ROOT="$EMPTY_INPUT_ROOT" \
    run_case "cpu_jws_missing" 2>&1
)" || RC=$?
[ "$RC" -ne 0 ] || fail "cpu_jws_missing: expected non-zero exit"
! printf '%s\n' "$OUT" | grep -q "persist_build_dataset: done" || fail "cpu_jws_missing: must not print done"
printf '%s\n' "$OUT" | grep -q "reason=missing" || fail "cpu_jws_missing: expected missing archive diagnostic"

echo "test_persist_build_dataset: PASS (13/13 cases)"
