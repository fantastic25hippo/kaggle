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

record_stage() {
    local stage_dir=""
    while [ "$#" -gt 0 ]; do
        if [ "$1" = "-p" ]; then
            stage_dir="${2:-}"
            shift 2
        else
            shift
        fi
    done
    if [ -n "$stage_dir" ] && [ -n "${KAGGLE_STUB_SAVED_STAGE:-}" ]; then
        printf '%s\n' "$stage_dir" > "$KAGGLE_STUB_SAVED_STAGE"
    fi
}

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
        shift 2
        record_stage "$@"
        exit "${KAGGLE_STUB_CREATE_RC:-0}"
        ;;
    version)
        shift 2
        record_stage "$@"
        exit "${KAGGLE_STUB_VERSION_RC:-0}"
        ;;
    files)
        has_csv=0
        for arg in "$@"; do
            if [ "$arg" = "--csv" ]; then
                has_csv=1
            fi
        done
        if [ "$has_csv" -ne 1 ]; then
            echo "error: stub expects --csv flag on kaggle datasets files" >&2
            exit 2
        fi
        if [ "${KAGGLE_STUB_FILES_RC:-0}" -ne 0 ]; then
            printf '%s\n' "${KAGGLE_STUB_FILES_OUT:-403 - Forbidden}" >&2
            exit "${KAGGLE_STUB_FILES_RC}"
        fi
        if [ -n "${KAGGLE_STUB_FILES_OUT+x}" ]; then
            printf '%s\n' "$KAGGLE_STUB_FILES_OUT"
            exit 0
        fi
        stage_dir="$(cat "$KAGGLE_STUB_SAVED_STAGE")"
        printf 'name,size,creationDate\n'
        for f in "$stage_dir"/*; do
            base="$(basename "$f")"
            [ "$base" = "dataset-metadata.json" ] && continue
            sz="$(stat -c %s "$f")"
            printf '%s,%s,2026-12-31\n' "$base" "$sz"
        done
        exit 0
        ;;
    download)
        # kaggle datasets download <dataset> -f SHA256SUMS.txt -p <dir> [--unzip]
        file_name=""
        out_dir=""
        shift 2
        while [ "$#" -gt 0 ]; do
            case "$1" in
                -f)
                    file_name="${2:-}"
                    shift 2
                    ;;
                -p)
                    out_dir="${2:-}"
                    shift 2
                    ;;
                *)
                    shift
                    ;;
            esac
        done
        if [ "${KAGGLE_STUB_DL_RC:-0}" -ne 0 ]; then
            printf '%s\n' "${KAGGLE_STUB_DL_ERR:-403 Forbidden}" >&2
            exit "${KAGGLE_STUB_DL_RC}"
        fi
        if [ "$file_name" != "SHA256SUMS.txt" ] || [ -z "$out_dir" ]; then
            echo "unexpected download args: file=$file_name out_dir=$out_dir" >&2
            exit 2
        fi
        mkdir -p "$out_dir"
        if [ -n "${KAGGLE_STUB_DL_SHA256SUMS+x}" ]; then
            printf '%s\n' "$KAGGLE_STUB_DL_SHA256SUMS" > "$out_dir/SHA256SUMS.txt"
        else
            stage_dir="$(cat "$KAGGLE_STUB_SAVED_STAGE")"
            cp "$stage_dir/SHA256SUMS.txt" "$out_dir/SHA256SUMS.txt"
        fi
        exit 0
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
        mcount=0
        if [ -f "$KAGGLE_STUB_META_COUNT" ]; then
            mcount="$(cat "$KAGGLE_STUB_META_COUNT")"
        fi
        mcount=$((mcount + 1))
        echo "$mcount" > "$KAGGLE_STUB_META_COUNT"
        meta_json="${KAGGLE_STUB_META_JSON:-}"
        if [ "$mcount" -eq 1 ] && [ -n "${KAGGLE_STUB_META_1+x}" ]; then
            meta_json="$KAGGLE_STUB_META_1"
        elif [ "$mcount" -eq 2 ] && [ -n "${KAGGLE_STUB_META_2+x}" ]; then
            meta_json="$KAGGLE_STUB_META_2"
        elif [ "$mcount" -eq 3 ] && [ -n "${KAGGLE_STUB_META_3+x}" ]; then
            meta_json="$KAGGLE_STUB_META_3"
        fi
        if [ -n "$out_dir" ]; then
            printf '%s\n' "$meta_json" > "$out_dir/dataset-metadata.json"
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

# Create a minimal valid build tree including nested CMakeFiles/**/*.o.
BUILD_DIR="$TMP_ROOT/build"
mkdir -p "$BUILD_DIR/bin" "$BUILD_DIR/CMakeFiles/foo.dir"
printf '#!/usr/bin/env bash\necho ok\n' > "$BUILD_DIR/bin/llama-server"
chmod +x "$BUILD_DIR/bin/llama-server"
printf 'ninja_required_version = 1.5\n' > "$BUILD_DIR/build.ninja"
printf 'CMAKE_BUILD_TYPE:STRING=Release\n' > "$BUILD_DIR/CMakeCache.txt"
printf 'obj-root' > "$BUILD_DIR/foo.o"
printf 'obj-nested' > "$BUILD_DIR/CMakeFiles/foo.dir/bar.o"
printf 'cmake-rule' > "$BUILD_DIR/CMakeFiles/rules.ninja"

DATASET="testowner/t4x2-llamacpp-7635c1fd-sm75"
SLUG="t4x2-llamacpp-7635c1fd-sm75"

run_case() {
    local name="$1"
    local stage="$TMP_ROOT/stage-$name"
    local log="$TMP_ROOT/log-$name"
    local cnt="$TMP_ROOT/cnt-$name"
    local mcnt="$TMP_ROOT/mcnt-$name"
    local saved="$TMP_ROOT/saved-$name"
    local extra_bin="${CASE_EXTRA_BIN:-}"
    local run_path="$STUB_BIN:$PATH"
    if [ -n "$extra_bin" ]; then
        run_path="$extra_bin:$run_path"
    fi
    rm -f "$log" "$cnt" "$mcnt" "$saved"
    PATH="$run_path" \
    KAGGLE_STUB_LOG="$log" \
    KAGGLE_STUB_STATUS_COUNT="$cnt" \
    KAGGLE_STUB_META_COUNT="$mcnt" \
    KAGGLE_STUB_SAVED_STAGE="$saved" \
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

# Case 3: HTTP 404 creates dataset, emits deduplicated .tar.gz even with zstd on PATH, polls pending->ready, verifies files --csv, SHA256SUMS.txt & isPrivate.
OUT=""
RC=0
OUT="$(
    KAGGLE_STUB_INITIAL_STATUS_OUT="404 - Not Found" \
    KAGGLE_STUB_INITIAL_STATUS_RC=1 \
    KAGGLE_STUB_POLL1_OUT="pending" \
    KAGGLE_STUB_POLL1_RC=0 \
    KAGGLE_STUB_POLL_OUT="ready" \
    KAGGLE_STUB_POLL_RC=0 \
    KAGGLE_STUB_META_JSON='{"id":"'"$DATASET"'","isPrivate":true,"currentVersionNumber":1}' \
    run_case "http404_ok" 2>&1
)" || RC=$?
[ "$RC" -eq 0 ] || fail "http404_ok: expected exit 0, got $RC (out=$OUT)"
ARCHIVE_404="$TMP_ROOT/stage-http404_ok/${SLUG}.tar.gz"
[ -f "$ARCHIVE_404" ] || fail "http404_ok: expected .tar.gz archive"
[ ! -f "$TMP_ROOT/stage-http404_ok/${SLUG}.tar.zst" ] || fail "http404_ok: unexpected .tar.zst archive"
grep -q "datasets create" "$TMP_ROOT/log-http404_ok" || fail "http404_ok: expected kaggle datasets create"
grep -q "datasets files .* --csv" "$TMP_ROOT/log-http404_ok" || fail "http404_ok: expected kaggle datasets files --csv"
grep -q "datasets download .* -f SHA256SUMS.txt" "$TMP_ROOT/log-http404_ok" || fail "http404_ok: expected kaggle datasets download SHA256SUMS.txt"
grep -q "datasets metadata" "$TMP_ROOT/log-http404_ok" || fail "http404_ok: expected kaggle datasets metadata"
(cd "$TMP_ROOT/stage-http404_ok" && sha256sum -c SHA256SUMS.txt >/dev/null) || fail "http404_ok: SHA256SUMS.txt mismatch"
# Verify zero duplicate tar entries and exact single inclusion of nested CMakeFiles/foo.dir/bar.o.
TAR_ENTRIES="$(tar -tzf "$ARCHIVE_404")"
DUPE_COUNT="$(printf '%s\n' "$TAR_ENTRIES" | sort | uniq -d | wc -l | tr -d '[:space:]')"
[ "$DUPE_COUNT" -eq 0 ] || fail "http404_ok: expected 0 duplicate tar entries, got $DUPE_COUNT"
BAR_COUNT="$(printf '%s\n' "$TAR_ENTRIES" | grep -cx "CMakeFiles/foo.dir/bar.o")"
[ "$BAR_COUNT" -eq 1 ] || fail "http404_ok: expected CMakeFiles/foo.dir/bar.o once, got $BAR_COUNT"
for req in "bin/llama-server" "build.ninja" "CMakeCache.txt"; do
    printf '%s\n' "$TAR_ENTRIES" | grep -qx "$req" || fail "http404_ok: archive missing $req"
done
printf '%s\n' "$OUT" | grep -q "persist_build_dataset: done" || fail "http404_ok: expected done marker"

# Case 4: Existing dataset (initial status rc=0) records pre-upload version, calls version, polls past stale ready(v2) to ready(v3), and verifies readback.
OUT=""
RC=0
OUT="$(
    CASE_MAX_ATTEMPTS=4 \
    KAGGLE_STUB_INITIAL_STATUS_OUT="ready" \
    KAGGLE_STUB_INITIAL_STATUS_RC=0 \
    KAGGLE_STUB_POLL_OUT="ready" \
    KAGGLE_STUB_POLL_RC=0 \
    KAGGLE_STUB_META_1='{"id":"'"$DATASET"'","isPrivate":true,"currentVersionNumber":2}' \
    KAGGLE_STUB_META_2='{"id":"'"$DATASET"'","isPrivate":true,"currentVersionNumber":2}' \
    KAGGLE_STUB_META_3='{"id":"'"$DATASET"'","isPrivate":true,"currentVersionNumber":3}' \
    KAGGLE_STUB_META_JSON='{"id":"'"$DATASET"'","isPrivate":true,"currentVersionNumber":3}' \
    run_case "version_ok" 2>&1
)" || RC=$?
[ "$RC" -eq 0 ] || fail "version_ok: expected exit 0, got $RC (out=$OUT)"
grep -q "datasets version" "$TMP_ROOT/log-version_ok" || fail "version_ok: expected kaggle datasets version"
! grep -q "datasets create" "$TMP_ROOT/log-version_ok" || fail "version_ok: must not call create"
[ "$(cat "$TMP_ROOT/mcnt-version_ok")" -eq 3 ] || fail "version_ok: expected 3 metadata calls (pre=v2, stale=v2, bumped=v3)"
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

# Case 6: Post-upload files --csv missing SHA256SUMS.txt -> must fail non-zero without done.
OUT=""
RC=0
OUT="$(
    KAGGLE_STUB_INITIAL_STATUS_OUT="404 - Not Found" \
    KAGGLE_STUB_INITIAL_STATUS_RC=1 \
    KAGGLE_STUB_POLL_OUT="ready" \
    KAGGLE_STUB_FILES_OUT="name,size,creationDate
${SLUG}.tar.gz,$(stat -c %s "$ARCHIVE_404"),2026-12-31" \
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

# Case 9: BUILD_DIR containing pipe and space characters archives cleanly and writes valid JSON metadata.
SPECIAL_BUILD_DIR="$TMP_ROOT/build|dir with spaces"
mkdir -p "$SPECIAL_BUILD_DIR/bin" "$SPECIAL_BUILD_DIR/CMakeFiles/sub.dir"
printf '#!/usr/bin/env bash\necho ok\n' > "$SPECIAL_BUILD_DIR/bin/llama-server"
chmod +x "$SPECIAL_BUILD_DIR/bin/llama-server"
printf 'ninja_required_version = 1.5\n' > "$SPECIAL_BUILD_DIR/build.ninja"
printf 'CMAKE_BUILD_TYPE:STRING=Release\n' > "$SPECIAL_BUILD_DIR/CMakeCache.txt"
printf 'obj' > "$SPECIAL_BUILD_DIR/CMakeFiles/sub.dir/foo.o"
OUT=""
RC=0
OUT="$(
    BUILD_DIR="$SPECIAL_BUILD_DIR" \
    KAGGLE_STUB_INITIAL_STATUS_OUT="404 - Not Found" \
    KAGGLE_STUB_INITIAL_STATUS_RC=1 \
    KAGGLE_STUB_POLL_OUT="ready" \
    KAGGLE_STUB_META_JSON='{"id":"'"$DATASET"'","isPrivate":true}' \
    run_case "special_dir" 2>&1
)" || RC=$?
[ "$RC" -eq 0 ] || fail "special_dir: expected exit 0, got $RC (out=$OUT)"
tar -tzf "$TMP_ROOT/stage-special_dir/${SLUG}.tar.gz" | grep -qx "bin/llama-server" || fail "special_dir: archive missing bin/llama-server"
grep -Fq "\"id\": \"$DATASET\"" "$TMP_ROOT/stage-special_dir/dataset-metadata.json" || fail "special_dir: dataset-metadata.json missing id"

# Case 10: Missing build.ninja fails pre-upload validation before invoking kaggle.
NO_NINJA_DIR="$TMP_ROOT/build-no-ninja"
mkdir -p "$NO_NINJA_DIR/bin"
printf '#!/usr/bin/env bash\necho ok\n' > "$NO_NINJA_DIR/bin/llama-server"
chmod +x "$NO_NINJA_DIR/bin/llama-server"
printf 'CMAKE_BUILD_TYPE:STRING=Release\n' > "$NO_NINJA_DIR/CMakeCache.txt"
OUT=""
RC=0
OUT="$(
    BUILD_DIR="$NO_NINJA_DIR" \
    KAGGLE_STUB_INITIAL_STATUS_OUT="404 - Not Found" \
    KAGGLE_STUB_INITIAL_STATUS_RC=1 \
    run_case "missing_build_ninja" 2>&1
)" || RC=$?
[ "$RC" -ne 0 ] || fail "missing_build_ninja: expected non-zero exit"
[ ! -f "$TMP_ROOT/log-missing_build_ninja" ] || fail "missing_build_ninja: must fail before calling kaggle"
printf '%s\n' "$OUT" | grep -q "missing required build file: build.ninja" || fail "missing_build_ninja: expected build.ninja diagnostic (out=$OUT)"
! printf '%s\n' "$OUT" | grep -q "persist_build_dataset: done" || fail "missing_build_ninja: must not print done"

# Case 11: Missing CMakeCache.txt fails pre-upload validation before invoking kaggle.
NO_CACHE_DIR="$TMP_ROOT/build-no-cache"
mkdir -p "$NO_CACHE_DIR/bin"
printf '#!/usr/bin/env bash\necho ok\n' > "$NO_CACHE_DIR/bin/llama-server"
chmod +x "$NO_CACHE_DIR/bin/llama-server"
printf 'ninja_required_version = 1.5\n' > "$NO_CACHE_DIR/build.ninja"
OUT=""
RC=0
OUT="$(
    BUILD_DIR="$NO_CACHE_DIR" \
    KAGGLE_STUB_INITIAL_STATUS_OUT="404 - Not Found" \
    KAGGLE_STUB_INITIAL_STATUS_RC=1 \
    run_case "missing_cmakecache" 2>&1
)" || RC=$?
[ "$RC" -ne 0 ] || fail "missing_cmakecache: expected non-zero exit"
[ ! -f "$TMP_ROOT/log-missing_cmakecache" ] || fail "missing_cmakecache: must fail before calling kaggle"
printf '%s\n' "$OUT" | grep -q "missing required build file: CMakeCache.txt" || fail "missing_cmakecache: expected CMakeCache.txt diagnostic (out=$OUT)"

# Case 12: Corrupt archive stream fails pre-upload readability check before invoking kaggle.
CORRUPT_BIN="$TMP_ROOT/corrupt-bin"
mkdir -p "$CORRUPT_BIN"
REAL_GZIP="$(command -v gzip)"
cat > "$CORRUPT_BIN/gzip" <<EOF
#!/usr/bin/env bash
for arg in "\$@"; do
    if [ "\$arg" = "-d" ] || [ "\$arg" = "--decompress" ]; then
        exec "$REAL_GZIP" "\$@"
    fi
done
cat >/dev/null
printf 'corrupt-not-a-gzip-stream'
EOF
chmod +x "$CORRUPT_BIN/gzip"
OUT=""
RC=0
OUT="$(
    CASE_EXTRA_BIN="$CORRUPT_BIN" \
    KAGGLE_STUB_INITIAL_STATUS_OUT="404 - Not Found" \
    KAGGLE_STUB_INITIAL_STATUS_RC=1 \
    run_case "corrupt_archive" 2>&1
)" || RC=$?
[ "$RC" -ne 0 ] || fail "corrupt_archive: expected non-zero exit"
[ ! -f "$TMP_ROOT/log-corrupt_archive" ] || fail "corrupt_archive: must fail before calling kaggle"
printf '%s\n' "$OUT" | grep -q "readability check failed" || fail "corrupt_archive: expected readability diagnostic (out=$OUT)"
! printf '%s\n' "$OUT" | grep -q "persist_build_dataset: done" || fail "corrupt_archive: must not print done"

# Case 13: Update run where remote version stays stale (v2) times out and fails closed.
OUT=""
RC=0
OUT="$(
    CASE_MAX_ATTEMPTS=2 \
    KAGGLE_STUB_INITIAL_STATUS_OUT="ready" \
    KAGGLE_STUB_INITIAL_STATUS_RC=0 \
    KAGGLE_STUB_POLL_OUT="ready" \
    KAGGLE_STUB_POLL_RC=0 \
    KAGGLE_STUB_META_JSON='{"id":"'"$DATASET"'","isPrivate":true,"currentVersionNumber":2}' \
    run_case "stale_version_timeout" 2>&1
)" || RC=$?
[ "$RC" -ne 0 ] || fail "stale_version_timeout: expected non-zero exit"
printf '%s\n' "$OUT" | grep -q "stale version=2" || fail "stale_version_timeout: expected stale version diagnostic (out=$OUT)"
! printf '%s\n' "$OUT" | grep -q "persist_build_dataset: done" || fail "stale_version_timeout: must not print done"

# Case 14: Remote byte-size mismatch in kaggle datasets files --csv fails closed without done.
OUT=""
RC=0
OUT="$(
    KAGGLE_STUB_INITIAL_STATUS_OUT="404 - Not Found" \
    KAGGLE_STUB_INITIAL_STATUS_RC=1 \
    KAGGLE_STUB_POLL_OUT="ready" \
    KAGGLE_STUB_FILES_OUT="name,size,creationDate
${SLUG}.tar.gz,1,2026-12-31
SHA256SUMS.txt,99,2026-12-31" \
    KAGGLE_STUB_META_JSON='{"id":"'"$DATASET"'","isPrivate":true}' \
    run_case "remote_size_mismatch" 2>&1
)" || RC=$?
[ "$RC" -ne 0 ] || fail "remote_size_mismatch: expected non-zero exit"
printf '%s\n' "$OUT" | grep -q "remote byte-size mismatch" || fail "remote_size_mismatch: expected byte-size mismatch diagnostic (out=$OUT)"
! printf '%s\n' "$OUT" | grep -q "persist_build_dataset: done" || fail "remote_size_mismatch: must not print done"

# Case 15: Remote SHA256SUMS.txt hash mismatch fails closed without done.
OUT=""
RC=0
OUT="$(
    KAGGLE_STUB_INITIAL_STATUS_OUT="404 - Not Found" \
    KAGGLE_STUB_INITIAL_STATUS_RC=1 \
    KAGGLE_STUB_POLL_OUT="ready" \
    KAGGLE_STUB_DL_SHA256SUMS="0000000000000000000000000000000000000000000000000000000000000000  ${SLUG}.tar.gz" \
    KAGGLE_STUB_META_JSON='{"id":"'"$DATASET"'","isPrivate":true}' \
    run_case "remote_sha256_mismatch" 2>&1
)" || RC=$?
[ "$RC" -ne 0 ] || fail "remote_sha256_mismatch: expected non-zero exit"
printf '%s\n' "$OUT" | grep -q "SHA256SUMS.txt hash mismatch" || fail "remote_sha256_mismatch: expected hash mismatch diagnostic (out=$OUT)"
! printf '%s\n' "$OUT" | grep -q "persist_build_dataset: done" || fail "remote_sha256_mismatch: must not print done"

echo "test_persist_build_dataset: PASS (15/15 cases)"
