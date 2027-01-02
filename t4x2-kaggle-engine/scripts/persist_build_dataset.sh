#!/usr/bin/env bash
# Persist a compiled llama.cpp build (+ incremental build cache) as a private
# Kaggle dataset so future VMs can skip the cold nvcc compile.
#
# Usage: persist_build_dataset.sh [BUILD_DIR] [DATASET_SLUG] [STAGE_DIR]
#   BUILD_DIR   build tree containing bin/ (default: $T4X2_BUILD_DIR or /tmp/build-7635c1fd)
#   DATASET     owner/slug (default: $T4X2_DATASET or zainzulu/t4x2-llamacpp-7635c1fd-sm75)
#   STAGE_DIR   staging dir for payload+metadata (default: $T4X2_STAGE_DIR or a private mktemp -d dir cleaned up on exit)
#
# Packages bin/ (llama-server + runtime libs) AND the incremental cache
# (build.ninja, CMakeCache.txt, CMakeFiles/, all *.o) into one archive
# (.tar.gz by default to match engine config archive_name), writes
# dataset-metadata.json with "isPrivate": true, prints SHA-256 + byte size,
# then creates the dataset (kaggle datasets create -p <stage>) on HTTP 404
# or bumps a new version (kaggle datasets version -p <stage> -m "<msg>")
# when the dataset exists. Fails closed on HTTP 403/unknown status errors
# and verifies post-upload readiness, remote files, and isPrivate metadata.
# Never prints credentials; the kaggle CLI uses its own configured auth.
set -euo pipefail

BUILD_DIR="${1:-${T4X2_BUILD_DIR:-/tmp/build-7635c1fd}}"
DATASET="${2:-${T4X2_DATASET:-zainzulu/t4x2-llamacpp-7635c1fd-sm75}}"
STAGE="${3:-${T4X2_STAGE_DIR:-}}"
AUTO_STAGE=0
SLUG="${DATASET##*/}"
ARCHIVE_NAME="${T4X2_ARCHIVE_NAME:-${SLUG}.tar.gz}"
VERIFY_MAX_ATTEMPTS="${T4X2_VERIFY_MAX_ATTEMPTS:-30}"
VERIFY_POLL_SECS="${T4X2_VERIFY_POLL_SECS:-5}"

if [ ! -d "$BUILD_DIR" ]; then
    echo "error: build dir not found: $BUILD_DIR" >&2
    exit 1
fi
if [ ! -x "$BUILD_DIR/bin/llama-server" ]; then
    echo "error: $BUILD_DIR/bin/llama-server missing or not executable" >&2
    exit 1
fi
if ! command -v kaggle >/dev/null 2>&1; then
    echo "error: kaggle CLI not found in PATH" >&2
    exit 1
fi
case "$ARCHIVE_NAME" in
    ""|*/*|*..*)
        echo "error: invalid archive name: $ARCHIVE_NAME" >&2
        exit 1
        ;;
esac
if ! [[ "$VERIFY_MAX_ATTEMPTS" =~ ^[1-9][0-9]*$ ]]; then
    echo "error: T4X2_VERIFY_MAX_ATTEMPTS must be a positive integer, got: $VERIFY_MAX_ATTEMPTS" >&2
    exit 1
fi
if ! [[ "$VERIFY_POLL_SECS" =~ ^[0-9]+$ ]]; then
    echo "error: T4X2_VERIFY_POLL_SECS must be a non-negative integer, got: $VERIFY_POLL_SECS" >&2
    exit 1
fi

FILE_LIST=""
VERIFY_META_DIR=""
cleanup() {
    [ -n "$FILE_LIST" ] && rm -f "$FILE_LIST"
    [ -n "$VERIFY_META_DIR" ] && rm -rf "$VERIFY_META_DIR"
    if [ "$AUTO_STAGE" -eq 1 ] && [ -n "$STAGE" ]; then
        rm -rf "$STAGE"
    fi
}
trap cleanup EXIT

if [ -z "$STAGE" ]; then
    STAGE="$(mktemp -d "${TMPDIR:-/tmp}/t4x2-dataset-stage.XXXXXX")"
    AUTO_STAGE=1
else
    while [ "$STAGE" != "/" ] && [ "${STAGE%/}" != "$STAGE" ]; do
        STAGE="${STAGE%/}"
    done
    if [ "$STAGE" = "/" ]; then
        echo "error: refusing to use / as staging dir" >&2
        exit 1
    fi
    if [ -L "$STAGE" ]; then
        echo "error: staging dir must not be a symlink: $STAGE" >&2
        exit 1
    fi
    if [ -e "$STAGE" ]; then
        if [ ! -d "$STAGE" ]; then
            echo "error: staging path exists and is not a directory: $STAGE" >&2
            exit 1
        fi
        if [ ! -O "$STAGE" ]; then
            echo "error: staging dir is not owned by current user: $STAGE" >&2
            exit 1
        fi
    fi
    rm -rf "$STAGE"
    (umask 077 && mkdir -p "$STAGE")
    if [ -L "$STAGE" ] || [ ! -d "$STAGE" ] || [ ! -O "$STAGE" ]; then
        echo "error: staging dir is not a private directory owned by current user: $STAGE" >&2
        exit 1
    fi
    chmod 0700 "$STAGE"
fi

# Archive payload: bin/ + ninja/cache files + every CMakeFiles dir and object.
# File list is built with find so no shell glob limits apply on large trees.
FILE_LIST="$(mktemp)"
(
    cd "$BUILD_DIR"
    find . \( -name CMakeFiles -type d \) -o -name '*.o' -o -path './bin/*' \
        -o -name build.ninja -o -name CMakeCache.txt
) | while IFS= read -r rel; do
    printf '%s\n' "${rel#./}"
done | sort -u > "$FILE_LIST"

PAYLOAD="$STAGE/$ARCHIVE_NAME"
case "$ARCHIVE_NAME" in
    *.tar.gz|*.tgz)
        (cd "$BUILD_DIR" && tar -cf - -T "$FILE_LIST") | gzip -9 > "$PAYLOAD"
        ;;
    *.tar.zst)
        if ! command -v zstd >/dev/null 2>&1; then
            echo "error: zstd required for archive $ARCHIVE_NAME" >&2
            exit 1
        fi
        (cd "$BUILD_DIR" && tar -cf - -T "$FILE_LIST") | zstd -q -19 > "$PAYLOAD"
        ;;
    *.tar)
        (cd "$BUILD_DIR" && tar -cf "$PAYLOAD" -T "$FILE_LIST")
        ;;
    *)
        echo "error: unsupported archive format: $ARCHIVE_NAME (expected .tar.gz, .tgz, .tar.zst, or .tar)" >&2
        exit 1
        ;;
esac
rm -f "$FILE_LIST"
FILE_LIST=""

json_esc() {
    local s="${1-}"
    s="${s//\\/\\\\}"
    s="${s//\"/\\\"}"
    s="${s//$'\n'/\\n}"
    s="${s//$'\r'/\\r}"
    s="${s//$'\t'/\\t}"
    printf '%s' "$s"
}

printf '{\n    "title": "%s",\n    "id": "%s",\n    "licenses": [{"name": "CC0-1.0"}],\n    "isPrivate": true\n}\n' \
    "$(json_esc "$SLUG")" "$(json_esc "$DATASET")" > "$STAGE/dataset-metadata.json"

BYTES="$(stat -c %s "$PAYLOAD")"
SHA256="$(sha256sum "$PAYLOAD" | awk '{print $1}')"
printf '%s  %s\n' "$SHA256" "$ARCHIVE_NAME" > "$STAGE/SHA256SUMS.txt"
echo "payload=$PAYLOAD"
echo "bytes=$BYTES"
echo "sha256=$SHA256"
echo "dataset=$DATASET stage=$STAGE"

is_auth_error() {
    printf '%s' "$1" | grep -Eiq '(^|[^0-9])403([^0-9]|$)|forbidden|unauthorized|permission denied'
}

is_not_found_error() {
    printf '%s' "$1" | grep -Eiq '(^|[^0-9])404([^0-9]|$)|not[[:space:]]+found'
}

MSG="sm_75 build cache 7635c1fd payload_sha256=$SHA256 bytes=$BYTES"
STATUS_OUT=""
STATUS_RC=0
STATUS_OUT="$(kaggle datasets status "$DATASET" 2>&1)" || STATUS_RC=$?
if is_auth_error "$STATUS_OUT"; then
    echo "error: kaggle datasets status authorization failure (HTTP 403, rc=$STATUS_RC) for $DATASET: $STATUS_OUT" >&2
    echo "remediation: verify Kaggle API token permissions/owner match and dataset privacy settings, then re-run 'kaggle datasets status $DATASET'" >&2
    exit 1
elif [ "$STATUS_RC" -eq 0 ]; then
    echo "dataset exists: creating new version"
    kaggle datasets version -p "$STAGE" -m "$MSG"
elif is_not_found_error "$STATUS_OUT"; then
    echo "dataset not found: creating private dataset"
    kaggle datasets create -p "$STAGE"
else
    echo "error: kaggle datasets status failed (rc=$STATUS_RC) for $DATASET: $STATUS_OUT" >&2
    exit 1
fi

# Bounded post-upload readback verification:
# 1. Poll kaggle datasets status until ready.
READY=0
LAST_POLL_OUT=""
for ((attempt = 1; attempt <= VERIFY_MAX_ATTEMPTS; attempt++)); do
    POLL_OUT=""
    POLL_RC=0
    POLL_OUT="$(kaggle datasets status "$DATASET" 2>&1)" || POLL_RC=$?
    LAST_POLL_OUT="$POLL_OUT"
    if is_auth_error "$POLL_OUT"; then
        echo "error: post-upload kaggle datasets status authorization failure (HTTP 403, rc=$POLL_RC) for $DATASET: $POLL_OUT" >&2
        echo "remediation: verify Kaggle API token permissions/owner match and dataset privacy settings, then re-run 'kaggle datasets status $DATASET'" >&2
        exit 1
    fi
    if [ "$POLL_RC" -eq 0 ]; then
        NORM_STATUS="$(printf '%s' "$POLL_OUT" | tr '[:upper:]' '[:lower:]' | tr -d '\r' | xargs)"
        case "$NORM_STATUS" in
            ready|*.ready)
                READY=1
                break
                ;;
            *error*|*fail*)
                echo "error: post-upload dataset status reported failure for $DATASET: $POLL_OUT" >&2
                exit 1
                ;;
        esac
    fi
    if [ "$attempt" -lt "$VERIFY_MAX_ATTEMPTS" ] && [ "$VERIFY_POLL_SECS" -gt 0 ]; then
        sleep "$VERIFY_POLL_SECS"
    fi
done
if [ "$READY" -ne 1 ]; then
    echo "error: timed out waiting for post-upload dataset $DATASET to reach ready status after $VERIFY_MAX_ATTEMPTS attempts (last: $LAST_POLL_OUT)" >&2
    echo "remediation: run 'kaggle datasets status $DATASET' to check processing state before using this cache" >&2
    exit 1
fi

# 2. List remote files and confirm both the archive and SHA256SUMS.txt exist.
FILES_OUT=""
FILES_RC=0
FILES_OUT="$(kaggle datasets files "$DATASET" 2>&1)" || FILES_RC=$?
if [ "$FILES_RC" -ne 0 ]; then
    if is_auth_error "$FILES_OUT"; then
        echo "error: Kaggle returned HTTP 403 while listing files for $DATASET: $FILES_OUT" >&2
        echo "remediation: verify Kaggle API credentials have read access to private dataset $DATASET" >&2
    else
        echo "error: post-upload kaggle datasets files failed for $DATASET: $FILES_OUT" >&2
    fi
    exit 1
fi
if ! printf '%s\n' "$FILES_OUT" | grep -Fq "$ARCHIVE_NAME"; then
    echo "error: post-upload remote file list missing archive $ARCHIVE_NAME for $DATASET" >&2
    exit 1
fi
if ! printf '%s\n' "$FILES_OUT" | grep -Fq "SHA256SUMS.txt"; then
    echo "error: post-upload remote file list missing SHA256SUMS.txt for $DATASET" >&2
    exit 1
fi

# 3. Fetch remote metadata and confirm isPrivate is true.
VERIFY_META_DIR="$(mktemp -d)"
META_OUT=""
if ! META_OUT="$(kaggle datasets metadata "$DATASET" -p "$VERIFY_META_DIR" 2>&1)"; then
    echo "error: post-upload kaggle datasets metadata failed for $DATASET: $META_OUT" >&2
    exit 1
fi
REMOTE_META="$VERIFY_META_DIR/dataset-metadata.json"
if [ ! -f "$REMOTE_META" ]; then
    echo "error: post-upload dataset-metadata.json not found for $DATASET" >&2
    exit 1
fi
if ! grep -Eq '"isPrivate"[[:space:]]*:[[:space:]]*true([[:space:]]*[,}])' "$REMOTE_META"; then
    echo "error: post-upload dataset $DATASET metadata does not confirm isPrivate=true" >&2
    exit 1
fi

echo "persist_build_dataset: done dataset=$DATASET sha256=$SHA256 bytes=$BYTES"
