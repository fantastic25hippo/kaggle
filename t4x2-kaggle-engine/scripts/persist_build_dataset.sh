#!/usr/bin/env bash
# Persist a compiled llama.cpp build (+ incremental build cache) as a private
# Kaggle dataset so future VMs can skip the cold nvcc compile.
#
# Usage: persist_build_dataset.sh [BUILD_DIR] [DATASET_SLUG] [STAGE_DIR]
#   BUILD_DIR   build tree containing bin/ (default: $T4X2_BUILD_DIR or /tmp/build-7635c1fd)
#   DATASET     owner/slug (default: $T4X2_DATASET or zainzulu/t4x2-llamacpp-7635c1fd-sm75)
#   STAGE_DIR   staging dir for payload+metadata (default: $T4X2_STAGE_DIR or /tmp/t4x2-dataset-stage)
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
STAGE="${3:-${T4X2_STAGE_DIR:-/tmp/t4x2-dataset-stage}}"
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
ARCHIVE_LIST=""
PRE_META_DIR=""
VERIFY_META_DIR=""
VERIFY_DL_DIR=""
cleanup() {
    [ -n "$FILE_LIST" ] && rm -f "$FILE_LIST"
    [ -n "$ARCHIVE_LIST" ] && rm -f "$ARCHIVE_LIST"
    [ -n "$PRE_META_DIR" ] && rm -rf "$PRE_META_DIR"
    [ -n "$VERIFY_META_DIR" ] && rm -rf "$VERIFY_META_DIR"
    [ -n "$VERIFY_DL_DIR" ] && rm -rf "$VERIFY_DL_DIR"
}
trap cleanup EXIT

rm -rf "$STAGE"
mkdir -p "$STAGE"

# Archive payload: bin/ + ninja/cache files + regular files/symlinks under CMakeFiles and objects.
# Select only regular files and symlinks (never directories) and pass --no-recursion to tar
# so nested CMakeFiles/**/*.o objects are archived exactly once.
FILE_LIST="$(mktemp)"
(
    cd "$BUILD_DIR"
    find . \( -type f -o -type l \) \( \
        -path './CMakeFiles/*' -o -path '*/CMakeFiles/*' \
        -o -name '*.o' \
        -o -path './bin/*' \
        -o -name build.ninja -o -name CMakeCache.txt \
    \)
) | while IFS= read -r rel; do
    printf '%s\n' "${rel#./}"
done | sort -u > "$FILE_LIST"

PAYLOAD="$STAGE/$ARCHIVE_NAME"
case "$ARCHIVE_NAME" in
    *.tar.gz|*.tgz)
        (cd "$BUILD_DIR" && tar --no-recursion -cf - -T "$FILE_LIST") | gzip -9 > "$PAYLOAD"
        ;;
    *.tar.zst)
        if ! command -v zstd >/dev/null 2>&1; then
            echo "error: zstd required for archive $ARCHIVE_NAME" >&2
            exit 1
        fi
        (cd "$BUILD_DIR" && tar --no-recursion -cf - -T "$FILE_LIST") | zstd -q -19 > "$PAYLOAD"
        ;;
    *.tar)
        (cd "$BUILD_DIR" && tar --no-recursion -cf "$PAYLOAD" -T "$FILE_LIST")
        ;;
    *)
        echo "error: unsupported archive format: $ARCHIVE_NAME (expected .tar.gz, .tgz, .tar.zst, or .tar)" >&2
        exit 1
        ;;
esac
rm -f "$FILE_LIST"
FILE_LIST=""

# Pre-upload archive validation: stream readability, zero duplicate paths, required build files.
ARCHIVE_LIST="$(mktemp)"
TAR_CHECK_ERR=""
case "$ARCHIVE_NAME" in
    *.tar.gz|*.tgz)
        if ! TAR_CHECK_ERR="$({ tar -tzf "$PAYLOAD" > "$ARCHIVE_LIST"; } 2>&1)"; then
            echo "error: pre-upload archive readability check failed for $PAYLOAD: $TAR_CHECK_ERR" >&2
            exit 1
        fi
        ;;
    *.tar.zst)
        if ! TAR_CHECK_ERR="$({ tar --zstd -tf "$PAYLOAD" > "$ARCHIVE_LIST"; } 2>&1)"; then
            echo "error: pre-upload archive readability check failed for $PAYLOAD: $TAR_CHECK_ERR" >&2
            exit 1
        fi
        ;;
    *.tar)
        if ! TAR_CHECK_ERR="$({ tar -tf "$PAYLOAD" > "$ARCHIVE_LIST"; } 2>&1)"; then
            echo "error: pre-upload archive readability check failed for $PAYLOAD: $TAR_CHECK_ERR" >&2
            exit 1
        fi
        ;;
esac

if [ ! -s "$ARCHIVE_LIST" ]; then
    echo "error: pre-upload archive $PAYLOAD is empty" >&2
    exit 1
fi

DUPES="$(awk '{ sub(/^\.\//, ""); sub(/\/$/, ""); if (++seen[$0] == 2) print $0 }' "$ARCHIVE_LIST")"
if [ -n "$DUPES" ]; then
    echo "error: pre-upload archive $PAYLOAD contains duplicate member paths:" >&2
    printf '%s\n' "$DUPES" | head -n 20 >&2
    exit 1
fi

for req in "bin/llama-server" "build.ninja" "CMakeCache.txt"; do
    if ! awk -v target="$req" '{ sub(/^\.\//, ""); if ($0 == target) found=1 } END { exit (found ? 0 : 1) }' "$ARCHIVE_LIST"; then
        echo "error: pre-upload archive $PAYLOAD missing required build file: $req" >&2
        exit 1
    fi
done
rm -f "$ARCHIVE_LIST"
ARCHIVE_LIST=""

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

extract_version_from_json() {
    local meta_file="$1"
    local match=""
    local ver=""
    match="$(grep -Eo '"(currentVersionNumber|versionNumber|current_version_number|version_number)"[[:space:]]*:[[:space:]]*[0-9]+' "$meta_file" | head -n 1 || true)"
    if [ -z "$match" ]; then
        return 1
    fi
    ver="$(printf '%s' "${match##*:}" | tr -d '[:space:]')"
    if ! [[ "$ver" =~ ^[0-9]+$ ]]; then
        return 1
    fi
    printf '%s\n' "$ver"
}

parse_csv_file_size() {
    local csv_content="$1"
    local target_name="$2"
    printf '%s\n' "$csv_content" | awk -F',' -v target="$target_name" '
        function clean(s) {
            gsub(/\r/, "", s)
            sub(/^[[:space:]]+/, "", s)
            sub(/[[:space:]]+$/, "", s)
            if (substr(s, 1, 1) == "\"" && substr(s, length(s), 1) == "\"") {
                s = substr(s, 2, length(s) - 2)
            }
            return s
        }
        {
            line = $0
            gsub(/\r/, "", line)
            if (line ~ /^[[:space:]]*$/) next
            if (!header_seen) {
                header_seen = 1
                for (i = 1; i <= NF; i++) {
                    col = tolower(clean($i))
                    if (col == "name") name_col = i
                    if (col == "size" || col == "totalbytes") size_col = i
                }
                if (!name_col || !size_col) exit 2
                next
            }
            fname = clean($name_col)
            if (fname == target) {
                print clean($size_col)
                found = 1
                exit 0
            }
        }
        END {
            if (!header_seen || !name_col || !size_col) exit 2
            if (!found) exit 1
        }
    '
}

MSG="sm_75 build cache 7635c1fd payload_sha256=$SHA256 bytes=$BYTES"
IS_UPDATE=0
PRE_VERSION=""
STATUS_OUT=""
STATUS_RC=0
STATUS_OUT="$(kaggle datasets status "$DATASET" 2>&1)" || STATUS_RC=$?
if is_auth_error "$STATUS_OUT"; then
    echo "error: kaggle datasets status authorization failure (HTTP 403, rc=$STATUS_RC) for $DATASET: $STATUS_OUT" >&2
    echo "remediation: verify Kaggle API token permissions/owner match and dataset privacy settings, then re-run 'kaggle datasets status $DATASET'" >&2
    exit 1
elif [ "$STATUS_RC" -eq 0 ]; then
    IS_UPDATE=1
    PRE_META_DIR="$(mktemp -d)"
    PRE_META_OUT=""
    PRE_META_RC=0
    PRE_META_OUT="$(kaggle datasets metadata "$DATASET" -p "$PRE_META_DIR" 2>&1)" || PRE_META_RC=$?
    if [ "$PRE_META_RC" -ne 0 ]; then
        if is_auth_error "$PRE_META_OUT"; then
            echo "error: pre-upload kaggle datasets metadata authorization failure (HTTP 403, rc=$PRE_META_RC) for $DATASET: $PRE_META_OUT" >&2
            echo "remediation: verify Kaggle API token permissions/owner match and dataset privacy settings, then re-run 'kaggle datasets metadata $DATASET -p /tmp'" >&2
        else
            echo "error: pre-upload kaggle datasets metadata failed (rc=$PRE_META_RC) for $DATASET: $PRE_META_OUT" >&2
        fi
        exit 1
    fi
    if [ ! -f "$PRE_META_DIR/dataset-metadata.json" ]; then
        echo "error: pre-upload dataset-metadata.json not found for $DATASET" >&2
        exit 1
    fi
    if ! PRE_VERSION="$(extract_version_from_json "$PRE_META_DIR/dataset-metadata.json")"; then
        echo "error: could not determine pre-upload dataset version from metadata for $DATASET" >&2
        exit 1
    fi
    echo "dataset exists (current_version=$PRE_VERSION): creating new version"
    kaggle datasets version -p "$STAGE" -m "$MSG"
elif is_not_found_error "$STATUS_OUT"; then
    echo "dataset not found: creating private dataset"
    kaggle datasets create -p "$STAGE"
else
    echo "error: kaggle datasets status failed (rc=$STATUS_RC) for $DATASET: $STATUS_OUT" >&2
    exit 1
fi

# Bounded post-upload readback verification:
# 1. Poll kaggle datasets status until ready (and version increments on update runs).
READY=0
LAST_POLL_OUT=""
VERIFY_META_DIR="$(mktemp -d)"
META_FETCHED=0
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
                if [ "$IS_UPDATE" -eq 1 ]; then
                    rm -f "$VERIFY_META_DIR/dataset-metadata.json"
                    POLL_META_OUT=""
                    POLL_META_RC=0
                    POLL_META_OUT="$(kaggle datasets metadata "$DATASET" -p "$VERIFY_META_DIR" 2>&1)" || POLL_META_RC=$?
                    if [ "$POLL_META_RC" -ne 0 ]; then
                        if is_auth_error "$POLL_META_OUT"; then
                            echo "error: post-upload kaggle datasets metadata authorization failure (HTTP 403, rc=$POLL_META_RC) for $DATASET: $POLL_META_OUT" >&2
                            echo "remediation: verify Kaggle API token permissions/owner match and dataset privacy settings, then re-run 'kaggle datasets metadata $DATASET -p /tmp'" >&2
                            exit 1
                        fi
                        LAST_POLL_OUT="ready (metadata fetch failed: $POLL_META_OUT)"
                    elif [ -f "$VERIFY_META_DIR/dataset-metadata.json" ]; then
                        POST_VERSION=""
                        if POST_VERSION="$(extract_version_from_json "$VERIFY_META_DIR/dataset-metadata.json")"; then
                            if [ "$POST_VERSION" -gt "$PRE_VERSION" ]; then
                                META_FETCHED=1
                                READY=1
                                break
                            fi
                            LAST_POLL_OUT="ready (stale version=$POST_VERSION, expected >$PRE_VERSION)"
                        else
                            LAST_POLL_OUT="ready (missing version number in metadata)"
                        fi
                    else
                        LAST_POLL_OUT="ready (dataset-metadata.json missing)"
                    fi
                else
                    READY=1
                    break
                fi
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

# 2. List remote files via --csv and confirm exact filenames and exact archive byte size.
FILES_OUT=""
FILES_RC=0
FILES_OUT="$(kaggle datasets files "$DATASET" --csv 2>&1)" || FILES_RC=$?
if [ "$FILES_RC" -ne 0 ]; then
    if is_auth_error "$FILES_OUT"; then
        echo "error: Kaggle returned HTTP 403 while listing files for $DATASET: $FILES_OUT" >&2
        echo "remediation: verify Kaggle API credentials have read access to private dataset $DATASET" >&2
    else
        echo "error: post-upload kaggle datasets files --csv failed for $DATASET: $FILES_OUT" >&2
    fi
    exit 1
fi

REMOTE_ARCHIVE_SIZE=""
ARCHIVE_CSV_RC=0
REMOTE_ARCHIVE_SIZE="$(parse_csv_file_size "$FILES_OUT" "$ARCHIVE_NAME")" || ARCHIVE_CSV_RC=$?
if [ "$ARCHIVE_CSV_RC" -eq 2 ]; then
    echo "error: post-upload kaggle datasets files --csv returned malformed CSV header for $DATASET" >&2
    exit 1
elif [ "$ARCHIVE_CSV_RC" -ne 0 ]; then
    echo "error: post-upload remote file list missing archive $ARCHIVE_NAME for $DATASET" >&2
    exit 1
fi
if [[ "$REMOTE_ARCHIVE_SIZE" =~ ^[0-9]+B$ ]]; then
    REMOTE_ARCHIVE_SIZE="${REMOTE_ARCHIVE_SIZE%B}"
fi
if ! [[ "$REMOTE_ARCHIVE_SIZE" =~ ^[0-9]+$ ]] || [ "$REMOTE_ARCHIVE_SIZE" -ne "$BYTES" ]; then
    echo "error: post-upload remote byte-size mismatch for $ARCHIVE_NAME in $DATASET (expected=$BYTES got=$REMOTE_ARCHIVE_SIZE)" >&2
    echo "remediation: inspect remote files with 'kaggle datasets files $DATASET --csv' and re-upload if truncated" >&2
    exit 1
fi

SHA_CSV_RC=0
parse_csv_file_size "$FILES_OUT" "SHA256SUMS.txt" >/dev/null || SHA_CSV_RC=$?
if [ "$SHA_CSV_RC" -ne 0 ]; then
    echo "error: post-upload remote file list missing SHA256SUMS.txt for $DATASET" >&2
    exit 1
fi

# 3. Download remote SHA256SUMS.txt into a temp dir and verify hash matches $SHA256 for $ARCHIVE_NAME.
VERIFY_DL_DIR="$(mktemp -d)"
DL_OUT=""
DL_RC=0
DL_OUT="$(kaggle datasets download "$DATASET" -f SHA256SUMS.txt -p "$VERIFY_DL_DIR" --unzip 2>&1)" || DL_RC=$?
if [ "$DL_RC" -ne 0 ]; then
    if is_auth_error "$DL_OUT"; then
        echo "error: Kaggle returned HTTP 403 while downloading SHA256SUMS.txt for $DATASET: $DL_OUT" >&2
        echo "remediation: verify Kaggle API credentials have read access to private dataset $DATASET" >&2
    else
        echo "error: post-upload kaggle datasets download SHA256SUMS.txt failed for $DATASET: $DL_OUT" >&2
    fi
    exit 1
fi
REMOTE_SHA_FILE="$VERIFY_DL_DIR/SHA256SUMS.txt"
if [ ! -f "$REMOTE_SHA_FILE" ]; then
    echo "error: post-upload downloaded SHA256SUMS.txt not found for $DATASET" >&2
    exit 1
fi
REMOTE_SHA256="$(awk -v target="$ARCHIVE_NAME" '
    {
        sub(/\r$/, "")
        if (NF < 2) next
        hash = $1
        line = $0
        sub(/^[[:space:]]*[^[:space:]]+[[:space:]]+/, "", line)
        sub(/^\*/, "", line)
        if (line == target) {
            print tolower(hash)
            found = 1
            exit 0
        }
    }
    END { if (!found) exit 1 }
' "$REMOTE_SHA_FILE")" || REMOTE_SHA256=""
LOCAL_SHA256_LOWER="$(printf '%s' "$SHA256" | tr '[:upper:]' '[:lower:]')"
if [ -z "$REMOTE_SHA256" ]; then
    echo "error: post-upload remote SHA256SUMS.txt for $DATASET missing entry for $ARCHIVE_NAME" >&2
    exit 1
fi
if [ "$REMOTE_SHA256" != "$LOCAL_SHA256_LOWER" ]; then
    echo "error: post-upload remote SHA256SUMS.txt hash mismatch for $ARCHIVE_NAME in $DATASET (expected=$LOCAL_SHA256_LOWER got=$REMOTE_SHA256)" >&2
    echo "remediation: inspect remote dataset with 'kaggle datasets files $DATASET --csv' and re-run persist_build_dataset.sh" >&2
    exit 1
fi

# 4. Fetch remote metadata (if not already fetched for the new version) and confirm isPrivate is true.
if [ "$META_FETCHED" -ne 1 ]; then
    META_OUT=""
    META_RC=0
    META_OUT="$(kaggle datasets metadata "$DATASET" -p "$VERIFY_META_DIR" 2>&1)" || META_RC=$?
    if [ "$META_RC" -ne 0 ]; then
        if is_auth_error "$META_OUT"; then
            echo "error: post-upload kaggle datasets metadata authorization failure (HTTP 403, rc=$META_RC) for $DATASET: $META_OUT" >&2
            echo "remediation: verify Kaggle API token permissions/owner match and dataset privacy settings, then re-run 'kaggle datasets metadata $DATASET -p /tmp'" >&2
        else
            echo "error: post-upload kaggle datasets metadata failed for $DATASET: $META_OUT" >&2
        fi
        exit 1
    fi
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
