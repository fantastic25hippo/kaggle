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
# (zstd if available, else gzip), writes dataset-metadata.json with
# "isPrivate": true, prints SHA-256 + byte size, then creates the dataset
# (kaggle datasets create -p <stage>) or bumps a new version
# (kaggle datasets version -p <stage> -m "<msg>").
# Never prints credentials; the kaggle CLI uses its own configured auth.
set -euo pipefail

BUILD_DIR="${1:-${T4X2_BUILD_DIR:-/tmp/build-7635c1fd}}"
DATASET="${2:-${T4X2_DATASET:-zainzulu/t4x2-llamacpp-7635c1fd-sm75}}"
STAGE="${3:-${T4X2_STAGE_DIR:-/tmp/t4x2-dataset-stage}}"
SLUG="${DATASET##*/}"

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

rm -rf "$STAGE"
mkdir -p "$STAGE"

# Archive payload: bin/ + ninja/cache files + every CMakeFiles dir and object.
# File list is built with find so no shell glob limits apply on large trees.
FILE_LIST="$(mktemp)"
find "$BUILD_DIR" \( -name CMakeFiles -type d \) -o -name '*.o' -o -path "$BUILD_DIR/bin/*" \
    -o -name build.ninja -o -name CMakeCache.txt | sed "s|^$BUILD_DIR/||" | sort -u > "$FILE_LIST"
if command -v zstd >/dev/null 2>&1; then
    PAYLOAD="$STAGE/${SLUG}.tar.zst"
    (cd "$BUILD_DIR" && tar -cf - -T "$FILE_LIST") | zstd -q -19 > "$PAYLOAD"
else
    PAYLOAD="$STAGE/${SLUG}.tar.gz"
    (cd "$BUILD_DIR" && tar -cf - -T "$FILE_LIST") | gzip -9 > "$PAYLOAD"
fi
rm -f "$FILE_LIST"

cat > "$STAGE/dataset-metadata.json" <<EOF
{
    "title": "$SLUG",
    "id": "$DATASET",
    "licenses": [{"name": "CC0-1.0"}],
    "isPrivate": true
}
EOF

BYTES="$(stat -c %s "$PAYLOAD")"
SHA256="$(sha256sum "$PAYLOAD" | awk '{print $1}')"
printf '%s  %s\n' "$SHA256" "$(basename "$PAYLOAD")" > "$STAGE/SHA256SUMS.txt"
echo "payload=$PAYLOAD"
echo "bytes=$BYTES"
echo "sha256=$SHA256"
echo "dataset=$DATASET stage=$STAGE"

MSG="sm_75 build cache 7635c1fd payload_sha256=$SHA256 bytes=$BYTES"
if kaggle datasets status "$DATASET" >/dev/null 2>&1; then
    echo "dataset exists: creating new version"
    kaggle datasets version -p "$STAGE" -m "$MSG"
else
    echo "dataset not found: creating private dataset"
    kaggle datasets create -p "$STAGE"
fi
echo "persist_build_dataset: done dataset=$DATASET sha256=$SHA256 bytes=$BYTES"
