#!/usr/bin/env bash
# Zero-GPU Kaggle CPU mount + SHA-256 verification for a private build-cache
# dataset when Kaggle REST dataset status/files endpoints return HTTP 403.
#
# Usage: verify_dataset_cpu_mount.sh <owner/slug> <archive_name> <expected_sha256>
#
# Uses ONLY official Kaggle APIs:
#   - Mode "jws": executes a mount + sha256sum check on an active zero-GPU
#     Kaggle Jupyter session via `kgrun exec` (official Kaggle Jupyter REST + WS).
#   - Mode "kernel": pushes a private zero-GPU CPU kernel (enable_gpu=false,
#     enable_internet=false) via official `kaggle kernels push/status/output`
#     REST APIs with the dataset attached, then verifies the downloaded receipt.
#   - Mode "auto" (default): uses "jws" if a Kaggle Jupyter session URL and
#     `kgrun` binary are configured, otherwise falls back to "kernel".
#
# Never prints credentials or secret URLs. Fails closed on missing archive,
# path mismatch, SHA-256 mismatch, or API error.
set -euo pipefail

if [ "$#" -ne 3 ]; then
    echo "usage: verify_dataset_cpu_mount.sh <owner/slug> <archive_name> <expected_sha256>" >&2
    exit 2
fi

DATASET="$1"
ARCHIVE_NAME="$2"
EXPECTED_SHA="$(printf '%s' "$3" | tr '[:upper:]' '[:lower:]')"

OWNER="${DATASET%%/*}"
SLUG="${DATASET##*/}"
if [ -z "$OWNER" ] || [ -z "$SLUG" ] || [ "$OWNER/$SLUG" != "$DATASET" ]; then
    echo "error: invalid dataset slug (expected owner/slug): $DATASET" >&2
    exit 2
fi
case "$ARCHIVE_NAME" in
    ""|*/*|*..*)
        echo "error: invalid archive name: $ARCHIVE_NAME" >&2
        exit 2
        ;;
esac
if ! [[ "$EXPECTED_SHA" =~ ^[0-9a-f]{64}$ ]]; then
    echo "error: expected SHA-256 must be 64 hex chars, got: $EXPECTED_SHA" >&2
    exit 2
fi

MODE="${T4X2_CPU_VERIFY_MODE:-auto}"
INPUT_ROOT="${T4X2_KAGGLE_INPUT_ROOT:-/kaggle/input}"
KGRUN_BIN="${T4X2_KGRUN_BIN:-kgrun}"
JWS_TIMEOUT="${T4X2_CPU_VERIFY_TIMEOUT:-90s}"
KERNEL_MAX_ATTEMPTS="${T4X2_CPU_VERIFY_MAX_ATTEMPTS:-${T4X2_VERIFY_MAX_ATTEMPTS:-30}}"
KERNEL_POLL_SECS="${T4X2_CPU_VERIFY_POLL_SECS:-${T4X2_VERIFY_POLL_SECS:-5}}"
KERNEL_SLUG="${T4X2_CPU_VERIFY_KERNEL_SLUG:-t4x2-cpu-mount-verify}"

if ! [[ "$KERNEL_MAX_ATTEMPTS" =~ ^[1-9][0-9]*$ ]]; then
    echo "error: T4X2_CPU_VERIFY_MAX_ATTEMPTS must be a positive integer, got: $KERNEL_MAX_ATTEMPTS" >&2
    exit 2
fi
if ! [[ "$KERNEL_POLL_SECS" =~ ^[0-9]+$ ]]; then
    echo "error: T4X2_CPU_VERIFY_POLL_SECS must be a non-negative integer, got: $KERNEL_POLL_SECS" >&2
    exit 2
fi

CAND_PRIMARY="$INPUT_ROOT/datasets/$OWNER/$SLUG/$ARCHIVE_NAME"
CAND_FALLBACK="$INPUT_ROOT/$SLUG/$ARCHIVE_NAME"

WORK_DIR=""
cleanup() {
    if [ -n "$WORK_DIR" ]; then
        rm -rf "$WORK_DIR"
    fi
}
trap cleanup EXIT

json_esc() {
    local s="${1-}"
    s="${s//\\/\\\\}"
    s="${s//\"/\\\"}"
    s="${s//$'\n'/\\n}"
    s="${s//$'\r'/\\r}"
    s="${s//$'\t'/\\t}"
    printf '%s' "$s"
}

validate_receipt() {
    local receipt="$1"
    local ok_line=""
    ok_line="$(printf '%s\n' "$receipt" | grep -E '^T4X2_CPU_MOUNT_OK ' | tail -n 1 || true)"
    if [ -z "$ok_line" ]; then
        echo "error: zero-GPU CPU mount check did not emit T4X2_CPU_MOUNT_OK for $DATASET (output: $receipt)" >&2
        return 1
    fi
    local got_path=""
    local got_sha=""
    got_path="$(printf '%s\n' "$ok_line" | sed -n 's/.*path=\([^[:space:]]*\).*/\1/p')"
    got_sha="$(printf '%s\n' "$ok_line" | sed -n 's/.*sha256=\([0-9a-fA-F]\{64\}\).*/\1/p' | tr '[:upper:]' '[:lower:]')"
    if [ "$got_path" != "$CAND_PRIMARY" ] && [ "$got_path" != "$CAND_FALLBACK" ]; then
        echo "error: zero-GPU CPU mount check reported unexpected path '$got_path' (expected $CAND_PRIMARY or $CAND_FALLBACK)" >&2
        return 1
    fi
    if [ "$got_sha" != "$EXPECTED_SHA" ]; then
        echo "error: zero-GPU CPU mount SHA-256 mismatch for $got_path: got '${got_sha:-<empty>}' want '$EXPECTED_SHA'" >&2
        return 1
    fi
    echo "verify_dataset_cpu_mount: OK dataset=$DATASET path=$got_path sha256=$got_sha"
    return 0
}

has_jws_session() {
    command -v "$KGRUN_BIN" >/dev/null 2>&1 || return 1
    if [ -n "${KAGGLE_JUPYTER_URL:-}" ]; then
        return 0
    fi
    if [ -n "${KGRUN_URL_FILE:-}" ] && [ -r "$KGRUN_URL_FILE" ]; then
        return 0
    fi
    if [ -n "${XDG_RUNTIME_DIR:-}" ] && [ -r "$XDG_RUNTIME_DIR/kgrun.url" ]; then
        return 0
    fi
    return 1
}

run_jws_verify() {
    if ! command -v "$KGRUN_BIN" >/dev/null 2>&1; then
        echo "error: kgrun binary not found for JWS CPU mount verification: $KGRUN_BIN" >&2
        return 1
    fi
    local remote_script=""
    remote_script="$(cat <<EOF
set -euo pipefail
CAND_PRIMARY=$(printf '%q' "$CAND_PRIMARY")
CAND_FALLBACK=$(printf '%q' "$CAND_FALLBACK")
EXPECTED_SHA=$(printf '%q' "$EXPECTED_SHA")
FOUND=""
for cand in "\$CAND_PRIMARY" "\$CAND_FALLBACK"; do
    if [ -f "\$cand" ]; then
        FOUND="\$cand"
        break
    fi
done
if [ -z "\$FOUND" ]; then
    echo "T4X2_CPU_MOUNT_FAIL reason=missing checked=\$CAND_PRIMARY,\$CAND_FALLBACK" >&2
    exit 1
fi
ACTUAL_SHA="\$(sha256sum "\$FOUND" | awk '{print \$1}' | tr '[:upper:]' '[:lower:]')"
if [ "\$ACTUAL_SHA" != "\$EXPECTED_SHA" ]; then
    echo "T4X2_CPU_MOUNT_FAIL reason=sha256_mismatch path=\$FOUND actual=\$ACTUAL_SHA expected=\$EXPECTED_SHA" >&2
    exit 1
fi
echo "T4X2_CPU_MOUNT_OK path=\$FOUND sha256=\$ACTUAL_SHA"
EOF
)"
    local exec_out=""
    local exec_rc=0
    exec_out="$(printf '%s\n' "$remote_script" | "$KGRUN_BIN" exec --timeout "$JWS_TIMEOUT" --stdin 2>&1)" || exec_rc=$?
    if [ "$exec_rc" -ne 0 ]; then
        echo "error: zero-GPU Kaggle JWS CPU mount verification failed (rc=$exec_rc) for $DATASET: $exec_out" >&2
        return 1
    fi
    validate_receipt "$exec_out"
}

run_kernel_verify() {
    if ! command -v kaggle >/dev/null 2>&1; then
        echo "error: kaggle CLI not found in PATH for headless CPU kernel verification" >&2
        return 1
    fi
    WORK_DIR="$(mktemp -d)"
    local kdir="$WORK_DIR/kernel"
    local odir="$WORK_DIR/out"
    mkdir -p "$kdir" "$odir"

    local kernel_id="$OWNER/$KERNEL_SLUG"
    cat > "$kdir/verify_mount.py" <<EOF
import hashlib
import os
import sys

cands = [
    "$(json_esc "$CAND_PRIMARY")",
    "$(json_esc "$CAND_FALLBACK")",
]
expected = "$(json_esc "$EXPECTED_SHA")"
found = next((p for p in cands if os.path.isfile(p)), "")
if not found:
    msg = "T4X2_CPU_MOUNT_FAIL reason=missing checked=" + ",".join(cands)
    print(msg, file=sys.stderr)
    with open("cpu_mount_verify.txt", "w", encoding="utf-8") as fh:
        fh.write(msg + "\n")
    sys.exit(1)

h = hashlib.sha256()
with open(found, "rb") as fh:
    for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
        h.update(chunk)
actual = h.hexdigest().lower()
if actual != expected:
    msg = f"T4X2_CPU_MOUNT_FAIL reason=sha256_mismatch path={found} actual={actual} expected={expected}"
    print(msg, file=sys.stderr)
    with open("cpu_mount_verify.txt", "w", encoding="utf-8") as fh:
        fh.write(msg + "\n")
    sys.exit(1)

msg = f"T4X2_CPU_MOUNT_OK path={found} sha256={actual}"
print(msg)
with open("cpu_mount_verify.txt", "w", encoding="utf-8") as fh:
    fh.write(msg + "\n")
EOF

    cat > "$kdir/kernel-metadata.json" <<EOF
{
  "id": "$(json_esc "$kernel_id")",
  "title": "$(json_esc "$KERNEL_SLUG")",
  "code_file": "verify_mount.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": "true",
  "enable_gpu": "false",
  "enable_tpu": "false",
  "enable_internet": "false",
  "dataset_sources": ["$(json_esc "$DATASET")"]
}
EOF

    local push_out=""
    local push_rc=0
    push_out="$(kaggle kernels push -p "$kdir" 2>&1)" || push_rc=$?
    if [ "$push_rc" -ne 0 ]; then
        echo "error: kaggle kernels push failed (rc=$push_rc) for zero-GPU CPU mount check ($kernel_id): $push_out" >&2
        return 1
    fi

    local done_ok=0
    local last_status=""
    local attempt=0
    for ((attempt = 1; attempt <= KERNEL_MAX_ATTEMPTS; attempt++)); do
        local st_out=""
        local st_rc=0
        st_out="$(kaggle kernels status "$kernel_id" 2>&1)" || st_rc=$?
        last_status="$st_out"
        if [ "$st_rc" -eq 0 ]; then
            local norm=""
            norm="$(printf '%s' "$st_out" | tr '[:upper:]' '[:lower:]')"
            case "$norm" in
                *complete*)
                    done_ok=1
                    break
                    ;;
                *error*|*fail*|*cancel*)
                    echo "error: zero-GPU CPU mount kernel $kernel_id failed: $st_out" >&2
                    return 1
                    ;;
            esac
        fi
        if [ "$attempt" -lt "$KERNEL_MAX_ATTEMPTS" ] && [ "$KERNEL_POLL_SECS" -gt 0 ]; then
            sleep "$KERNEL_POLL_SECS"
        fi
    done

    if [ "$done_ok" -ne 1 ]; then
        echo "error: timed out waiting for zero-GPU CPU mount kernel $kernel_id after $KERNEL_MAX_ATTEMPTS attempts (last: $last_status)" >&2
        return 1
    fi

    local out_cmd=""
    local out_rc=0
    out_cmd="$(kaggle kernels output "$kernel_id" -p "$odir" 2>&1)" || out_rc=$?
    if [ "$out_rc" -ne 0 ]; then
        echo "error: kaggle kernels output failed (rc=$out_rc) for $kernel_id: $out_cmd" >&2
        return 1
    fi

    local receipt_file="$odir/cpu_mount_verify.txt"
    if [ ! -f "$receipt_file" ]; then
        echo "error: zero-GPU CPU mount kernel $kernel_id output missing cpu_mount_verify.txt" >&2
        return 1
    fi
    validate_receipt "$(cat "$receipt_file")"
}

case "$MODE" in
    jws)
        run_jws_verify
        ;;
    kernel)
        run_kernel_verify
        ;;
    auto)
        if has_jws_session; then
            if run_jws_verify; then
                exit 0
            fi
            echo "warning: JWS zero-GPU CPU mount verification failed; trying headless Kaggle CPU kernel fallback" >&2
        fi
        run_kernel_verify
        ;;
    *)
        echo "error: invalid T4X2_CPU_VERIFY_MODE=$MODE (expected auto, jws, or kernel)" >&2
        exit 2
        ;;
esac
