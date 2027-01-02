package build

import (
	"context"
	"fmt"
	"regexp"
	"strings"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/config"
	"github.com/fantastic25hippo/kaggle/internal/shellquote"
)

// DefaultRemoteTimeout bounds a cold remote compile when none is configured.
const DefaultRemoteTimeout = 30 * time.Minute

const (
	defaultRepoURL   = "https://github.com/ggml-org/llama.cpp"
	defaultSourceDir = "/tmp/llama.cpp"
)

// Options controls a build run. EngineID/Commit/BuildCache normally come
// from the selected engine config (see cmd/kgrun); SourceDir, BuildDir,
// PatchPath and InputRoot describe the remote VM layout.
type Options struct {
	EngineID     string
	BuildCache   *config.BuildCacheConfig
	BinarySHA256 string // optional expected SHA-256 of extracted bin/llama-server
	Commit       string
	RequireCache bool
	CompileOnly  bool // accepted for CLI parity; this command only ever compiles/restores
	// AllowUnpatched permits a cold compile with no TP MoE cache patch.
	// Without it (and with empty PatchPath) a cold compile fails closed
	// instead of silently building stock llama.cpp.
	AllowUnpatched bool
	RemoteTimeout  time.Duration
	InputRoot      string
	SourceDir      string
	BuildDir       string
	PatchPath      string
	RepoURL        string
}

func (o Options) normalized() Options {
	if o.InputRoot == "" {
		o.InputRoot = DefaultInputRoot
	}
	if o.SourceDir == "" {
		o.SourceDir = defaultSourceDir
	}
	if o.BuildDir == "" {
		o.BuildDir = o.SourceDir + "/build"
	}
	if o.RepoURL == "" {
		o.RepoURL = defaultRepoURL
	}
	if o.RemoteTimeout <= 0 {
		o.RemoteTimeout = DefaultRemoteTimeout
	}
	return o
}

// Result summarizes a build run parsed from the remote script markers.
type Result struct {
	EngineID        string `json:"engine_id"`
	Action          string `json:"action"` // "cache-hit", "cold-compile", or "unknown"
	CachePath       string `json:"cache_path,omitempty"`
	CacheSHA256     string `json:"cache_sha256,omitempty"`
	CacheMissReason string `json:"cache_miss_reason,omitempty"`
	Verified        bool   `json:"verified"`
	BinaryPath      string `json:"binary_path,omitempty"`
	CompileOnly     bool   `json:"compile_only"`
	Stdout          string `json:"-"`
}

func bool01(b bool) string {
	if b {
		return "1"
	}
	return "0"
}

// BuildScript renders the remote bash script for a build run. On the VM it
// resolves the datasets mount then the slug fallback, verifies SHA-256,
// fails closed (exit 3) under require-cache on missing archive, unset SHA,
// or SHA mismatch, and otherwise restores a verified cache or falls back to
// a cold compile of llama.cpp at Options.Commit with the TP MoE cache patch
// applied idempotently.
//
// CUDA include wiring: neither the patch nor the engine CMakeLists adds a
// /usr/local/cuda/include fallback (both rely on find_package(CUDAToolkit)),
// so when that directory exists the script exports CUDA_PATH/
// CUDAToolkit_ROOT/CPATH and passes -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc.
func BuildScript(opts Options) string {
	o := opts.normalized()
	var b strings.Builder
	b.WriteString("set -euo pipefail\n")
	fmt.Fprintf(&b, "SRC_DIR=%s\nBUILD_DIR=%s\nCOMMIT=%s\nREPO_URL=%s\nPATCH_PATH=%s\nINPUT_ROOT=%s\nREQUIRE_CACHE=%s\nALLOW_UNPATCHED=%s\n",
		shellquote.Quote(o.SourceDir), shellquote.Quote(o.BuildDir), shellquote.Quote(o.Commit), shellquote.Quote(o.RepoURL),
		shellquote.Quote(o.PatchPath), shellquote.Quote(o.InputRoot), bool01(o.RequireCache), bool01(o.AllowUnpatched))
	if o.BuildCache != nil {
		owner, slug, _ := strings.Cut(o.BuildCache.KaggleDataset, "/")
		expectedBinSHA := strings.ToLower(strings.TrimSpace(o.BinarySHA256))
		if expectedBinSHA == "" {
			expectedBinSHA = strings.ToLower(strings.TrimSpace(o.BuildCache.BinarySHA256))
		}
		fmt.Fprintf(&b, "BC_DATASET=%s\nBC_OWNER=%s\nBC_SLUG=%s\nBC_ARCHIVE=%s\nBC_EXPECTED_SHA=%s\nBC_EXPECTED_BIN_SHA=%s\n",
			shellquote.Quote(o.BuildCache.KaggleDataset), shellquote.Quote(owner), shellquote.Quote(slug), shellquote.Quote(o.BuildCache.ArchiveName),
			shellquote.Quote(strings.ToLower(strings.TrimSpace(o.BuildCache.ArchiveSHA256))),
			shellquote.Quote(expectedBinSHA))
		b.WriteString(`
DIR_PRIMARY="$INPUT_ROOT/datasets/$BC_OWNER/$BC_SLUG"
DIR_FALLBACK="$INPUT_ROOT/$BC_SLUG"
CAND_PRIMARY="$INPUT_ROOT/datasets/$BC_OWNER/$BC_SLUG/$BC_ARCHIVE"
CAND_FALLBACK="$INPUT_ROOT/$BC_SLUG/$BC_ARCHIVE"
MOUNT_DIR=""
for cand_dir in "$DIR_PRIMARY" "$DIR_FALLBACK"; do
  if [ -d "$cand_dir" ]; then MOUNT_DIR="$cand_dir"; break; fi
done
CACHE_PATH=""
for cand in "$CAND_PRIMARY" "$CAND_FALLBACK"; do
  if [ -f "$cand" ]; then CACHE_PATH="$cand"; break; fi
done
lookup_sha256sum() {
  local sums_file="$1" target="$2"
  awk -v want="$target" '
    /^[[:space:]]*#/ || /^[[:space:]]*$/ { next }
    {
      hash = tolower($1)
      file = $2
      sub(/^\*/, "", file)
      sub(/^\.\//, "", file)
      if (file == want) {
        print hash
        found = 1
        exit 0
      }
    }
    END { if (!found) exit 1 }
  ' "$sums_file"
}
CACHE_OK=0
CACHE_MISS_REASON=""
ACTUAL_SHA=""
if [ -n "$CACHE_PATH" ]; then
  echo "KGRUN_BUILD_MOUNT_CHECK status=found dataset=$BC_DATASET mount_dir=${MOUNT_DIR:-$(dirname "$CACHE_PATH")} path=$CACHE_PATH"
  ACTUAL_SHA="$(sha256sum "$CACHE_PATH" | awk '{print $1}')"
  if [ -z "$BC_EXPECTED_SHA" ]; then
    CACHE_MISS_REASON="unset_sha256"
    echo "KGRUN_BUILD_CACHE_MISS reason=unset_sha256 dataset=$BC_DATASET path=$CACHE_PATH sha256=$ACTUAL_SHA"
    if [ "$REQUIRE_CACHE" = "1" ]; then echo "kgrun build: --require-cache but no archive_sha256 configured for dataset $BC_DATASET ($CACHE_PATH). Recovery: pin build_cache.archive_sha256 to $ACTUAL_SHA in the engine config and re-run" >&2; exit 3; fi
    echo "kgrun build: cache present for dataset $BC_DATASET but unverified (no archive_sha256): $CACHE_PATH sha256=$ACTUAL_SHA; falling back to cold compile"
  elif [ "$ACTUAL_SHA" != "$BC_EXPECTED_SHA" ]; then
    CACHE_MISS_REASON="sha256_mismatch"
    echo "KGRUN_BUILD_CACHE_MISS reason=sha256_mismatch dataset=$BC_DATASET path=$CACHE_PATH actual=$ACTUAL_SHA expected=$BC_EXPECTED_SHA"
    if [ "$REQUIRE_CACHE" = "1" ]; then echo "kgrun build: --require-cache cache SHA-256 mismatch for dataset $BC_DATASET ($CACHE_PATH): got $ACTUAL_SHA want $BC_EXPECTED_SHA. Recovery: verify dataset $BC_DATASET via persist_build_dataset.sh --verify-only $BC_DATASET or update build_cache.archive_sha256" >&2; exit 3; fi
    echo "kgrun build: cache SHA-256 mismatch for dataset $BC_DATASET ($CACHE_PATH): got $ACTUAL_SHA want $BC_EXPECTED_SHA; falling back to cold compile"
  else
    MOUNT_SUMS="$(dirname "$CACHE_PATH")/SHA256SUMS.txt"
    if [ -f "$MOUNT_SUMS" ]; then
      SUMS_SHA=""
      if ! SUMS_SHA="$(lookup_sha256sum "$MOUNT_SUMS" "$BC_ARCHIVE")"; then SUMS_SHA=""; fi
      if [ -z "$SUMS_SHA" ] || [ "$SUMS_SHA" != "$ACTUAL_SHA" ]; then
        CACHE_MISS_REASON="sha256sums_mismatch"
        echo "KGRUN_BUILD_CACHE_MISS reason=sha256sums_mismatch dataset=$BC_DATASET path=$MOUNT_SUMS actual=$ACTUAL_SHA expected=${SUMS_SHA:-missing}"
        if [ "$REQUIRE_CACHE" = "1" ]; then echo "kgrun build: --require-cache SHA256SUMS.txt mismatch for $BC_ARCHIVE in dataset $BC_DATASET ($MOUNT_SUMS): got $ACTUAL_SHA want ${SUMS_SHA:-missing}. Recovery: re-persist dataset $BC_DATASET and verify with persist_build_dataset.sh --verify-only $BC_DATASET" >&2; exit 3; fi
        echo "kgrun build: SHA256SUMS.txt mismatch for $BC_ARCHIVE in dataset $BC_DATASET ($MOUNT_SUMS): got $ACTUAL_SHA want ${SUMS_SHA:-missing}; falling back to cold compile"
      else
        CACHE_OK=1
      fi
    else
      CACHE_OK=1
    fi
  fi
else
  CACHE_MISS_REASON="missing"
  if [ -n "$MOUNT_DIR" ]; then
    MOUNT_FILES="$(ls -1 "$MOUNT_DIR" 2>/dev/null | head -n 20 | tr '\n' ',' | sed 's/,$//')"
    echo "KGRUN_BUILD_MOUNT_CHECK status=archive_missing dataset=$BC_DATASET mount_dir=$MOUNT_DIR expected_archive=$BC_ARCHIVE entries=${MOUNT_FILES:-none}"
    MOUNT_DIAG="dataset directory $MOUNT_DIR is mounted but missing archive $BC_ARCHIVE (entries: ${MOUNT_FILES:-none})"
  else
    MOUNTED_ENTRIES=""
    if [ -d "$INPUT_ROOT" ]; then
      MOUNTED_ENTRIES="$(ls -1 "$INPUT_ROOT" 2>/dev/null | head -n 20 | tr '\n' ',' | sed 's/,$//')"
    fi
    echo "KGRUN_BUILD_MOUNT_CHECK status=unmounted dataset=$BC_DATASET input_root=$INPUT_ROOT mounted=${MOUNTED_ENTRIES:-none}"
    MOUNT_DIAG="dataset $BC_DATASET is not mounted under $INPUT_ROOT (mounted: ${MOUNTED_ENTRIES:-none})"
  fi
  echo "KGRUN_BUILD_CACHE_MISS reason=missing dataset=$BC_DATASET tried=$CAND_PRIMARY,$CAND_FALLBACK"
  if [ "$REQUIRE_CACHE" = "1" ]; then echo "kgrun build: --require-cache but build cache archive not found for dataset $BC_DATASET ($MOUNT_DIAG; checked $CAND_PRIMARY and $CAND_FALLBACK). Recovery: attach private dataset $BC_DATASET in Kaggle notebook inputs and verify token read scope with persist_build_dataset.sh --verify-only $BC_DATASET" >&2; exit 3; fi
  echo "kgrun build: build cache archive not found for dataset $BC_DATASET ($MOUNT_DIAG; checked $CAND_PRIMARY and $CAND_FALLBACK); falling back to cold compile"
fi
if [ "$CACHE_OK" = "1" ]; then
  BUILD_TARGET="${BUILD_DIR%/}"
  if [ -z "$BUILD_TARGET" ] || [ "$BUILD_TARGET" = "/" ]; then echo "kgrun build: invalid BUILD_DIR=$BUILD_DIR" >&2; exit 3; fi
  BUILD_PARENT="$(dirname "$BUILD_TARGET")"
  mkdir -p "$BUILD_PARENT"
  STAGE_DIR="$(mktemp -d "$BUILD_PARENT/.kgrun-build-stage.XXXXXX")"
  EXTRACT_RC=0
  case "$CACHE_PATH" in
    *.tar.zst) tar --zstd -xf "$CACHE_PATH" -C "$STAGE_DIR" || EXTRACT_RC=$? ;;
    *.tar.gz|*.tgz) tar -xzf "$CACHE_PATH" -C "$STAGE_DIR" || EXTRACT_RC=$? ;;
    *) tar -xf "$CACHE_PATH" -C "$STAGE_DIR" || EXTRACT_RC=$? ;;
  esac
  if [ "$EXTRACT_RC" -ne 0 ]; then
    rm -rf "$STAGE_DIR"
    echo "kgrun build: failed to extract cache archive $CACHE_PATH (rc=$EXTRACT_RC)" >&2
    exit 3
  fi
  if [ ! -x "$STAGE_DIR/bin/llama-server" ]; then
    rm -rf "$STAGE_DIR"
    echo "kgrun build: extracted cache missing executable bin/llama-server" >&2
    exit 3
  fi
  if [ -f "$STAGE_DIR/SHA256SUMS.txt" ]; then
    EMB_ARC_SHA=""
    if EMB_ARC_SHA="$(lookup_sha256sum "$STAGE_DIR/SHA256SUMS.txt" "$BC_ARCHIVE" 2>/dev/null)"; then
      if [ "$EMB_ARC_SHA" != "$ACTUAL_SHA" ]; then
        rm -rf "$STAGE_DIR"
        echo "KGRUN_BUILD_CACHE_MISS reason=sha256sums_mismatch dataset=$BC_DATASET path=$STAGE_DIR/SHA256SUMS.txt actual=$ACTUAL_SHA expected=$EMB_ARC_SHA"
        echo "kgrun build: embedded SHA256SUMS.txt mismatch for $BC_ARCHIVE in dataset $BC_DATASET: got $ACTUAL_SHA want $EMB_ARC_SHA. Recovery: re-persist dataset $BC_DATASET and verify with persist_build_dataset.sh --verify-only $BC_DATASET" >&2
        exit 3
      fi
    fi
    EMB_BIN_SHA=""
    if EMB_BIN_SHA="$(lookup_sha256sum "$STAGE_DIR/SHA256SUMS.txt" "bin/llama-server" 2>/dev/null)"; then
      ACTUAL_BIN_SHA="$(sha256sum "$STAGE_DIR/bin/llama-server" | awk '{print $1}')"
      if [ "$EMB_BIN_SHA" != "$ACTUAL_BIN_SHA" ]; then
        rm -rf "$STAGE_DIR"
        echo "KGRUN_BUILD_CACHE_MISS reason=sha256sums_mismatch dataset=$BC_DATASET path=$STAGE_DIR/SHA256SUMS.txt actual=$ACTUAL_BIN_SHA expected=$EMB_BIN_SHA"
        echo "kgrun build: embedded SHA256SUMS.txt mismatch for bin/llama-server in dataset $BC_DATASET: got $ACTUAL_BIN_SHA want $EMB_BIN_SHA. Recovery: re-persist dataset $BC_DATASET and verify with persist_build_dataset.sh --verify-only $BC_DATASET" >&2
        exit 3
      fi
    fi
  fi
  if [ -n "$BC_EXPECTED_BIN_SHA" ]; then
    ACTUAL_BIN_SHA="$(sha256sum "$STAGE_DIR/bin/llama-server" | awk '{print $1}')"
    if [ "$ACTUAL_BIN_SHA" != "$BC_EXPECTED_BIN_SHA" ]; then
      rm -rf "$STAGE_DIR"
      echo "KGRUN_BUILD_CACHE_MISS reason=binary_sha256_mismatch dataset=$BC_DATASET path=$CACHE_PATH actual=$ACTUAL_BIN_SHA expected=$BC_EXPECTED_BIN_SHA"
      echo "kgrun build: binary SHA-256 mismatch for bin/llama-server in dataset $BC_DATASET: got $ACTUAL_BIN_SHA want $BC_EXPECTED_BIN_SHA. Recovery: verify build_cache.binary_sha256 matches the cached archive or re-persist dataset $BC_DATASET" >&2
      exit 3
    fi
  fi
  echo "KGRUN_BUILD_CACHE_HIT path=$CACHE_PATH sha256=$ACTUAL_SHA"
  OLD_DIR=""
  if [ -e "$BUILD_TARGET" ]; then
    OLD_DIR="$BUILD_PARENT/.kgrun-build-old.$$"
    rm -rf "$OLD_DIR"
    mv "$BUILD_TARGET" "$OLD_DIR"
  fi
  if ! mv "$STAGE_DIR" "$BUILD_TARGET"; then
    if [ -n "$OLD_DIR" ] && [ -e "$OLD_DIR" ]; then mv "$OLD_DIR" "$BUILD_TARGET" || true; fi
    rm -rf "$STAGE_DIR"
    echo "kgrun build: failed to atomically swap $BUILD_TARGET" >&2
    exit 3
  fi
  if [ -n "$OLD_DIR" ]; then rm -rf "$OLD_DIR"; fi
  test -x "$BUILD_TARGET/bin/llama-server"
  echo "KGRUN_BUILD_OK bin=$BUILD_TARGET/bin/llama-server"
  exit 0
fi
`)
	} else {
		b.WriteString("CACHE_MISS_REASON=\"\"\nBC_DATASET=\"\"\nCAND_PRIMARY=\"\"\nCAND_FALLBACK=\"\"\nCACHE_PATH=\"\"\n")
		if o.RequireCache {
			// Run() rejects this case before invoking the runner; keep the
			// script fail-closed too so a hand-rendered script is safe.
			b.WriteString(`echo "kgrun build: --require-cache but engine has no build_cache configured" >&2; exit 3` + "\n")
		}
	}
	b.WriteString(`
echo "KGRUN_BUILD_COLD_COMPILE src=$SRC_DIR commit=$COMMIT"
if [ -z "$PATCH_PATH" ] && [ "$ALLOW_UNPATCHED" != "1" ]; then
  if [ -n "$CACHE_MISS_REASON" ]; then
    echo "kgrun build: cache miss ($CACHE_MISS_REASON) for dataset $BC_DATASET (checked $CAND_PRIMARY and $CAND_FALLBACK); cold compile without a patch is refused. Recovery: attach/verify dataset $BC_DATASET and re-run with --require-cache, or cold-compile with --patch-path <path> or --allow-unpatched" >&2
  else
    echo "kgrun build: cold compile without a patch is refused (pass --patch-path or --allow-unpatched)" >&2
  fi
  exit 5
fi
if [ -z "$COMMIT" ]; then echo "kgrun build: empty engine commit for cold compile" >&2; exit 4; fi
if [ ! -d "$SRC_DIR/.git" ]; then
  rm -rf "$SRC_DIR"
  git clone "$REPO_URL" "$SRC_DIR"
fi
git -C "$SRC_DIR" checkout "$COMMIT"
if [ -n "$PATCH_PATH" ]; then
  if [ ! -f "$PATCH_PATH" ]; then echo "kgrun build: patch path set but missing on VM: $PATCH_PATH" >&2; exit 5; fi
  if git -C "$SRC_DIR" apply --reverse --check "$PATCH_PATH" 2>/dev/null; then
    echo "kgrun build: patch already applied: $PATCH_PATH"
  elif git -C "$SRC_DIR" apply --check "$PATCH_PATH" 2>/dev/null; then
    git -C "$SRC_DIR" apply "$PATCH_PATH"
    echo "kgrun build: patch applied: $PATCH_PATH"
  else
    echo "kgrun build: patch does not apply cleanly: $PATCH_PATH" >&2; exit 5
  fi
fi
CMAKE_CUDA_ARGS=()
if [ -d /usr/local/cuda/include ]; then
  export CUDA_PATH="${CUDA_PATH:-/usr/local/cuda}"
  export CUDAToolkit_ROOT="${CUDAToolkit_ROOT:-/usr/local/cuda}"
  export CPATH="/usr/local/cuda/include${CPATH:+:$CPATH}"
  if [ -x /usr/local/cuda/bin/nvcc ]; then CMAKE_CUDA_ARGS+=(-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc); fi
fi
mkdir -p "$BUILD_DIR"
cmake -S "$SRC_DIR" -B "$BUILD_DIR" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DGGML_NATIVE=OFF ${CMAKE_CUDA_ARGS[@]+"${CMAKE_CUDA_ARGS[@]}"}
cmake --build "$BUILD_DIR" -j"$(nproc)" --target llama-server
test -x "$BUILD_DIR/bin/llama-server"
echo "KGRUN_BUILD_OK bin=$BUILD_DIR/bin/llama-server"
`)
	return b.String()
}

var (
	cacheHitRe  = regexp.MustCompile(`KGRUN_BUILD_CACHE_HIT path=(\S+) sha256=(\S+)`)
	cacheMissRe = regexp.MustCompile(`KGRUN_BUILD_CACHE_MISS reason=(\S+)`)
	buildOKRe   = regexp.MustCompile(`KGRUN_BUILD_OK bin=(\S+)`)
	coldCompile = "KGRUN_BUILD_COLD_COMPILE"
	outputTailN = 2000
)

func cacheMissDiagnostic(o Options, reason string) string {
	dataset := "<unconfigured>"
	checked := ""
	if o.BuildCache != nil {
		dataset = o.BuildCache.KaggleDataset
		if cands, err := CacheCandidates(o.InputRoot, o.BuildCache); err == nil && len(cands) > 0 {
			checked = fmt.Sprintf(" (checked %s)", strings.Join(cands, ", "))
		}
	}
	return fmt.Sprintf("cache_miss=%s dataset=%s%s; recovery: attach/verify dataset %s and run with --require-cache, or pass --patch-path <path> or --allow-unpatched",
		reason, dataset, checked, dataset)
}

func tail(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return "..." + s[len(s)-n:]
}

// Run executes the build script via runner and parses its markers into a
// Result. --require-cache without a build_cache config fails closed before
// the runner is invoked; all other require-cache enforcement happens in
// the remote script (see BuildScript), whose exit-3 path surfaces here as
// an error carrying the output tail.
func Run(ctx context.Context, runner DetachedRunner, opts Options) (Result, error) {
	o := opts.normalized()
	res := Result{EngineID: o.EngineID, Action: "unknown", CompileOnly: o.CompileOnly}
	if runner == nil {
		return res, fmt.Errorf("build: nil DetachedRunner")
	}
	if o.RequireCache && o.BuildCache == nil {
		return res, fmt.Errorf("build: --require-cache but engine has no build_cache configured")
	}
	// Guaranteed cold compile (no cache config to hit): refuse to build
	// stock unpatched llama.cpp unless explicitly allowed. With a cache
	// config the remote script gates at the actual cold-compile point.
	if o.BuildCache == nil && !o.RequireCache && o.PatchPath == "" && !o.AllowUnpatched {
		return res, fmt.Errorf("build: cold compile without a patch is refused (set --patch-path or pass --allow-unpatched)")
	}
	if ctx == nil {
		ctx = context.Background()
	}
	out, err := runner.RunDetached(ctx, BuildScript(o), o.RemoteTimeout)
	res.Stdout = out
	if m := cacheMissRe.FindStringSubmatch(out); m != nil {
		res.CacheMissReason = m[1]
	}
	if m := cacheHitRe.FindStringSubmatch(out); m != nil {
		res.Action = "cache-hit"
		res.CachePath, res.CacheSHA256 = m[1], m[2]
		if o.BuildCache != nil && o.BuildCache.ArchiveSHA256 != "" && strings.EqualFold(res.CacheSHA256, o.BuildCache.ArchiveSHA256) {
			res.Verified = true
		}
	} else if strings.Contains(out, coldCompile) {
		res.Action = "cold-compile"
	}
	if m := buildOKRe.FindStringSubmatch(out); m != nil {
		res.BinaryPath = m[1]
	}
	if err != nil {
		if res.CacheMissReason != "" {
			return res, fmt.Errorf("build: %s: %w: %s", cacheMissDiagnostic(o, res.CacheMissReason), err, tail(out, outputTailN))
		}
		return res, fmt.Errorf("build: remote build failed: %w: %s", err, tail(out, outputTailN))
	}
	if res.BinaryPath == "" {
		return res, fmt.Errorf("build: remote build did not report KGRUN_BUILD_OK: %s", tail(out, outputTailN))
	}
	return res, nil
}
