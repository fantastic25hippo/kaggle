package build_test

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/build"
	"github.com/fantastic25hippo/kaggle/internal/config"
)

func TestBuildScriptBashExecution(t *testing.T) {
	t.Parallel()
	binPayload := []byte("#!/usr/bin/env bash\necho llama-server-ok\n")
	binSumArr := sha256.Sum256(binPayload)
	binSHA := hex.EncodeToString(binSumArr[:])

	t.Run("valid_archive_clean_swap_and_binary_sha256", func(t *testing.T) {
		t.Parallel()
		tmp := t.TempDir()
		inputRoot := filepath.Join(tmp, "input")
		buildDir, stale := setupDirtyBuildDir(t, tmp)
		archivePath := filepath.Join(inputRoot, "datasets", "owner1", "cache-slug", "cache.tar.gz")
		archiveSHA := writeTarGz(t, archivePath, []tarEntry{
			{name: "bin/llama-server", body: binPayload, mode: 0o755},
			{name: "build.ninja", body: []byte("rule cc\n"), mode: 0o644},
		})
		opts := testCacheOpts(inputRoot, buildDir, archiveSHA, binSHA)
		out, code := runBuildScriptBash(t, build.BuildScript(opts))
		if code != 0 {
			t.Fatalf("expected exit 0, got %d:\n%s", code, out)
		}
		if !strings.Contains(out, "KGRUN_BUILD_CACHE_HIT path="+archivePath+" sha256="+archiveSHA) {
			t.Fatalf("missing cache hit marker:\n%s", out)
		}
		if !strings.Contains(out, "KGRUN_BUILD_OK bin="+filepath.Join(buildDir, "bin", "llama-server")) {
			t.Fatalf("missing build ok marker:\n%s", out)
		}
		if _, err := os.Stat(stale); !os.IsNotExist(err) {
			t.Fatalf("expected stale file %s removed by atomic swap, err=%v", stale, err)
		}
		info, err := os.Stat(filepath.Join(buildDir, "bin", "llama-server"))
		if err != nil || info.Mode()&0o111 == 0 {
			t.Fatalf("expected executable bin/llama-server, info=%v err=%v", info, err)
		}
		entries, err := os.ReadDir(tmp)
		if err != nil {
			t.Fatal(err)
		}
		for _, e := range entries {
			if strings.HasPrefix(e.Name(), ".kgrun-build-") {
				t.Fatalf("leftover temp dir %s after swap", e.Name())
			}
		}
	})

	t.Run("corrupted_archive_1byte_exits_3", func(t *testing.T) {
		t.Parallel()
		tmp := t.TempDir()
		inputRoot := filepath.Join(tmp, "input")
		buildDir, stale := setupDirtyBuildDir(t, tmp)
		archivePath := filepath.Join(inputRoot, "datasets", "owner1", "cache-slug", "cache.tar.gz")
		archiveSHA := writeTarGz(t, archivePath, []tarEntry{
			{name: "bin/llama-server", body: binPayload, mode: 0o755},
		})
		data, err := os.ReadFile(archivePath)
		if err != nil {
			t.Fatal(err)
		}
		data[len(data)-1] ^= 0xff
		if err := os.WriteFile(archivePath, data, 0o644); err != nil {
			t.Fatal(err)
		}
		opts := testCacheOpts(inputRoot, buildDir, archiveSHA, binSHA)
		out, code := runBuildScriptBash(t, build.BuildScript(opts))
		if code != 3 {
			t.Fatalf("expected exit 3 on 1-byte corruption, got %d:\n%s", code, out)
		}
		if _, err := os.Stat(stale); err != nil {
			t.Fatalf("expected BUILD_DIR untouched on failure, err=%v", err)
		}
	})

	t.Run("missing_archive_exits_3", func(t *testing.T) {
		t.Parallel()
		tmp := t.TempDir()
		buildDir, stale := setupDirtyBuildDir(t, tmp)
		opts := testCacheOpts(filepath.Join(tmp, "empty-input"), buildDir, strings.Repeat("a", 64), binSHA)
		out, code := runBuildScriptBash(t, build.BuildScript(opts))
		if code != 3 {
			t.Fatalf("expected exit 3 on missing archive, got %d:\n%s", code, out)
		}
		if _, err := os.Stat(stale); err != nil {
			t.Fatalf("expected BUILD_DIR untouched on failure, err=%v", err)
		}
	})

	t.Run("missing_or_non_executable_binary_exits_nonzero", func(t *testing.T) {
		t.Parallel()
		for _, tc := range []struct {
			name    string
			entries []tarEntry
		}{
			{name: "missing_bin", entries: []tarEntry{{name: "build.ninja", body: []byte("ok\n"), mode: 0o644}}},
			{name: "non_exec_bin", entries: []tarEntry{{name: "bin/llama-server", body: binPayload, mode: 0o644}}},
		} {
			t.Run(tc.name, func(t *testing.T) {
				tmp := t.TempDir()
				inputRoot := filepath.Join(tmp, "input")
				buildDir, stale := setupDirtyBuildDir(t, tmp)
				archivePath := filepath.Join(inputRoot, "datasets", "owner1", "cache-slug", "cache.tar.gz")
				archiveSHA := writeTarGz(t, archivePath, tc.entries)
				opts := testCacheOpts(inputRoot, buildDir, archiveSHA, "")
				out, code := runBuildScriptBash(t, build.BuildScript(opts))
				if code == 0 {
					t.Fatalf("expected non-zero exit for %s, got 0:\n%s", tc.name, out)
				}
				if _, err := os.Stat(stale); err != nil {
					t.Fatalf("expected BUILD_DIR untouched for %s, err=%v", tc.name, err)
				}
			})
		}
	})

	t.Run("binary_sha256_mismatch_exits_3", func(t *testing.T) {
		t.Parallel()
		tmp := t.TempDir()
		inputRoot := filepath.Join(tmp, "input")
		buildDir, stale := setupDirtyBuildDir(t, tmp)
		archivePath := filepath.Join(inputRoot, "datasets", "owner1", "cache-slug", "cache.tar.gz")
		archiveSHA := writeTarGz(t, archivePath, []tarEntry{
			{name: "bin/llama-server", body: binPayload, mode: 0o755},
		})
		opts := testCacheOpts(inputRoot, buildDir, archiveSHA, strings.Repeat("b", 64))
		out, code := runBuildScriptBash(t, build.BuildScript(opts))
		if code != 3 {
			t.Fatalf("expected exit 3 on binary_sha256 mismatch, got %d:\n%s", code, out)
		}
		if !strings.Contains(out, "KGRUN_BUILD_CACHE_MISS reason=binary_sha256_mismatch") {
			t.Fatalf("expected binary_sha256_mismatch marker:\n%s", out)
		}
		if strings.Contains(out, "KGRUN_BUILD_CACHE_HIT") {
			t.Fatalf("unexpected KGRUN_BUILD_CACHE_HIT on binary mismatch:\n%s", out)
		}
		if _, err := os.Stat(stale); err != nil {
			t.Fatalf("expected BUILD_DIR untouched on mismatch, err=%v", err)
		}
		entries, err := os.ReadDir(tmp)
		if err != nil {
			t.Fatal(err)
		}
		for _, e := range entries {
			if strings.HasPrefix(e.Name(), ".kgrun-build-") {
				t.Fatalf("leftover staging dir %s after binary mismatch", e.Name())
			}
		}
	})

	t.Run("binary_sha256_mismatch_falls_back_to_cold_compile", func(t *testing.T) {
		t.Parallel()
		tmp := t.TempDir()
		inputRoot := filepath.Join(tmp, "input")
		srcDir := filepath.Join(tmp, "llama.cpp")
		buildDir, stale := setupDirtyBuildDir(t, tmp)
		repoDir, commit, _ := initTestGitRepoAndPatch(t, tmp)
		archivePath := filepath.Join(inputRoot, "datasets", "owner1", "cache-slug", "cache.tar.gz")
		archiveSHA := writeTarGz(t, archivePath, []tarEntry{
			{name: "bin/llama-server", body: binPayload, mode: 0o755},
		})
		fakeBin := filepath.Join(tmp, "fakebin")
		writeStubTool(t, fakeBin, "cmake", `#!/usr/bin/env bash
set -euo pipefail
if [ "${1:-}" = "--build" ]; then
  bdir="$2"
  mkdir -p "$bdir/bin"
  printf '#!/usr/bin/env bash\necho cold-compiled\n' > "$bdir/bin/llama-server"
  chmod +x "$bdir/bin/llama-server"
fi
`)
		opts := testCacheOpts(inputRoot, buildDir, archiveSHA, strings.Repeat("b", 64))
		opts.Commit = commit
		opts.RepoURL = repoDir
		opts.SourceDir = srcDir
		opts.RequireCache = false
		opts.AllowUnpatched = true
		out, code := runBuildScriptBashWithEnv(t, build.BuildScript(opts), []string{"PATH=" + fakeBin + ":" + os.Getenv("PATH")})
		if code != 0 {
			t.Fatalf("expected exit 0 on cold compile fallback, got %d:\n%s", code, out)
		}
		if !strings.Contains(out, "KGRUN_BUILD_CACHE_MISS reason=binary_sha256_mismatch") {
			t.Fatalf("missing binary_sha256_mismatch marker:\n%s", out)
		}
		if strings.Contains(out, "KGRUN_BUILD_CACHE_HIT") {
			t.Fatalf("must not emit KGRUN_BUILD_CACHE_HIT on binary mismatch fallback:\n%s", out)
		}
		if !strings.Contains(out, "KGRUN_BUILD_COLD_COMPILE") {
			t.Fatalf("expected KGRUN_BUILD_COLD_COMPILE fallback:\n%s", out)
		}
		if !strings.Contains(out, "KGRUN_BUILD_OK bin="+filepath.Join(buildDir, "bin", "llama-server")) {
			t.Fatalf("missing KGRUN_BUILD_OK:\n%s", out)
		}
		if _, err := os.Stat(stale); err != nil {
			t.Fatalf("expected original BUILD_DIR not swapped on binary mismatch, err=%v", err)
		}
		res, err := build.Run(context.Background(), &fakeRunner{out: out}, opts)
		if err != nil {
			t.Fatalf("build.Run failed: %v", err)
		}
		if res.Action != "cold-compile" || res.CacheMissReason != build.CacheMissBinarySHAMismatch || res.Verified {
			t.Fatalf("unexpected build.Run result: %+v", res)
		}
	})

	t.Run("cache_hit_without_patch_skips_git_and_cmake", func(t *testing.T) {
		t.Parallel()
		tmp := t.TempDir()
		inputRoot := filepath.Join(tmp, "input")
		buildDir := filepath.Join(tmp, "llama.cpp", "build")
		archivePath := filepath.Join(inputRoot, "datasets", "owner1", "cache-slug", "cache.tar.gz")
		archiveSHA := writeTarGz(t, archivePath, []tarEntry{
			{name: "bin/llama-server", body: binPayload, mode: 0o755},
		})
		fakeBin := filepath.Join(tmp, "fakebin")
		writeStubTool(t, fakeBin, "git", "#!/usr/bin/env bash\necho 'git should not be called' >&2\nexit 99\n")
		writeStubTool(t, fakeBin, "cmake", "#!/usr/bin/env bash\necho 'cmake should not be called' >&2\nexit 99\n")
		opts := build.Options{
			EngineID:     "eng-a",
			Commit:       "abc1234",
			InputRoot:    inputRoot,
			SourceDir:    filepath.Join(tmp, "llama.cpp"),
			BuildDir:     buildDir,
			RequireCache: true,
			BuildCache: &config.BuildCacheConfig{
				KaggleDataset: "owner1/cache-slug",
				ArchiveName:   "cache.tar.gz",
				ArchiveSHA256: archiveSHA,
				BinarySHA256:  binSHA,
			},
		}
		out, code := runBuildScriptBashWithEnv(t, build.BuildScript(opts), []string{"PATH=" + fakeBin + ":" + os.Getenv("PATH")})
		if code != 0 {
			t.Fatalf("expected exit 0 without calling git/cmake, got %d:\n%s", code, out)
		}
		if !strings.Contains(out, "KGRUN_BUILD_CACHE_HIT path="+archivePath+" sha256="+archiveSHA) {
			t.Fatalf("missing cache hit marker:\n%s", out)
		}
		if strings.Contains(out, "KGRUN_BUILD_INCREMENTAL_PATCH") || strings.Contains(out, "KGRUN_BUILD_COLD_COMPILE") {
			t.Fatalf("unexpected rebuild marker on unpatched cache hit:\n%s", out)
		}
		if !strings.Contains(out, "KGRUN_BUILD_OK bin="+filepath.Join(buildDir, "bin", "llama-server")) {
			t.Fatalf("missing build ok marker:\n%s", out)
		}
	})

	t.Run("cache_hit_with_patch_applies_patch_and_rebuilds_incrementally", func(t *testing.T) {
		t.Parallel()
		tmp := t.TempDir()
		inputRoot := filepath.Join(tmp, "input")
		srcDir := filepath.Join(tmp, "llama.cpp")
		buildDir := filepath.Join(srcDir, "build")
		repoDir, commit, patchPath := initTestGitRepoAndPatch(t, tmp)
		cmakeCache := "CMAKE_HOME_DIRECTORY:INTERNAL=" + srcDir + "\nCMAKE_CACHEFILE_DIR:INTERNAL=" + buildDir + "\n"
		archivePath := filepath.Join(inputRoot, "datasets", "owner1", "cache-slug", "cache.tar.gz")
		archiveSHA := writeTarGz(t, archivePath, []tarEntry{
			{name: "bin/llama-server", body: binPayload, mode: 0o755},
			{name: "build.ninja", body: []byte("rule cc\n"), mode: 0o644},
			{name: "CMakeCache.txt", body: []byte(cmakeCache), mode: 0o644},
			{name: "CMakeFiles/cached.o", body: []byte("cached-obj"), mode: 0o644},
		})
		cmakeLog := filepath.Join(tmp, "cmake.log")
		fakeBin := filepath.Join(tmp, "fakebin")
		writeStubTool(t, fakeBin, "cmake", `#!/usr/bin/env bash
set -euo pipefail
echo "cmake $*" >> "`+cmakeLog+`"
if [ "${1:-}" = "--build" ]; then
  bdir="$2"
  test -f "$bdir/CMakeFiles/cached.o"
  test -f "$bdir/CMakeCache.txt"
  grep -qx "patched" "`+srcDir+`/kernel.txt"
  mkdir -p "$bdir/bin"
  printf '#!/usr/bin/env bash\necho patched-llama-server\n' > "$bdir/bin/llama-server"
  chmod +x "$bdir/bin/llama-server"
fi
`)
		opts := build.Options{
			EngineID:     "eng-a",
			Commit:       commit,
			RepoURL:      repoDir,
			SourceDir:    srcDir,
			BuildDir:     buildDir,
			InputRoot:    inputRoot,
			PatchPath:    patchPath,
			RequireCache: true,
			BuildCache: &config.BuildCacheConfig{
				KaggleDataset: "owner1/cache-slug",
				ArchiveName:   "cache.tar.gz",
				ArchiveSHA256: archiveSHA,
				BinarySHA256:  binSHA,
			},
		}
		env := []string{"PATH=" + fakeBin + ":" + os.Getenv("PATH")}
		out, code := runBuildScriptBashWithEnv(t, build.BuildScript(opts), env)
		if code != 0 {
			t.Fatalf("expected exit 0 on cache-backed incremental patch build, got %d:\n%s", code, out)
		}
		if !strings.Contains(out, "KGRUN_BUILD_CACHE_HIT path="+archivePath+" sha256="+archiveSHA) {
			t.Fatalf("missing KGRUN_BUILD_CACHE_HIT:\n%s", out)
		}
		if !strings.Contains(out, "KGRUN_BUILD_INCREMENTAL_PATCH src="+srcDir+" commit="+commit+" patch="+patchPath) {
			t.Fatalf("missing KGRUN_BUILD_INCREMENTAL_PATCH:\n%s", out)
		}
		if strings.Contains(out, "KGRUN_BUILD_COLD_COMPILE") {
			t.Fatalf("must not emit KGRUN_BUILD_COLD_COMPILE on cache-backed patch build:\n%s", out)
		}
		if !strings.Contains(out, "KGRUN_BUILD_OK bin="+filepath.Join(buildDir, "bin", "llama-server")) {
			t.Fatalf("missing KGRUN_BUILD_OK:\n%s", out)
		}
		logBytes, err := os.ReadFile(cmakeLog)
		if err != nil {
			t.Fatalf("cmake was not invoked: %v", err)
		}
		if !strings.Contains(string(logBytes), "cmake -S "+srcDir+" -B "+buildDir) || !strings.Contains(string(logBytes), "cmake --build "+buildDir) {
			t.Fatalf("unexpected cmake invocations:\n%s", string(logBytes))
		}
		binOut, err := os.ReadFile(filepath.Join(buildDir, "bin", "llama-server"))
		if err != nil || !strings.Contains(string(binOut), "patched-llama-server") {
			t.Fatalf("expected patched binary, got %q err=%v", string(binOut), err)
		}
		res, err := build.Run(context.Background(), &fakeRunner{out: out}, opts)
		if err != nil {
			t.Fatalf("build.Run failed: %v", err)
		}
		if res.Action != "cache-patch-build" || !res.Verified || res.PatchPath != patchPath {
			t.Fatalf("unexpected build.Run result: %+v", res)
		}
		out2, code2 := runBuildScriptBashWithEnv(t, build.BuildScript(opts), env)
		if code2 != 0 {
			t.Fatalf("idempotent re-run failed (code=%d):\n%s", code2, out2)
		}
		if !strings.Contains(out2, "patch already applied") {
			t.Fatalf("expected idempotent patch detection on re-run:\n%s", out2)
		}
	})

	t.Run("cache_hit_with_patch_clears_drifted_cmake_cache", func(t *testing.T) {
		t.Parallel()
		tmp := t.TempDir()
		inputRoot := filepath.Join(tmp, "input")
		srcDir := filepath.Join(tmp, "llama.cpp")
		buildDir := filepath.Join(srcDir, "build")
		repoDir, commit, patchPath := initTestGitRepoAndPatch(t, tmp)
		driftedCache := "CMAKE_HOME_DIRECTORY:INTERNAL=/tmp/other-llama.cpp\nCMAKE_CACHEFILE_DIR:INTERNAL=/tmp/build-7635c1fd\n"
		archivePath := filepath.Join(inputRoot, "datasets", "owner1", "cache-slug", "cache.tar.gz")
		archiveSHA := writeTarGz(t, archivePath, []tarEntry{
			{name: "bin/llama-server", body: binPayload, mode: 0o755},
			{name: "build.ninja", body: []byte("rule cc\n"), mode: 0o644},
			{name: "CMakeCache.txt", body: []byte(driftedCache), mode: 0o644},
			{name: "CMakeFiles/stale.o", body: []byte("stale-obj"), mode: 0o644},
		})
		fakeBin := filepath.Join(tmp, "fakebin")
		writeStubTool(t, fakeBin, "cmake", `#!/usr/bin/env bash
set -euo pipefail
if [ "${1:-}" = "-S" ]; then
  bdir="$4"
  if [ -e "$bdir/CMakeCache.txt" ] || [ -e "$bdir/CMakeFiles" ] || [ -e "$bdir/build.ninja" ]; then
    echo "drifted CMake state was not cleared" >&2
    exit 42
  fi
elif [ "${1:-}" = "--build" ]; then
  bdir="$2"
  mkdir -p "$bdir/bin"
  printf '#!/usr/bin/env bash\necho rebuilt-after-drift\n' > "$bdir/bin/llama-server"
  chmod +x "$bdir/bin/llama-server"
fi
`)
		opts := testCacheOpts(inputRoot, buildDir, archiveSHA, "")
		opts.Commit = commit
		opts.RepoURL = repoDir
		opts.SourceDir = srcDir
		opts.PatchPath = patchPath
		out, code := runBuildScriptBashWithEnv(t, build.BuildScript(opts), []string{"PATH=" + fakeBin + ":" + os.Getenv("PATH")})
		if code != 0 {
			t.Fatalf("expected exit 0 after clearing drifted CMake cache, got %d:\n%s", code, out)
		}
		if !strings.Contains(out, "CMakeCache.txt path drift detected") {
			t.Fatalf("expected path drift log message:\n%s", out)
		}
		if !strings.Contains(out, "KGRUN_BUILD_OK bin="+filepath.Join(buildDir, "bin", "llama-server")) {
			t.Fatalf("missing KGRUN_BUILD_OK:\n%s", out)
		}
	})
}
