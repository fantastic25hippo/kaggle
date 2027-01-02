package build_test

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/build"
	"github.com/fantastic25hippo/kaggle/internal/config"
)

type fakeRunner struct {
	out     string
	err     error
	calls   int
	script  string
	timeout time.Duration
}

func (f *fakeRunner) RunDetached(_ context.Context, script string, timeout time.Duration) (string, error) {
	f.calls++
	f.script = script
	f.timeout = timeout
	return f.out, f.err
}

func compileOpts() build.Options {
	return build.Options{
		EngineID: "eng-a",
		Commit:   "abc1234",
		BuildCache: &config.BuildCacheConfig{
			KaggleDataset: "owner1/cache-slug",
			ArchiveName:   "cache.tar.gz",
			ArchiveSHA256: strings.Repeat("a", 64),
		},
		PatchPath: "/tmp/t4x2_tp_moe_cache.patch",
	}
}

func TestBuildScriptCacheAndCompile(t *testing.T) {
	opts := compileOpts()
	opts.RequireCache = true
	script := build.BuildScript(opts)
	for _, want := range []string{
		`"$INPUT_ROOT/datasets/$BC_OWNER/$BC_SLUG/$BC_ARCHIVE"`,
		`"$INPUT_ROOT/$BC_SLUG/$BC_ARCHIVE"`,
		"sha256sum",
		"exit 3",
		"REQUIRE_CACHE=1",
		"KGRUN_BUILD_CACHE_HIT",
		"/usr/local/cuda/include",
		"CUDAToolkit_ROOT",
		"CMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc",
		"-DGGML_CUDA=ON",
		"-DCMAKE_CUDA_ARCHITECTURES=75",
		"--target llama-server",
		"git -C \"$SRC_DIR\" apply --reverse --check",
		"'abc1234'",
	} {
		if !strings.Contains(script, want) {
			t.Fatalf("script missing %q\n--- script ---\n%s", want, script)
		}
	}

	opts.RequireCache = false
	if script := build.BuildScript(opts); !strings.Contains(script, "REQUIRE_CACHE=0") {
		t.Fatal("expected REQUIRE_CACHE=0 when not required")
	}

	// Shell quoting of hostile-ish values.
	opts.Commit = "a'b"
	if script := build.BuildScript(opts); !strings.Contains(script, `'a'\''b'`) {
		t.Fatalf("commit not shell-quoted:\n%s", script)
	}
}

func TestBuildScriptRequireCacheNoConfig(t *testing.T) {
	opts := compileOpts()
	opts.BuildCache = nil
	opts.RequireCache = true
	script := build.BuildScript(opts)
	if !strings.Contains(script, "no build_cache configured") || !strings.Contains(script, "exit 3") {
		t.Fatalf("expected fail-closed script, got:\n%s", script)
	}
}

func TestRunCacheHit(t *testing.T) {
	opts := compileOpts()
	sha := opts.BuildCache.ArchiveSHA256
	fr := &fakeRunner{out: "KGRUN_BUILD_CACHE_HIT path=/kaggle/input/datasets/owner1/cache-slug/cache.tar.gz sha256=" + sha +
		"\nKGRUN_BUILD_OK bin=/tmp/llama.cpp/build/bin/llama-server\n"}
	res, err := build.Run(context.Background(), fr, opts)
	if err != nil {
		t.Fatal(err)
	}
	if fr.calls != 1 || res.Action != "cache-hit" || !res.Verified || res.CacheSHA256 != sha ||
		res.BinaryPath != "/tmp/llama.cpp/build/bin/llama-server" || fr.timeout != build.DefaultRemoteTimeout {
		t.Fatalf("unexpected result: %+v calls=%d timeout=%v", res, fr.calls, fr.timeout)
	}
	if !strings.Contains(fr.script, "owner1") {
		t.Fatal("runner did not receive the build script")
	}
}

func TestRunColdCompile(t *testing.T) {
	opts := compileOpts()
	opts.RemoteTimeout = time.Minute
	fr := &fakeRunner{out: "KGRUN_BUILD_COLD_COMPILE src=/tmp/llama.cpp commit=abc1234\nKGRUN_BUILD_OK bin=/tmp/llama.cpp/build/bin/llama-server\n"}
	res, err := build.Run(context.Background(), fr, opts)
	if err != nil {
		t.Fatal(err)
	}
	if res.Action != "cold-compile" || res.Verified || fr.timeout != time.Minute {
		t.Fatalf("unexpected result: %+v timeout=%v", res, fr.timeout)
	}
}

func TestRunRequireCacheFailsClosedBeforeRunner(t *testing.T) {
	opts := compileOpts()
	opts.BuildCache = nil
	opts.RequireCache = true
	fr := &fakeRunner{}
	if _, err := build.Run(context.Background(), fr, opts); err == nil {
		t.Fatal("expected fail-closed error")
	}
	if fr.calls != 0 {
		t.Fatalf("runner called %d times, want 0", fr.calls)
	}
}

func TestRunErrors(t *testing.T) {
	opts := compileOpts()
	if _, err := build.Run(context.Background(), nil, opts); err == nil {
		t.Fatal("nil runner: expected error")
	}
	fr := &fakeRunner{out: "boom tail", err: errors.New("exit 3")}
	if _, err := build.Run(context.Background(), fr, opts); err == nil || !strings.Contains(err.Error(), "boom tail") {
		t.Fatalf("runner error: %v", err)
	}
	fr = &fakeRunner{out: "no markers here"}
	if _, err := build.Run(context.Background(), fr, opts); err == nil {
		t.Fatal("missing KGRUN_BUILD_OK marker: expected error")
	}
}

func TestBuildScriptPatchFailClosed(t *testing.T) {
	opts := compileOpts()
	script := build.BuildScript(opts)
	if !strings.Contains(script, `[ ! -f "$PATCH_PATH" ]`) || !strings.Contains(script, "patch path set but missing on VM") {
		t.Fatalf("set-but-missing patch must fail closed with exit 5:\n%s", script)
	}
	opts.PatchPath = ""
	script = build.BuildScript(opts)
	if !strings.Contains(script, "ALLOW_UNPATCHED=0") || !strings.Contains(script, `[ -z "$PATCH_PATH" ]`) ||
		!strings.Contains(script, "cold compile without a patch is refused") {
		t.Fatalf("empty patch without allow must be refused at cold compile:\n%s", script)
	}
	opts.AllowUnpatched = true
	if script := build.BuildScript(opts); !strings.Contains(script, "ALLOW_UNPATCHED=1") {
		t.Fatalf("allow-unpatched must render ALLOW_UNPATCHED=1:\n%s", script)
	}
}

func TestRunColdCompileUnpatchedGuard(t *testing.T) {
	opts := compileOpts()
	opts.BuildCache = nil
	opts.PatchPath = ""
	fr := &fakeRunner{out: "KGRUN_BUILD_COLD_COMPILE src=/tmp/llama.cpp commit=abc1234\nKGRUN_BUILD_OK bin=/tmp/llama.cpp/build/bin/llama-server\n"}
	if _, err := build.Run(context.Background(), fr, opts); err == nil {
		t.Fatal("expected guaranteed-cold unpatched compile to fail closed")
	}
	if fr.calls != 0 {
		t.Fatalf("runner called %d times, want 0", fr.calls)
	}
	opts.AllowUnpatched = true
	res, err := build.Run(context.Background(), fr, opts)
	if err != nil {
		t.Fatal(err)
	}
	if fr.calls != 1 || res.Action != "cold-compile" {
		t.Fatalf("allowed unpatched cold compile: %+v calls=%d", res, fr.calls)
	}
}

type tarEntry struct {
	name string
	body []byte
	mode int64
}

func writeTarGz(t *testing.T, path string, entries []tarEntry) string {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	gw := gzip.NewWriter(&buf)
	tw := tar.NewWriter(gw)
	for _, e := range entries {
		hdr := &tar.Header{
			Name: e.name,
			Mode: e.mode,
			Size: int64(len(e.body)),
		}
		if err := tw.WriteHeader(hdr); err != nil {
			t.Fatal(err)
		}
		if _, err := tw.Write(e.body); err != nil {
			t.Fatal(err)
		}
	}
	if err := tw.Close(); err != nil {
		t.Fatal(err)
	}
	if err := gw.Close(); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, buf.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(buf.Bytes())
	return hex.EncodeToString(sum[:])
}

func runBuildScriptBash(t *testing.T, script string) (string, int) {
	t.Helper()
	cmd := exec.Command("bash", "-c", script)
	out, err := cmd.CombinedOutput()
	if err == nil {
		return string(out), 0
	}
	var exitErr *exec.ExitError
	if errors.As(err, &exitErr) {
		return string(out), exitErr.ExitCode()
	}
	t.Fatalf("failed to run bash: %v", err)
	return "", -1
}

func TestBuildScriptBashExecution(t *testing.T) {
	t.Parallel()
	binPayload := []byte("#!/usr/bin/env bash\necho llama-server-ok\n")
	binSumArr := sha256.Sum256(binPayload)
	binSHA := hex.EncodeToString(binSumArr[:])

	setupDirtyBuildDir := func(t *testing.T, root string) (string, string) {
		t.Helper()
		buildDir := filepath.Join(root, "build")
		if err := os.MkdirAll(buildDir, 0o755); err != nil {
			t.Fatal(err)
		}
		stale := filepath.Join(buildDir, "stale.o")
		if err := os.WriteFile(stale, []byte("stale"), 0o644); err != nil {
			t.Fatal(err)
		}
		return buildDir, stale
	}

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
		opts := build.Options{
			EngineID:     "eng-a",
			Commit:       "abc1234",
			RequireCache: true,
			InputRoot:    inputRoot,
			BuildDir:     buildDir,
			BinarySHA256: binSHA,
			BuildCache: &config.BuildCacheConfig{
				KaggleDataset: "owner1/cache-slug",
				ArchiveName:   "cache.tar.gz",
				ArchiveSHA256: archiveSHA,
			},
		}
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
		opts := build.Options{
			EngineID:     "eng-a",
			Commit:       "abc1234",
			RequireCache: true,
			InputRoot:    inputRoot,
			BuildDir:     buildDir,
			BinarySHA256: binSHA,
			BuildCache: &config.BuildCacheConfig{
				KaggleDataset: "owner1/cache-slug",
				ArchiveName:   "cache.tar.gz",
				ArchiveSHA256: archiveSHA,
			},
		}
		out, code := runBuildScriptBash(t, build.BuildScript(opts))
		if code != 3 {
			t.Fatalf("expected exit 3 on 1-byte corruption, got %d:\n%s", code, out)
		}
		if _, err := os.Stat(stale); err != nil {
			t.Fatalf("expected BUILD_DIR untouched on failure, err=%v", err)
		}
		for _, want := range []string{
			"KGRUN_BUILD_CACHE_MISS reason=" + build.CacheMissSHAMismatch,
			archiveSHA,
			"Recovery:",
		} {
			if !strings.Contains(out, want) {
				t.Fatalf("output missing %q:\n%s", want, out)
			}
		}
		entries, err := os.ReadDir(tmp)
		if err != nil {
			t.Fatal(err)
		}
		for _, e := range entries {
			if strings.HasPrefix(e.Name(), ".kgrun-build-") {
				t.Fatalf("leftover temp dir %s after corrupted archive", e.Name())
			}
		}
	})

	t.Run("missing_archive_exits_3", func(t *testing.T) {
		t.Parallel()
		tmp := t.TempDir()
		buildDir, stale := setupDirtyBuildDir(t, tmp)
		opts := build.Options{
			EngineID:     "eng-a",
			Commit:       "abc1234",
			RequireCache: true,
			InputRoot:    filepath.Join(tmp, "empty-input"),
			BuildDir:     buildDir,
			BinarySHA256: binSHA,
			BuildCache: &config.BuildCacheConfig{
				KaggleDataset: "owner1/cache-slug",
				ArchiveName:   "cache.tar.gz",
				ArchiveSHA256: strings.Repeat("a", 64),
			},
		}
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
				opts := build.Options{
					EngineID:     "eng-a",
					Commit:       "abc1234",
					RequireCache: true,
					InputRoot:    inputRoot,
					BuildDir:     buildDir,
					BuildCache: &config.BuildCacheConfig{
						KaggleDataset: "owner1/cache-slug",
						ArchiveName:   "cache.tar.gz",
						ArchiveSHA256: archiveSHA,
					},
				}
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
		opts := build.Options{
			EngineID:     "eng-a",
			Commit:       "abc1234",
			RequireCache: true,
			InputRoot:    inputRoot,
			BuildDir:     buildDir,
			BuildCache: &config.BuildCacheConfig{
				KaggleDataset: "owner1/cache-slug",
				ArchiveName:   "cache.tar.gz",
				ArchiveSHA256: archiveSHA,
				BinarySHA256:  strings.Repeat("b", 64),
			},
		}
		out, code := runBuildScriptBash(t, build.BuildScript(opts))
		if code != 3 {
			t.Fatalf("expected exit 3 on binary_sha256 mismatch, got %d:\n%s", code, out)
		}
		if _, err := os.Stat(stale); err != nil {
			t.Fatalf("expected BUILD_DIR untouched on mismatch, err=%v", err)
		}
		for _, want := range []string{
			"KGRUN_BUILD_CACHE_MISS reason=" + build.CacheMissBinarySHAMismatch,
			binSHA,
			strings.Repeat("b", 64),
			"Recovery:",
		} {
			if !strings.Contains(out, want) {
				t.Fatalf("output missing %q:\n%s", want, out)
			}
		}
		entries, err := os.ReadDir(tmp)
		if err != nil {
			t.Fatal(err)
		}
		for _, e := range entries {
			if strings.HasPrefix(e.Name(), ".kgrun-build-") {
				t.Fatalf("leftover temp dir %s after binary_sha256 mismatch", e.Name())
			}
		}
	})
}
