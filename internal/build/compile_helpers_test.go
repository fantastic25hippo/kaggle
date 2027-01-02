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
	return runBuildScriptBashWithEnv(t, script, nil)
}

func runBuildScriptBashWithEnv(t *testing.T, script string, extraEnv []string) (string, int) {
	t.Helper()
	cmd := exec.Command("bash", "-c", script)
	if len(extraEnv) > 0 {
		cmd.Env = append(os.Environ(), extraEnv...)
	}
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

func setupDirtyBuildDir(t *testing.T, root string) (string, string) {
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

func initTestGitRepoAndPatch(t *testing.T, dir string) (repoDir, commit, patchPath string) {
	t.Helper()
	repoDir = filepath.Join(dir, "upstream-repo")
	if err := os.MkdirAll(repoDir, 0o755); err != nil {
		t.Fatal(err)
	}
	runGit := func(args ...string) string {
		t.Helper()
		cmd := exec.Command("git", append([]string{"-C", repoDir}, args...)...)
		cmd.Env = append(os.Environ(),
			"GIT_AUTHOR_NAME=test",
			"GIT_AUTHOR_EMAIL=test@example.invalid",
			"GIT_COMMITTER_NAME=test",
			"GIT_COMMITTER_EMAIL=test@example.invalid",
		)
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("git %v failed: %v\n%s", args, err, string(out))
		}
		return strings.TrimSpace(string(out))
	}
	runGit("init")
	if err := os.WriteFile(filepath.Join(repoDir, "kernel.txt"), []byte("unpatched\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	runGit("add", "kernel.txt")
	runGit("commit", "-m", "base")
	commit = runGit("rev-parse", "HEAD")

	if err := os.WriteFile(filepath.Join(repoDir, "kernel.txt"), []byte("patched\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	diff := runGit("diff")
	runGit("checkout", "--", "kernel.txt")

	patchPath = filepath.Join(dir, "fix.patch")
	if err := os.WriteFile(patchPath, []byte(diff+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	return repoDir, commit, patchPath
}

func writeStubTool(t *testing.T, binDir, name, body string) {
	t.Helper()
	if err := os.MkdirAll(binDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(binDir, name), []byte(body), 0o755); err != nil {
		t.Fatal(err)
	}
}

func testCacheOpts(inputRoot, buildDir, archiveSHA, binSHA string) build.Options {
	return build.Options{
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
}
