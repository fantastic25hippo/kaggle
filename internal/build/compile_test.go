package build_test

import (
	"context"
	"errors"
	"os/exec"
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

func TestBuildScriptCacheMissDiagnostics(t *testing.T) {
	cases := []struct {
		name       string
		setup      func(root string)
		sha        string
		wantReason string
	}{
		{
			name:       "missing_archive",
			setup:      func(string) {},
			sha:        strings.Repeat("a", 64),
			wantReason: build.CacheMissMissing,
		},
		{
			name: "sha256_mismatch",
			setup: func(root string) {
				writeArchive(t, root, "datasets/owner1/cache-slug/cache.tar.gz", "wrong-bytes")
			},
			sha:        strings.Repeat("a", 64),
			wantReason: build.CacheMissSHAMismatch,
		},
		{
			name: "unset_sha256",
			setup: func(root string) {
				writeArchive(t, root, "datasets/owner1/cache-slug/cache.tar.gz", "some-bytes")
			},
			sha:        "",
			wantReason: build.CacheMissUnsetSHA256,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			root := t.TempDir()
			tc.setup(root)
			opts := compileOpts()
			opts.InputRoot = root
			opts.PatchPath = ""
			opts.AllowUnpatched = false
			opts.RequireCache = false
			opts.BuildCache.ArchiveSHA256 = tc.sha

			script := build.BuildScript(opts)
			cmd := exec.Command("bash", "-c", script)
			outBytes, err := cmd.CombinedOutput()
			out := string(outBytes)
			if err == nil {
				t.Fatalf("expected non-zero exit, got 0; out=%s", out)
			}
			var ee *exec.ExitError
			if !errors.As(err, &ee) || ee.ExitCode() != 5 {
				t.Fatalf("expected exit 5, got %v; out=%s", err, out)
			}
			for _, want := range []string{
				"KGRUN_BUILD_CACHE_MISS reason=" + tc.wantReason,
				"owner1/cache-slug",
				root + "/datasets/owner1/cache-slug/cache.tar.gz",
				root + "/cache-slug/cache.tar.gz",
				"--require-cache",
				"--patch-path",
				"--allow-unpatched",
			} {
				if !strings.Contains(out, want) {
					t.Fatalf("output missing %q\n--- out ---\n%s", want, out)
				}
			}

			// Verify build.Run classifies the cache miss and includes recovery guidance.
			fr := &fakeRunner{out: out, err: errors.New("remote build script exited 5")}
			res, runErr := build.Run(context.Background(), fr, opts)
			if runErr == nil {
				t.Fatal("expected build.Run error")
			}
			if res.CacheMissReason != tc.wantReason {
				t.Fatalf("CacheMissReason=%q want %q", res.CacheMissReason, tc.wantReason)
			}
			for _, want := range []string{
				"cache_miss=" + tc.wantReason,
				"dataset=owner1/cache-slug",
				root + "/datasets/owner1/cache-slug/cache.tar.gz",
				"--require-cache",
				"--patch-path",
				"--allow-unpatched",
			} {
				if !strings.Contains(runErr.Error(), want) {
					t.Fatalf("runErr missing %q: %v", want, runErr)
				}
			}
		})
	}
}
