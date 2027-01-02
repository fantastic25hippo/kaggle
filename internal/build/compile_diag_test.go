package build_test

import (
	"context"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/build"
)

func writeArchive(t *testing.T, root, rel, content string) string {
	t.Helper()
	p := filepath.Join(root, rel)
	if err := os.MkdirAll(filepath.Dir(p), 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p, []byte(content), 0600); err != nil {
		t.Fatal(err)
	}
	return p
}

// Cache-miss diagnostics (#55): script markers, classified reasons, and
// recovery guidance, over the S4 #46 fail-closed/atomic extraction script.

func TestBuildScriptCacheMissDiagnostics(t *testing.T) {
	cases := []struct {
		name       string
		setup      func(root string) (archiveSHA, binSHA string)
		wantReason string
	}{
		{
			name: "missing_archive",
			setup: func(string) (string, string) {
				return strings.Repeat("a", 64), ""
			},
			wantReason: build.CacheMissMissing,
		},
		{
			name: "sha256_mismatch",
			setup: func(root string) (string, string) {
				writeArchive(t, root, "datasets/owner1/cache-slug/cache.tar.gz", "wrong-bytes")
				return strings.Repeat("a", 64), ""
			},
			wantReason: build.CacheMissSHAMismatch,
		},
		{
			name: "unset_sha256",
			setup: func(root string) (string, string) {
				writeArchive(t, root, "datasets/owner1/cache-slug/cache.tar.gz", "some-bytes")
				return "", ""
			},
			wantReason: build.CacheMissUnsetSHA256,
		},
		{
			name: "binary_sha256_mismatch",
			setup: func(root string) (string, string) {
				archivePath := filepath.Join(root, "datasets/owner1/cache-slug/cache.tar.gz")
				sha := writeTarGz(t, archivePath, []tarEntry{
					{name: "bin/llama-server", body: []byte("#!/usr/bin/env bash\necho ok\n"), mode: 0o755},
				})
				return sha, strings.Repeat("b", 64)
			},
			wantReason: build.CacheMissBinarySHAMismatch,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			root := t.TempDir()
			archiveSHA, binSHA := tc.setup(root)
			opts := compileOpts()
			opts.InputRoot = root
			opts.BuildDir = filepath.Join(root, "build")
			opts.PatchPath = ""
			opts.AllowUnpatched = false
			opts.RequireCache = false
			opts.BuildCache.ArchiveSHA256 = archiveSHA
			opts.BinarySHA256 = binSHA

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
