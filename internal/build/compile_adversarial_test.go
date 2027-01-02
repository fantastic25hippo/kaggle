package build_test

import (
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/build"
	"github.com/fantastic25hippo/kaggle/internal/config"
)

func TestBuildScriptSHA256SumsAndMountAdversarial(t *testing.T) {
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

	assertNoStageDirs := func(t *testing.T, parent string) {
		t.Helper()
		entries, err := os.ReadDir(parent)
		if err != nil {
			t.Fatal(err)
		}
		for _, e := range entries {
			if strings.HasPrefix(e.Name(), ".kgrun-build-") {
				t.Fatalf("leftover temp dir %s in %s", e.Name(), parent)
			}
		}
	}

	t.Run("valid_mounted_sha256sums_and_empty_binary_sha256_succeeds", func(t *testing.T) {
		t.Parallel()
		tmp := t.TempDir()
		inputRoot := filepath.Join(tmp, "input")
		buildDir, stale := setupDirtyBuildDir(t, tmp)
		archivePath := filepath.Join(inputRoot, "datasets", "owner1", "cache-slug", "cache.tar.gz")
		archiveSHA := writeTarGz(t, archivePath, []tarEntry{
			{name: "bin/llama-server", body: binPayload, mode: 0o755},
		})
		sumsPath := filepath.Join(filepath.Dir(archivePath), "SHA256SUMS.txt")
		if err := os.WriteFile(sumsPath, []byte(archiveSHA+"  cache.tar.gz\n"), 0o644); err != nil {
			t.Fatal(err)
		}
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
				BinarySHA256:  "",
			},
		}
		out, code := runBuildScriptBash(t, build.BuildScript(opts))
		if code != 0 {
			t.Fatalf("expected exit 0, got %d:\n%s", code, out)
		}
		if !strings.Contains(out, "KGRUN_BUILD_MOUNT_CHECK status=found") {
			t.Fatalf("missing mount check found marker:\n%s", out)
		}
		if !strings.Contains(out, "KGRUN_BUILD_CACHE_HIT path="+archivePath+" sha256="+archiveSHA) {
			t.Fatalf("missing cache hit marker:\n%s", out)
		}
		if _, err := os.Stat(stale); !os.IsNotExist(err) {
			t.Fatalf("expected stale file removed by atomic swap, err=%v", err)
		}
		assertNoStageDirs(t, tmp)
	})

	t.Run("mismatched_mounted_sha256sums_exits_3", func(t *testing.T) {
		t.Parallel()
		tmp := t.TempDir()
		inputRoot := filepath.Join(tmp, "input")
		buildDir, stale := setupDirtyBuildDir(t, tmp)
		archivePath := filepath.Join(inputRoot, "datasets", "owner1", "cache-slug", "cache.tar.gz")
		archiveSHA := writeTarGz(t, archivePath, []tarEntry{
			{name: "bin/llama-server", body: binPayload, mode: 0o755},
		})
		badSHA := strings.Repeat("c", 64)
		sumsPath := filepath.Join(filepath.Dir(archivePath), "SHA256SUMS.txt")
		if err := os.WriteFile(sumsPath, []byte(badSHA+"  cache.tar.gz\n"), 0o644); err != nil {
			t.Fatal(err)
		}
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
		if code != 3 {
			t.Fatalf("expected exit 3 on mounted SHA256SUMS.txt mismatch, got %d:\n%s", code, out)
		}
		if _, err := os.Stat(stale); err != nil {
			t.Fatalf("expected BUILD_DIR untouched, err=%v", err)
		}
		for _, want := range []string{
			"KGRUN_BUILD_CACHE_MISS reason=" + build.CacheMissSHA256SumsMismatch,
			archiveSHA,
			badSHA,
			"Recovery:",
		} {
			if !strings.Contains(out, want) {
				t.Fatalf("output missing %q:\n%s", want, out)
			}
		}
		assertNoStageDirs(t, tmp)
	})

	t.Run("mismatched_embedded_sha256sums_exits_3", func(t *testing.T) {
		t.Parallel()
		tmp := t.TempDir()
		inputRoot := filepath.Join(tmp, "input")
		buildDir, stale := setupDirtyBuildDir(t, tmp)
		archivePath := filepath.Join(inputRoot, "datasets", "owner1", "cache-slug", "cache.tar.gz")
		badSHA := strings.Repeat("d", 64)
		archiveSHA := writeTarGz(t, archivePath, []tarEntry{
			{name: "bin/llama-server", body: binPayload, mode: 0o755},
			{name: "SHA256SUMS.txt", body: []byte(badSHA + "  bin/llama-server\n"), mode: 0o644},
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
			},
		}
		out, code := runBuildScriptBash(t, build.BuildScript(opts))
		if code != 3 {
			t.Fatalf("expected exit 3 on embedded SHA256SUMS.txt mismatch, got %d:\n%s", code, out)
		}
		if _, err := os.Stat(stale); err != nil {
			t.Fatalf("expected BUILD_DIR untouched, err=%v", err)
		}
		for _, want := range []string{
			"KGRUN_BUILD_CACHE_MISS reason=" + build.CacheMissSHA256SumsMismatch,
			binSHA,
			badSHA,
			"Recovery:",
		} {
			if !strings.Contains(out, want) {
				t.Fatalf("output missing %q:\n%s", want, out)
			}
		}
		assertNoStageDirs(t, tmp)
	})

	t.Run("missing_mount_emits_preflight_diagnostics_and_recovery_hint", func(t *testing.T) {
		t.Parallel()
		tmp := t.TempDir()
		buildDir, stale := setupDirtyBuildDir(t, tmp)
		inputRoot := filepath.Join(tmp, "empty-input")
		if err := os.MkdirAll(filepath.Join(inputRoot, "other-dataset"), 0o755); err != nil {
			t.Fatal(err)
		}
		opts := build.Options{
			EngineID:     "eng-a",
			Commit:       "abc1234",
			RequireCache: true,
			InputRoot:    inputRoot,
			BuildDir:     buildDir,
			BuildCache: &config.BuildCacheConfig{
				KaggleDataset: "owner1/cache-slug",
				ArchiveName:   "cache.tar.gz",
				ArchiveSHA256: strings.Repeat("a", 64),
			},
		}
		out, code := runBuildScriptBash(t, build.BuildScript(opts))
		if code != 3 {
			t.Fatalf("expected exit 3 on missing mount, got %d:\n%s", code, out)
		}
		if _, err := os.Stat(stale); err != nil {
			t.Fatalf("expected BUILD_DIR untouched, err=%v", err)
		}
		for _, want := range []string{
			"KGRUN_BUILD_MOUNT_CHECK status=unmounted",
			"KGRUN_BUILD_CACHE_MISS reason=" + build.CacheMissMissing,
			"persist_build_dataset.sh --verify-only owner1/cache-slug",
			"Recovery:",
		} {
			if !strings.Contains(out, want) {
				t.Fatalf("output missing %q:\n%s", want, out)
			}
		}
		assertNoStageDirs(t, tmp)
	})

	t.Run("mounted_dir_missing_archive_emits_archive_missing_diagnostic", func(t *testing.T) {
		t.Parallel()
		tmp := t.TempDir()
		buildDir, stale := setupDirtyBuildDir(t, tmp)
		inputRoot := filepath.Join(tmp, "input")
		mountDir := filepath.Join(inputRoot, "datasets", "owner1", "cache-slug")
		if err := os.MkdirAll(mountDir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(mountDir, "other.tar.gz"), []byte("x"), 0o644); err != nil {
			t.Fatal(err)
		}
		opts := build.Options{
			EngineID:     "eng-a",
			Commit:       "abc1234",
			RequireCache: true,
			InputRoot:    inputRoot,
			BuildDir:     buildDir,
			BuildCache: &config.BuildCacheConfig{
				KaggleDataset: "owner1/cache-slug",
				ArchiveName:   "cache.tar.gz",
				ArchiveSHA256: strings.Repeat("a", 64),
			},
		}
		out, code := runBuildScriptBash(t, build.BuildScript(opts))
		if code != 3 {
			t.Fatalf("expected exit 3, got %d:\n%s", code, out)
		}
		if _, err := os.Stat(stale); err != nil {
			t.Fatalf("expected BUILD_DIR untouched, err=%v", err)
		}
		for _, want := range []string{
			"KGRUN_BUILD_MOUNT_CHECK status=archive_missing",
			"other.tar.gz",
			"KGRUN_BUILD_CACHE_MISS reason=" + build.CacheMissMissing,
			"Recovery:",
		} {
			if !strings.Contains(out, want) {
				t.Fatalf("output missing %q:\n%s", want, out)
			}
		}
		assertNoStageDirs(t, tmp)
	})
}
