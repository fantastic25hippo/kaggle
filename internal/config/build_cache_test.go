package config_test

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/config"
)

func TestValidateBuildCache(t *testing.T) {
	valid := config.BuildCacheConfig{
		KaggleDataset: "owner/cache-slug",
		ArchiveName:   "cache.tar.gz",
		ArchiveSHA256: testSHA,
	}
	if err := config.ValidateBuildCache(valid); err != nil {
		t.Fatalf("valid build_cache rejected: %v", err)
	}
	noSHA := valid
	noSHA.ArchiveSHA256 = ""
	if err := config.ValidateBuildCache(noSHA); err != nil {
		t.Fatalf("empty archive_sha256 (pending verification) rejected: %v", err)
	}
	withBinSHA := valid
	withBinSHA.BinarySHA256 = testSHA
	if err := config.ValidateBuildCache(withBinSHA); err != nil {
		t.Fatalf("valid build_cache.binary_sha256 rejected: %v", err)
	}

	mutate := func(fn func(*config.BuildCacheConfig)) config.BuildCacheConfig {
		bc := valid
		fn(&bc)
		return bc
	}
	bad := map[string]config.BuildCacheConfig{
		"dataset no slash":     mutate(func(bc *config.BuildCacheConfig) { bc.KaggleDataset = "noslash" }),
		"dataset empty owner":  mutate(func(bc *config.BuildCacheConfig) { bc.KaggleDataset = "/slug" }),
		"dataset empty slug":   mutate(func(bc *config.BuildCacheConfig) { bc.KaggleDataset = "owner/" }),
		"dataset three parts":  mutate(func(bc *config.BuildCacheConfig) { bc.KaggleDataset = "a/b/c" }),
		"dataset uppercase":    mutate(func(bc *config.BuildCacheConfig) { bc.KaggleDataset = "Owner/Slug" }),
		"dataset underscore":   mutate(func(bc *config.BuildCacheConfig) { bc.KaggleDataset = "owner/slug_x" }),
		"archive empty":        mutate(func(bc *config.BuildCacheConfig) { bc.ArchiveName = "" }),
		"archive with path":    mutate(func(bc *config.BuildCacheConfig) { bc.ArchiveName = "sub/cache.tar.gz" }),
		"archive dotdot":       mutate(func(bc *config.BuildCacheConfig) { bc.ArchiveName = "../cache.tar.gz" }),
		"archive no suffix":    mutate(func(bc *config.BuildCacheConfig) { bc.ArchiveName = "cache" }),
		"archive wrong suffix": mutate(func(bc *config.BuildCacheConfig) { bc.ArchiveName = "cache.zip" }),
		"archive with space":   mutate(func(bc *config.BuildCacheConfig) { bc.ArchiveName = "my cache.tar.gz" }),
		"sha short":            mutate(func(bc *config.BuildCacheConfig) { bc.ArchiveSHA256 = "abc123" }),
		"sha non-hex":          mutate(func(bc *config.BuildCacheConfig) { bc.ArchiveSHA256 = strings.Repeat("z", 64) }),
		"sha 63 hex":           mutate(func(bc *config.BuildCacheConfig) { bc.ArchiveSHA256 = testSHA[:63] }),
		"bin sha short":        mutate(func(bc *config.BuildCacheConfig) { bc.BinarySHA256 = "abc123" }),
		"bin sha non-hex":      mutate(func(bc *config.BuildCacheConfig) { bc.BinarySHA256 = strings.Repeat("g", 64) }),
		"bin sha 63 hex":       mutate(func(bc *config.BuildCacheConfig) { bc.BinarySHA256 = testSHA[:63] }),
	}
	for name, bc := range bad {
		if err := config.ValidateBuildCache(bc); err == nil {
			t.Fatalf("%s: expected validation error for %+v", name, bc)
		}
	}
	for _, name := range []string{"cache.tgz", "cache.tar.zst", "cache.tar", "Cache.TAR.GZ"} {
		bc := mutate(func(b *config.BuildCacheConfig) { b.ArchiveName = name })
		if err := config.ValidateBuildCache(bc); err != nil {
			t.Fatalf("archive %q rejected: %v", name, err)
		}
	}
}

func TestLoadBuildCache(t *testing.T) {
	writeEngine := func(t *testing.T, dir string, bc any) {
		t.Helper()
		path := filepath.Join(dir, "engines", "eng-a.json")
		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		var doc map[string]any
		if err := json.Unmarshal(data, &doc); err != nil {
			t.Fatal(err)
		}
		if bc == nil {
			delete(doc, "build_cache")
		} else {
			doc["build_cache"] = bc
		}
		out, _ := json.Marshal(doc)
		if err := os.WriteFile(path, out, 0600); err != nil {
			t.Fatal(err)
		}
	}
	validBC := map[string]any{
		"kaggle_dataset": "owner/cache-slug",
		"archive_name":   "cache.tar.gz",
		"archive_sha256": testSHA,
		// (no other keys: strict decoder must accept exactly these)
	}

	dir := makeValidConfigsDir(t)
	writeEngine(t, dir, validBC)
	bundle, err := config.Load(dir, config.LoadOptions{})
	if err != nil {
		t.Fatalf("Load with valid build_cache: %v", err)
	}
	got := bundle.Engines["eng-a"].BuildCache
	if got == nil || got.KaggleDataset != "owner/cache-slug" || got.ArchiveName != "cache.tar.gz" || got.ArchiveSHA256 != testSHA {
		t.Fatalf("unexpected BuildCache: %+v", got)
	}

	dir = makeValidConfigsDir(t)
	writeEngine(t, dir, map[string]any{
		"kaggle_dataset": "owner/cache-slug",
		"archive_name":   "cache.tar.gz",
		"archive_sha256": "not-hex",
	})
	if _, err := config.Load(dir, config.LoadOptions{}); err == nil {
		t.Fatal("expected Load error for invalid build_cache.archive_sha256")
	}

	dir = makeValidConfigsDir(t)
	writeEngine(t, dir, map[string]any{
		"kaggle_dataset": "owner/cache-slug",
		"archive_name":   "cache.tar.gz",
		"archive_sha256": testSHA,
		"binary_sha256":  testSHA,
	})
	bundle, err = config.Load(dir, config.LoadOptions{})
	if err != nil {
		t.Fatalf("Load with valid build_cache.binary_sha256: %v", err)
	}
	if bundle.Engines["eng-a"].BuildCache.BinarySHA256 != testSHA {
		t.Fatalf("unexpected BuildCache.BinarySHA256: %q", bundle.Engines["eng-a"].BuildCache.BinarySHA256)
	}

	dir = makeValidConfigsDir(t)
	writeEngine(t, dir, map[string]any{
		"kaggle_dataset": "owner/cache-slug",
		"archive_name":   "cache.tar.gz",
		"archive_sha256": testSHA,
		"binary_sha256":  "not-hex",
	})
	if _, err := config.Load(dir, config.LoadOptions{}); err == nil {
		t.Fatal("expected Load error for invalid build_cache.binary_sha256")
	}

	dir = makeValidConfigsDir(t)
	writeEngine(t, dir, map[string]any{
		"kaggle_dataset": "owner/cache-slug",
		"archive_name":   "cache.tar.gz",
		"archive_sha256": testSHA,
		"unknown_field":  "nope",
	})
	if _, err := config.Load(dir, config.LoadOptions{}); err == nil {
		t.Fatal("expected strict JSON decode error for unknown build_cache key")
	}

	dir = makeValidConfigsDir(t)
	writeEngine(t, dir, nil)
	bundle, err = config.Load(dir, config.LoadOptions{})
	if err != nil {
		t.Fatalf("Load without build_cache (optional): %v", err)
	}
	if bundle.Engines["eng-a"].BuildCache != nil {
		t.Fatalf("expected nil BuildCache, got %+v", bundle.Engines["eng-a"].BuildCache)
	}

	repoBundle, err := config.Load(filepath.Join("..", "..", "configs"), config.LoadOptions{})
	if err != nil {
		t.Fatalf("Load repo configs: %v", err)
	}
	eng, ok := repoBundle.Engines["llamacpp-t4-7635c1fd"]
	if !ok {
		t.Fatal("missing llamacpp-t4-7635c1fd engine in repo configs")
	}
	if eng.Artifacts.BinarySHA256 == "" {
		t.Fatal("expected artifacts.binary_sha256 to remain pinned")
	}
	if eng.BuildCache == nil || eng.BuildCache.ArchiveSHA256 == "" || eng.BuildCache.BinarySHA256 != "" {
		t.Fatalf("unexpected repo build_cache: %+v", eng.BuildCache)
	}
}
