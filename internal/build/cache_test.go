package build_test

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/build"
	"github.com/fantastic25hippo/kaggle/internal/config"
)

func testBuildCache(archive, sha string) *config.BuildCacheConfig {
	return &config.BuildCacheConfig{
		KaggleDataset: "owner1/cache-slug",
		ArchiveName:   archive,
		ArchiveSHA256: sha,
	}
}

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

func TestCacheCandidates(t *testing.T) {
	got, err := build.CacheCandidates("/kaggle/input", testBuildCache("a.tar.gz", ""))
	if err != nil {
		t.Fatal(err)
	}
	want := []string{
		"/kaggle/input/datasets/owner1/cache-slug/a.tar.gz",
		"/kaggle/input/cache-slug/a.tar.gz",
	}
	if len(got) != len(want) || got[0] != want[0] || got[1] != want[1] {
		t.Fatalf("candidates=%v want %v", got, want)
	}
	if _, err := build.CacheCandidates("/kaggle/input", nil); err == nil {
		t.Fatal("expected error for nil build_cache")
	}
}

func TestLocateCachePrimaryAndFallback(t *testing.T) {
	root := t.TempDir()
	bc := testBuildCache("a.tar.gz", "")

	// Datasets mount wins when both exist.
	writeArchive(t, root, "datasets/owner1/cache-slug/a.tar.gz", "primary")
	writeArchive(t, root, "cache-slug/a.tar.gz", "fallback")
	st, err := build.LocateCache(root, bc)
	if err != nil || !st.Found || !strings.HasSuffix(st.Path, filepath.Join("datasets", "owner1", "cache-slug", "a.tar.gz")) {
		t.Fatalf("primary locate: %+v err=%v", st, err)
	}

	// Slug fallback used when the datasets mount is absent.
	root2 := t.TempDir()
	writeArchive(t, root2, "cache-slug/a.tar.gz", "fallback")
	st, err = build.LocateCache(root2, bc)
	if err != nil || !st.Found || !strings.HasSuffix(st.Path, filepath.Join("cache-slug", "a.tar.gz")) {
		t.Fatalf("fallback locate: %+v err=%v", st, err)
	}

	// Missing entirely.
	st, err = build.LocateCache(t.TempDir(), bc)
	if err != nil || st.Found || len(st.Candidates) != 2 {
		t.Fatalf("missing locate: %+v err=%v", st, err)
	}
}

func TestVerifyCacheSHA(t *testing.T) {
	// Known vector: sha256("abc").
	const abcSHA = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
	root := t.TempDir()
	p := writeArchive(t, root, "datasets/owner1/cache-slug/a.tar.gz", "abc")
	got, err := build.SHA256File(p)
	if err != nil || got != abcSHA {
		t.Fatalf("SHA256File=%q err=%v want %s", got, err, abcSHA)
	}

	st, err := build.VerifyCache(root, testBuildCache("a.tar.gz", abcSHA), true)
	if err != nil || !st.Found || !st.Verified || st.SHA256 != abcSHA || st.MissReason != build.CacheMissNone || st.Dataset != "owner1/cache-slug" {
		t.Fatalf("match: %+v err=%v", st, err)
	}

	// Mismatch.
	st, err = build.VerifyCache(root, testBuildCache("a.tar.gz", strings.Repeat("0", 64)), true)
	if err == nil || st.MissReason != build.CacheMissSHAMismatch || !strings.Contains(err.Error(), "owner1/cache-slug") {
		t.Fatalf("mismatch with require=true: st=%+v err=%v", st, err)
	}
	st, err = build.VerifyCache(root, testBuildCache("a.tar.gz", strings.Repeat("0", 64)), false)
	if err != nil || !st.Found || st.Verified || st.SHA256 != abcSHA || st.MissReason != build.CacheMissSHAMismatch {
		t.Fatalf("mismatch fallback: %+v err=%v", st, err)
	}

	// Empty expected SHA.
	st, err = build.VerifyCache(root, testBuildCache("a.tar.gz", ""), true)
	if err == nil || st.MissReason != build.CacheMissUnsetSHA256 || !strings.Contains(err.Error(), "owner1/cache-slug") {
		t.Fatalf("empty SHA with require=true: st=%+v err=%v", st, err)
	}
	st, err = build.VerifyCache(root, testBuildCache("a.tar.gz", ""), false)
	if err != nil || !st.Found || st.Verified || st.SHA256 != abcSHA || st.MissReason != build.CacheMissUnsetSHA256 {
		t.Fatalf("empty SHA fallback: %+v err=%v", st, err)
	}
}

func TestVerifyCacheMissingAndNil(t *testing.T) {
	root := t.TempDir()
	st, err := build.VerifyCache(root, testBuildCache("a.tar.gz", strings.Repeat("0", 64)), true)
	if err == nil || st.MissReason != build.CacheMissMissing || !strings.Contains(err.Error(), "owner1/cache-slug") {
		t.Fatalf("missing with require=true: st=%+v err=%v", st, err)
	}
	st, err = build.VerifyCache(root, testBuildCache("a.tar.gz", strings.Repeat("0", 64)), false)
	if err != nil || st.Found || st.MissReason != build.CacheMissMissing || st.Dataset != "owner1/cache-slug" {
		t.Fatalf("missing fallback: %+v err=%v", st, err)
	}

	st, err = build.VerifyCache(root, nil, true)
	if err == nil || st.MissReason != build.CacheMissNotConfigured {
		t.Fatalf("nil build_cache with require=true: st=%+v err=%v", st, err)
	}
	st, err = build.VerifyCache(root, nil, false)
	if err != nil || st.Found || st.MissReason != build.CacheMissNotConfigured {
		t.Fatalf("nil fallback: %+v err=%v", st, err)
	}
}
