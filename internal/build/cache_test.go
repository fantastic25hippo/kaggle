package build_test

import (
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/build"
	"github.com/fantastic25hippo/kaggle/internal/config"
)

func TestCacheCandidates(t *testing.T) {
	bc := &config.BuildCacheConfig{
		KaggleDataset: "owner1/cache-slug",
		ArchiveName:   "a.tar.gz",
	}
	got, err := build.CacheCandidates("/kaggle/input", bc)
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
