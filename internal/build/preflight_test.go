package build_test

import (
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/build"
	"github.com/fantastic25hippo/kaggle/internal/config"
)

func TestValidateLocal(t *testing.T) {
	if err := build.ValidateLocal(build.Options{EngineID: "eng-a", RequireCache: true}); err == nil || !strings.Contains(err.Error(), "no build_cache configured") {
		t.Fatalf("expected --require-cache without build_cache error, got %v", err)
	}
	if err := build.ValidateLocal(build.Options{EngineID: "eng-a"}); err == nil || !strings.Contains(err.Error(), "cold compile without a patch is refused") {
		t.Fatalf("expected unpatched cold compile error, got %v", err)
	}
	if err := build.ValidateLocal(build.Options{EngineID: "eng-a", PatchPath: "/tmp/p.patch"}); err != nil {
		t.Fatalf("expected valid with PatchPath, got %v", err)
	}
	if err := build.ValidateLocal(build.Options{EngineID: "eng-a", AllowUnpatched: true}); err != nil {
		t.Fatalf("expected valid with AllowUnpatched, got %v", err)
	}
	if err := build.ValidateLocal(build.Options{
		EngineID:     "eng-a",
		RequireCache: true,
		BuildCache: &config.BuildCacheConfig{
			KaggleDataset: "owner/slug",
			ArchiveName:   "cache.tar.gz",
		},
	}); err != nil {
		t.Fatalf("expected valid with BuildCache, got %v", err)
	}
}
