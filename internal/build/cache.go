// Package build implements `kgrun build`: resolving and verifying a
// persisted compiled-engine cache archive mounted on the VM, and compiling
// llama.cpp (with the t4x2 TP MoE cache patch) when no usable cache exists.
//
// Cache mounts live on the remote VM under /kaggle/input, so the compile
// flow runs a generated bash script there via DetachedRunner.
package build

import (
	"context"
	"fmt"
	"path/filepath"
	"strings"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/config"
)

// DefaultInputRoot is the Kaggle VM input mount root.
const DefaultInputRoot = "/kaggle/input"

// Cache miss reason classifications parsed from remote build script
// KGRUN_BUILD_CACHE_MISS markers.
const (
	CacheMissNone               = ""
	CacheMissNotConfigured      = "not_configured"
	CacheMissMissing            = "missing"
	CacheMissUnsetSHA256        = "unset_sha256"
	CacheMissSHAMismatch        = "sha256_mismatch"
	CacheMissSHA256SumsMismatch = "sha256sums_mismatch"
	CacheMissBinarySHAMismatch  = "binary_sha256_mismatch"
)

// DetachedRunner runs a bash script detached on the VM and returns its
// combined output. It is deliberately independent of any concrete transport
// (e.g. the Jupyter WS client) so cmd/kgrun can adapt its own runner at
// integration time without this package depending on it.
type DetachedRunner interface {
	RunDetached(ctx context.Context, script string, timeout time.Duration) (string, error)
}

// CacheCandidates returns the mount paths tried for a build-cache archive,
// in order: the datasets mount, then the short slug mount fallback.
func CacheCandidates(inputRoot string, bc *config.BuildCacheConfig) ([]string, error) {
	if bc == nil {
		return nil, fmt.Errorf("engine has no build_cache configured")
	}
	if err := config.ValidateBuildCache(*bc); err != nil {
		return nil, err
	}
	if inputRoot == "" {
		inputRoot = DefaultInputRoot
	}
	owner, slug, _ := strings.Cut(bc.KaggleDataset, "/")
	return []string{
		filepath.Join(inputRoot, "datasets", owner, slug, bc.ArchiveName),
		filepath.Join(inputRoot, slug, bc.ArchiveName),
	}, nil
}
