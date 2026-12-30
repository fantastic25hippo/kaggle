// Package build implements `kgrun build`: resolving and verifying a
// persisted compiled-engine cache archive mounted on the VM, and compiling
// llama.cpp (with the t4x2 TP MoE cache patch) when no usable cache exists.
//
// Cache mounts live on the remote VM under /kaggle/input, so the compile
// flow runs a generated bash script there via DetachedRunner. The pure
// helpers in this file mirror that script's resolution/verification rules
// exactly and operate on any input root (the real /kaggle/input on the VM,
// or a temp dir in tests).
package build

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/config"
)

// DefaultInputRoot is the Kaggle VM input mount root.
const DefaultInputRoot = "/kaggle/input"

// DetachedRunner runs a bash script detached on the VM and returns its
// combined output. It is deliberately independent of any concrete transport
// (e.g. the Jupyter WS client) so cmd/kgrun can adapt its own runner at
// integration time without this package depending on it.
type DetachedRunner interface {
	RunDetached(ctx context.Context, script string, timeout time.Duration) (string, error)
}

// CacheStatus describes the outcome of locating/verifying a build-cache archive.
type CacheStatus struct {
	Found      bool
	Path       string
	Candidates []string
	SHA256     string // actual SHA-256 of Path when Found
	Verified   bool   // SHA256 matched the configured archive_sha256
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

// LocateCache finds the first existing candidate archive mount.
func LocateCache(inputRoot string, bc *config.BuildCacheConfig) (CacheStatus, error) {
	candidates, err := CacheCandidates(inputRoot, bc)
	if err != nil {
		return CacheStatus{}, err
	}
	st := CacheStatus{Candidates: candidates}
	for _, c := range candidates {
		if fi, statErr := os.Stat(c); statErr == nil && !fi.IsDir() {
			st.Found = true
			st.Path = c
			return st, nil
		}
	}
	return st, nil
}

// SHA256File streams a file's SHA-256 hex digest.
func SHA256File(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// VerifyCache locates the cache archive and checks its SHA-256 against
// bc.ArchiveSHA256. With require=true any of missing archive, unset
// SHA-256, or SHA mismatch is an error (fail closed). With require=false
// those cases return Found/Verified flags for the caller to fall back to a
// cold compile, without an error.
func VerifyCache(inputRoot string, bc *config.BuildCacheConfig, require bool) (CacheStatus, error) {
	if bc == nil {
		if require {
			return CacheStatus{}, fmt.Errorf("build: --require-cache but engine has no build_cache configured")
		}
		return CacheStatus{}, nil
	}
	st, err := LocateCache(inputRoot, bc)
	if err != nil {
		return CacheStatus{}, err
	}
	if !st.Found {
		if require {
			return st, fmt.Errorf("build: --require-cache but build cache archive not found (tried %s)", strings.Join(st.Candidates, ", "))
		}
		return st, nil
	}
	actual, err := SHA256File(st.Path)
	if err != nil {
		return st, fmt.Errorf("build: hash cache archive %s: %w", st.Path, err)
	}
	st.SHA256 = actual
	expected := strings.ToLower(strings.TrimSpace(bc.ArchiveSHA256))
	switch {
	case expected == "":
		if require {
			return st, fmt.Errorf("build: --require-cache but build_cache.archive_sha256 is unset (cannot verify %s)", st.Path)
		}
		return st, nil
	case !strings.EqualFold(actual, expected):
		if require {
			return st, fmt.Errorf("build: --require-cache but cache SHA-256 mismatch for %s: got %s want %s", st.Path, actual, expected)
		}
		return st, nil
	default:
		st.Verified = true
		return st, nil
	}
}
