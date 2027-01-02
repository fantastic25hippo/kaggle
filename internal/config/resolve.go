package config

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// InstalledConfigsDir may be injected at build time via -ldflags -X (for
// example by `make install`) so an installed kgrun binary can locate the
// repository's configs directory when invoked from outside the checkout.
var InstalledConfigsDir string

// ResolveConfigsDir resolves the configs root directory using the following
// precedence:
//  1. Explicit --configs-dir value (when non-empty).
//  2. KGRUN_CONFIGS_DIR environment variable (when non-empty).
//  3. Upward search for configs/defaults.json starting from the current working directory.
//  4. Upward search for configs/defaults.json starting from the executable directory
//     (including its symlink target), followed by build-time InstalledConfigsDir metadata.
//  5. Fallback to relative "configs".
func ResolveConfigsDir(explicit string) string {
	cwd, _ := os.Getwd()
	exe, _ := os.Executable()
	return resolveConfigsDirWith(explicit, os.Getenv("KGRUN_CONFIGS_DIR"), cwd, exe, InstalledConfigsDir)
}

func resolveConfigsDirWith(explicit, envDir, cwd, exePath, installedDir string) string {
	if d := strings.TrimSpace(explicit); d != "" {
		return d
	}
	if d := strings.TrimSpace(envDir); d != "" {
		return d
	}
	if found := findConfigsUpward(cwd); found != "" {
		return found
	}
	if exe := strings.TrimSpace(exePath); exe != "" {
		if found := findConfigsUpward(filepath.Dir(exe)); found != "" {
			return found
		}
		if resolved, err := filepath.EvalSymlinks(exe); err == nil && resolved != exe {
			if found := findConfigsUpward(filepath.Dir(resolved)); found != "" {
				return found
			}
		}
	}
	if d := strings.TrimSpace(installedDir); d != "" && isConfigsRoot(d) {
		return d
	}
	return "configs"
}

func findConfigsUpward(startDir string) string {
	start := strings.TrimSpace(startDir)
	if start == "" {
		return ""
	}
	abs, err := filepath.Abs(start)
	if err != nil {
		return ""
	}
	for dir := abs; ; {
		cand := filepath.Join(dir, "configs")
		if isConfigsRoot(cand) {
			return cand
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return ""
		}
		dir = parent
	}
}

func isConfigsRoot(dir string) bool {
	fi, err := os.Stat(filepath.Join(dir, "defaults.json"))
	return err == nil && fi.Mode().IsRegular()
}

// MissingConfigsError formats an actionable error when configs/defaults.json
// cannot be found in configsDir, naming both --configs-dir and KGRUN_CONFIGS_DIR.
func MissingConfigsError(configsDir string, err error) error {
	defaultsPath := filepath.Join(configsDir, "defaults.json")
	return fmt.Errorf("configs/defaults.json not found at %q: pass --configs-dir <dir> or set KGRUN_CONFIGS_DIR (%w)", defaultsPath, err)
}
