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
//  3. Upward search for configs/defaults.json starting from the executable directory
//     (including its symlink target).
//  4. Build-time InstalledConfigsDir metadata when it is a valid configs root.
//
// It never walks upward from the current working directory. When no trusted
// configs root can be located, it returns an error directing the user to set
// --configs-dir or KGRUN_CONFIGS_DIR.
func ResolveConfigsDir(explicit string) (string, error) {
	exe, _ := os.Executable()
	return resolveConfigsDirWith(explicit, os.Getenv("KGRUN_CONFIGS_DIR"), exe, InstalledConfigsDir)
}

func resolveConfigsDirWith(explicit, envDir, exePath, installedDir string) (string, error) {
	if d := strings.TrimSpace(explicit); d != "" {
		return d, nil
	}
	if d := strings.TrimSpace(envDir); d != "" {
		return d, nil
	}
	if exe := strings.TrimSpace(exePath); exe != "" {
		if found := findConfigsUpward(filepath.Dir(exe)); found != "" {
			return found, nil
		}
		if resolved, err := filepath.EvalSymlinks(exe); err == nil && resolved != exe {
			if found := findConfigsUpward(filepath.Dir(resolved)); found != "" {
				return found, nil
			}
		}
	}
	if d := strings.TrimSpace(installedDir); d != "" && isConfigsRoot(d) {
		return d, nil
	}
	return "", fmt.Errorf("could not locate kgrun configs directory from executable path or build-time metadata; set --configs-dir or KGRUN_CONFIGS_DIR")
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
