package preflight

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"syscall"

	"github.com/fantastic25hippo/kaggle/internal/config"
)

func checkAgentSettings(opts Options) Check {
	explicit := strings.TrimSpace(opts.ModelsFile)
	if explicit == "" && strings.TrimSpace(opts.PiDir) != "" {
		explicit = filepath.Join(strings.TrimSpace(opts.PiDir), "models.json")
	}
	if explicit == "" {
		explicit = strings.TrimSpace(os.Getenv("PI_MODELS_FILE"))
	}

	homeDir := strings.TrimSpace(opts.HomeDir)
	if homeDir == "" {
		homeDir = strings.TrimSpace(os.Getenv("HOME"))
	}
	if homeDir == "" {
		homeDir, _ = os.UserHomeDir()
	}

	t3Explicit := strings.TrimSpace(opts.T3SettingsFile)
	if t3Explicit == "" {
		t3Explicit = strings.TrimSpace(os.Getenv("T3_SETTINGS_FILE"))
	}
	t3Settings := t3Explicit
	if t3Settings == "" && homeDir != "" {
		t3Settings = filepath.Join(homeDir, ".t3", "userdata", "settings.json")
	}

	var targets []string
	var issues []string
	var hints []string

	if explicit != "" {
		targets = []string{explicit}
		if t3Explicit != "" {
			if issue, hint := inspectT3SettingsFile(t3Explicit); issue != "" {
				issues = append(issues, issue)
				if hint != "" {
					hints = append(hints, hint)
				}
			}
		}
	} else {
		if t3Settings != "" {
			if issue, hint := inspectT3SettingsFile(t3Settings); issue != "" {
				issues = append(issues, issue)
				if hint != "" {
					hints = append(hints, hint)
				}
			}
		}
		var warnings []string
		targets, warnings = config.ResolveSyncPiTargets(homeDir, t3Settings)
		for _, w := range warnings {
			if len(issues) == 0 {
				issues = append(issues, w)
				hints = append(hints, fmt.Sprintf("repair JSON in %s or unset T3_SETTINGS_FILE", t3Settings))
			}
		}
	}

	for _, target := range targets {
		if issue, hint := inspectPiModelsFile(target); issue != "" {
			issues = append(issues, issue)
			if hint != "" {
				hints = append(hints, hint)
			}
		}
	}

	if len(issues) > 0 {
		rem := "kgrun models sync-pi --dry-run"
		if len(hints) > 0 {
			rem = strings.Join(dedupeStrings(hints), "; ")
		}
		return Check{
			Name:        "agent_settings",
			Status:      StatusWarn,
			Detail:      strings.Join(issues, "; "),
			Remediation: rem,
		}
	}
	return Check{
		Name:   "agent_settings",
		Status: StatusPass,
		Detail: fmt.Sprintf("checked %s", strings.Join(targets, ", ")),
	}
}

func inspectT3SettingsFile(path string) (string, string) {
	fi, err := os.Lstat(path)
	if err != nil {
		if os.IsNotExist(err) {
			return "", ""
		}
		return fmt.Sprintf("cannot inspect T3 settings %s: %v", path, err), fmt.Sprintf("check permissions on %s", path)
	}
	if fi.IsDir() {
		return fmt.Sprintf("T3 settings path %s is a directory", path), fmt.Sprintf("point T3_SETTINGS_FILE to a JSON file instead of %s", path)
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return fmt.Sprintf("cannot read T3 settings %s: %v", path, err), fmt.Sprintf("chmod u+r %s", path)
	}
	var doc any
	if err := json.Unmarshal(raw, &doc); err != nil {
		return fmt.Sprintf("T3 settings %s is malformed JSON: %v", path, err), fmt.Sprintf("repair JSON in %s", path)
	}
	return "", ""
}

func inspectPiModelsFile(path string) (string, string) {
	fi, err := os.Lstat(path)
	if err != nil {
		if os.IsNotExist(err) {
			return checkWritableAncestor(filepath.Dir(path), path)
		}
		return fmt.Sprintf("cannot inspect Pi models file %s: %v", path, err), fmt.Sprintf("check permissions on %s", path)
	}
	if fi.Mode()&os.ModeSymlink != 0 {
		return fmt.Sprintf("Pi models file %s is a symlink (refused by sync-pi)", path), fmt.Sprintf("replace symlink %s with a regular file or set PI_MODELS_FILE", path)
	}
	if !fi.Mode().IsRegular() {
		return fmt.Sprintf("Pi models file %s is not a regular file", path), fmt.Sprintf("point PI_MODELS_FILE to a regular file instead of %s", path)
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return fmt.Sprintf("cannot read Pi models file %s: %v", path, err), fmt.Sprintf("chmod u+rw %s", path)
	}
	var root any
	if err := json.Unmarshal(raw, &root); err != nil {
		return fmt.Sprintf("Pi models file %s is malformed JSON: %v", path, err), fmt.Sprintf("repair JSON in %s or back it up and run 'kgrun models sync-pi'", path)
	}
	doc, ok := root.(map[string]any)
	if !ok || doc == nil {
		return fmt.Sprintf("Pi models file %s root must be a JSON object", path), fmt.Sprintf("repair JSON object root in %s", path)
	}
	if rawProviders, exists := doc["providers"]; exists && rawProviders != nil {
		if _, ok := rawProviders.(map[string]any); !ok {
			return fmt.Sprintf("Pi models file %s providers field must be a JSON object", path), fmt.Sprintf("repair providers object in %s", path)
		}
	}
	if !isWritablePath(path, fi.Mode()) {
		return fmt.Sprintf("Pi models file %s is not writable", path), fmt.Sprintf("chmod u+w %s", path)
	}
	parent := filepath.Dir(path)
	if pfi, perr := os.Stat(parent); perr == nil && !isWritablePath(parent, pfi.Mode()) {
		return fmt.Sprintf("parent directory %s for %s is not writable", parent, path), fmt.Sprintf("chmod u+w %s", parent)
	}
	return "", ""
}

func checkWritableAncestor(dir, target string) (string, string) {
	cur := filepath.Clean(dir)
	for {
		fi, err := os.Stat(cur)
		if err == nil {
			if !fi.IsDir() {
				return fmt.Sprintf("ancestor %s for %s is not a directory", cur, target), fmt.Sprintf("choose a writable --pi-dir or PI_MODELS_FILE instead of %s", target)
			}
			if !isWritablePath(cur, fi.Mode()) {
				return fmt.Sprintf("parent directory %s for %s is not writable", cur, target), fmt.Sprintf("chmod u+w %s (or pass --pi-dir /writable/dir)", cur)
			}
			return "", ""
		}
		if !os.IsNotExist(err) {
			return fmt.Sprintf("cannot inspect parent directory %s for %s: %v", cur, target, err), fmt.Sprintf("check permissions on %s", cur)
		}
		parent := filepath.Dir(cur)
		if parent == cur {
			return "", ""
		}
		cur = parent
	}
}

func isWritablePath(path string, mode os.FileMode) bool {
	if mode.Perm()&0o222 == 0 {
		return false
	}
	return syscall.Access(path, 0x2) == nil
}

func dedupeStrings(in []string) []string {
	seen := make(map[string]bool, len(in))
	out := make([]string, 0, len(in))
	for _, s := range in {
		if s == "" || seen[s] {
			continue
		}
		seen[s] = true
		out = append(out, s)
	}
	return out
}
