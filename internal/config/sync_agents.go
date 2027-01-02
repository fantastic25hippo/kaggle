package config

import (
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"time"
)

const (
	AgentsRuleStartSentinel = "<!-- kgrun-kaggle-rule:start -->"
	AgentsRuleEndSentinel   = "<!-- kgrun-kaggle-rule:end -->"
)

// AgentsRuleBlock returns the opt-in, model-agnostic Kaggle GPU rule block
// fenced by AgentsRuleStartSentinel and AgentsRuleEndSentinel.
func AgentsRuleBlock() string {
	return strings.Join([]string{
		AgentsRuleStartSentinel,
		"## Kaggle GPU (opt-in)",
		"",
		`- Trigger only on a pasted Kaggle Jupyter proxy URL, "Kaggle GPU is up", or an explicit ` + "`kaggle/<model-id>`" + ` request; never change default models or providers, and never put Kaggle URLs or tokens in argv, files, logs, or commits.`,
		`- Discover configured models with ` + "`kgrun models list`" + `, boot and sync Pi/T3 in one step with ` + "`kgrun up --from-clipboard --install-pi`" + ` (or pass ` + "`--model <id> --ctx <n>`" + `, or run ` + "`kgrun models sync-pi`" + ` separately), and refresh T3 discovery.`,
		`- All hardware, engine, and model parameters come from ` + "`configs/`" + `; never hardcode model IDs, split modes, or context sizes.`,
		AgentsRuleEndSentinel,
	}, "\n")
}

// SyncAgentsOptions controls merging the opt-in Kaggle rule block into an
// AGENTS.md file. Empty path fields fall back to environment defaults.
type SyncAgentsOptions struct {
	// File overrides the target AGENTS.md path.
	File string
	// XDGConfigHome defaults to $XDG_CONFIG_HOME.
	XDGConfigHome string
	// HomeDir defaults to $HOME (or os.UserHomeDir).
	HomeDir string
	// DryRun validates and reports planned changes without writing files.
	DryRun bool
	// PrintOnly returns the fenced rule block without touching any file.
	PrintOnly bool
	// Now supplies the backup timestamp clock (nil = time.Now).
	Now func() time.Time
}

type SyncAgentsResult struct {
	Path      string
	Status    string // "created", "updated", "up-to-date", "dry-run"
	RuleBlock string
}

// ResolveAgentsPath returns the target AGENTS.md path: explicit file if set,
// otherwise ${XDG_CONFIG_HOME:-~/.config}/opencode/AGENTS.md.
func ResolveAgentsPath(opts SyncAgentsOptions) (string, error) {
	if p := strings.TrimSpace(opts.File); p != "" {
		return p, nil
	}
	xdg := strings.TrimSpace(opts.XDGConfigHome)
	if xdg == "" {
		xdg = strings.TrimSpace(os.Getenv("XDG_CONFIG_HOME"))
	}
	if xdg != "" {
		return filepath.Join(xdg, "opencode", "AGENTS.md"), nil
	}
	home := strings.TrimSpace(opts.HomeDir)
	if home == "" {
		home = strings.TrimSpace(os.Getenv("HOME"))
	}
	if home == "" {
		home, _ = os.UserHomeDir()
	}
	if home == "" {
		return "", fmt.Errorf("cannot determine default AGENTS.md path; pass --file <path>")
	}
	return filepath.Join(home, ".config", "opencode", "AGENTS.md"), nil
}

// MergeAgentsRule merges block into existing AGENTS.md text, preserving all
// user content outside the kgrun-kaggle-rule sentinel block.
func MergeAgentsRule(existing, block string) (string, bool, error) {
	startIdx := strings.Index(existing, AgentsRuleStartSentinel)
	endIdx := strings.Index(existing, AgentsRuleEndSentinel)
	if (startIdx >= 0) != (endIdx >= 0) || (startIdx >= 0 && endIdx < startIdx) {
		return "", false, fmt.Errorf("malformed kgrun-kaggle-rule sentinel block")
	}
	if startIdx >= 0 {
		endPos := endIdx + len(AgentsRuleEndSentinel)
		merged := existing[:startIdx] + block + existing[endPos:]
		return merged, merged != existing, nil
	}
	if strings.TrimSpace(existing) == "" {
		merged := block + "\n"
		return merged, merged != existing, nil
	}
	merged := strings.TrimRight(existing, "\n") + "\n\n" + block + "\n"
	return merged, merged != existing, nil
}

// SyncAgents merges the opt-in Kaggle rule block into AGENTS.md using an
// idempotent backup-and-atomic-rename workflow matching SyncPi.
func SyncAgents(opts SyncAgentsOptions) (*SyncAgentsResult, error) {
	block := AgentsRuleBlock()
	if opts.PrintOnly {
		return &SyncAgentsResult{RuleBlock: block}, nil
	}
	path, err := ResolveAgentsPath(opts)
	if err != nil {
		return nil, err
	}
	now := time.Now
	if opts.Now != nil {
		now = opts.Now
	}
	status, err := mergeAgentsRuleFile(path, block, opts.DryRun, now().UTC())
	if err != nil {
		return nil, err
	}
	return &SyncAgentsResult{Path: path, Status: status, RuleBlock: block}, nil
}

func mergeAgentsRuleFile(path, block string, dryRun bool, now time.Time) (string, error) {
	info, statErr := os.Lstat(path)
	exists := statErr == nil
	if statErr != nil && !os.IsNotExist(statErr) {
		return "", statErr
	}
	var raw []byte
	perm := os.FileMode(0o600)
	if exists {
		if info.Mode()&os.ModeSymlink != 0 {
			return "", fmt.Errorf("refusing symlink target: %s", path)
		}
		if !info.Mode().IsRegular() {
			return "", fmt.Errorf("target path is not a regular file: %s", path)
		}
		f, err := os.OpenFile(path, os.O_RDONLY|syscall.O_NOFOLLOW, 0)
		if err != nil {
			return "", fmt.Errorf("failed to open AGENTS.md: %w", err)
		}
		fInfo, statErr := f.Stat()
		if statErr != nil {
			_ = f.Close()
			return "", fmt.Errorf("failed to stat AGENTS.md: %w", statErr)
		}
		if !fInfo.Mode().IsRegular() {
			_ = f.Close()
			return "", fmt.Errorf("target path is not a regular file: %s", path)
		}
		perm = fInfo.Mode().Perm()
		raw, err = io.ReadAll(f)
		closeErr := f.Close()
		if err != nil {
			return "", fmt.Errorf("failed to read AGENTS.md: %w", err)
		}
		if closeErr != nil {
			return "", fmt.Errorf("failed to close AGENTS.md: %w", closeErr)
		}
	}

	merged, changed, err := MergeAgentsRule(string(raw), block)
	if err != nil {
		return "", fmt.Errorf("%s: %w", path, err)
	}
	if exists && !changed {
		return "up-to-date", nil
	}
	if dryRun {
		return "dry-run", nil
	}

	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", err
	}
	tmp, err := os.CreateTemp(dir, ".AGENTS.md.tmp.*")
	if err != nil {
		return "", err
	}
	tmpName := tmp.Name()
	defer os.Remove(tmpName)
	if err := tmp.Chmod(perm); err != nil {
		_ = tmp.Close()
		return "", err
	}
	if _, err := tmp.WriteString(merged); err != nil {
		_ = tmp.Close()
		return "", err
	}
	if err := tmp.Close(); err != nil {
		return "", err
	}
	if exists {
		backup := path + ".bak." + now.UTC().Format("20060102T150405Z")
		if err := writeExclusiveNoFollow(backup, raw, perm); err != nil {
			return "", err
		}
	}
	if err := os.Rename(tmpName, path); err != nil {
		return "", err
	}
	if exists {
		return "updated", nil
	}
	return "created", nil
}
