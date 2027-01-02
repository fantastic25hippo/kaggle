package config

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"sort"
	"strings"
	"syscall"
	"time"
)

// SyncPiOptions controls merging the exported Pi provider into models.json
// files. Empty fields fall back to the environment, mirroring the retired
// scripts/install-pi-provider.sh golden behavior (minus the legacy
// kaggle/models.json manifest fallback, which is intentionally dropped).
type SyncPiOptions struct {
	// ConfigsDir defaults to $KGRUN_CONFIGS_DIR or "configs".
	ConfigsDir string
	// ModelsFile, when set (flag) or via $PI_MODELS_FILE, is the only target
	// and disables T3 profile auto-registration.
	ModelsFile string
	// HomeDir defaults to $HOME (or os.UserHomeDir).
	HomeDir string
	// T3SettingsFile defaults to $T3_SETTINGS_FILE or
	// $HOME/.t3/userdata/settings.json.
	T3SettingsFile string
	// ModelID selects the model for ContextWindow/MaxTokens overrides;
	// empty selects the first exported model.
	ModelID string
	// ContextWindow (0 = unset) overrides contextWindow; must be >= 512.
	ContextWindow int
	// MaxTokens (0 = unset) overrides maxTokens; must be >= 1 and
	// <= effective contextWindow.
	MaxTokens int
	// KVType, when set, must be "f16".
	KVType          string
	IncludeArchived bool
	// DryRun validates and resolves targets without writing any file.
	DryRun bool
	// PrintOnly returns the exported provider JSON in the result
	// (SyncPiResult.ProviderJSON) without writing any file.
	PrintOnly bool
	// Now supplies the backup timestamp clock (nil = time.Now).
	Now func() time.Time
}

type SyncPiTargetResult struct {
	Path   string
	Status string // "created", "updated", or "up-to-date"
}

type SyncPiResult struct {
	ProviderID string
	Targets    []SyncPiTargetResult
	Warnings   []string
	// ProviderJSON is set only when SyncPiOptions.PrintOnly is true.
	ProviderJSON []byte
}

// SyncPi loads the v2 bundle, exports the Pi provider, applies optional
// per-model overrides, resolves target models.json files, and merges the
// provider into each (preserving all other providers/keys). Validation
// happens before any file is touched, so rejections never modify targets
// or create backups.
func SyncPi(opts SyncPiOptions) (*SyncPiResult, error) {
	if opts.KVType != "" && opts.KVType != "f16" {
		return nil, fmt.Errorf("--kv-type must be f16 on T4 sm_75 (got: %s)", opts.KVType)
	}
	if opts.ContextWindow != 0 && opts.ContextWindow < 512 {
		return nil, fmt.Errorf("--ctx must be an integer >= 512 (got: %d)", opts.ContextWindow)
	}
	if opts.MaxTokens != 0 && opts.MaxTokens < 1 {
		return nil, fmt.Errorf("--max-tokens must be an integer >= 1 (got: %d)", opts.MaxTokens)
	}
	configsDir := ResolveConfigsDir(opts.ConfigsDir)
	bundle, err := Load(configsDir, LoadOptions{IncludeArchived: opts.IncludeArchived})
	if err != nil {
		return nil, err
	}
	provider, err := ExportPiProvider(bundle, PiExportOptions{IncludeArchived: opts.IncludeArchived})
	if err != nil {
		return nil, err
	}
	if err := ApplyPiOverrides(provider, opts.ModelID, opts.ContextWindow, opts.MaxTokens); err != nil {
		return nil, err
	}
	providerID := bundle.Defaults.ProviderID
	if opts.PrintOnly {
		b, err := json.Marshal(provider) //nolint:gosec // apiKey field holds non-secret local placeholder string for pi provider config
		if err != nil {
			return nil, err
		}
		return &SyncPiResult{ProviderID: providerID, ProviderJSON: b}, nil
	}

	explicit := opts.ModelsFile
	if explicit == "" {
		explicit = os.Getenv("PI_MODELS_FILE")
	}
	homeDir := opts.HomeDir
	if homeDir == "" {
		homeDir = os.Getenv("HOME")
	}
	if homeDir == "" {
		homeDir, _ = os.UserHomeDir()
	}
	t3Settings := opts.T3SettingsFile
	if t3Settings == "" {
		t3Settings = os.Getenv("T3_SETTINGS_FILE")
	}
	if t3Settings == "" && homeDir != "" {
		t3Settings = filepath.Join(homeDir, ".t3", "userdata", "settings.json")
	}

	var targets []string
	var warnings []string
	if explicit != "" {
		targets = []string{explicit}
	} else {
		targets, warnings = ResolveSyncPiTargets(homeDir, t3Settings)
	}
	if len(targets) == 0 {
		return nil, fmt.Errorf("no Pi models.json targets resolved")
	}

	now := time.Now
	if opts.Now != nil {
		now = opts.Now
	}
	res := &SyncPiResult{ProviderID: providerID, Warnings: warnings}
	if opts.DryRun {
		for _, target := range targets {
			res.Targets = append(res.Targets, SyncPiTargetResult{Path: target, Status: "dry-run"})
		}
		return res, nil
	}
	for _, target := range targets {
		status, err := MergePiProviderFile(target, providerID, provider, now().UTC())
		if err != nil {
			return res, err
		}
		res.Targets = append(res.Targets, SyncPiTargetResult{Path: target, Status: status})
	}
	return res, nil
}

// ApplyPiOverrides applies --model/--ctx/--max-tokens overrides to an
// exported provider in place, mirroring the configs path of the retired
// shell script: target is modelID or the first model; a ctx override
// clamps maxTokens unless maxTokens is explicitly set.
func ApplyPiOverrides(provider *PiProviderConfig, modelID string, ctx, maxTokens int) error {
	if provider == nil || len(provider.Models) == 0 {
		return fmt.Errorf("exported provider has no models")
	}
	targetID := modelID
	if targetID == "" {
		targetID = provider.Models[0].ID
	}
	idx := -1
	for i := range provider.Models {
		if provider.Models[i].ID == targetID {
			idx = i
			break
		}
	}
	if idx < 0 {
		return fmt.Errorf("unknown model id: %s", targetID)
	}
	m := &provider.Models[idx]
	if ctx != 0 {
		if ctx < 512 {
			return fmt.Errorf("--ctx must be an integer >= 512 (got: %d)", ctx)
		}
		m.ContextWindow = ctx
		if maxTokens == 0 && m.MaxTokens > ctx {
			m.MaxTokens = ctx
		}
	}
	if maxTokens != 0 {
		if maxTokens < 1 || maxTokens > m.ContextWindow {
			return fmt.Errorf("--max-tokens (%d) must be an integer between 1 and %d", maxTokens, m.ContextWindow)
		}
		m.MaxTokens = maxTokens
	}
	return nil
}

// ResolveSyncPiTargets returns the default Pi models.json plus any T3 Pi
// profile models.json files referenced by PI_CODING_AGENT_DIR entries in
// the T3 settings providerInstances (pi driver or instance id "pi").
// Unparseable T3 settings yield a warning and only the default target,
// matching the shell script. T3 settings are only read, never written.
func ResolveSyncPiTargets(homeDir, t3SettingsFile string) ([]string, []string) {
	primaryDir := strings.TrimSpace(os.Getenv("PI_CODING_AGENT_DIR"))
	if primaryDir == "" {
		primaryDir = filepath.Join(homeDir, ".pi", "agent")
	}
	primary := filepath.Join(primaryDir, "models.json")
	targets := []string{primary}
	var warnings []string
	if t3SettingsFile == "" {
		return targets, warnings
	}
	raw, err := os.ReadFile(t3SettingsFile) //nolint:gosec // reads user-configured local T3 settings JSON
	if err != nil {
		return targets, warnings
	}
	var doc any
	if err := json.Unmarshal(raw, &doc); err != nil {
		warnings = append(warnings, "could not parse T3 settings; skipping Pi profile auto-registration")
		return targets, warnings
	}
	seen := map[string]bool{filepath.Clean(primary): true}
	for _, dir := range t3PiAgentDirs(doc) {
		target := filepath.Join(dir, "models.json")
		cleanTarget := filepath.Clean(target)
		if !seen[cleanTarget] {
			seen[cleanTarget] = true
			targets = append(targets, target)
		}
	}
	return targets, warnings
}

func t3PiAgentDirs(doc any) []string {
	root, _ := doc.(map[string]any)
	instances, _ := root["providerInstances"].(map[string]any)
	var dirs []string
	seen := map[string]bool{}
	add := func(v any) {
		s, ok := v.(string)
		if !ok {
			return
		}
		s = strings.TrimSpace(s)
		if s != "" && !seen[s] {
			seen[s] = true
			dirs = append(dirs, s)
		}
	}
	scan := func(env any) {
		switch e := env.(type) {
		case []any:
			for _, item := range e {
				switch it := item.(type) {
				case string:
					if strings.HasPrefix(it, "PI_CODING_AGENT_DIR=") {
						add(strings.TrimPrefix(it, "PI_CODING_AGENT_DIR="))
					}
				case map[string]any:
					if it["name"] == "PI_CODING_AGENT_DIR" {
						add(it["value"])
					}
				}
			}
		case map[string]any:
			add(e["PI_CODING_AGENT_DIR"])
		}
	}
	ids := make([]string, 0, len(instances))
	for id := range instances {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	for _, id := range ids {
		inst, _ := instances[id].(map[string]any)
		if inst == nil {
			continue
		}
		if id != "pi" && inst["driver"] != "pi" {
			continue
		}
		scan(inst["environment"])
		scan(inst["env"])
	}
	return dirs
}

// MergePiProviderFile merges provider under providers[providerID] in the
// models.json at path, preserving every other key/provider. It returns
// "created", "updated", or "up-to-date" (deep-equal provider already
// present: no write, no backup). Updates write a .bak.<UTC> backup and
// preserve the existing file mode; fresh files are created with 0600.
func MergePiProviderFile(path, providerID string, provider *PiProviderConfig, now time.Time) (string, error) {
	providerJSON, err := json.Marshal(provider) //nolint:gosec // apiKey field holds non-secret local placeholder string for pi provider config
	if err != nil {
		return "", err
	}
	var providerAny any
	if err := json.Unmarshal(providerJSON, &providerAny); err != nil {
		return "", fmt.Errorf("failed to read generated provider schema: %w", err)
	}

	info, statErr := os.Lstat(path) //nolint:gosec // checks symlink/type of user-configured pi models.json path
	exists := statErr == nil
	if statErr != nil && !os.IsNotExist(statErr) {
		return "", statErr
	}
	var raw []byte
	var doc map[string]any
	perm := os.FileMode(0o600)
	if exists {
		if info.Mode()&os.ModeSymlink != 0 {
			return "", fmt.Errorf("refusing symlink target: %s", path)
		}
		if !info.Mode().IsRegular() {
			return "", fmt.Errorf("target path is not a regular file: %s", path)
		}
		f, err := os.OpenFile(path, os.O_RDONLY|syscall.O_NOFOLLOW, 0) //nolint:gosec // opens verified regular models.json with O_NOFOLLOW
		if err != nil {
			return "", fmt.Errorf("failed to open models.json: %w", err)
		}
		fInfo, statErr := f.Stat()
		if statErr != nil {
			_ = f.Close()
			return "", fmt.Errorf("failed to stat models.json: %w", statErr)
		}
		if !fInfo.Mode().IsRegular() {
			_ = f.Close()
			return "", fmt.Errorf("target path is not a regular file: %s", path)
		}
		perm = fInfo.Mode().Perm()
		raw, err = io.ReadAll(f)
		closeErr := f.Close()
		if err != nil {
			return "", fmt.Errorf("failed to read models.json: %w", err)
		}
		if closeErr != nil {
			return "", fmt.Errorf("failed to close models.json: %w", closeErr)
		}
		var rootAny any
		if err := json.Unmarshal(raw, &rootAny); err != nil {
			return "", fmt.Errorf("existing models.json is not valid JSON: %w", err)
		}
		doc, _ = rootAny.(map[string]any)
		if doc == nil {
			return "", fmt.Errorf("existing models.json root must be a JSON object")
		}
		if rawProviders, ok := doc["providers"]; ok && rawProviders != nil {
			if _, ok := rawProviders.(map[string]any); !ok {
				return "", fmt.Errorf("existing models.json providers field must be a JSON object")
			}
		}
		if providers, _ := doc["providers"].(map[string]any); providers != nil {
			if cur, ok := providers[providerID]; ok && reflect.DeepEqual(cur, providerAny) {
				return "up-to-date", nil
			}
		}
	} else {
		doc = map[string]any{}
	}

	providers, _ := doc["providers"].(map[string]any)
	if providers == nil {
		providers = map[string]any{}
	}
	providers[providerID] = providerAny
	doc["providers"] = providers

	out, err := json.MarshalIndent(doc, "", "  ")
	if err != nil {
		return "", err
	}
	out = append(out, '\n')

	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o750); err != nil { //nolint:gosec // creates parent directory for user-configured pi models.json
		return "", err
	}
	tmp, err := os.CreateTemp(dir, ".models.json.tmp.*")
	if err != nil {
		return "", err
	}
	tmpName := tmp.Name()
	defer func() { _ = os.Remove(tmpName) }() //nolint:gosec // cleanup of temp file created in dir above
	if err := tmp.Chmod(perm); err != nil {
		_ = tmp.Close()
		return "", err
	}
	if _, err := tmp.Write(out); err != nil {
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
	if err := os.Rename(tmpName, path); err != nil { //nolint:gosec // atomic replace of user-configured pi models.json
		return "", err
	}
	if exists {
		return "updated", nil
	}
	return "created", nil
}

func writeExclusiveNoFollow(path string, data []byte, perm os.FileMode) error {
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL|syscall.O_NOFOLLOW, perm) //nolint:gosec // backup file path derived from validated config path with O_EXCL|O_NOFOLLOW
	if err != nil {
		return fmt.Errorf("failed to create backup %s: %w", path, err)
	}
	if err := f.Chmod(perm); err != nil {
		_ = f.Close()
		_ = os.Remove(path) //nolint:gosec // cleanup of backup file just created above
		return err
	}
	if _, err := f.Write(data); err != nil {
		_ = f.Close()
		_ = os.Remove(path) //nolint:gosec // cleanup of backup file just created above
		return err
	}
	if err := f.Close(); err != nil {
		_ = os.Remove(path) //nolint:gosec // cleanup of backup file just created above
		return err
	}
	return nil
}
