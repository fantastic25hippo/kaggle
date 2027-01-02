package config

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
)

// DefaultMaxPiBackups is the default per-target retention limit for .bak.* files.
const DefaultMaxPiBackups = 10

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
	// empty resolves to defaults.json default_model first, falling back to
	// the first exported model only when default_model is empty.
	ModelID string
	// ContextWindow (0 = unset) overrides contextWindow; must be >= 512.
	ContextWindow int
	// MaxTokens (0 = unset) overrides maxTokens; must be >= 1 and
	// <= effective contextWindow.
	MaxTokens int
	// KVType, when set, must be "f16".
	KVType          string
	IncludeArchived bool
	// DryRun runs the prepare phase and reports exact planned statuses without writing any file.
	DryRun bool
	// PrintOnly returns the exported provider JSON in the result
	// (SyncPiResult.ProviderJSON) without writing any file.
	PrintOnly bool
	// MaxBackups limits retained .bak.* files per target (<= 0 uses DefaultMaxPiBackups).
	MaxBackups int
	// Now supplies the backup timestamp clock (nil = time.Now).
	Now func() time.Time
}

type SyncPiTargetResult struct {
	Path   string
	Status string // "created", "updated", "up-to-date", "would-create", "would-update", or "error"
	Error  string `json:",omitempty"`
}

type SyncPiResult struct {
	ProviderID      string
	OverrideModelID string
	Targets         []SyncPiTargetResult
	Warnings        []string
	// ProviderJSON is set only when SyncPiOptions.PrintOnly is true.
	ProviderJSON []byte
}

// SyncPi loads the v2 bundle, exports the Pi provider, applies optional
// per-model overrides, resolves target models.json files, prepares and
// validates every target before any disk write, and commits updates while
// preserving all other providers/keys.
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
	defaultModel := ""
	if bundle.Defaults.DefaultModel != nil {
		defaultModel = *bundle.Defaults.DefaultModel
	}
	overrideModelID, err := ApplyPiOverrides(provider, defaultModel, opts.ModelID, opts.ContextWindow, opts.MaxTokens)
	if err != nil {
		return nil, err
	}
	providerID := bundle.Defaults.ProviderID
	if opts.PrintOnly {
		b, err := json.Marshal(provider)
		if err != nil {
			return nil, err
		}
		return &SyncPiResult{
			ProviderID:      providerID,
			OverrideModelID: overrideModelID,
			ProviderJSON:    b,
		}, nil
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

	providerAny, err := marshalProviderAny(provider)
	if err != nil {
		return nil, err
	}

	res := &SyncPiResult{
		ProviderID:      providerID,
		OverrideModelID: overrideModelID,
		Warnings:        warnings,
	}

	prepared := make([]*preparedPiTarget, 0, len(targets))
	prepResults := make([]SyncPiTargetResult, 0, len(targets))
	var prepareErrs []error
	for _, target := range targets {
		p, err := preparePiProviderFile(target, providerID, providerAny)
		if err != nil {
			prepareErrs = append(prepareErrs, err)
			prepResults = append(prepResults, SyncPiTargetResult{
				Path:   target,
				Status: "error",
				Error:  err.Error(),
			})
			continue
		}
		prepared = append(prepared, p)
		prepResults = append(prepResults, SyncPiTargetResult{
			Path:   target,
			Status: p.status,
		})
	}
	if len(prepareErrs) > 0 {
		res.Targets = prepResults
		return res, errors.Join(prepareErrs...)
	}
	if opts.DryRun {
		res.Targets = prepResults
		return res, nil
	}

	now := time.Now
	if opts.Now != nil {
		now = opts.Now
	}
	maxBackups := opts.MaxBackups
	if maxBackups <= 0 {
		maxBackups = DefaultMaxPiBackups
	}
	for _, p := range prepared {
		status, commitWarnings, err := commitPiProviderFile(p, now().UTC(), maxBackups)
		if len(commitWarnings) > 0 {
			res.Warnings = append(res.Warnings, commitWarnings...)
		}
		if err != nil {
			res.Targets = append(res.Targets, SyncPiTargetResult{
				Path:   p.path,
				Status: "error",
				Error:  err.Error(),
			})
			return res, err
		}
		res.Targets = append(res.Targets, SyncPiTargetResult{Path: p.path, Status: status})
	}
	return res, nil
}

// ApplyPiOverrides applies --model/--ctx/--max-tokens overrides to an
// exported provider in place and returns the resolved target model ID when
// ctx or maxTokens is non-zero. When modelID is empty, it resolves to
// defaultModel first, falling back to the first exported model only when
// defaultModel is empty.
func ApplyPiOverrides(provider *PiProviderConfig, defaultModel, modelID string, ctx, maxTokens int) (string, error) {
	if provider == nil || len(provider.Models) == 0 {
		return "", fmt.Errorf("exported provider has no models")
	}
	targetID := strings.TrimSpace(modelID)
	usedDefault := false
	if targetID == "" {
		if dm := strings.TrimSpace(defaultModel); dm != "" {
			targetID = dm
			usedDefault = true
		} else {
			targetID = provider.Models[0].ID
		}
	}
	idx := -1
	for i := range provider.Models {
		if provider.Models[i].ID == targetID {
			idx = i
			break
		}
	}
	if idx < 0 {
		if usedDefault {
			return "", fmt.Errorf("default model %q is not in exported models (it may be archived or missing; pass --include-archived or --model)", targetID)
		}
		return "", fmt.Errorf("unknown model id: %s", targetID)
	}
	m := &provider.Models[idx]
	if ctx != 0 {
		if ctx < 512 {
			return "", fmt.Errorf("--ctx must be an integer >= 512 (got: %d)", ctx)
		}
		m.ContextWindow = ctx
		if maxTokens == 0 && m.MaxTokens > ctx {
			m.MaxTokens = ctx
		}
	}
	if maxTokens != 0 {
		if maxTokens < 1 || maxTokens > m.ContextWindow {
			return "", fmt.Errorf("--max-tokens (%d) must be an integer between 1 and %d", maxTokens, m.ContextWindow)
		}
		m.MaxTokens = maxTokens
	}
	if ctx != 0 || maxTokens != 0 {
		return targetID, nil
	}
	return "", nil
}

// ResolveSyncPiTargets returns the default Pi models.json plus any T3 Pi
// profile models.json files referenced by PI_CODING_AGENT_DIR entries in
// the T3 settings providerInstances (pi driver or instance id "pi").
// Unreadable (other than os.ErrNotExist) or unparseable T3 settings yield a
// warning and only the default target. T3 settings are only read, never written.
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
	raw, err := os.ReadFile(t3SettingsFile)
	if err != nil {
		if !errors.Is(err, os.ErrNotExist) {
			warnings = append(warnings, fmt.Sprintf("could not read T3 settings %s: %v; skipping Pi profile auto-registration", t3SettingsFile, err))
		}
		return targets, warnings
	}
	var doc any
	if err := json.Unmarshal(raw, &doc); err != nil {
		warnings = append(warnings, fmt.Sprintf("could not parse T3 settings %s; skipping Pi profile auto-registration", t3SettingsFile))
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
	var scan func(env any)
	scan = func(env any) {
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
