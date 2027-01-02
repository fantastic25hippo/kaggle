package config_test

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/config"
)

func TestSyncPiDryRunAndPrintOnly(t *testing.T) {
	cfg := t.TempDir()
	writeSyncPiConfigs(t, cfg)
	target := filepath.Join(t.TempDir(), "models.json")
	res, err := config.SyncPi(config.SyncPiOptions{ConfigsDir: cfg, ModelsFile: target, DryRun: true})
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Targets) != 1 || res.Targets[0].Status != "would-create" {
		t.Fatalf("dry-run missing=%+v want would-create", res.Targets)
	}
	if _, err := os.Stat(target); !os.IsNotExist(err) {
		t.Fatal("dry-run must not write")
	}

	// Existing file with different content -> would-update (without modifying disk).
	initial := []byte("{\"providers\": {}}\n")
	if err := os.WriteFile(target, initial, 0o600); err != nil {
		t.Fatal(err)
	}
	res, err = config.SyncPi(config.SyncPiOptions{ConfigsDir: cfg, ModelsFile: target, DryRun: true})
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Targets) != 1 || res.Targets[0].Status != "would-update" {
		t.Fatalf("dry-run modified=%+v want would-update", res.Targets)
	}
	if got, _ := os.ReadFile(target); !bytes.Equal(got, initial) {
		t.Fatal("dry-run modified existing file")
	}

	// Sync for real, then dry-run -> up-to-date.
	if _, err := config.SyncPi(config.SyncPiOptions{ConfigsDir: cfg, ModelsFile: target, Now: fixedNow}); err != nil {
		t.Fatal(err)
	}
	res, err = config.SyncPi(config.SyncPiOptions{ConfigsDir: cfg, ModelsFile: target, DryRun: true})
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Targets) != 1 || res.Targets[0].Status != "up-to-date" {
		t.Fatalf("dry-run identical=%+v want up-to-date", res.Targets)
	}

	// Invalid JSON and symlink fail during dry-run with path in error and zero writes.
	badJSON := filepath.Join(t.TempDir(), "bad.json")
	if err := os.WriteFile(badJSON, []byte("{bad"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := config.SyncPi(config.SyncPiOptions{ConfigsDir: cfg, ModelsFile: badJSON, DryRun: true}); err == nil || !strings.Contains(err.Error(), badJSON) {
		t.Fatalf("dry-run invalid JSON err=%v want path %s", err, badJSON)
	}
	linkTarget := filepath.Join(t.TempDir(), "link.json")
	if err := os.Symlink(target, linkTarget); err != nil {
		t.Fatal(err)
	}
	if _, err := config.SyncPi(config.SyncPiOptions{ConfigsDir: cfg, ModelsFile: linkTarget, DryRun: true}); err == nil || !strings.Contains(err.Error(), "symlink") {
		t.Fatalf("dry-run symlink err=%v", err)
	}

	printTarget := filepath.Join(t.TempDir(), "print-only.json")
	res, err = config.SyncPi(config.SyncPiOptions{ConfigsDir: cfg, ModelsFile: printTarget, PrintOnly: true, ContextWindow: 8192})
	if err != nil {
		t.Fatal(err)
	}
	if res.OverrideModelID != "model-a" {
		t.Fatalf("print-only OverrideModelID=%q want model-a", res.OverrideModelID)
	}
	var provider map[string]any
	if err := json.Unmarshal(res.ProviderJSON, &provider); err != nil {
		t.Fatal(err)
	}
	if provider["baseUrl"] != "http://127.0.0.1:18080/v1" {
		t.Fatalf("provider=%#v", provider)
	}
	if _, err := os.Stat(printTarget); !os.IsNotExist(err) {
		t.Fatal("print-only must not write")
	}
}

func TestSyncPiDefaultModelTargeting(t *testing.T) {
	cfg := t.TempDir()
	writeSyncPiConfigs(t, cfg)
	// Point default_model to second-model while model-a sorts alphabetically first.
	writeJSON(t, filepath.Join(cfg, "defaults.json"), map[string]any{
		"schema_version": 2, "default_hardware": "hw-a", "default_engine": "eng-a",
		"default_model": "second-model", "default_suite": "suite-a",
		"proxy_listen": "127.0.0.1:18080", "provider_id": "kaggle",
	})
	target := filepath.Join(t.TempDir(), "models.json")
	res, err := config.SyncPi(config.SyncPiOptions{
		ConfigsDir:    cfg,
		ModelsFile:    target,
		ContextWindow: 16384,
		Now:           fixedNow,
	})
	if err != nil {
		t.Fatal(err)
	}
	if res.OverrideModelID != "second-model" {
		t.Fatalf("OverrideModelID=%q want second-model", res.OverrideModelID)
	}
	p, _ := readSyncProvider(t, target)
	if m := syncModel(t, p, "second-model"); m["contextWindow"] != float64(16384) {
		t.Fatalf("default_model not overridden: %#v", m)
	}
	if m := syncModel(t, p, "model-a"); m["contextWindow"] != float64(65536) {
		t.Fatalf("alphabetically first model unexpectedly modified: %#v", m)
	}

	// When default_model is null/empty, fall back to first exported model (model-a).
	writeJSON(t, filepath.Join(cfg, "defaults.json"), map[string]any{
		"schema_version": 2, "default_hardware": "hw-a", "default_engine": "eng-a",
		"default_model": nil, "default_suite": "suite-a",
		"proxy_listen": "127.0.0.1:18080", "provider_id": "kaggle",
	})
	target2 := filepath.Join(t.TempDir(), "models.json")
	res2, err := config.SyncPi(config.SyncPiOptions{
		ConfigsDir:    cfg,
		ModelsFile:    target2,
		ContextWindow: 16384,
		Now:           fixedNow,
	})
	if err != nil {
		t.Fatal(err)
	}
	if res2.OverrideModelID != "model-a" {
		t.Fatalf("fallback OverrideModelID=%q want model-a", res2.OverrideModelID)
	}
	p2, _ := readSyncProvider(t, target2)
	if m := syncModel(t, p2, "model-a"); m["contextWindow"] != float64(16384) {
		t.Fatalf("fallback first model not overridden: %#v", m)
	}

	// Missing/archived default_model fails clearly unless --model or --include-archived is supplied.
	prov := &config.PiProviderConfig{
		Models: []config.PiModel{{ID: "model-a", ContextWindow: 65536, MaxTokens: 16384}},
	}
	if _, err := config.ApplyPiOverrides(prov, "archived-default", "", 8192, 0); err == nil ||
		!strings.Contains(err.Error(), "archived-default") ||
		!strings.Contains(err.Error(), "--include-archived") ||
		!strings.Contains(err.Error(), "--model") {
		t.Fatalf("expected clear archived/missing default_model error, got: %v", err)
	}
	if gotID, err := config.ApplyPiOverrides(prov, "archived-default", "model-a", 8192, 0); err != nil || gotID != "model-a" {
		t.Fatalf("explicit --model override failed: gotID=%q err=%v", gotID, err)
	}
}

func TestSyncPiMultiProfilePrepareAbortsBeforeAnyWrite(t *testing.T) {
	cfg := t.TempDir()
	writeSyncPiConfigs(t, cfg)
	tmp := t.TempDir()
	homeDir := filepath.Join(tmp, "home")
	primary := filepath.Join(homeDir, ".pi", "agent", "models.json")
	goodProfileDir := filepath.Join(tmp, "good-profile")
	badJSONDir := filepath.Join(tmp, "bad-json-profile")
	symlinkDir := filepath.Join(tmp, "symlink-profile")

	if err := os.MkdirAll(filepath.Dir(primary), 0o755); err != nil {
		t.Fatal(err)
	}
	initialPrimary := []byte("{\"providers\": {\"keep\": {\"baseUrl\": \"https://keep.invalid/v1\", \"apiKey\": \"k\", \"api\": \"openai-completions\", \"models\": []}}}\n")
	if err := os.WriteFile(primary, initialPrimary, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(badJSONDir, 0o755); err != nil {
		t.Fatal(err)
	}
	badJSONFile := filepath.Join(badJSONDir, "models.json")
	if err := os.WriteFile(badJSONFile, []byte("{broken"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(symlinkDir, 0o755); err != nil {
		t.Fatal(err)
	}
	symlinkFile := filepath.Join(symlinkDir, "models.json")
	if err := os.Symlink(primary, symlinkFile); err != nil {
		t.Fatal(err)
	}

	t3Settings := filepath.Join(tmp, "t3.json")
	t3JSON := `{"providerInstances":{
		"p1":{"driver":"pi","env":{"PI_CODING_AGENT_DIR":"` + goodProfileDir + `"}},
		"p2":{"driver":"pi","env":{"PI_CODING_AGENT_DIR":"` + badJSONDir + `"}},
		"p3":{"driver":"pi","env":{"PI_CODING_AGENT_DIR":"` + symlinkDir + `"}}
	}}`
	if err := os.WriteFile(t3Settings, []byte(t3JSON), 0o600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PI_MODELS_FILE", "")
	t.Setenv("PI_CODING_AGENT_DIR", "")
	t.Setenv("T3_SETTINGS_FILE", t3Settings)

	res, err := config.SyncPi(config.SyncPiOptions{ConfigsDir: cfg, HomeDir: homeDir, Now: fixedNow})
	if err == nil {
		t.Fatal("expected prepare-phase error")
	}
	if !strings.Contains(err.Error(), badJSONFile) || !strings.Contains(err.Error(), symlinkFile) {
		t.Fatalf("expected both failing target paths in error, got: %v", err)
	}
	if res == nil || len(res.Targets) != 4 {
		t.Fatalf("expected all 4 targets reported in result, got: %+v", res)
	}
	// Primary must be untouched and have zero backups.
	if got, _ := os.ReadFile(primary); !bytes.Equal(got, initialPrimary) {
		t.Fatal("primary profile was mutated despite later profile error")
	}
	if baks, _ := filepath.Glob(primary + ".bak.*"); len(baks) != 0 {
		t.Fatalf("unexpected backup on primary: %v", baks)
	}
	// Good profile must not have been created.
	if _, statErr := os.Stat(filepath.Join(goodProfileDir, "models.json")); !os.IsNotExist(statErr) {
		t.Fatal("good profile was created despite later profile error")
	}
}

func TestSyncPiCommitPhaseReportsAlreadyCommittedTargets(t *testing.T) {
	cfg := t.TempDir()
	writeSyncPiConfigs(t, cfg)
	tmp := t.TempDir()
	homeDir := filepath.Join(tmp, "home")
	primary := filepath.Join(homeDir, ".pi", "agent", "models.json")
	prof2Dir := filepath.Join(tmp, "prof2")
	prof2Models := filepath.Join(prof2Dir, "models.json")
	if err := os.MkdirAll(prof2Dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(prof2Models, []byte("{\"providers\": {}}\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	// Place a symlink at prof2's backup path to trigger a commit-phase error after primary commits.
	victim := filepath.Join(tmp, "victim.txt")
	if err := os.WriteFile(victim, []byte("SAFE\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	bakLink := prof2Models + ".bak." + fixedNow().UTC().Format("20060102T150405Z")
	if err := os.Symlink(victim, bakLink); err != nil {
		t.Fatal(err)
	}
	t3Settings := filepath.Join(tmp, "t3.json")
	if err := os.WriteFile(t3Settings, []byte(`{"providerInstances":{"pi":{"driver":"pi","env":{"PI_CODING_AGENT_DIR":"`+prof2Dir+`"}}}}`), 0o600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PI_MODELS_FILE", "")
	t.Setenv("PI_CODING_AGENT_DIR", "")
	t.Setenv("T3_SETTINGS_FILE", t3Settings)

	res, err := config.SyncPi(config.SyncPiOptions{ConfigsDir: cfg, HomeDir: homeDir, Now: fixedNow})
	if err == nil {
		t.Fatal("expected commit-phase error")
	}
	if res == nil || len(res.Targets) != 2 {
		t.Fatalf("expected 2 targets in result, got %+v", res)
	}
	if res.Targets[0].Path != primary || res.Targets[0].Status != "created" {
		t.Fatalf("expected first target reported as created, got %+v", res.Targets[0])
	}
	if res.Targets[1].Path != prof2Models || res.Targets[1].Status != "error" {
		t.Fatalf("expected second target reported as error, got %+v", res.Targets[1])
	}
}

func TestResolveSyncPiTargetsUnreadableT3Warning(t *testing.T) {
	tmp := t.TempDir()
	homeDir := filepath.Join(tmp, "home")
	t.Setenv("PI_CODING_AGENT_DIR", "")
	// Passing a directory as t3SettingsFile fails os.ReadFile with EISDIR (non-ENOENT on all platforms).
	unreadable := filepath.Join(tmp, "t3-dir-not-file")
	if err := os.MkdirAll(unreadable, 0o755); err != nil {
		t.Fatal(err)
	}
	targets, warnings := config.ResolveSyncPiTargets(homeDir, unreadable)
	wantPrimary := filepath.Join(homeDir, ".pi", "agent", "models.json")
	if len(targets) != 1 || targets[0] != wantPrimary {
		t.Fatalf("targets=%v want [%s]", targets, wantPrimary)
	}
	if len(warnings) != 1 || !strings.Contains(warnings[0], unreadable) {
		t.Fatalf("expected warning mentioning %s, got %v", unreadable, warnings)
	}
}

func TestSyncPiSameSecondBackupsAndPruning(t *testing.T) {
	cfg := t.TempDir()
	writeSyncPiConfigs(t, cfg)
	target := filepath.Join(t.TempDir(), "models.json")
	if err := os.WriteFile(target, []byte("{\"providers\": {}}\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	ctxValues := []int{8192, 16384, 24576, 32768, 40960}
	for _, ctxVal := range ctxValues {
		res, err := config.SyncPi(config.SyncPiOptions{
			ConfigsDir:    cfg,
			ModelsFile:    target,
			ContextWindow: ctxVal,
			MaxBackups:    3,
			Now:           fixedNow,
		})
		if err != nil {
			t.Fatalf("ctx=%d failed: %v", ctxVal, err)
		}
		if len(res.Targets) != 1 || res.Targets[0].Status != "updated" {
			t.Fatalf("ctx=%d targets=%+v", ctxVal, res.Targets)
		}
	}
	baks, err := filepath.Glob(target + ".bak.*")
	if err != nil {
		t.Fatal(err)
	}
	if len(baks) != 3 {
		t.Fatalf("expected 3 retained backups after pruning, got %d: %v", len(baks), baks)
	}
	// Verify the newest backups (.2, .3, .4) were retained and oldest (base, .1) pruned.
	base := target + ".bak." + fixedNow().UTC().Format("20060102T150405Z")
	want := []string{base + ".2", base + ".3", base + ".4"}
	if !reflect.DeepEqual(baks, want) {
		t.Fatalf("retained backups=%v want %v", baks, want)
	}
}
