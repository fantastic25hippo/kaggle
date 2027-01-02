package config_test

import (
	"bytes"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"regexp"
	"strings"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/config"
)

func writeSyncPiConfigs(t *testing.T, dir string) {
	t.Helper()
	writeJSON(t, filepath.Join(dir, "defaults.json"), map[string]any{
		"schema_version": 2, "default_hardware": "hw-a", "default_engine": "eng-a",
		"default_model": "model-a", "default_suite": "suite-a",
		"proxy_listen": "127.0.0.1:18080", "provider_id": "kaggle",
	})
	writeJSON(t, filepath.Join(dir, "hardware", "hw-a.json"), map[string]any{
		"schema_version": 2, "id": "hw-a", "arch": "sm_75", "gpu_count": 2,
		"vram_per_gpu_mib": 14911, "vram_safety_headroom_mib": 1024, "tdp_w": 70,
		"idle_vram_tolerance_mib": 256, "host_ram_ceiling_mib": nil,
		"host_ram_headroom_mib": 5120, "defaults": map[string]string{"cuda_visible_devices": "0,1"},
	})
	writeJSON(t, filepath.Join(dir, "engines", "eng-a.json"), map[string]any{
		"schema_version": 2, "id": "eng-a", "kind": "llamacpp", "version": "v1", "commit": "abc1234",
		"artifact_formats": []string{"gguf"}, "allowed_kv_types_by_arch": map[string][]string{"sm_75": {"f16"}},
		"disallowed_dtypes_by_arch": map[string][]string{"sm_75": {"bf16"}},
		"artifacts":                 map[string]any{"kaggle_dataset": "", "kaggle_input_path": "", "kaggle_binary_path": "bin/srv", "hf_url": "", "archive_sha256": "", "binary_sha256": ""},
		"runtime":                   map[string]any{"health_path": "/health", "metrics_path": "/metrics", "openai_base": "/v1", "stderr_sink": "file", "defaults": map[string]any{"kv_type": "f16", "parallel_slots": 1}, "default_args": []string{"--host", "127.0.0.1"}, "default_env": map[string]string{}, "flag_map": map[string][]string{"kv_type": {"-ctk", "-ctv"}}},
		"p2p_overrides":             map[string]any{"true": map[string]any{}, "false": map[string]any{}},
		"metric_map":                map[string]string{}, "capabilities": map[string]bool{"tensor_split": true, "spec_decode": false, "parallel_slots": true},
	})
	writeJSON(t, filepath.Join(dir, "suites", "suite-a.json"), map[string]any{
		"schema_version": 2, "id": "suite-a", "fixture_id": "fix-1", "fixture_sha256": nil,
		"tool_call_max_tokens": 512, "min_tool_parity": "10/10", "min_soak_turns": 20, "experimental_vram_bar_mib": 13887,
	})
	mk := func(id, name string, ctx, maxTok int) map[string]any {
		return map[string]any{
			"schema_version": 2, "id": id, "display_name": name, "served_model_id": id, "status": "active",
			"compatible_engines": []string{"eng-a"},
			"artifact":           map[string]any{"format": "gguf", "url": "https://example.invalid/" + id + ".gguf", "files": []map[string]any{{"path": id + ".gguf", "sha256": testSHA, "size_bytes": 1024, "magic_hex": "47475546"}}, "kaggle_dataset": "", "kaggle_input_path": id + ".gguf", "verify_mode": "fast_size_magic"},
			"memory_budget":      map[string]any{"weights_bytes": 1024, "max_n_ctx": ctx, "recommended_n_ctx": ctx, "default_max_tokens": maxTok, "max_vram_per_gpu_mib": 13887},
			"capabilities":       map[string]any{"reasoning": true, "tool_calling": true, "input": []string{"text"}},
			"engine_overrides":   map[string]any{},
		}
	}
	writeJSON(t, filepath.Join(dir, "models", "model-a.json"), mk("model-a", "Model A", 65536, 16384))
	writeJSON(t, filepath.Join(dir, "models", "second-model.json"), mk("second-model", "Second Model", 32768, 8192))
}

func fixedNow() time.Time { return time.Date(2026, 12, 30, 1, 2, 3, 0, time.UTC) }

func readSyncProvider(t *testing.T, path string) (any, map[string]any) {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var doc map[string]any
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatal(err)
	}
	return doc["providers"].(map[string]any)["kaggle"], doc
}

func syncModel(t *testing.T, provider any, id string) map[string]any {
	t.Helper()
	for _, m := range provider.(map[string]any)["models"].([]any) {
		mm := m.(map[string]any)
		if mm["id"] == id {
			return mm
		}
	}
	t.Fatalf("model %s not found in %#v", id, provider)
	return nil
}

func TestSyncPiFreshAndIdempotent(t *testing.T) {
	cfg := t.TempDir()
	writeSyncPiConfigs(t, cfg)
	target := filepath.Join(t.TempDir(), "nested", "agent", "models.json")
	opts := config.SyncPiOptions{ConfigsDir: cfg, ModelsFile: target, Now: fixedNow}
	res, err := config.SyncPi(opts)
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Targets) != 1 || res.Targets[0].Status != "created" {
		t.Fatalf("targets=%+v", res.Targets)
	}
	info, _ := os.Stat(target)
	if info.Mode().Perm() != 0o600 {
		t.Fatalf("fresh perm=%o want 0600", info.Mode().Perm())
	}
	if baks, _ := filepath.Glob(target + ".bak.*"); len(baks) != 0 {
		t.Fatalf("fresh created backups %v", baks)
	}
	if _, err := os.Stat(filepath.Join(filepath.Dir(target), "settings.json")); !errors.Is(err, os.ErrNotExist) {
		t.Fatal("settings.json must not be created")
	}
	provider, doc := readSyncProvider(t, target)
	if _, has := doc["defaultModel"]; has {
		t.Fatal("must not add defaultModel")
	}
	m := syncModel(t, provider, "model-a")
	if m["contextWindow"] != float64(65536) || m["maxTokens"] != float64(16384) {
		t.Fatalf("model-a=%#v", m)
	}
	after1, _ := os.ReadFile(target)
	res, err = config.SyncPi(opts)
	if err != nil {
		t.Fatal(err)
	}
	if res.Targets[0].Status != "up-to-date" {
		t.Fatalf("second=%+v", res.Targets)
	}
	after2, _ := os.ReadFile(target)
	if !bytes.Equal(after1, after2) {
		t.Fatal("idempotent run modified file")
	}
	if baks, _ := filepath.Glob(target + ".bak.*"); len(baks) != 0 {
		t.Fatalf("idempotent run created backups %v", baks)
	}
}

func TestSyncPiMergePreserveBackupAndMode(t *testing.T) {
	cfg := t.TempDir()
	writeSyncPiConfigs(t, cfg)
	target := filepath.Join(t.TempDir(), "models.json")
	initial := []byte("{\n  \"extraTopLevel\": {\"keep\": true},\n  \"providers\": {\"other\": {\"baseUrl\": \"https://other.invalid/v1\", \"apiKey\": \"placeholder-keep-secret\", \"api\": \"openai-completions\", \"models\": []}}\n}\n")
	if err := os.WriteFile(target, initial, 0o640); err != nil {
		t.Fatal(err)
	}
	opts := config.SyncPiOptions{ConfigsDir: cfg, ModelsFile: target, Now: fixedNow}
	res, err := config.SyncPi(opts)
	if err != nil {
		t.Fatal(err)
	}
	if res.Targets[0].Status != "updated" {
		t.Fatalf("status=%+v", res.Targets)
	}
	provider, doc := readSyncProvider(t, target)
	_ = provider
	if !reflect.DeepEqual(doc["extraTopLevel"], map[string]any{"keep": true}) {
		t.Fatalf("extraTopLevel lost: %#v", doc)
	}
	other := doc["providers"].(map[string]any)["other"].(map[string]any)
	if other["apiKey"] != "placeholder-keep-secret" {
		t.Fatalf("other provider lost: %#v", other)
	}
	info, _ := os.Stat(target)
	if info.Mode().Perm() != 0o640 {
		t.Fatalf("merged perm=%o want 0640", info.Mode().Perm())
	}
	baks, _ := filepath.Glob(target + ".bak.*")
	if len(baks) != 1 || !regexp.MustCompile(`\.bak\.\d{8}T\d{6}Z$`).MatchString(baks[0]) {
		t.Fatalf("baks=%v", baks)
	}
	bak, _ := os.ReadFile(baks[0])
	if !bytes.Equal(bak, initial) {
		t.Fatal("backup content mismatch")
	}
}

func TestSyncPiOverridesAndRejections(t *testing.T) {
	cfg := t.TempDir()
	writeSyncPiConfigs(t, cfg)

	// ctx-only override targets first exported model (model-a) and clamps maxTokens.
	target := filepath.Join(t.TempDir(), "models.json")
	res, err := config.SyncPi(config.SyncPiOptions{ConfigsDir: cfg, ModelsFile: target, ContextWindow: 8192, KVType: "f16", Now: fixedNow})
	if err != nil {
		t.Fatal(err)
	}
	_ = res
	p, _ := readSyncProvider(t, target)
	m := syncModel(t, p, "model-a")
	if m["contextWindow"] != float64(8192) || m["maxTokens"] != float64(8192) {
		t.Fatalf("clamp failed: %#v", m)
	}
	if s := syncModel(t, p, "second-model"); s["contextWindow"] != float64(32768) {
		t.Fatalf("non-target model changed: %#v", s)
	}

	// Explicit model + ctx + max-tokens.
	target2 := filepath.Join(t.TempDir(), "models.json")
	if _, err := config.SyncPi(config.SyncPiOptions{ConfigsDir: cfg, ModelsFile: target2, ModelID: "second-model", ContextWindow: 65536, MaxTokens: 12288}); err != nil {
		t.Fatal(err)
	}
	p2, _ := readSyncProvider(t, target2)
	s := syncModel(t, p2, "second-model")
	if s["contextWindow"] != float64(65536) || s["maxTokens"] != float64(12288) {
		t.Fatalf("explicit override failed: %#v", s)
	}

	// Rejections must not modify an existing target or create backups.
	reject := filepath.Join(t.TempDir(), "models.json")
	initial := []byte("{\"providers\":{\"keep\":{\"baseUrl\":\"https://keep.invalid/v1\",\"apiKey\":\"placeholder-reject-keep\",\"api\":\"openai-completions\",\"models\":[]}}}\n")
	if err := os.WriteFile(reject, initial, 0o600); err != nil {
		t.Fatal(err)
	}
	cases := []config.SyncPiOptions{
		{KVType: "q8_0"},
		{ModelID: "does-not-exist", ContextWindow: 8192},
		{ContextWindow: 511},
		{MaxTokens: -1},
		{ContextWindow: 8192, MaxTokens: 9000},
	}
	for i, tc := range cases {
		tc.ConfigsDir, tc.ModelsFile, tc.Now = cfg, reject, fixedNow
		if _, err := config.SyncPi(tc); err == nil {
			t.Fatalf("case %d (%+v) unexpectedly succeeded", i, tc)
		}
		got, _ := os.ReadFile(reject)
		if !bytes.Equal(got, initial) {
			t.Fatalf("case %d modified target", i)
		}
		if baks, _ := filepath.Glob(reject + ".bak.*"); len(baks) != 0 {
			t.Fatalf("case %d created backups %v", i, baks)
		}
	}
}

func TestSyncPiMalformedTargets(t *testing.T) {
	cfg := t.TempDir()
	writeSyncPiConfigs(t, cfg)
	cases := map[string]string{
		"invalid_json":      "{ not valid json\n",
		"root_array":        "[1,2]\n",
		"providers_array":   "{\"providers\": []}\n",
		"providers_null_ok": "{\"providers\": null}\n", // valid: replaced below
	}
	for name, content := range cases {
		target := filepath.Join(t.TempDir(), "models.json")
		if err := os.WriteFile(target, []byte(content), 0o600); err != nil {
			t.Fatal(err)
		}
		_, err := config.SyncPi(config.SyncPiOptions{ConfigsDir: cfg, ModelsFile: target})
		if name == "providers_null_ok" {
			if err != nil {
				t.Fatalf("%s: %v", name, err)
			}
			continue
		}
		if err == nil {
			t.Fatalf("%s unexpectedly succeeded", name)
		}
		got, _ := os.ReadFile(target)
		if string(got) != content {
			t.Fatalf("%s modified target on error", name)
		}
	}
	// Directory as target is not a regular file.
	dirTarget := t.TempDir()
	if _, err := config.SyncPi(config.SyncPiOptions{ConfigsDir: cfg, ModelsFile: dirTarget}); err == nil || !strings.Contains(err.Error(), "not a regular file") {
		t.Fatalf("dir target err=%v", err)
	}
}

func TestSyncPiT3AutoRegistration(t *testing.T) {
	cfg := t.TempDir()
	writeSyncPiConfigs(t, cfg)
	tmp := t.TempDir()
	homeDir := filepath.Join(tmp, "home")
	primary := filepath.Join(homeDir, ".pi", "agent", "models.json")
	profileDir := filepath.Join(tmp, "profile")
	profileModels := filepath.Join(profileDir, "models.json")
	strDir := filepath.Join(tmp, "profile-str")
	mapDir := filepath.Join(tmp, "profile-map")
	t3Settings := filepath.Join(tmp, "t3-settings.json")
	t3Bytes := []byte(`{"providerInstances":{
		"pi":{"driver":"pi","environment":[{"name":"PI_CODING_AGENT_DIR","value":"` + profileDir + `"}]},
		"custom":{"driver":"pi","env":["PI_CODING_AGENT_DIR=` + strDir + `"]},
		"other":{"driver":"opencode","environment":[{"name":"PI_CODING_AGENT_DIR","value":"` + filepath.Join(tmp, "nope") + `"}]},
		"pi2":{"driver":"pi","env":{"PI_CODING_AGENT_DIR":"` + mapDir + `"}}
	}}`)
	if err := os.WriteFile(t3Settings, t3Bytes, 0o600); err != nil {
		t.Fatal(err)
	}
	initial := []byte("{\"providers\": {\"keep\": {\"baseUrl\": \"https://keep.invalid/v1\", \"apiKey\": \"placeholder-keep\", \"api\": \"openai-completions\", \"models\": []}}}\n")
	for _, f := range []string{primary, profileModels} {
		if err := os.MkdirAll(filepath.Dir(f), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(f, initial, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	t.Setenv("PI_MODELS_FILE", "")
	t.Setenv("PI_CODING_AGENT_DIR", "")
	t.Setenv("T3_SETTINGS_FILE", t3Settings)
	res, err := config.SyncPi(config.SyncPiOptions{ConfigsDir: cfg, HomeDir: homeDir, Now: fixedNow})
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Targets) != 4 {
		t.Fatalf("targets=%+v want primary+3 profiles", res.Targets)
	}
	for _, f := range []string{primary, profileModels, filepath.Join(strDir, "models.json"), filepath.Join(mapDir, "models.json")} {
		if _, err := os.Stat(f); err != nil {
			t.Fatalf("missing synced target %s: %v", f, err)
		}
	}
	if _, err := os.Stat(filepath.Join(tmp, "nope", "models.json")); !errors.Is(err, os.ErrNotExist) {
		t.Fatal("non-pi profile must not be synced")
	}
	gotT3, _ := os.ReadFile(t3Settings)
	if !bytes.Equal(gotT3, t3Bytes) {
		t.Fatal("T3 settings must never be modified")
	}
	if baks, _ := filepath.Glob(t3Settings + ".bak.*"); len(baks) != 0 {
		t.Fatal("T3 settings must never get a backup")
	}
	// Second run: all up-to-date.
	res, err = config.SyncPi(config.SyncPiOptions{ConfigsDir: cfg, HomeDir: homeDir, Now: fixedNow})
	if err != nil {
		t.Fatal(err)
	}
	for _, tg := range res.Targets {
		if tg.Status != "up-to-date" {
			t.Fatalf("second run target=%+v", tg)
		}
	}
}

func TestSyncPiExplicitEnvAndUnparseableT3(t *testing.T) {
	cfg := t.TempDir()
	writeSyncPiConfigs(t, cfg)
	tmp := t.TempDir()
	explicit := filepath.Join(tmp, "explicit", "models.json")
	t.Setenv("PI_MODELS_FILE", explicit)
	homeDir := filepath.Join(tmp, "home")
	res, err := config.SyncPi(config.SyncPiOptions{ConfigsDir: cfg, HomeDir: homeDir})
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Targets) != 1 || res.Targets[0].Path != explicit {
		t.Fatalf("env explicit targets=%+v", res.Targets)
	}

	// Unparseable T3 settings: warning + primary target only.
	t.Setenv("PI_MODELS_FILE", "")
	t.Setenv("PI_CODING_AGENT_DIR", "")
	badT3 := filepath.Join(tmp, "bad.json")
	if err := os.WriteFile(badT3, []byte("{nope"), 0o600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("T3_SETTINGS_FILE", badT3)
	res, err = config.SyncPi(config.SyncPiOptions{ConfigsDir: cfg, HomeDir: homeDir})
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Targets) != 1 || len(res.Warnings) != 1 {
		t.Fatalf("res=%+v", res)
	}
	if _, err := os.Stat(filepath.Join(homeDir, ".pi", "agent", "models.json")); err != nil {
		t.Fatal(err)
	}
}

func TestSyncPiDryRunAndPrintOnly(t *testing.T) {
	cfg := t.TempDir()
	writeSyncPiConfigs(t, cfg)
	target := filepath.Join(t.TempDir(), "models.json")
	res, err := config.SyncPi(config.SyncPiOptions{ConfigsDir: cfg, ModelsFile: target, DryRun: true})
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Targets) != 1 || res.Targets[0].Status != "dry-run" {
		t.Fatalf("dry-run=%+v", res.Targets)
	}
	if _, err := os.Stat(target); !errors.Is(err, os.ErrNotExist) {
		t.Fatal("dry-run must not write")
	}
	res, err = config.SyncPi(config.SyncPiOptions{ConfigsDir: cfg, ModelsFile: target, PrintOnly: true, ContextWindow: 8192})
	if err != nil {
		t.Fatal(err)
	}
	var provider map[string]any
	if err := json.Unmarshal(res.ProviderJSON, &provider); err != nil {
		t.Fatal(err)
	}
	if provider["baseUrl"] != "http://127.0.0.1:18080/v1" {
		t.Fatalf("provider=%#v", provider)
	}
	if _, err := os.Stat(target); !errors.Is(err, os.ErrNotExist) {
		t.Fatal("print-only must not write")
	}
}

func TestSyncPiRejectsSymlinkTargetAndBackup(t *testing.T) {
	cfg := t.TempDir()
	writeSyncPiConfigs(t, cfg)
	mustWrite := func(p string, b []byte) {
		t.Helper()
		if err := os.WriteFile(p, b, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	assertContent := func(p string, want []byte) {
		t.Helper()
		if got, err := os.ReadFile(p); err != nil || !bytes.Equal(got, want) {
			t.Fatalf("file %s modified: err=%v got=%q want=%q", p, err, string(got), string(want))
		}
	}

	t.Run("symlink_models_json_target", func(t *testing.T) {
		dir := t.TempDir()
		canary, canaryBytes := filepath.Join(dir, "canary_source.json"), []byte("{\"sentinel_key\": \"canary-value-from-symlink-target\"}\n")
		mustWrite(canary, canaryBytes)
		target := filepath.Join(dir, "models.json")
		if err := os.Symlink(canary, target); err != nil {
			t.Fatal(err)
		}
		if _, err := config.SyncPi(config.SyncPiOptions{ConfigsDir: cfg, ModelsFile: target, Now: fixedNow}); err == nil || !strings.Contains(err.Error(), "symlink") {
			t.Fatalf("expected symlink target error, got: %v", err)
		}
		assertContent(canary, canaryBytes)
		if baks, _ := filepath.Glob(target + ".bak.*"); len(baks) != 0 {
			t.Fatalf("unexpected backups created: %v", baks)
		}
	})

	t.Run("dangling_symlink_models_json_target", func(t *testing.T) {
		dir := t.TempDir()
		missing, target := filepath.Join(dir, "does_not_exist.json"), filepath.Join(dir, "models.json")
		if err := os.Symlink(missing, target); err != nil {
			t.Fatal(err)
		}
		if _, err := config.SyncPi(config.SyncPiOptions{ConfigsDir: cfg, ModelsFile: target, Now: fixedNow}); err == nil || !strings.Contains(err.Error(), "symlink") {
			t.Fatalf("expected dangling symlink target error, got: %v", err)
		}
		if _, err := os.Lstat(missing); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("dangling symlink target must not be created: %v", err)
		}
	})

	t.Run("preexisting_backup_symlink", func(t *testing.T) {
		dir := t.TempDir()
		target, initial := filepath.Join(dir, "models.json"), []byte("{\"sentinel_backup\": \"overwritten-by-backup\"}\n")
		victim, victimBytes := filepath.Join(dir, "victim.txt"), []byte("UNMODIFIED_CANARY\n")
		mustWrite(target, initial)
		mustWrite(victim, victimBytes)
		backupPath := target + ".bak." + fixedNow().UTC().Format("20060102T150405Z")
		if err := os.Symlink(victim, backupPath); err != nil {
			t.Fatal(err)
		}
		if _, err := config.SyncPi(config.SyncPiOptions{ConfigsDir: cfg, ModelsFile: target, Now: fixedNow}); err == nil {
			t.Fatal("expected error when backup path is a pre-existing symlink")
		}
		assertContent(victim, victimBytes)
		assertContent(target, initial)
	})

	t.Run("preexisting_backup_regular_file", func(t *testing.T) {
		dir := t.TempDir()
		target, initial := filepath.Join(dir, "models.json"), []byte("{\"providers\": {}}\n")
		backupPath, existingBak := target+".bak."+fixedNow().UTC().Format("20060102T150405Z"), []byte("EXISTING_BACKUP_CONTENT\n")
		mustWrite(target, initial)
		mustWrite(backupPath, existingBak)
		if _, err := config.SyncPi(config.SyncPiOptions{ConfigsDir: cfg, ModelsFile: target, Now: fixedNow}); err == nil {
			t.Fatal("expected error when backup file already exists")
		}
		assertContent(backupPath, existingBak)
		assertContent(target, initial)
	})
}

func TestResolveSyncPiTargetsPiCodingAgentDirAndModelsFileOverride(t *testing.T) {
	cfg, tmp := t.TempDir(), t.TempDir()
	writeSyncPiConfigs(t, cfg)
	homeDir, customAgent, t3Profile := filepath.Join(tmp, "home"), filepath.Join(tmp, "custom-agent"), filepath.Join(tmp, "t3-prof")
	t3File := filepath.Join(tmp, "t3.json")
	if err := os.WriteFile(t3File, []byte(`{"providerInstances":{"pi":{"driver":"pi","env":["PI_CODING_AGENT_DIR=`+t3Profile+`"]},"dup":{"driver":"pi","env":{"PI_CODING_AGENT_DIR":"`+customAgent+`/"}}}}`), 0o600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PI_CODING_AGENT_DIR", customAgent)
	t.Setenv("PI_MODELS_FILE", "")
	targets, warnings := config.ResolveSyncPiTargets(homeDir, t3File)
	want := []string{filepath.Join(customAgent, "models.json"), filepath.Join(t3Profile, "models.json")}
	if len(warnings) != 0 || !reflect.DeepEqual(targets, want) {
		t.Fatalf("targets=%v warnings=%v want %v", targets, warnings, want)
	}
	explicit := filepath.Join(tmp, "single", "models.json")
	t.Setenv("PI_MODELS_FILE", explicit)
	t.Setenv("T3_SETTINGS_FILE", t3File)
	res, err := config.SyncPi(config.SyncPiOptions{ConfigsDir: cfg, HomeDir: homeDir, Now: fixedNow})
	if err != nil || len(res.Targets) != 1 || res.Targets[0].Path != explicit {
		t.Fatalf("PI_MODELS_FILE override: res=%+v err=%v", res, err)
	}
}
