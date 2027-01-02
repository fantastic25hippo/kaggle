package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const testSHA256 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"

func writeSyncPiTestConfigs(t *testing.T, dir string) {
	t.Helper()
	files := map[string]string{
		"defaults.json":       `{"schema_version":2,"default_hardware":"hw-a","default_engine":"eng-a","default_model":"model-a","default_suite":"suite-a","proxy_listen":"127.0.0.1:18080","provider_id":"kaggle"}`,
		"hardware/hw-a.json":  `{"schema_version":2,"id":"hw-a","arch":"sm_75","gpu_count":2,"vram_per_gpu_mib":14911,"vram_safety_headroom_mib":1024,"tdp_w":70,"idle_vram_tolerance_mib":256,"host_ram_ceiling_mib":null,"host_ram_headroom_mib":5120,"defaults":{"cuda_visible_devices":"0,1"}}`,
		"engines/eng-a.json":  `{"schema_version":2,"id":"eng-a","kind":"llamacpp","version":"v1","commit":"abc1234","artifact_formats":["gguf"],"allowed_kv_types_by_arch":{"sm_75":["f16"]},"disallowed_dtypes_by_arch":{"sm_75":["bf16"]},"artifacts":{"kaggle_dataset":"","kaggle_input_path":"","kaggle_binary_path":"bin/srv","hf_url":"","archive_sha256":"","binary_sha256":""},"runtime":{"health_path":"/health","metrics_path":"/metrics","openai_base":"/v1","stderr_sink":"file","defaults":{"kv_type":"f16","parallel_slots":1},"default_args":["--host","127.0.0.1"],"default_env":{},"flag_map":{"kv_type":["-ctk","-ctv"]}},"p2p_overrides":{"true":{},"false":{}},"metric_map":{},"capabilities":{"tensor_split":true,"spec_decode":false,"parallel_slots":true}}`,
		"suites/suite-a.json": `{"schema_version":2,"id":"suite-a","fixture_id":"fix-1","fixture_sha256":null,"tool_call_max_tokens":512,"min_tool_parity":"10/10","min_soak_turns":20,"experimental_vram_bar_mib":13887}`,
		"models/model-a.json": `{"schema_version":2,"id":"model-a","display_name":"Model A","served_model_id":"model-a","status":"active","compatible_engines":["eng-a"],"artifact":{"format":"gguf","url":"https://example.invalid/model-a.gguf","files":[{"path":"model-a.gguf","sha256":"` + testSHA256 + `","size_bytes":1024,"magic_hex":"47475546"}],"kaggle_dataset":"","kaggle_input_path":"model-a.gguf","verify_mode":"fast_size_magic"},"memory_budget":{"weights_bytes":1024,"max_n_ctx":65536,"recommended_n_ctx":65536,"default_max_tokens":16384,"max_vram_per_gpu_mib":13887},"capabilities":{"reasoning":true,"tool_calling":true,"input":["text"]},"engine_overrides":{}}`,
	}
	for rel, content := range files {
		p := filepath.Join(dir, rel)
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(content), 0o600); err != nil {
			t.Fatal(err)
		}
	}
}

func TestRunModelsSyncPiBasicAndDryRun(t *testing.T) {
	cfg := t.TempDir()
	writeSyncPiTestConfigs(t, cfg)
	target := filepath.Join(t.TempDir(), "agent", "models.json")
	if ec := runModelsSyncPi([]string{"--configs-dir", cfg, "--models-file", target, "--kv-type", "f16"}); ec != 0 {
		t.Fatalf("sync-pi ec=%d", ec)
	}
	if _, err := os.Stat(target); err != nil {
		t.Fatalf("target missing: %v", err)
	}
	if ec := runModelsSyncPi([]string{"--configs-dir", cfg, "--models-file", target}); ec != 0 {
		t.Fatalf("sync-pi idempotent ec=%d", ec)
	}
	if baks, _ := filepath.Glob(target + ".bak.*"); len(baks) != 0 {
		t.Fatalf("unexpected backups %v", baks)
	}

	dry := filepath.Join(t.TempDir(), "models.json")
	if ec := runModelsSyncPi([]string{"--configs-dir", cfg, "--models-file", dry, "--dry-run"}); ec != 0 {
		t.Fatalf("dry-run ec=%d", ec)
	}
	if _, err := os.Stat(dry); !os.IsNotExist(err) {
		t.Fatal("dry-run wrote file")
	}
	if ec := runModelsSyncPi([]string{"--configs-dir", cfg, "--models-file", dry, "--print-only"}); ec != 0 {
		t.Fatalf("print-only ec=%d", ec)
	}
	if _, err := os.Stat(dry); !os.IsNotExist(err) {
		t.Fatal("print-only wrote file")
	}
	if ec := runModelsSyncPi([]string{"--configs-dir", cfg, "--pi-dir", filepath.Dir(dry)}); ec != 0 {
		t.Fatalf("pi-dir ec=%d", ec)
	}
	if _, err := os.Stat(dry); err != nil {
		t.Fatalf("pi-dir target missing: %v", err)
	}
	aliasDir := t.TempDir()
	if ec := runModelsSyncPi([]string{"--configs-dir", cfg, "--agent-dir", aliasDir, "--context-length", "32768"}); ec != 0 {
		t.Fatalf("agent-dir/context-length alias ec=%d", ec)
	}
	aliasRaw, err := os.ReadFile(filepath.Join(aliasDir, "models.json"))
	if err != nil {
		t.Fatalf("agent-dir target missing: %v", err)
	}
	if string(aliasRaw) == "" || !containsSubstr(string(aliasRaw), "32768") {
		t.Fatalf("context-length alias not applied: %s", string(aliasRaw))
	}
}

func containsSubstr(s, sub string) bool {
	return len(sub) == 0 || (len(s) >= len(sub) && indexSubstr(s, sub) >= 0)
}

func indexSubstr(s, sub string) int {
	for i := 0; i+len(sub) <= len(s); i++ {
		if s[i:i+len(sub)] == sub {
			return i
		}
	}
	return -1
}

func TestRunModelsSyncPiFlagErrors(t *testing.T) {
	cfg := t.TempDir()
	writeSyncPiTestConfigs(t, cfg)
	target := filepath.Join(t.TempDir(), "models.json")
	cases := []struct {
		name string
		args []string
		want int
	}{
		{"help", []string{"--help"}, 0},
		{"unknown", []string{"--bogus"}, 2},
		{"empty_models_file", []string{"--models-file="}, 2},
		{"empty_pi_dir", []string{"--pi-dir="}, 2},
		{"empty_listen", []string{"--configs-dir", cfg, "--models-file", target, "--listen="}, 2},
		{"non_loopback_listen", []string{"--configs-dir", cfg, "--models-file", target, "--listen", "0.0.0.0:18080"}, 2},
		{"localhost_listen", []string{"--configs-dir", cfg, "--models-file", target, "--listen", "localhost:18080"}, 2},
		{"both_targets", []string{"--models-file", target, "--pi-dir", "/tmp"}, 2},
		{"bad_ctx_type", []string{"--configs-dir", cfg, "--models-file", target, "--ctx", "abc"}, 2},
		{"positional", []string{"extra"}, 2},
		{"kv_rejected", []string{"--configs-dir", cfg, "--models-file", target, "--kv-type", "q8_0"}, 1},
		{"ctx_too_small", []string{"--configs-dir", cfg, "--models-file", target, "--ctx", "100"}, 1},
		{"unknown_model", []string{"--configs-dir", cfg, "--models-file", target, "--model", "nope", "--ctx", "8192"}, 1},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if ec := runModelsSyncPi(tc.args); ec != tc.want {
				t.Fatalf("ec=%d want %d", ec, tc.want)
			}
		})
	}
	if _, err := os.Stat(target); !os.IsNotExist(err) {
		t.Fatal("rejected sync-pi wrote target")
	}
	if ec := runModels([]string{"bogus"}); ec != 2 {
		t.Fatalf("runModels bogus ec=%d want 2", ec)
	}
	if ec := runModels([]string{"export-pi", "--configs-dir", cfg}); ec != 0 {
		t.Fatalf("export-pi regression ec=%d", ec)
	}
}

func TestRunModelsSyncPiListenAndBearerEnvNoSecretLeak(t *testing.T) {
	cfg := t.TempDir()
	writeSyncPiTestConfigs(t, cfg)
	target := filepath.Join(t.TempDir(), "models.json")
	secretToken := "super-secret-kgrun-bearer-token-do-not-write"
	t.Setenv("KGRUN_BEARER_TOKEN", secretToken)

	if ec := runModelsSyncPi([]string{"--configs-dir", cfg, "--models-file", target, "--listen", "127.0.0.1:19090"}); ec != 0 {
		t.Fatalf("sync-pi with --listen and bearer env ec=%d", ec)
	}
	raw, err := os.ReadFile(target)
	if err != nil {
		t.Fatalf("read target: %v", err)
	}
	if strings.Contains(string(raw), secretToken) {
		t.Fatalf("models.json leaked raw KGRUN_BEARER_TOKEN")
	}
	var doc map[string]any
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatalf("unmarshal target: %v", err)
	}
	prov := doc["providers"].(map[string]any)["kaggle"].(map[string]any)
	if prov["baseUrl"] != "http://127.0.0.1:19090/v1" {
		t.Fatalf("baseUrl = %v, want http://127.0.0.1:19090/v1", prov["baseUrl"])
	}
	if prov["apiKey"] != "KGRUN_BEARER_TOKEN" || prov["authHeader"] != true {
		t.Fatalf("auth fields = apiKey:%v authHeader:%v", prov["apiKey"], prov["authHeader"])
	}

	// Idempotent re-sync should not create backups.
	if ec := runModelsSyncPi([]string{"--configs-dir", cfg, "--models-file", target, "--listen", "127.0.0.1:19090"}); ec != 0 {
		t.Fatalf("idempotent sync-pi ec=%d", ec)
	}
	if baks, _ := filepath.Glob(target + ".bak.*"); len(baks) != 0 {
		t.Fatalf("idempotent run created backups: %v", baks)
	}

	// Unsetting KGRUN_BEARER_TOKEN transitions back to unauthenticated and creates a clean backup.
	t.Setenv("KGRUN_BEARER_TOKEN", "")
	if ec := runModelsSyncPi([]string{"--configs-dir", cfg, "--models-file", target, "--listen", "127.0.0.1:19090"}); ec != 0 {
		t.Fatalf("unauth transition sync-pi ec=%d", ec)
	}
	raw2, err := os.ReadFile(target)
	if err != nil {
		t.Fatalf("read target after unauth: %v", err)
	}
	if strings.Contains(string(raw2), secretToken) {
		t.Fatalf("models.json leaked raw token after transition")
	}
	var doc2 map[string]any
	if err := json.Unmarshal(raw2, &doc2); err != nil {
		t.Fatalf("unmarshal target2: %v", err)
	}
	prov2 := doc2["providers"].(map[string]any)["kaggle"].(map[string]any)
	if prov2["apiKey"] != "kgrun-local" || prov2["authHeader"] != false {
		t.Fatalf("unauth fields = apiKey:%v authHeader:%v", prov2["apiKey"], prov2["authHeader"])
	}
	baks, _ := filepath.Glob(target + ".bak.*")
	if len(baks) != 1 {
		t.Fatalf("expected 1 backup, got %v", baks)
	}
	bakRaw, err := os.ReadFile(baks[0])
	if err != nil {
		t.Fatalf("read backup: %v", err)
	}
	if strings.Contains(string(bakRaw), secretToken) {
		t.Fatalf("backup file leaked raw KGRUN_BEARER_TOKEN")
	}
}

func TestSyncPiOnUpPropagatesListenAndBearerAuth(t *testing.T) {
	cfg := t.TempDir()
	writeSyncPiTestConfigs(t, cfg)
	piDir := t.TempDir()
	var logBuf, progBuf bytes.Buffer
	flog := newLogger(&logBuf)
	prog := newProgressReporter(&progBuf, nil, "kgrun")

	res, err := syncPiOnUp(cfg, piDir, "model-a", 32768, "f16", "127.0.0.1:19191", true, flog, prog)
	if err != nil {
		t.Fatalf("syncPiOnUp: %v", err)
	}
	if len(res.Targets) != 1 {
		t.Fatalf("targets=%+v", res.Targets)
	}
	raw, err := os.ReadFile(filepath.Join(piDir, "models.json"))
	if err != nil {
		t.Fatalf("read models.json: %v", err)
	}
	var doc map[string]any
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	prov := doc["providers"].(map[string]any)["kaggle"].(map[string]any)
	if prov["baseUrl"] != "http://127.0.0.1:19191/v1" || prov["apiKey"] != "KGRUN_BEARER_TOKEN" || prov["authHeader"] != true {
		t.Fatalf("unexpected provider from syncPiOnUp: %#v", prov)
	}
	if !strings.Contains(logBuf.String(), "up_sync_pi_warning") || !strings.Contains(logBuf.String(), "KGRUN_BEARER_TOKEN") {
		t.Fatalf("expected bearer auth warning in log, got %q", logBuf.String())
	}
}
