package main

import (
	"bytes"
	"encoding/json"
	"io"
	"log/slog"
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

func captureSyncPiOutput(t *testing.T, fn func() int) (int, string, string) {
	t.Helper()
	origStdout := os.Stdout
	origStderr := os.Stderr
	origLog := stderrLog

	rOut, wOut, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	rErr, wErr, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	os.Stdout = wOut
	os.Stderr = wErr
	stderrLog = slog.New(slog.NewTextHandler(wErr, nil))

	var outBuf, errBuf bytes.Buffer
	outDone := make(chan struct{})
	errDone := make(chan struct{})
	go func() {
		_, _ = io.Copy(&outBuf, rOut)
		close(outDone)
	}()
	go func() {
		_, _ = io.Copy(&errBuf, rErr)
		close(errDone)
	}()

	ec := fn()

	_ = wOut.Close()
	_ = wErr.Close()
	os.Stdout = origStdout
	os.Stderr = origStderr
	stderrLog = origLog
	<-outDone
	<-errDone
	_ = rOut.Close()
	_ = rErr.Close()
	return ec, outBuf.String(), errBuf.String()
}

func TestRunModelsSyncPiRealConfigsDefaultModelOverride(t *testing.T) {
	repoConfigs := filepath.Join("..", "..", "configs")
	target := filepath.Join(t.TempDir(), "models.json")
	ec, stdout, stderr := captureSyncPiOutput(t, func() int {
		return runModelsSyncPi([]string{"--configs-dir", repoConfigs, "--models-file", target, "--ctx", "65536"})
	})
	if ec != 0 {
		t.Fatalf("ec=%d stdout=%q stderr=%q", ec, stdout, stderr)
	}
	if !strings.Contains(stdout, "qwen3.6-35b-a3b-ud-q4km") {
		t.Fatalf("expected overridden default model ID in stdout, got: %q", stdout)
	}
	raw, err := os.ReadFile(target)
	if err != nil {
		t.Fatal(err)
	}
	var doc map[string]any
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatal(err)
	}
	prov := doc["providers"].(map[string]any)["kaggle"].(map[string]any)
	models := prov["models"].([]any)
	foundDefault := false
	foundCandidate := false
	for _, item := range models {
		m := item.(map[string]any)
		switch m["id"] {
		case "qwen3.6-35b-a3b-ud-q4km":
			foundDefault = true
			if m["contextWindow"] != float64(65536) {
				t.Fatalf("default model contextWindow=%v want 65536", m["contextWindow"])
			}
		case "muse-glimmer-1.5-30b-ud-q4xl":
			foundCandidate = true
			if m["contextWindow"] == float64(65536) {
				t.Fatalf("candidate model was unexpectedly overridden to 65536: %#v", m)
			}
		}
	}
	if !foundDefault || !foundCandidate {
		t.Fatalf("expected both default and candidate models in exported models (foundDefault=%v foundCandidate=%v)", foundDefault, foundCandidate)
	}
}

func TestRunModelsSyncPiDryRunStatusesAndErrors(t *testing.T) {
	cfg := t.TempDir()
	writeSyncPiTestConfigs(t, cfg)
	target := filepath.Join(t.TempDir(), "models.json")

	// Missing -> would create.
	ec, stdout, stderr := captureSyncPiOutput(t, func() int {
		return runModelsSyncPi([]string{"--configs-dir", cfg, "--models-file", target, "--dry-run"})
	})
	if ec != 0 || !strings.Contains(stdout, "would create "+target) {
		t.Fatalf("dry-run missing ec=%d stdout=%q stderr=%q", ec, stdout, stderr)
	}
	if _, err := os.Stat(target); !os.IsNotExist(err) {
		t.Fatal("dry-run created file")
	}

	// Existing different -> would update.
	if err := os.WriteFile(target, []byte("{\"providers\": {}}\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	ec, stdout, stderr = captureSyncPiOutput(t, func() int {
		return runModelsSyncPi([]string{"--configs-dir", cfg, "--models-file", target, "--dry-run"})
	})
	if ec != 0 || !strings.Contains(stdout, "would update "+target) {
		t.Fatalf("dry-run update ec=%d stdout=%q stderr=%q", ec, stdout, stderr)
	}

	// Sync for real, then dry-run -> already up to date.
	if ec := runModelsSyncPi([]string{"--configs-dir", cfg, "--models-file", target}); ec != 0 {
		t.Fatalf("real sync ec=%d", ec)
	}
	ec, stdout, stderr = captureSyncPiOutput(t, func() int {
		return runModelsSyncPi([]string{"--configs-dir", cfg, "--models-file", target, "--dry-run"})
	})
	if ec != 0 || !strings.Contains(stdout, "already up to date in "+target) {
		t.Fatalf("dry-run up-to-date ec=%d stdout=%q stderr=%q", ec, stdout, stderr)
	}

	// Invalid JSON fails in dry-run with path in stderr.
	bad := filepath.Join(t.TempDir(), "bad.json")
	if err := os.WriteFile(bad, []byte("{bad"), 0o600); err != nil {
		t.Fatal(err)
	}
	ec, _, stderr = captureSyncPiOutput(t, func() int {
		return runModelsSyncPi([]string{"--configs-dir", cfg, "--models-file", bad, "--dry-run"})
	})
	if ec != 1 || !strings.Contains(stderr, bad) {
		t.Fatalf("dry-run bad json ec=%d stderr=%q", ec, stderr)
	}
}

func TestRunModelsSyncPiPrintsWarningsAndTargetErrorsOnFailure(t *testing.T) {
	cfg := t.TempDir()
	writeSyncPiTestConfigs(t, cfg)
	tmp := t.TempDir()
	homeDir := filepath.Join(tmp, "home")
	primary := filepath.Join(homeDir, ".pi", "agent", "models.json")
	if err := os.MkdirAll(filepath.Dir(primary), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(primary, []byte("{broken"), 0o600); err != nil {
		t.Fatal(err)
	}
	unreadableT3 := filepath.Join(tmp, "t3-dir")
	if err := os.MkdirAll(unreadableT3, 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("HOME", homeDir)
	t.Setenv("PI_MODELS_FILE", "")
	t.Setenv("PI_CODING_AGENT_DIR", "")
	t.Setenv("T3_SETTINGS_FILE", unreadableT3)

	ec, _, stderr := captureSyncPiOutput(t, func() int {
		return runModelsSyncPi([]string{"--configs-dir", cfg})
	})
	if ec != 1 {
		t.Fatalf("expected ec=1, got %d (stderr=%q)", ec, stderr)
	}
	if !strings.Contains(stderr, "warning:") || !strings.Contains(stderr, unreadableT3) {
		t.Fatalf("expected T3 warning in stderr on failure, got: %q", stderr)
	}
	if !strings.Contains(stderr, primary) {
		t.Fatalf("expected failing target path in stderr, got: %q", stderr)
	}
}
