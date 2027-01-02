package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func writeModelsListTestConfigs(t *testing.T, dir string) {
	t.Helper()
	writeSyncPiTestConfigs(t, dir)
	extra := map[string]string{
		"engines/eng-b.json":        `{"schema_version":2,"id":"eng-b","kind":"llamacpp","version":"v2","commit":"def5678","artifact_formats":["gguf"],"allowed_kv_types_by_arch":{"sm_75":["f16"]},"disallowed_dtypes_by_arch":{"sm_75":["bf16"]},"artifacts":{"kaggle_dataset":"","kaggle_input_path":"","kaggle_binary_path":"bin/srv","hf_url":"","archive_sha256":"","binary_sha256":"` + testSHA256 + `"},"runtime":{"health_path":"/health","metrics_path":"/metrics","openai_base":"/v1","stderr_sink":"file","defaults":{"kv_type":"f16","parallel_slots":1},"default_args":["--host","127.0.0.1"],"default_env":{},"flag_map":{"kv_type":["-ctk","-ctv"]}},"p2p_overrides":{"true":{},"false":{}},"metric_map":{},"capabilities":{"tensor_split":true,"spec_decode":false,"parallel_slots":true}}`,
		"models/model-b.json":       `{"schema_version":2,"id":"model-b","display_name":"Model B","served_model_id":"model-b","status":"candidate","compatible_engines":["eng-a","eng-b"],"artifact":{"format":"gguf","url":"https://example.invalid/model-b.gguf","files":[{"path":"model-b.gguf","sha256":"` + testSHA256 + `","size_bytes":2048,"magic_hex":"47475546"}],"kaggle_dataset":"","kaggle_input_path":"model-b.gguf","verify_mode":"fast_size_magic"},"memory_budget":{"weights_bytes":2048,"max_n_ctx":131072,"recommended_n_ctx":32768,"default_max_tokens":8192,"max_vram_per_gpu_mib":12000},"capabilities":{"reasoning":false,"tool_calling":true,"input":["text"]},"engine_overrides":{}}`,
		"models/archive/old-a.json": `{"schema_version":2,"id":"model-archived","display_name":"Model Archived","served_model_id":"model-archived","status":"archived","compatible_engines":["eng-b"],"artifact":{"format":"gguf","url":"https://example.invalid/old.gguf","files":[{"path":"old.gguf","sha256":"` + testSHA256 + `","size_bytes":512,"magic_hex":"47475546"}],"kaggle_dataset":"","kaggle_input_path":"old.gguf","verify_mode":"fast_size_magic"},"memory_budget":{"weights_bytes":512,"max_n_ctx":32768,"recommended_n_ctx":16384,"default_max_tokens":4096,"max_vram_per_gpu_mib":9000},"capabilities":{"reasoning":false,"tool_calling":false,"input":["text"]},"engine_overrides":{}}`,
	}
	for rel, content := range extra {
		p := filepath.Join(dir, rel)
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(content), 0o600); err != nil {
			t.Fatal(err)
		}
	}
}

func TestRunModelsListTableJSONAndFilters(t *testing.T) {
	cfg := t.TempDir()
	writeModelsListTestConfigs(t, cfg)

	// Table output excludes archived by default and marks default model.
	var tableBuf bytes.Buffer
	if ec := runModelsListTo(&tableBuf, []string{"--configs-dir", cfg}); ec != 0 {
		t.Fatalf("list ec=%d", ec)
	}
	out := tableBuf.String()
	for _, want := range []string{"ID", "DISPLAY_NAME", "STATUS", "ENGINES", "REC_CTX", "MAX_VRAM_MIB", "DEFAULT", "model-a", "model-b", "*"} {
		if !strings.Contains(out, want) {
			t.Errorf("table missing %q:\n%s", want, out)
		}
	}
	if strings.Contains(out, "model-archived") {
		t.Errorf("archived model should be excluded by default:\n%s", out)
	}

	// JSON output with --include-archived includes archived model and sorts by ID.
	var jsonBuf bytes.Buffer
	if ec := runModelsListTo(&jsonBuf, []string{"--configs-dir", cfg, "--include-archived", "--json"}); ec != 0 {
		t.Fatalf("list --include-archived --json ec=%d", ec)
	}
	var rows []modelListRow
	if err := json.Unmarshal(jsonBuf.Bytes(), &rows); err != nil {
		t.Fatalf("unmarshal json: %v (raw=%s)", err, jsonBuf.String())
	}
	if len(rows) != 3 {
		t.Fatalf("len(rows)=%d want 3: %+v", len(rows), rows)
	}
	wantIDs := []string{"model-a", "model-archived", "model-b"}
	for i, want := range wantIDs {
		if rows[i].ID != want {
			t.Errorf("rows[%d].ID=%q want %q", i, rows[i].ID, want)
		}
	}
	if !rows[0].Default || rows[1].Default || rows[2].Default {
		t.Errorf("unexpected default flags: %+v", rows)
	}

	// Engine filter.
	var engBuf bytes.Buffer
	if ec := runModelsListTo(&engBuf, []string{"--configs-dir", cfg, "--include-archived", "--engine", "eng-b", "--json"}); ec != 0 {
		t.Fatalf("list --engine ec=%d", ec)
	}
	rows = nil
	if err := json.Unmarshal(engBuf.Bytes(), &rows); err != nil {
		t.Fatalf("unmarshal filtered json: %v", err)
	}
	if len(rows) != 2 || rows[0].ID != "model-archived" || rows[1].ID != "model-b" {
		t.Fatalf("unexpected engine-filtered rows: %+v", rows)
	}
}

func TestRunModelsListAliasAndFlagErrors(t *testing.T) {
	cfg := t.TempDir()
	writeModelsListTestConfigs(t, cfg)

	if ec := runModels([]string{"list", "--configs-dir", cfg}); ec != 0 {
		t.Fatalf("runModels list ec=%d", ec)
	}
	if ec := runModels([]string{"ls", "--configs-dir", cfg, "--json"}); ec != 0 {
		t.Fatalf("runModels ls ec=%d", ec)
	}
	if ec := runModelsList([]string{"--help"}); ec != 0 {
		t.Fatalf("help ec=%d want 0", ec)
	}
	if ec := runModelsList([]string{"--bogus"}); ec != 2 {
		t.Fatalf("bogus flag ec=%d want 2", ec)
	}
	if ec := runModelsList([]string{"extra-arg"}); ec != 2 {
		t.Fatalf("extra arg ec=%d want 2", ec)
	}
	if ec := runModelsList([]string{"--configs-dir", filepath.Join(t.TempDir(), "missing")}); ec != 1 {
		t.Fatalf("missing configs-dir ec=%d want 1", ec)
	}
}
