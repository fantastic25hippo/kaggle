package main

import (
	"bytes"
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/build"
	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

type fakeBuildRunner struct {
	out    string
	calls  int
	script string
}

func (f *fakeBuildRunner) RunDetached(_ context.Context, script string, _ time.Duration) (string, error) {
	f.calls++
	f.script = script
	return f.out, nil
}

var _ build.DetachedRunner = (*fakeBuildRunner)(nil)

func writeBuildTestConfigs(t *testing.T, withBuildCache bool) string {
	t.Helper()
	dir := t.TempDir()
	write := func(rel, content string) {
		t.Helper()
		p := filepath.Join(dir, rel)
		if err := os.MkdirAll(filepath.Dir(p), 0755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(content), 0600); err != nil {
			t.Fatal(err)
		}
	}
	write("defaults.json", `{"schema_version":2,"default_hardware":"hw-a","default_engine":"eng-a","default_model":null,"default_suite":"suite-a","proxy_listen":"127.0.0.1:18080","provider_id":"kaggle"}`)
	write("hardware/hw-a.json", `{"schema_version":2,"id":"hw-a","arch":"sm_75","gpu_count":2,"vram_per_gpu_mib":14911,"vram_safety_headroom_mib":1024,"tdp_w":70,"idle_vram_tolerance_mib":256,"host_ram_ceiling_mib":null,"host_ram_headroom_mib":5120,"defaults":{"cuda_visible_devices":"0,1"}}`)
	buildCache := ""
	if withBuildCache {
		buildCache = `,"build_cache":{"kaggle_dataset":"owner1/cache-slug","archive_name":"cache.tar.gz","archive_sha256":"` + testSHA256 + `"}`
	}
	write("engines/eng-a.json", `{"schema_version":2,"id":"eng-a","kind":"llamacpp","version":"v1","commit":"abc1234","artifact_formats":["gguf"],"allowed_kv_types_by_arch":{"sm_75":["f16"]},"disallowed_dtypes_by_arch":{"sm_75":["bf16"]},"artifacts":{"kaggle_dataset":"","kaggle_input_path":"","kaggle_binary_path":"bin/srv","hf_url":"","archive_sha256":"","binary_sha256":"`+testSHA256+`"}`+
		buildCache+
		`,"runtime":{"health_path":"/health","metrics_path":"/metrics","openai_base":"/v1","stderr_sink":"file","defaults":{"kv_type":"f16","parallel_slots":1},"default_args":["--host","127.0.0.1"],"default_env":{},"flag_map":{"kv_type":["-ctk","-ctv"]}},"p2p_overrides":{"true":{},"false":{}},"metric_map":{},"capabilities":{"tensor_split":true,"spec_decode":false,"parallel_slots":true}}`)
	write("suites/suite-a.json", `{"schema_version":2,"id":"suite-a","fixture_id":"fix-1","fixture_sha256":null,"tool_call_max_tokens":512,"min_tool_parity":"10/10","min_soak_turns":20,"experimental_vram_bar_mib":13887}`)
	write("models/model-a.json", `{"schema_version":2,"id":"model-a","display_name":"Model A","served_model_id":"model-a","status":"active","compatible_engines":["eng-a"],"artifact":{"format":"gguf","url":"https://example.invalid/model-a.gguf","files":[{"path":"model-a.gguf","sha256":"`+testSHA256+`","size_bytes":1024,"magic_hex":"47475546"}],"kaggle_dataset":"","kaggle_input_path":"model-a.gguf","verify_mode":"fast_size_magic"},"memory_budget":{"weights_bytes":1024,"max_n_ctx":65536,"recommended_n_ctx":65536,"default_max_tokens":16384,"max_vram_per_gpu_mib":13887},"capabilities":{"reasoning":true,"tool_calling":true,"input":["text"]},"engine_overrides":{}}`)
	return dir
}

func TestRunBuildCacheHitJSON(t *testing.T) {
	dir := writeBuildTestConfigs(t, true)
	fr := &fakeBuildRunner{out: "KGRUN_BUILD_CACHE_HIT path=/kaggle/input/datasets/owner1/cache-slug/cache.tar.gz sha256=" + testSHA256 +
		"\nKGRUN_BUILD_OK bin=/tmp/llama.cpp/build/bin/llama-server\n"}
	var stdout bytes.Buffer
	code := runBuildWith([]string{
		"--configs-dir", dir, "--json", "--compile-only", "--require-cache", "--remote-timeout", "1m",
	}, fr, &stdout)
	if code != 0 {
		t.Fatalf("runBuildWith code=%d stdout=%s", code, stdout.String())
	}
	if fr.calls != 1 {
		t.Fatalf("runner calls=%d want 1", fr.calls)
	}
	for _, want := range []string{"datasets/$BC_OWNER/$BC_SLUG/$BC_ARCHIVE", "BC_EXPECTED_BIN_SHA='" + testSHA256 + "'", "'abc1234'", "/usr/local/cuda/include"} {
		if !strings.Contains(fr.script, want) {
			t.Fatalf("script missing %q\n%s", want, fr.script)
		}
	}
	var out buildJSONOut
	if err := json.Unmarshal(stdout.Bytes(), &out); err != nil {
		t.Fatalf("stdout not JSON: %v (%s)", err, stdout.String())
	}
	if !out.OK || out.Action != "cache-hit" || !out.Verified || out.EngineID != "eng-a" || !out.CompileOnly {
		t.Fatalf("unexpected JSON out: %+v", out)
	}
}

func TestRunBuildRequireCacheNoBuildCacheFailsClosed(t *testing.T) {
	dir := writeBuildTestConfigs(t, false)
	fr := &fakeBuildRunner{}
	var stdout bytes.Buffer
	code := runBuildWith([]string{"--configs-dir", dir, "--require-cache"}, fr, &stdout)
	if code == 0 {
		t.Fatal("expected nonzero exit for --require-cache without build_cache")
	}
	if fr.calls != 0 {
		t.Fatalf("runner calls=%d want 0 (fail closed before runner)", fr.calls)
	}
}

func TestRunBuildFlagErrors(t *testing.T) {
	dir := writeBuildTestConfigs(t, true)
	fr := &fakeBuildRunner{out: "KGRUN_BUILD_OK bin=/tmp/x/bin/llama-server\n"}
	var stdout bytes.Buffer
	if code := runBuildWith([]string{"--configs-dir", dir, "--engine", "nope"}, fr, &stdout); code != 2 {
		t.Fatalf("unknown engine code=%d want 2", code)
	}
	if code := runBuildWith([]string{"--bogus-flag"}, fr, &stdout); code != 2 {
		t.Fatalf("bad flag code=%d want 2", code)
	}
	if fr.calls != 0 {
		t.Fatalf("runner calls=%d want 0 on flag errors", fr.calls)
	}
}

func TestRunBuildPatchFlags(t *testing.T) {
	dir := writeBuildTestConfigs(t, false)
	coldOut := "KGRUN_BUILD_COLD_COMPILE src=/tmp/llama.cpp commit=abc1234\nKGRUN_BUILD_OK bin=/tmp/llama.cpp/build/bin/llama-server\n"

	// No patch configured and not allowed: fail closed before the runner.
	fr := &fakeBuildRunner{out: coldOut}
	var buf bytes.Buffer
	if ec := runBuildWith([]string{"--configs-dir", dir}, fr, &buf); ec != 1 || fr.calls != 0 {
		t.Fatalf("unpatched cold ec=%d calls=%d out=%s", ec, fr.calls, buf.String())
	}
	// --allow-unpatched permits the guaranteed cold compile.
	fr = &fakeBuildRunner{out: coldOut}
	buf.Reset()
	if ec := runBuildWith([]string{"--configs-dir", dir, "--allow-unpatched"}, fr, &buf); ec != 0 || fr.calls != 1 {
		t.Fatalf("allow-unpatched ec=%d calls=%d out=%s", ec, fr.calls, buf.String())
	}
	// --patch-path is carried into the remote script.
	fr = &fakeBuildRunner{out: coldOut}
	buf.Reset()
	if ec := runBuildWith([]string{"--configs-dir", dir, "--patch-path", "/tmp/x.patch"}, fr, &buf); ec != 0 || fr.calls != 1 {
		t.Fatalf("patch-path ec=%d calls=%d out=%s", ec, fr.calls, buf.String())
	}
	if !strings.Contains(fr.script, "PATCH_PATH='/tmp/x.patch'") {
		t.Fatalf("patch path not in script:\n%s", fr.script)
	}
}

func TestJWSDetachedRunnerLogsJobIDAndRemoteDirOnFailure(t *testing.T) {
	jwe := "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..BLD_IV.BLD_CT.BLD_TAG"
	secPath := "/k/66666666/" + jwe + "/proxy"
	sec, err := secreturl.Parse("https://example.invalid" + secPath)
	if err != nil {
		t.Fatal(err)
	}
	var errBuf bytes.Buffer
	runner := &jwsDetachedRunner{
		client:   jws.New(sec, nil),
		progress: newProgressReporter(&errBuf, sec, "kgrun build"),
		kernelID: "kid-build",
		execFn: func(ctx context.Context, kernelID, script string, timeout time.Duration) (*jws.ExecResult, error) {
			if strings.Contains(script, "setsid") {
				return &jws.ExecResult{Stdout: "KGRUN_PID:4242\nKGRUN_START:555\n"}, nil
			}
			return &jws.ExecResult{Stdout: "KGRUN_SIZE:bad " + secPath + "\n"}, nil
		},
	}
	_, err = runner.RunDetached(context.Background(), "echo build", time.Minute)
	if err == nil {
		t.Fatal("expected error from detached build poll failure")
	}
	logged := errBuf.String()
	if !strings.Contains(logged, "phase=detached_build status=failed") ||
		!strings.Contains(logged, "job_id=") ||
		!strings.Contains(logged, "remote_dir=/tmp/kgrun/jobs/") {
		t.Fatalf("expected detached_build failure log with job_id and remote_dir, got:\n%s", logged)
	}
	if strings.Contains(logged, jwe) || strings.Contains(logged, secPath) {
		t.Fatalf("secret leaked in build failure log:\n%s", logged)
	}
}
