package supervisor_test

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/config"
	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/plan"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
	"github.com/fantastic25hippo/kaggle/internal/supervisor"
)

func TestSupervisorScriptFailClosedInvariants(t *testing.T) {
	if strings.Contains(supervisor.Script, `[[ -z "$want" ]] && return 0`) {
		t.Fatal("supervisor.sh verify_sha256 must not return 0 on empty hash")
	}
	if count := strings.Count(supervisor.Script, `--proto '=https' --proto-redir '=https'`); count < 2 {
		t.Fatalf("supervisor.sh must restrict both download curl calls to https, found %d occurrences", count)
	}
}

func TestStageAndStartRejectsUnsafeArgv(t *testing.T) {
	const jwe = "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..TEST_IV_0001.TEST_CT_0002.TEST_TAG_0003"
	execCalls := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		execCalls++
		http.Error(w, "should not be called", http.StatusInternalServerError)
	}))
	defer srv.Close()

	sec, err := secreturl.Parse(srv.URL + "/k/12345678/" + jwe + "/proxy")
	if err != nil {
		t.Fatal(err)
	}
	client := jws.New(sec, srv.Client())
	bundle := &config.Bundle{
		Engines: map[string]config.Engine{"eng-a": {
			ID: "eng-a", Kind: "llamacpp", Version: "v1",
			Artifacts: config.EngineArtifacts{
				KaggleInputPath: "eng/eng.tar.gz", KaggleBinaryPath: "eng/srv",
				ArchiveSHA256: strings.Repeat("b", 64), BinarySHA256: strings.Repeat("c", 64),
			},
			Runtime: config.EngineRuntime{HealthPath: "/health", StderrSink: "file"},
		}},
		Models: map[string]config.Model{"m-a": {
			ID: "m-a", DisplayName: "Model A", Status: "experimental",
			Artifact: config.ModelArtifact{
				Format: "gguf", KaggleInputPath: "m/m.gguf", VerifyMode: "fast_size_magic",
				Files: []config.ArtifactFile{{Path: "m.gguf", SHA256: strings.Repeat("a", 64), SizeBytes: 1234, MagicHex: "47475546"}},
			},
		}},
	}

	for _, bad := range []string{"--canary\n--injected", "--canary\r--injected", "--canary\x00--injected"} {
		p := &plan.RunPlan{
			SchemaVersion: 2, HardwareID: "t4x2", EngineID: "eng-a", EngineKind: "llamacpp", EngineVersion: "v1",
			ModelID: "m-a", StderrSink: "file", PlanSHA256: "abc123",
			Argv: []string{"--host", "127.0.0.1", bad},
		}
		if _, err := supervisor.StageAndStart(context.Background(), client, "kern-1", p, bundle, supervisor.StageConfig{
			RemoteDir: t.TempDir(),
		}); err == nil {
			t.Fatalf("StageAndStart accepted unsafe argv %q", bad)
		}
	}
	if execCalls != 0 {
		t.Fatalf("expected 0 remote calls for unsafe argv, got %d", execCalls)
	}
}

func TestSupervisorLocalFailClosedEmptySHA256(t *testing.T) {
	engineBody := []byte("#!/usr/bin/env bash\ntrap 'exit 0' TERM INT\nwhile true; do sleep 0.1; done\n")

	t.Run("empty_engine_binary_sha256_fails", func(t *testing.T) {
		env := newLocalSupervisorEnv(t)
		stageLocalInputs(t, env, 0o666, engineBody, "")
		planPath := filepath.Join(env.remoteDir, "plan.env")
		raw, _ := os.ReadFile(planPath)
		mutated := strings.Replace(string(raw), "ENGINE_BINARY_SHA256='"+testSHA256Hex(engineBody)+"'", "ENGINE_BINARY_SHA256=''", 1)
		if err := os.WriteFile(planPath, []byte(mutated), 0o600); err != nil {
			t.Fatal(err)
		}
		out, err := runLocalSupervisor(t, env)
		if err == nil {
			t.Fatalf("expected failure on empty ENGINE_BINARY_SHA256\n%s", out)
		}
		bs := readLocalBootState(t, env.remoteDir)
		if bs.State != "FAILED" || !strings.Contains(bs.Error, "engine binary sha256 mismatch") {
			t.Fatalf("unexpected boot state: %+v\n%s", bs, out)
		}
	})

	t.Run("empty_model_sha256_in_sha256_mode_fails", func(t *testing.T) {
		env := newLocalSupervisorEnv(t)
		stageLocalInputs(t, env, 0o666, engineBody, "")
		planPath := filepath.Join(env.remoteDir, "plan.env")
		raw, _ := os.ReadFile(planPath)
		modelSHA := testSHA256Hex([]byte("GGUF-LOCAL-MODEL-DATA"))
		mutated := strings.Replace(string(raw), "MODEL_SHA256='"+modelSHA+"'", "MODEL_SHA256=''", 1)
		if err := os.WriteFile(planPath, []byte(mutated), 0o600); err != nil {
			t.Fatal(err)
		}
		out, err := runLocalSupervisor(t, env)
		if err == nil {
			t.Fatalf("expected failure on empty MODEL_SHA256 in sha256 mode\n%s", out)
		}
		bs := readLocalBootState(t, env.remoteDir)
		if bs.State != "FAILED" || !strings.Contains(bs.Error, "model verification failed") {
			t.Fatalf("unexpected boot state: %+v\n%s", bs, out)
		}
	})

	t.Run("fast_size_magic_still_works_without_model_sha256", func(t *testing.T) {
		env := newLocalSupervisorEnv(t)
		stageLocalInputs(t, env, 0o666, engineBody, "")
		planPath := filepath.Join(env.remoteDir, "plan.env")
		raw, _ := os.ReadFile(planPath)
		modelSHA := testSHA256Hex([]byte("GGUF-LOCAL-MODEL-DATA"))
		mutated := strings.Replace(string(raw), "MODEL_VERIFY_MODE='sha256'", "MODEL_VERIFY_MODE='fast_size_magic'", 1)
		mutated = strings.Replace(mutated, "MODEL_SHA256='"+modelSHA+"'", "MODEL_SHA256=''", 1)
		mutated = strings.Replace(mutated, "MODEL_MAGIC_HEX=''", "MODEL_MAGIC_HEX='47475546'", 1)
		if err := os.WriteFile(planPath, []byte(mutated), 0o600); err != nil {
			t.Fatal(err)
		}
		out, err := runLocalSupervisor(t, env)
		if err != nil {
			t.Fatalf("fast_size_magic should still pass without MODEL_SHA256: %v\n%s", err, out)
		}
		bs := readLocalBootState(t, env.remoteDir)
		t.Cleanup(func() { killBootProcesses(bs) })
		if bs.State != "READY" {
			t.Fatalf("unexpected boot state: %+v\n%s", bs, out)
		}
	})
}

func TestSupervisorLocalRejectsPathTraversalAndNonHTTPSDownloads(t *testing.T) {
	engineBody := []byte("#!/usr/bin/env bash\ntrap 'exit 0' TERM INT\nwhile true; do sleep 0.1; done\n")

	traversalCases := []struct {
		name  string
		field string
		value string
	}{
		{"engine_bin_dotdot", "ENGINE_INPUT_BIN", "../../tmp/canary-engine"},
		{"engine_bin_leading_slash", "ENGINE_INPUT_BIN", "/etc/passwd"},
		{"engine_archive_dotdot", "ENGINE_INPUT_ARCHIVE", "datasets/../../tmp/canary.tar.gz"},
		{"model_input_dotdot", "MODEL_INPUT_PATH", "../../tmp/canary.gguf"},
		{"model_input_leading_slash", "MODEL_INPUT_PATH", "/etc/passwd"},
	}
	for _, tc := range traversalCases {
		t.Run(tc.name, func(t *testing.T) {
			env := newLocalSupervisorEnv(t)
			stageLocalInputs(t, env, 0o666, engineBody, "")
			planPath := filepath.Join(env.remoteDir, "plan.env")
			raw, _ := os.ReadFile(planPath)
			lines := strings.Split(string(raw), "\n")
			for i, l := range lines {
				if strings.HasPrefix(l, tc.field+"=") {
					lines[i] = fmt.Sprintf("%s='%s'", tc.field, tc.value)
				}
			}
			if err := os.WriteFile(planPath, []byte(strings.Join(lines, "\n")), 0o600); err != nil {
				t.Fatal(err)
			}
			out, err := runLocalSupervisor(t, env)
			if err == nil {
				t.Fatalf("expected failure for %s=%q\n%s", tc.field, tc.value, out)
			}
			bs := readLocalBootState(t, env.remoteDir)
			if bs.State != "FAILED" || !strings.Contains(bs.Error, "invalid kaggle input path") {
				t.Fatalf("unexpected boot state for %s=%q: %+v\n%s", tc.field, tc.value, bs, out)
			}
		})
	}

	t.Run("real_curl_rejects_file_url", func(t *testing.T) {
		realCurl, err := exec.LookPath("curl")
		if err != nil {
			t.Skip("curl not installed")
		}
		env := newLocalSupervisorEnv(t)
		// Remove stub curl so supervisor.sh invokes real curl for the download.
		_ = os.Remove(filepath.Join(env.binDir, "curl"))
		if err := os.Symlink(realCurl, filepath.Join(env.binDir, "curl")); err != nil {
			t.Fatal(err)
		}
		canaryArc := filepath.Join(env.root, "canary-engine.tar.gz")
		if err := os.WriteFile(canaryArc, []byte("not-a-valid-tar"), 0o644); err != nil {
			t.Fatal(err)
		}
		planEnv := fmt.Sprintf(`PLAN_SHA256='plan1'
HARDWARE_ID='t4x2'
ENGINE_ID='eng-a'
ENGINE_VERSION='v1'
MODEL_ID='m-a'
HEALTH_PATH='/health'
HEALTH_TIMEOUT_S='5'
ENGINE_PORT='8080'
ENGINE_BIN_NAME='llama-server'
ENGINE_INPUT_BIN=''
ENGINE_INPUT_ARCHIVE=''
ENGINE_HF_URL='file://%s'
ENGINE_ARCHIVE_SHA256=''
ENGINE_BINARY_SHA256=''
MODEL_FILE_NAME='m.gguf'
MODEL_INPUT_PATH=''
MODEL_HF_URL=''
MODEL_VERIFY_MODE='sha256'
MODEL_SHA256=''
MODEL_SIZE_BYTES='0'
MODEL_MAGIC_HEX=''
`, canaryArc)
		if err := os.WriteFile(filepath.Join(env.remoteDir, "plan.env"), []byte(planEnv), 0o600); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(env.remoteDir, "argv"), []byte("--host\n127.0.0.1\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		out, err := runLocalSupervisor(t, env)
		if err == nil {
			t.Fatalf("expected real curl to reject file:// URL\n%s", out)
		}
		bs := readLocalBootState(t, env.remoteDir)
		if bs.State != "FAILED" || !strings.Contains(bs.Error, "engine download failed") {
			t.Fatalf("unexpected boot state for file:// URL: %+v\n%s", bs, out)
		}
	})
}
