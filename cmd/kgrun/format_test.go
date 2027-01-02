package main

import (
	"bytes"
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/collect"
	"github.com/fantastic25hippo/kaggle/internal/config"
	"github.com/fantastic25hippo/kaggle/internal/probe"
	"github.com/fantastic25hippo/kaggle/internal/qualify"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

func TestReadableTextFormatters(t *testing.T) {
	t.Run("up", func(t *testing.T) {
		var buf bytes.Buffer
		err := writeUpText(&buf, upResponse{
			Ready: true, Listen: "127.0.0.1:18080", ModelID: "model-a", EngineID: "eng-a",
			HardwareID: "hw-a", Bootstrapped: true, LocalBound: true, UpstreamReady: true,
			V1ModelsReady: true, PiSynced: true, UpTimingsMS: upTimingsMS{TotalMS: 420},
		})
		if err != nil {
			t.Fatal(err)
		}
		got := buf.String()
		for _, want := range []string{"Status: ready", "Listen: 127.0.0.1:18080", "Model: model-a", "Pi config: synced", "420ms"} {
			if !strings.Contains(got, want) {
				t.Errorf("up text missing %q:\n%s", want, got)
			}
		}
	})

	t.Run("probe", func(t *testing.T) {
		var buf bytes.Buffer
		err := writeProbeText(&buf, probe.Report{
			OK: true, Class: probe.ClassOK,
			Kernels: probe.CheckResult{OK: true, Status: http.StatusOK, Class: probe.ClassOK},
			Health:  probe.CheckResult{OK: true, Status: http.StatusOK, Class: probe.ClassOK},
			Boot:    &probe.BootState{State: "READY", PID: 1234},
		})
		if err != nil {
			t.Fatal(err)
		}
		got := buf.String()
		for _, want := range []string{"Probe: ok", "Kernels: ok http=200", "Health: ok http=200", "Boot: state=READY pid=1234"} {
			if !strings.Contains(got, want) {
				t.Errorf("probe text missing %q:\n%s", want, got)
			}
		}
	})

	t.Run("status", func(t *testing.T) {
		var buf bytes.Buffer
		err := writeStatusText(&buf, statusReport{
			LocalProxy: localProxyStatus{
				Listen: "127.0.0.1:18080", PID: 99, Alive: true, Reachable: true, HealthStatus: http.StatusOK,
			},
			RemoteKernelsCount: 1,
		})
		if err != nil {
			t.Fatal(err)
		}
		got := buf.String()
		for _, want := range []string{"Local proxy: healthy", "pid=99", "Remote kernels: 1"} {
			if !strings.Contains(got, want) {
				t.Errorf("status text missing %q:\n%s", want, got)
			}
		}
	})

	t.Run("stop", func(t *testing.T) {
		var buf bytes.Buffer
		err := writeStopText(&buf, stopResult{
			Stopped: true, KilledEngine: true, HealthDown: true, StoppedProxy: true,
			KernelsDeleted: 1, ServerShutdown: true, VRAMUsedMiB: []int{120, 118},
		})
		if err != nil {
			t.Fatal(err)
		}
		got := buf.String()
		for _, want := range []string{"Stop: stopped", "killed=true", "VRAM MiB: 120, 118"} {
			if !strings.Contains(got, want) {
				t.Errorf("stop text missing %q:\n%s", want, got)
			}
		}
	})

	t.Run("verify", func(t *testing.T) {
		var buf bytes.Buffer
		err := writeVerifyText(&buf, &qualify.VerifyResult{
			Boot:     &collect.BootArtifact{State: "DRY_RUN", HardwareID: "hw-a", EngineID: "eng-a", ModelID: "model-a"},
			Workload: &qualify.WorkloadArtifact{SuiteID: "suite-a", Gates: qualify.WorkloadGates{OverallPass: true}},
		})
		if err != nil {
			t.Fatal(err)
		}
		got := buf.String()
		for _, want := range []string{"Boot: state=DRY_RUN", "Workload: pass (suite=suite-a)"} {
			if !strings.Contains(got, want) {
				t.Errorf("verify text missing %q:\n%s", want, got)
			}
		}
	})

	t.Run("qualify", func(t *testing.T) {
		var buf bytes.Buffer
		err := writeQualifyText(&buf, map[string]any{
			"ok":            true,
			"phase_profile": "phase2",
			"model":         "model-a",
			"receipt_path":  "/tmp/receipt.json",
		})
		if err != nil {
			t.Fatal(err)
		}
		got := buf.String()
		for _, want := range []string{"Qualify: ok=true", "phase_profile: phase2", "receipt_path: /tmp/receipt.json"} {
			if !strings.Contains(got, want) {
				t.Errorf("qualify text missing %q:\n%s", want, got)
			}
		}
	})

	t.Run("export-pi", func(t *testing.T) {
		var buf bytes.Buffer
		err := writePiExportText(&buf, &config.PiProviderConfig{
			BaseURL: "http://127.0.0.1:18080/v1",
			API:     "openai-completions",
			Models: []config.PiModel{
				{ID: "model-a", Name: "Model A", ContextWindow: 65536, MaxTokens: 16384, Reasoning: true},
			},
		})
		if err != nil {
			t.Fatal(err)
		}
		got := buf.String()
		for _, want := range []string{"Base URL: http://127.0.0.1:18080/v1", "model-a", "Model A", "65536"} {
			if !strings.Contains(got, want) {
				t.Errorf("export-pi text missing %q:\n%s", want, got)
			}
		}
	})
}

func TestSaveURLAndModelsJSONToggle(t *testing.T) {
	cfgDir := t.TempDir()
	writeSyncPiTestConfigs(t, cfgDir)

	t.Run("save-url_json_false_and_true", func(t *testing.T) {
		urlFile := filepath.Join(t.TempDir(), "kgrun.url")
		rawURL := syntheticURL("12345678")
		t.Setenv("KGRUN_URL_FILE", urlFile)
		t.Setenv("XDG_RUNTIME_DIR", "")
		t.Setenv(secreturl.EnvVar, rawURL)

		code, out, errLog := runKgrunCaptured(t, []string{"kgrun", "save-url", "--json=false"})
		if code != 0 || errLog != "" {
			t.Fatalf("save-url --json=false code=%d err=%q", code, errLog)
		}
		if !strings.Contains(out, "Saved Kaggle proxy URL") || strings.Contains(out, rawURL) {
			t.Fatalf("save-url --json=false unexpected output: %q", out)
		}

		t.Setenv(secreturl.EnvVar, rawURL)
		code, out, errLog = runKgrunCaptured(t, []string{"kgrun", "save-url", "--json=true"})
		if code != 0 || errLog != "" {
			t.Fatalf("save-url --json=true code=%d err=%q", code, errLog)
		}
		if strings.TrimSpace(out) != `{"saved":true}` {
			t.Fatalf("save-url --json=true got %q, want {\"saved\":true}", out)
		}
	})

	t.Run("models_export-pi_json_false_and_true", func(t *testing.T) {
		code, out, errLog := runKgrunCaptured(t, []string{"kgrun", "models", "export-pi", "--configs-dir", cfgDir, "--json=false"})
		if code != 0 || errLog != "" {
			t.Fatalf("export-pi --json=false code=%d err=%q", code, errLog)
		}
		if !strings.Contains(out, "Base URL:") || !strings.Contains(out, "model-a") {
			t.Fatalf("export-pi --json=false unexpected output:\n%s", out)
		}

		code, out, errLog = runKgrunCaptured(t, []string{"kgrun", "models", "export-pi", "--configs-dir", cfgDir, "--json=true"})
		if code != 0 || errLog != "" {
			t.Fatalf("export-pi --json=true code=%d err=%q", code, errLog)
		}
		var parsed map[string]any
		if err := json.Unmarshal([]byte(out), &parsed); err != nil {
			t.Fatalf("export-pi --json=true invalid json: %v (%q)", err, out)
		}
	})

	t.Run("models_sync-pi_json_true_and_false", func(t *testing.T) {
		target := filepath.Join(t.TempDir(), "models.json")
		code, out, errLog := runKgrunCaptured(t, []string{"kgrun", "models", "sync-pi", "--configs-dir", cfgDir, "--models-file", target, "--dry-run", "--json=true"})
		if code != 0 || errLog != "" {
			t.Fatalf("sync-pi --json=true code=%d err=%q", code, errLog)
		}
		var parsed syncPiJSONOut
		if err := json.Unmarshal([]byte(out), &parsed); err != nil {
			t.Fatalf("sync-pi --json=true invalid json: %v (%q)", err, out)
		}
		if parsed.ProviderID != "kaggle" || len(parsed.Targets) != 1 || parsed.Targets[0].Status != "dry-run" {
			t.Fatalf("sync-pi --json=true unexpected payload: %+v", parsed)
		}

		code, out, errLog = runKgrunCaptured(t, []string{"kgrun", "models", "sync-pi", "--configs-dir", cfgDir, "--models-file", target, "--dry-run", "--json=false"})
		if code != 0 || errLog != "" {
			t.Fatalf("sync-pi --json=false code=%d err=%q", code, errLog)
		}
		if !strings.Contains(out, "would update") {
			t.Fatalf("sync-pi --json=false unexpected output: %q", out)
		}
	})

	t.Run("verify_dry_run_json_false_and_true", func(t *testing.T) {
		code, out, errLog := runKgrunCaptured(t, []string{"kgrun", "verify", "--configs-dir", cfgDir, "--dry-run", "--json=false"})
		if code != 0 || errLog != "" {
			t.Fatalf("verify --dry-run --json=false code=%d err=%q", code, errLog)
		}
		if !strings.Contains(out, "Boot: state=DRY_RUN") {
			t.Fatalf("verify --dry-run --json=false unexpected output:\n%s", out)
		}

		code, out, errLog = runKgrunCaptured(t, []string{"kgrun", "verify", "--configs-dir", cfgDir, "--dry-run", "--json=true"})
		if code != 0 || errLog != "" {
			t.Fatalf("verify --dry-run --json=true code=%d err=%q", code, errLog)
		}
		var parsed map[string]any
		if err := json.Unmarshal([]byte(out), &parsed); err != nil {
			t.Fatalf("verify --dry-run --json=true invalid json: %v (%q)", err, out)
		}
	})

	t.Run("status_json_false", func(t *testing.T) {
		t.Setenv(secreturl.EnvVar, "")
		t.Setenv("KGRUN_URL_FILE", "")
		t.Setenv("XDG_RUNTIME_DIR", t.TempDir())
		pidPath := filepath.Join(t.TempDir(), "kgrun.pid")
		code, out, _ := runKgrunCaptured(t, []string{"kgrun", "status", "--pidfile", pidPath, "--timeout", "1s", "--json=false"})
		if code != 1 {
			t.Fatalf("status --json=false expected exit 1 without URL/proxy, got %d (out=%q)", code, out)
		}
		if !strings.Contains(out, "Local proxy:") || !strings.Contains(out, "Remote error:") {
			t.Fatalf("status --json=false unexpected output:\n%s", out)
		}
		if _, err := os.Stat(pidPath); !os.IsNotExist(err) {
			t.Fatalf("unexpected pidfile created")
		}
	})
}
