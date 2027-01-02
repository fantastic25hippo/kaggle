package main

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/preflight"
)

func setupCheckEnv(t *testing.T) (configsDir, vmBin, urlFile, piDir string) {
	t.Helper()
	wd, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	configsDir = filepath.Join(wd, "..", "..", "configs")
	tmp := t.TempDir()
	vmBin = filepath.Join(tmp, "kgrun-vm")
	if err := os.WriteFile(vmBin, []byte("#!/bin/sh\nexit 0\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	urlFile = filepath.Join(tmp, "kgrun.url")
	piDir = filepath.Join(tmp, "pi-agent")

	t.Setenv("KGRUN_VM_BIN", vmBin)
	t.Setenv("KGRUN_URL_FILE", urlFile)
	t.Setenv("KAGGLE_JUPYTER_URL", "")
	t.Setenv("PI_MODELS_FILE", "")
	t.Setenv("T3_SETTINGS_FILE", "")
	return configsDir, vmBin, urlFile, piDir
}

func TestKgrunCheckHelp(t *testing.T) {
	code, out, errLog := runKgrunCaptured(t, []string{"kgrun", "--help"})
	if code != 0 || errLog != "" {
		t.Fatalf("kgrun --help code=%d err=%q", code, errLog)
	}
	if !strings.Contains(out, "check") {
		t.Fatalf("kgrun --help missing check command:\n%s", out)
	}

	code, out, errLog = runKgrunCaptured(t, []string{"kgrun", "check", "--help"})
	if code != 0 || errLog != "" {
		t.Fatalf("kgrun check --help code=%d err=%q", code, errLog)
	}
	for _, flagName := range []string{"-json", "-remote", "-configs-dir", "-pi-dir", "-timeout", "-read-stdin"} {
		if !strings.Contains(out, flagName) {
			t.Fatalf("kgrun check --help missing %s:\n%s", flagName, out)
		}
	}
}

func TestKgrunCheckInvalidFlagsExit2(t *testing.T) {
	cases := [][]string{
		{"kgrun", "check", "--bogus-flag"},
		{"kgrun", "check", "unexpected-arg"},
		{"kgrun", "check", "--timeout", "0s"},
		{"kgrun", "check", "https://kkb.kaggle.net/k/1/jwe/proxy"},
	}
	for _, args := range cases {
		code, _, _ := runKgrunCaptured(t, args)
		if code != 2 {
			t.Fatalf("args %v exited %d, want 2", args, code)
		}
	}
}

func TestKgrunCheckLocalNoURLWarnsAndExitsZero(t *testing.T) {
	configsDir, _, _, piDir := setupCheckEnv(t)

	code, out, errLog := runKgrunCaptured(t, []string{
		"kgrun", "check",
		"--configs-dir", configsDir,
		"--pi-dir", piDir,
	})
	if code != 0 {
		t.Fatalf("expected exit 0, got %d (out=%q err=%q)", code, out, errLog)
	}
	if !strings.Contains(out, "[PASS] configs:") || !strings.Contains(out, "[PASS] vm_bin:") {
		t.Fatalf("expected PASS lines for configs and vm_bin:\n%s", out)
	}
	if !strings.Contains(out, "[WARN] runtime_url:") {
		t.Fatalf("expected WARN line for missing runtime_url:\n%s", out)
	}
	if !strings.Contains(out, "fix:") {
		t.Fatalf("expected remediation fix line in output:\n%s", out)
	}
}

func TestKgrunCheckFailuresExitOne(t *testing.T) {
	t.Run("missing_configs", func(t *testing.T) {
		_, _, _, piDir := setupCheckEnv(t)
		code, out, _ := runKgrunCaptured(t, []string{
			"kgrun", "check",
			"--configs-dir", t.TempDir(),
			"--pi-dir", piDir,
		})
		if code != 1 {
			t.Fatalf("expected exit 1, got %d (out=%q)", code, out)
		}
		if !strings.Contains(out, "[FAIL] configs:") {
			t.Fatalf("expected FAIL configs line:\n%s", out)
		}
	})

	t.Run("unsafe_runtime_url_perms", func(t *testing.T) {
		configsDir, _, urlFile, piDir := setupCheckEnv(t)
		const jwe = "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..iv111.ct222.tag333"
		rawURL := "https://kkb.kaggle.net/k/42/" + jwe + "/proxy"
		if err := os.WriteFile(urlFile, []byte(rawURL+"\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		code, out, _ := runKgrunCaptured(t, []string{
			"kgrun", "check",
			"--configs-dir", configsDir,
			"--pi-dir", piDir,
		})
		if code != 1 {
			t.Fatalf("expected exit 1 for 0644 url file, got %d (out=%q)", code, out)
		}
		if !strings.Contains(out, "chmod 0600") {
			t.Fatalf("expected chmod 0600 fix hint:\n%s", out)
		}
		if strings.Contains(out, jwe) || strings.Contains(out, rawURL) {
			t.Fatalf("output leaked raw URL or JWE:\n%s", out)
		}
	})
}

func TestKgrunCheckJSONAndRemote(t *testing.T) {
	configsDir, _, urlFile, piDir := setupCheckEnv(t)
	const jwe = "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..iv999.ct888.tag777"
	const prefix = "/k/99/" + jwe + "/proxy"

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case prefix + "/api/kernels":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`[]`))
		case prefix + "/proxy/8080/health":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"status":"ok"}`))
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	rawURL := srv.URL + prefix
	if err := os.WriteFile(urlFile, []byte(rawURL+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	code, out, errLog := runKgrunCaptured(t, []string{
		"kgrun", "check",
		"--json",
		"--remote",
		"--configs-dir", configsDir,
		"--pi-dir", piDir,
		"--timeout", "5s",
	})
	if code != 0 {
		t.Fatalf("expected exit 0, got %d (out=%q err=%q)", code, out, errLog)
	}
	if strings.Contains(out, jwe) || strings.Contains(out, rawURL) {
		t.Fatalf("JSON output leaked raw URL or JWE:\n%s", out)
	}

	var rep preflight.Report
	if err := json.Unmarshal([]byte(out), &rep); err != nil {
		t.Fatalf("invalid JSON output: %v\n%s", err, out)
	}
	if !rep.OK {
		t.Fatalf("expected rep.OK=true, got false: %+v", rep)
	}
	if rep.Remote == nil || !rep.Remote.Kernels.OK || !rep.Remote.Health.OK {
		t.Fatalf("expected remote kernels and health OK, got %+v", rep.Remote)
	}
	// Verify all required JSON keys exist on every check object.
	var rawDoc map[string]any
	if err := json.Unmarshal([]byte(out), &rawDoc); err != nil {
		t.Fatal(err)
	}
	checksSlice, ok := rawDoc["checks"].([]any)
	if !ok || len(checksSlice) < 7 {
		t.Fatalf("expected >=7 checks (5 local + remote), got %v", rawDoc["checks"])
	}
	for _, item := range checksSlice {
		m, ok := item.(map[string]any)
		if !ok {
			t.Fatalf("check item is not object: %T", item)
		}
		for _, key := range []string{"name", "status", "detail", "remediation"} {
			if _, exists := m[key]; !exists {
				t.Errorf("check %v missing JSON key %q", m["name"], key)
			}
		}
	}
}
