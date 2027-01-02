package preflight

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/probe"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

const (
	testJWE = "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..iv1234567890.ciphertext9876543210.tag1234"
	testURL = "https://kkb-production.jupyter-proxy.kaggle.net/k/12345678/" + testJWE + "/proxy"
)

func repoConfigsDir(t *testing.T) string {
	t.Helper()
	wd, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	dir := filepath.Join(wd, "..", "..", "configs")
	if _, err := os.Stat(filepath.Join(dir, "defaults.json")); err != nil {
		t.Fatalf("repo configs dir not found at %s: %v", dir, err)
	}
	return dir
}

func makeExecutable(t *testing.T, dir, name string) string {
	t.Helper()
	p := filepath.Join(dir, name)
	if err := os.WriteFile(p, []byte("#!/bin/sh\nexit 0\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	return p
}

func findCheck(t *testing.T, rep Report, name string) Check {
	t.Helper()
	for _, c := range rep.Checks {
		if c.Name == name {
			return c
		}
	}
	t.Fatalf("check %q not found in report: %+v", name, rep.Checks)
	return Check{}
}

func baseValidOptions(t *testing.T) Options {
	t.Helper()
	tmp := t.TempDir()
	vmBin := makeExecutable(t, tmp, "kgrun-vm")
	urlPath := filepath.Join(tmp, "kgrun.url")
	if err := os.WriteFile(urlPath, []byte(testURL+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	piDir := filepath.Join(tmp, "pi-agent")
	return Options{
		ConfigsDir:     repoConfigsDir(t),
		PiDir:          piDir,
		HomeDir:        tmp,
		LocateVMBin:    func() (string, error) { return vmBin, nil },
		RuntimeURLPath: func() string { return urlPath },
		EnvURL:         func() string { return "" },
		LookPath: func(name string) (string, error) {
			if name == "xclip" {
				return "/usr/bin/xclip", nil
			}
			return "", errors.New("not found")
		},
		WaylandDisplay: func() string { return "" },
	}
}

func TestRunAllLocalPassAndReadOnly(t *testing.T) {
	opts := baseValidOptions(t)
	rep := Run(context.Background(), opts)

	if !rep.OK {
		t.Fatalf("expected OK=true, got false: %+v", rep)
	}
	if rep.Status != StatusPass {
		t.Fatalf("expected status PASS, got %s", rep.Status)
	}
	if len(rep.Checks) != 5 {
		t.Fatalf("expected 5 local checks, got %d", len(rep.Checks))
	}
	for _, name := range []string{"configs", "vm_bin", "runtime_url", "clipboard", "agent_settings"} {
		c := findCheck(t, rep, name)
		if c.Status != StatusPass {
			t.Errorf("check %s = %s (%s), want PASS", name, c.Status, c.Detail)
		}
	}
	// Verify read-only: PiDir must NOT have been created.
	if _, err := os.Stat(opts.PiDir); !os.IsNotExist(err) {
		t.Fatalf("preflight mutated filesystem: %s was created", opts.PiDir)
	}
	// Verify zero raw URL or JWE token leakage in text and JSON output.
	assertNoSecrets(t, rep)
}

func TestConfigsCheckFailure(t *testing.T) {
	opts := baseValidOptions(t)
	opts.ConfigsDir = t.TempDir() // no defaults.json
	rep := Run(context.Background(), opts)

	if rep.OK || rep.Status != StatusFail {
		t.Fatalf("expected FAIL when defaults.json missing, got ok=%v status=%s", rep.OK, rep.Status)
	}
	c := findCheck(t, rep, "configs")
	if c.Status != StatusFail {
		t.Fatalf("expected configs FAIL, got %s", c.Status)
	}
	if !strings.Contains(c.Remediation, "--configs-dir") {
		t.Fatalf("expected remediation to mention --configs-dir, got %q", c.Remediation)
	}
}

func TestVMBinCheckFailures(t *testing.T) {
	t.Run("missing", func(t *testing.T) {
		opts := baseValidOptions(t)
		opts.LocateVMBin = func() (string, error) {
			return "", errors.New("kgrun-vm not found at /tmp/kgrun-vm: no such file")
		}
		rep := Run(context.Background(), opts)
		if rep.OK {
			t.Fatal("expected OK=false when kgrun-vm missing")
		}
		c := findCheck(t, rep, "vm_bin")
		if c.Status != StatusFail || !strings.Contains(c.Remediation, "make kgrun-vm") {
			t.Fatalf("unexpected vm_bin check: %+v", c)
		}
	})

	t.Run("not_executable", func(t *testing.T) {
		opts := baseValidOptions(t)
		opts.LocateVMBin = func() (string, error) {
			return "", errors.New("kgrun-vm at /tmp/kgrun-vm is not executable")
		}
		rep := Run(context.Background(), opts)
		if rep.OK {
			t.Fatal("expected OK=false when kgrun-vm not executable")
		}
		c := findCheck(t, rep, "vm_bin")
		if c.Status != StatusFail || !strings.Contains(c.Remediation, "chmod +x /tmp/kgrun-vm") {
			t.Fatalf("unexpected vm_bin check: %+v", c)
		}
	})
}

func TestRuntimeURLCheckCases(t *testing.T) {
	t.Run("missing_warns_local_only", func(t *testing.T) {
		opts := baseValidOptions(t)
		opts.RuntimeURLPath = func() string { return filepath.Join(t.TempDir(), "nonexistent.url") }
		opts.EnvURL = func() string { return "" }
		rep := Run(context.Background(), opts)
		if !rep.OK {
			t.Fatalf("expected OK=true when URL missing in local-only mode: %+v", rep)
		}
		if rep.Status != StatusWarn {
			t.Fatalf("expected overall status WARN, got %s", rep.Status)
		}
		c := findCheck(t, rep, "runtime_url")
		if c.Status != StatusWarn || !strings.Contains(c.Remediation, "kgrun save-url") {
			t.Fatalf("unexpected runtime_url check: %+v", c)
		}
	})

	t.Run("unsafe_permissions_fails", func(t *testing.T) {
		opts := baseValidOptions(t)
		badFile := filepath.Join(t.TempDir(), "kgrun.url")
		if err := os.WriteFile(badFile, []byte(testURL+"\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		opts.RuntimeURLPath = func() string { return badFile }
		rep := Run(context.Background(), opts)
		if rep.OK {
			t.Fatal("expected OK=false for 0644 runtime URL file")
		}
		c := findCheck(t, rep, "runtime_url")
		if c.Status != StatusFail || !strings.Contains(c.Remediation, "chmod 0600 "+badFile) {
			t.Fatalf("unexpected runtime_url check: %+v", c)
		}
		assertNoSecrets(t, rep)
	})

	t.Run("symlink_fails", func(t *testing.T) {
		opts := baseValidOptions(t)
		tmp := t.TempDir()
		realFile := filepath.Join(tmp, "real.url")
		if err := os.WriteFile(realFile, []byte(testURL+"\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		linkFile := filepath.Join(tmp, "kgrun.url")
		if err := os.Symlink(realFile, linkFile); err != nil {
			t.Fatal(err)
		}
		opts.RuntimeURLPath = func() string { return linkFile }
		rep := Run(context.Background(), opts)
		if rep.OK {
			t.Fatal("expected OK=false for symlink runtime URL file")
		}
		c := findCheck(t, rep, "runtime_url")
		if c.Status != StatusFail || !strings.Contains(c.Detail, "symlink") {
			t.Fatalf("unexpected runtime_url check: %+v", c)
		}
		assertNoSecrets(t, rep)
	})

	t.Run("env_var_valid", func(t *testing.T) {
		opts := baseValidOptions(t)
		opts.RuntimeURLPath = func() string { return filepath.Join(t.TempDir(), "missing.url") }
		opts.EnvURL = func() string { return testURL }
		rep := Run(context.Background(), opts)
		if !rep.OK {
			t.Fatalf("expected OK=true for valid KAGGLE_JUPYTER_URL: %+v", rep)
		}
		c := findCheck(t, rep, "runtime_url")
		if c.Status != StatusPass {
			t.Fatalf("expected runtime_url PASS, got %+v", c)
		}
		assertNoSecrets(t, rep)
	})

	t.Run("env_var_invalid", func(t *testing.T) {
		opts := baseValidOptions(t)
		opts.RuntimeURLPath = func() string { return filepath.Join(t.TempDir(), "missing.url") }
		opts.EnvURL = func() string { return "https://example.com/not-kaggle" }
		rep := Run(context.Background(), opts)
		if rep.OK {
			t.Fatal("expected OK=false for invalid KAGGLE_JUPYTER_URL")
		}
		c := findCheck(t, rep, "runtime_url")
		if c.Status != StatusFail {
			t.Fatalf("expected runtime_url FAIL, got %+v", c)
		}
	})
}

func TestClipboardCheckCases(t *testing.T) {
	t.Run("missing_warns_with_stdin_note", func(t *testing.T) {
		opts := baseValidOptions(t)
		opts.LookPath = func(string) (string, error) { return "", errors.New("not found") }
		rep := Run(context.Background(), opts)
		if !rep.OK {
			t.Fatalf("expected OK=true when clipboard tool missing: %+v", rep)
		}
		c := findCheck(t, rep, "clipboard")
		if c.Status != StatusWarn {
			t.Fatalf("expected clipboard WARN, got %+v", c)
		}
		if !strings.Contains(strings.ToLower(c.Detail), "stdin") {
			t.Fatalf("expected detail to note stdin piping remains available, got %q", c.Detail)
		}
		if c.Remediation == "" {
			t.Fatal("expected non-empty install hint remediation")
		}
	})

	t.Run("wayland_prefers_wl_paste", func(t *testing.T) {
		opts := baseValidOptions(t)
		opts.WaylandDisplay = func() string { return "wayland-0" }
		opts.LookPath = func(name string) (string, error) {
			return "/usr/bin/" + name, nil
		}
		rep := Run(context.Background(), opts)
		c := findCheck(t, rep, "clipboard")
		if c.Status != StatusPass || !strings.Contains(c.Detail, "wl-paste") {
			t.Fatalf("expected wl-paste on Wayland, got %+v", c)
		}
	})
}

func TestAgentSettingsCheckCases(t *testing.T) {
	t.Run("malformed_models_json_warns", func(t *testing.T) {
		opts := baseValidOptions(t)
		piDir := t.TempDir()
		modelsPath := filepath.Join(piDir, "models.json")
		if err := os.WriteFile(modelsPath, []byte("{not-json"), 0o600); err != nil {
			t.Fatal(err)
		}
		opts.PiDir = piDir
		rep := Run(context.Background(), opts)
		if !rep.OK {
			t.Fatalf("expected OK=true (warning only) for malformed models.json: %+v", rep)
		}
		c := findCheck(t, rep, "agent_settings")
		if c.Status != StatusWarn || !strings.Contains(c.Detail, "malformed JSON") {
			t.Fatalf("unexpected agent_settings check: %+v", c)
		}
	})

	t.Run("unwritable_models_json_warns", func(t *testing.T) {
		opts := baseValidOptions(t)
		piDir := t.TempDir()
		modelsPath := filepath.Join(piDir, "models.json")
		if err := os.WriteFile(modelsPath, []byte(`{"providers":{}}`), 0o400); err != nil {
			t.Fatal(err)
		}
		opts.PiDir = piDir
		rep := Run(context.Background(), opts)
		if !rep.OK {
			t.Fatalf("expected OK=true (warning only) for unwritable models.json: %+v", rep)
		}
		c := findCheck(t, rep, "agent_settings")
		if c.Status != StatusWarn || !strings.Contains(c.Remediation, "chmod u+w") {
			t.Fatalf("unexpected agent_settings check: %+v", c)
		}
	})

	t.Run("malformed_t3_settings_warns", func(t *testing.T) {
		opts := baseValidOptions(t)
		tmp := t.TempDir()
		t3Path := filepath.Join(tmp, "settings.json")
		if err := os.WriteFile(t3Path, []byte("{bad"), 0o600); err != nil {
			t.Fatal(err)
		}
		opts.PiDir = ""
		opts.ModelsFile = ""
		opts.HomeDir = tmp
		opts.T3SettingsFile = t3Path
		t.Setenv("PI_MODELS_FILE", "")
		t.Setenv("PI_CODING_AGENT_DIR", "")
		rep := Run(context.Background(), opts)
		if !rep.OK {
			t.Fatalf("expected OK=true (warning only) for malformed T3 settings: %+v", rep)
		}
		c := findCheck(t, rep, "agent_settings")
		if c.Status != StatusWarn || !strings.Contains(c.Detail, "T3 settings") {
			t.Fatalf("unexpected agent_settings check: %+v", c)
		}
	})
}

func TestRemoteProbeCasesAndScrubbing(t *testing.T) {
	sec, err := secreturl.Parse(testURL)
	if err != nil {
		t.Fatal(err)
	}

	t.Run("healthy_remote", func(t *testing.T) {
		opts := baseValidOptions(t)
		opts.Remote = true
		opts.ResolveURL = func(secreturl.ResolveOptions) (*secreturl.SecretURL, error) { return sec, nil }
		opts.RunProbe = func(context.Context, *secreturl.SecretURL, time.Duration) probe.Report {
			return probe.Report{
				OK:      true,
				Class:   probe.ClassOK,
				Kernels: probe.CheckResult{OK: true, Status: http.StatusOK, Class: probe.ClassOK},
				Health:  probe.CheckResult{OK: true, Status: http.StatusOK, Class: probe.ClassOK},
				Boot:    &probe.BootState{State: "READY", PID: 4242, PlanSHA256: "abcdef1234567890"},
			}
		}
		rep := Run(context.Background(), opts)
		if !rep.OK || rep.Status != StatusPass {
			t.Fatalf("expected PASS for healthy remote, got %+v", rep)
		}
		if rep.Remote == nil || !rep.Remote.OK || rep.Remote.Boot == nil {
			t.Fatalf("expected Remote probe report populated, got %+v", rep.Remote)
		}
		for _, name := range []string{"remote_kernels", "remote_health", "remote_boot"} {
			if c := findCheck(t, rep, name); c.Status != StatusPass {
				t.Errorf("%s = %s, want PASS", name, c.Status)
			}
		}
		assertNoSecrets(t, rep)
	})

	t.Run("kernels_ok_engine_not_started_warns", func(t *testing.T) {
		opts := baseValidOptions(t)
		opts.Remote = true
		opts.ResolveURL = func(secreturl.ResolveOptions) (*secreturl.SecretURL, error) { return sec, nil }
		opts.RunProbe = func(context.Context, *secreturl.SecretURL, time.Duration) probe.Report {
			return probe.Report{
				OK:      false,
				Class:   probe.ClassUpstreamUnavailable,
				Kernels: probe.CheckResult{OK: true, Status: http.StatusOK, Class: probe.ClassOK},
				Health:  probe.CheckResult{OK: false, Status: http.StatusBadGateway, Class: probe.ClassUpstreamUnavailable, Error: "Bad Gateway"},
				Boot:    nil,
			}
		}
		rep := Run(context.Background(), opts)
		if !rep.OK || rep.Status != StatusWarn {
			t.Fatalf("expected OK=true WARN when kernels reachable but engine not started: %+v", rep)
		}
		if c := findCheck(t, rep, "remote_kernels"); c.Status != StatusPass {
			t.Errorf("remote_kernels = %s, want PASS", c.Status)
		}
		if c := findCheck(t, rep, "remote_health"); c.Status != StatusWarn {
			t.Errorf("remote_health = %s, want WARN", c.Status)
		}
		if c := findCheck(t, rep, "remote_boot"); c.Status != StatusWarn {
			t.Errorf("remote_boot = %s, want WARN", c.Status)
		}
	})

	t.Run("secret_scrubbed_from_remote_errors", func(t *testing.T) {
		opts := baseValidOptions(t)
		opts.Remote = true
		opts.ResolveURL = func(secreturl.ResolveOptions) (*secreturl.SecretURL, error) { return sec, nil }
		opts.RunProbe = func(context.Context, *secreturl.SecretURL, time.Duration) probe.Report {
			return probe.Report{
				OK:      false,
				Class:   probe.ClassTransport,
				Kernels: probe.CheckResult{OK: false, Class: probe.ClassTransport, Error: "Get " + testURL + "/api/kernels: dial tcp timeout"},
				Health:  probe.CheckResult{OK: false, Class: probe.ClassTransport, Error: "token leak " + testJWE},
			}
		}
		rep := Run(context.Background(), opts)
		if rep.OK {
			t.Fatal("expected OK=false on remote transport failure")
		}
		assertNoSecrets(t, rep)
	})

	t.Run("missing_url_fails_remote", func(t *testing.T) {
		opts := baseValidOptions(t)
		opts.Remote = true
		opts.RuntimeURLPath = func() string { return filepath.Join(t.TempDir(), "missing.url") }
		opts.ResolveURL = func(secreturl.ResolveOptions) (*secreturl.SecretURL, error) {
			return nil, secreturl.ErrMissingEnvVar
		}
		rep := Run(context.Background(), opts)
		if rep.OK {
			t.Fatal("expected OK=false when --remote has no URL")
		}
		c := findCheck(t, rep, "remote_probe")
		if c.Status != StatusFail {
			t.Fatalf("expected remote_probe FAIL, got %+v", c)
		}
	})
}

func assertNoSecrets(t *testing.T, rep Report) {
	t.Helper()
	var textBuf bytes.Buffer
	if err := FormatText(&textBuf, rep); err != nil {
		t.Fatalf("FormatText failed: %v", err)
	}
	rawJSON, err := json.Marshal(rep)
	if err != nil {
		t.Fatalf("json.Marshal failed: %v", err)
	}
	for label, payload := range map[string]string{"text": textBuf.String(), "json": string(rawJSON)} {
		if strings.Contains(payload, testJWE) {
			t.Fatalf("%s output leaked JWE token:\n%s", label, payload)
		}
		if strings.Contains(payload, testURL) {
			t.Fatalf("%s output leaked raw Kaggle URL:\n%s", label, payload)
		}
	}
}
