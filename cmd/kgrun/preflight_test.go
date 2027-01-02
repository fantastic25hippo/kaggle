package main

import (
	"bytes"
	"encoding/json"
	"path/filepath"
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

func clearSecretEnv(t *testing.T) {
	t.Helper()
	t.Setenv(secreturl.EnvVar, "")
	t.Setenv("KGRUN_URL_FILE", filepath.Join(t.TempDir(), "missing.url"))
	t.Setenv("XDG_RUNTIME_DIR", t.TempDir())
}

func TestRunUpLocalPreflightBeforeSecretResolve(t *testing.T) {
	clearSecretEnv(t)

	t.Run("unknown_model_lists_valid_ids", func(t *testing.T) {
		code, logOut, rawStderr := captureRunUp(t, []string{"--model", "nonexistent"})
		if code != 2 {
			t.Fatalf("exit=%d want 2 (log=%q rawStderr=%q)", code, logOut, rawStderr)
		}
		if rawStderr != "" {
			t.Fatalf("unexpected raw stderr: %q", rawStderr)
		}
		if !strings.Contains(logOut, "unknown model") || !strings.Contains(logOut, "valid models:") {
			t.Fatalf("expected unknown model with valid models list, got %q", logOut)
		}
		if strings.Contains(logOut, secreturl.EnvVar) {
			t.Fatalf("should fail before secreturl.Resolve, got %q", logOut)
		}
	})

	t.Run("archived_model_reports_archived", func(t *testing.T) {
		code, logOut, _ := captureRunUp(t, []string{"--model", "mellum-2.1-12b-q4km"})
		if code != 2 {
			t.Fatalf("exit=%d want 2 (log=%q)", code, logOut)
		}
		if !strings.Contains(logOut, "archived") {
			t.Fatalf("expected archived hint for mellum-2.1-12b-q4km, got %q", logOut)
		}
	})

	t.Run("ctx_100_reports_flag_and_range", func(t *testing.T) {
		code, logOut, _ := captureRunUp(t, []string{"--ctx", "100"})
		if code != 2 {
			t.Fatalf("exit=%d want 2 (log=%q)", code, logOut)
		}
		if !strings.Contains(logOut, "--ctx") || !strings.Contains(logOut, "[512, ") {
			t.Fatalf("expected --ctx and [512, MaxNCtx], got %q", logOut)
		}
	})

	t.Run("missing_configs_dir_actionable", func(t *testing.T) {
		missing := filepath.Join(t.TempDir(), "no-configs")
		code, logOut, _ := captureRunUp(t, []string{"--configs-dir", missing})
		if code != 1 {
			t.Fatalf("exit=%d want 1 (log=%q)", code, logOut)
		}
		if !strings.Contains(logOut, "--configs-dir") || !strings.Contains(logOut, "KGRUN_CONFIGS_DIR") {
			t.Fatalf("expected actionable missing configs message, got %q", logOut)
		}
	})

	t.Run("skip_bootstrap_skips_local_plan_preflight", func(t *testing.T) {
		missing := filepath.Join(t.TempDir(), "no-configs")
		code, logOut, _ := captureRunUp(t, []string{"--skip-bootstrap", "--configs-dir", missing})
		if code != 1 {
			t.Fatalf("exit=%d want 1 (log=%q)", code, logOut)
		}
		// --skip-bootstrap does not load configs; it should reach secreturl.Resolve.
		if strings.Contains(logOut, "defaults.json") {
			t.Fatalf("--skip-bootstrap should not load configs, got %q", logOut)
		}
	})
}

func TestRunVerifyLocalPreflightBeforeSecretResolve(t *testing.T) {
	clearSecretEnv(t)

	cases := []struct {
		name    string
		args    []string
		wantSub string
	}{
		{"invalid_suite", []string{"--suite", "bad-suite"}, "valid suites:"},
		{"invalid_model", []string{"--model", "nonexistent"}, "valid models:"},
		{"archived_model", []string{"--model", "mellum-2.1-12b-q4km"}, "archived"},
		{"invalid_engine", []string{"--engine", "bad-engine"}, "valid engines:"},
		{"invalid_hardware", []string{"--hardware", "bad-hw"}, "valid hardware:"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var logBuf bytes.Buffer
			origLog := stderrLog
			stderrLog = newLogger(&logBuf)
			t.Cleanup(func() { stderrLog = origLog })

			code := runVerify(append([]string{"kgrun", "verify"}, tc.args...), tc.args)
			if code != 2 {
				t.Fatalf("exit=%d want 2 (log=%q)", code, logBuf.String())
			}
			if !strings.Contains(logBuf.String(), tc.wantSub) {
				t.Fatalf("log %q missing %q", logBuf.String(), tc.wantSub)
			}
			if strings.Contains(logBuf.String(), secreturl.EnvVar) {
				t.Fatalf("should fail before secreturl.Resolve, got %q", logBuf.String())
			}
		})
	}
}

func TestRunModelsListUnknownEngineExits2WithValidIDs(t *testing.T) {
	cfg := t.TempDir()
	writeModelsListTestConfigs(t, cfg)

	var outBuf, logBuf bytes.Buffer
	origLog := stderrLog
	stderrLog = newLogger(&logBuf)
	t.Cleanup(func() { stderrLog = origLog })

	code := runModelsListTo(&outBuf, []string{"--configs-dir", cfg, "--engine", "bad-engine"})
	if code != 2 {
		t.Fatalf("exit=%d want 2 (stdout=%q log=%q)", code, outBuf.String(), logBuf.String())
	}
	if outBuf.Len() != 0 {
		t.Fatalf("expected empty stdout on unknown engine, got %q", outBuf.String())
	}
	if !strings.Contains(logBuf.String(), "valid engines: eng-a, eng-b") {
		t.Fatalf("expected sorted valid engines in error, got %q", logBuf.String())
	}
}

func TestRunBuildPreflightBeforeSecretAndJSONNoDuplicateStderr(t *testing.T) {
	clearSecretEnv(t)
	dir := writeBuildTestConfigs(t, false)

	var stdout, stderr, logBuf bytes.Buffer
	origLog := stderrLog
	stderrLog = newLogger(&logBuf)
	t.Cleanup(func() { stderrLog = origLog })

	// runner == nil exercises the real secreturl.Resolve path; ValidateLocal must fail before it.
	code := runBuildWithIO([]string{"--configs-dir", dir, "--require-cache", "--json"}, nil, &stdout, &stderr)
	if code != 1 {
		t.Fatalf("exit=%d want 1 (stdout=%q stderr=%q log=%q)", code, stdout.String(), stderr.String(), logBuf.String())
	}
	if logBuf.Len() != 0 {
		t.Fatalf("expected no duplicate stderr log via die under --json, got %q", logBuf.String())
	}
	if stderr.Len() != 0 {
		t.Fatalf("expected empty stderr under --json failure, got %q", stderr.String())
	}
	var out buildJSONOut
	if err := json.Unmarshal(stdout.Bytes(), &out); err != nil {
		t.Fatalf("stdout not valid single JSON object: %v (%q)", err, stdout.String())
	}
	if out.OK || !strings.Contains(out.Error, "no build_cache configured") {
		t.Fatalf("unexpected JSON error payload: %+v", out)
	}
	if strings.Contains(out.Error, secreturl.EnvVar) {
		t.Fatalf("should fail before secreturl.Resolve, got %+v", out)
	}
}

func TestRunBuildCompileOnlyDeprecationNotice(t *testing.T) {
	dir := writeBuildTestConfigs(t, true)
	fr := &fakeBuildRunner{out: "KGRUN_BUILD_CACHE_HIT path=/kaggle/input/datasets/owner1/cache-slug/cache.tar.gz sha256=" + testSHA256 +
		"\nKGRUN_BUILD_OK bin=/tmp/llama.cpp/build/bin/llama-server\n"}
	var stdout, stderr bytes.Buffer
	code := runBuildWithIO([]string{"--configs-dir", dir, "--json", "--compile-only", "--require-cache"}, fr, &stdout, &stderr)
	if code != 0 {
		t.Fatalf("exit=%d stdout=%q stderr=%q", code, stdout.String(), stderr.String())
	}
	if !strings.Contains(stderr.String(), "--compile-only is deprecated") {
		t.Fatalf("expected deprecation notice on stderr, got %q", stderr.String())
	}
	var out buildJSONOut
	if err := json.Unmarshal(stdout.Bytes(), &out); err != nil {
		t.Fatalf("stdout should remain valid JSON: %v (%q)", err, stdout.String())
	}
}
