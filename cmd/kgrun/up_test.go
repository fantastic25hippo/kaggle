package main

import (
	"bytes"
	"io"
	"os"
	"strings"
	"testing"
)

func TestValidateUpFlags(t *testing.T) {
	tests := []struct {
		name      string
		model     string
		ctxSize   int
		kvType    string
		skipBoot  bool
		reconf    bool
		wantErr   string
		forbidSub string
	}{
		{name: "defaults_valid"},
		{name: "valid_model_chars", model: "Qwen2.5-32B_Instruct.gguf"},
		{name: "valid_ctx_zero", ctxSize: 0},
		{name: "valid_ctx_min_boundary", ctxSize: 512},
		{name: "valid_ctx_large", ctxSize: 65536},
		{name: "valid_kv_f16", kvType: "f16"},
		{name: "valid_skip_bootstrap_alone", skipBoot: true},
		{name: "valid_reconf_with_bootstrap", model: "model-alpha", ctxSize: 512, kvType: "f16", reconf: true},

		{name: "invalid_model_space", model: "bad model", wantErr: "--model", forbidSub: "bad model"},
		{name: "invalid_model_path_traversal", model: "../evil", wantErr: "--model", forbidSub: "../evil"},
		{name: "invalid_model_slash", model: "org/model", wantErr: "--model", forbidSub: "org/model"},
		{name: "invalid_model_secret_not_echoed", model: "https://secret.example/token?a=1", wantErr: "--model", forbidSub: "secret.example"},

		{name: "invalid_ctx_negative", ctxSize: -1, wantErr: "--ctx"},
		{name: "invalid_ctx_one", ctxSize: 1, wantErr: "--ctx"},
		{name: "invalid_ctx_256", ctxSize: 256, wantErr: "--ctx"},
		{name: "invalid_ctx_511_boundary", ctxSize: 511, wantErr: "--ctx"},

		{name: "invalid_kv_q8_0", kvType: "q8_0", wantErr: "--kv-type", forbidSub: "q8_0"},
		{name: "invalid_kv_uppercase_F16", kvType: "F16", wantErr: "--kv-type", forbidSub: "F16"},
		{name: "invalid_kv_secret_not_echoed", kvType: "SECRET_TOKEN_VALUE", wantErr: "--kv-type", forbidSub: "SECRET_TOKEN_VALUE"},

		{name: "skip_bootstrap_with_reconf", skipBoot: true, reconf: true, wantErr: "--skip-bootstrap"},
		{name: "skip_bootstrap_with_model", skipBoot: true, model: "qwen", wantErr: "--skip-bootstrap", forbidSub: "qwen"},
		{name: "skip_bootstrap_with_ctx", skipBoot: true, ctxSize: 512, wantErr: "--skip-bootstrap"},
		{name: "skip_bootstrap_with_kv_type", skipBoot: true, kvType: "f16", wantErr: "--skip-bootstrap"},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := validateUpFlags(tc.model, tc.ctxSize, tc.kvType, tc.skipBoot, tc.reconf)
			if tc.wantErr == "" {
				if err != nil {
					t.Fatalf("unexpected error: %v", err)
				}
				return
			}
			if err == nil {
				t.Fatalf("expected error containing %q, got nil", tc.wantErr)
			}
			if !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("error %q does not contain %q", err.Error(), tc.wantErr)
			}
			if tc.forbidSub != "" && strings.Contains(err.Error(), tc.forbidSub) {
				t.Fatalf("error %q leaked raw value %q", err.Error(), tc.forbidSub)
			}
		})
	}
}

func captureRunUp(t *testing.T, args []string) (int, string, string) {
	t.Helper()
	var logBuf bytes.Buffer
	origLog := stderrLog
	stderrLog = newLogger(&logBuf)
	t.Cleanup(func() { stderrLog = origLog })

	origStderr := os.Stderr
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	os.Stderr = w
	t.Cleanup(func() {
		os.Stderr = origStderr
		_ = r.Close()
		_ = w.Close()
	})

	code := runUp(args)
	_ = w.Close()
	os.Stderr = origStderr
	rawStderr, err := io.ReadAll(r)
	if err != nil {
		t.Fatal(err)
	}
	return code, logBuf.String(), string(rawStderr)
}

func TestRunUpFlagValidationErrors(t *testing.T) {
	tests := []struct {
		name      string
		args      []string
		wantSub   string
		forbidSub string
	}{
		{
			name:    "unknown_flag",
			args:    []string{"--does-not-exist"},
			wantSub: "flag provided but not defined: -does-not-exist",
		},
		{
			name:    "invalid_int_flag",
			args:    []string{"--ctx", "not-a-number"},
			wantSub: "flag -ctx",
		},
		{
			name:      "positional_arg",
			args:      []string{"unexpected-positional-secret"},
			wantSub:   "unexpected positional arguments",
			forbidSub: "unexpected-positional-secret",
		},
		{
			name:      "non_loopback_listen",
			args:      []string{"--listen", "0.0.0.0:18080"},
			wantSub:   "listen address must be loopback IP:port",
			forbidSub: "0.0.0.0:18080",
		},
		{
			name:    "ctx_below_min",
			args:    []string{"--ctx", "256"},
			wantSub: "invalid --ctx: must be 0 or >= 512",
		},
		{
			name:    "context_length_alias_below_min",
			args:    []string{"--context-length", "256"},
			wantSub: "invalid --ctx: must be 0 or >= 512",
		},
		{
			name:    "empty_pi_dir",
			args:    []string{"--pi-dir="},
			wantSub: "--pi-dir/--agent-dir requires a path",
		},
		{
			name:    "empty_agent_dir",
			args:    []string{"--agent-dir="},
			wantSub: "--pi-dir/--agent-dir requires a path",
		},
		{
			name:      "kv_type_unsupported",
			args:      []string{"--kv-type", "q8_0"},
			wantSub:   "invalid --kv-type: only f16 is supported",
			forbidSub: "q8_0",
		},
		{
			name:      "model_invalid_chars",
			args:      []string{"--model", "../evil"},
			wantSub:   "invalid --model: must contain only [A-Za-z0-9._-]",
			forbidSub: "../evil",
		},
		{
			name:      "skip_bootstrap_with_model",
			args:      []string{"--skip-bootstrap", "--model", "qwen"},
			wantSub:   "--skip-bootstrap cannot be combined with --model, --ctx, --kv-type, --force, or --reconfigure",
			forbidSub: "qwen",
		},
		{
			name:    "skip_bootstrap_with_force",
			args:    []string{"--skip-bootstrap", "--force"},
			wantSub: "--skip-bootstrap cannot be combined",
		},
		{
			name:    "skip_bootstrap_with_reconfigure",
			args:    []string{"--skip-bootstrap", "--reconfigure"},
			wantSub: "--skip-bootstrap cannot be combined",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			code, logOut, rawStderr := captureRunUp(t, tc.args)
			if code != 2 {
				t.Fatalf("args=%v: exit=%d, want 2 (log=%q rawStderr=%q)", tc.args, code, logOut, rawStderr)
			}
			if rawStderr != "" {
				t.Fatalf("args=%v: expected no duplicate unstructured stderr output, got %q", tc.args, rawStderr)
			}
			if strings.Contains(logOut, "invalid flags or arguments") {
				t.Fatalf("args=%v: got generic error message: %q", tc.args, logOut)
			}
			if !strings.Contains(logOut, tc.wantSub) {
				t.Fatalf("args=%v: log %q does not contain %q", tc.args, logOut, tc.wantSub)
			}
			if tc.forbidSub != "" && strings.Contains(logOut, tc.forbidSub) {
				t.Fatalf("args=%v: log %q leaked raw input %q", tc.args, logOut, tc.forbidSub)
			}
		})
	}
}

func TestRunUpHelp(t *testing.T) {
	for _, helpFlag := range []string{"-h", "--help"} {
		t.Run(helpFlag, func(t *testing.T) {
			var outBuf bytes.Buffer
			origStdout := cliStdout
			cliStdout = &outBuf
			t.Cleanup(func() { cliStdout = origStdout })

			code, logOut, rawStderr := captureRunUp(t, []string{helpFlag})
			if code != 0 {
				t.Fatalf("%s: exit=%d, want 0 (log=%q rawStderr=%q)", helpFlag, code, logOut, rawStderr)
			}
			if logOut != "" || rawStderr != "" {
				t.Fatalf("%s: unexpected stderr output log=%q rawStderr=%q", helpFlag, logOut, rawStderr)
			}
			got := outBuf.String()
			if !strings.Contains(got, "Usage: kgrun up") || !strings.Contains(got, "-listen") || !strings.Contains(got, "-ctx") {
				t.Fatalf("%s: expected usage text on stdout, got %q", helpFlag, got)
			}
		})
	}
}

func TestClipIOPbpasteAndPbcopy(t *testing.T) {
	tmp := t.TempDir()
	stateFile := tmp + "/pb.txt"
	const sampleURL = "https://kkb.kaggle.net/k/123/a.b.c.d.e/proxy"
	if err := os.WriteFile(stateFile, []byte(sampleURL), 0o600); err != nil {
		t.Fatal(err)
	}
	pbpaste := "#!/bin/sh\ncat \"" + stateFile + "\"\n"
	pbcopy := "#!/bin/sh\ncat > \"" + stateFile + "\"\n"
	if err := os.WriteFile(tmp+"/pbpaste", []byte(pbpaste), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(tmp+"/pbcopy", []byte(pbcopy), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("WAYLAND_DISPLAY", "")
	t.Setenv("PATH", tmp+":/bin:/usr/bin")

	raw, tool, ok, err := clipIO("")
	if !ok || err != nil {
		t.Fatalf("clipIO read failed: ok=%v err=%v", ok, err)
	}
	if tool != "pbpaste" {
		t.Fatalf("tool=%q, want pbpaste", tool)
	}
	if raw != sampleURL {
		t.Fatalf("raw=%q, want %q", raw, sampleURL)
	}
	if _, _, cleared, cerr := clipIO(tool); !cleared || cerr != nil {
		t.Fatalf("clipIO clear failed: cleared=%v err=%v", cleared, cerr)
	}
	after, err := os.ReadFile(stateFile)
	if err != nil {
		t.Fatal(err)
	}
	if strings.TrimSpace(string(after)) != "" {
		t.Fatalf("expected pbcopy to clear clipboard, got %q", string(after))
	}
}

func TestClipboardMissingAndReadFailureRecoveryHints(t *testing.T) {
	emptyDir := t.TempDir()
	urlFile := emptyDir + "/kgrun.url"

	t.Run("save_url_missing_clipboard_tool", func(t *testing.T) {
		t.Setenv("PATH", emptyDir)
		t.Setenv("KAGGLE_JUPYTER_URL", "")
		t.Setenv("KGRUN_URL_FILE", urlFile)
		var logBuf bytes.Buffer
		origLog := stderrLog
		stderrLog = newLogger(&logBuf)
		t.Cleanup(func() { stderrLog = origLog })

		// Ensure stdin is not treated as piped input by using /dev/null? No, /dev/null is char device!
		origStdin := os.Stdin
		devNull, err := os.Open(os.DevNull)
		if err != nil {
			t.Fatal(err)
		}
		os.Stdin = devNull
		t.Cleanup(func() {
			os.Stdin = origStdin
			_ = devNull.Close()
		})

		code := runSaveURL(nil)
		if code != 1 {
			t.Fatalf("runSaveURL exited %d, want 1 (log=%q)", code, logBuf.String())
		}
		for _, want := range []string{"pbpaste", "xclip", "xsel", "wl-paste", "kgrun save-url", "kgrun up --read-stdin"} {
			if !strings.Contains(logBuf.String(), want) {
				t.Fatalf("save-url missing hint %q in %q", want, logBuf.String())
			}
		}
	})

	t.Run("up_from_clipboard_missing_clipboard_tool", func(t *testing.T) {
		t.Setenv("PATH", emptyDir)
		t.Setenv("KAGGLE_JUPYTER_URL", "")
		t.Setenv("KGRUN_URL_FILE", "")
		t.Setenv("XDG_RUNTIME_DIR", "")
		code, logOut, _ := captureRunUp(t, []string{"--from-clipboard", "--skip-bootstrap"})
		if code != 1 {
			t.Fatalf("runUp exited %d, want 1 (log=%q)", code, logOut)
		}
		for _, want := range []string{"pbpaste", "xclip", "xsel", "wl-paste", "kgrun save-url", "kgrun up --read-stdin"} {
			if !strings.Contains(logOut, want) {
				t.Fatalf("up --from-clipboard missing hint %q in %q", want, logOut)
			}
		}
	})

	t.Run("up_from_clipboard_read_failure", func(t *testing.T) {
		failBin := t.TempDir()
		if err := os.WriteFile(failBin+"/pbpaste", []byte("#!/bin/sh\nexit 1\n"), 0o755); err != nil {
			t.Fatal(err)
		}
		t.Setenv("WAYLAND_DISPLAY", "")
		t.Setenv("PATH", failBin)
		t.Setenv("KAGGLE_JUPYTER_URL", "")
		t.Setenv("KGRUN_URL_FILE", "")
		t.Setenv("XDG_RUNTIME_DIR", "")
		code, logOut, _ := captureRunUp(t, []string{"--from-clipboard", "--skip-bootstrap"})
		if code != 1 {
			t.Fatalf("runUp exited %d, want 1 (log=%q)", code, logOut)
		}
		for _, want := range []string{"clipboard read failed via pbpaste", "kgrun save-url", "kgrun up --read-stdin"} {
			if !strings.Contains(logOut, want) {
				t.Fatalf("up --from-clipboard read failure missing hint %q in %q", want, logOut)
			}
		}
	})
}
