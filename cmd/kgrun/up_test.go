package main

import (
	"bytes"
	"errors"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/secreturl"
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

func TestRunUpFromClipboardErrors(t *testing.T) {
	staleURL := "https://kkb-production.jupyter-proxy.kaggle.net/k/111111/fakeStaleJwe.seg1.seg2.seg3/proxy"

	tests := []struct {
		name      string
		raw       string
		tool      string
		ok        bool
		readErr   error
		wantSub   string
		forbidSub string
	}{
		{
			name:    "missing_clipboard_cli",
			ok:      false,
			wantSub: "no clipboard CLI found",
		},
		{
			name:      "clipboard_read_error",
			raw:       "SECRET_CLIP_RAW_VALUE",
			tool:      "xclip",
			ok:        true,
			readErr:   errors.New("exit status 1: SECRET_CLIP_ERR"),
			wantSub:   "clipboard read failed",
			forbidSub: "SECRET_CLIP_",
		},
		{
			name:    "empty_clipboard",
			raw:     "   \n\t",
			tool:    "xclip",
			ok:      true,
			wantSub: "invalid Kaggle Jupyter URL",
		},
		{
			name:      "invalid_clipboard_text",
			raw:       "not-a-url-SECRET_CLIP_TOKEN",
			tool:      "xclip",
			ok:        true,
			wantSub:   "invalid Kaggle Jupyter URL",
			forbidSub: "SECRET_CLIP_TOKEN",
		},
		{
			name:      "invalid_clipboard_url_path",
			raw:       "https://example.com/not/kaggle/SECRET_PATH_TOKEN",
			tool:      "wl-paste",
			ok:        true,
			wantSub:   "URL must match /k/<id>/<jwe>/proxy",
			forbidSub: "SECRET_PATH_TOKEN",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			tmp := t.TempDir()
			urlFile := filepath.Join(tmp, "kgrun.url")
			if err := os.WriteFile(urlFile, []byte(staleURL+"\n"), 0o600); err != nil {
				t.Fatal(err)
			}
			t.Setenv(secreturl.EnvVar, "")
			t.Setenv("KGRUN_URL_FILE", urlFile)
			t.Setenv("XDG_RUNTIME_DIR", "")

			var clearCalls []string
			origClipIO := clipIO
			clipIO = func(clearTool string) (string, string, bool, error) {
				if clearTool != "" {
					clearCalls = append(clearCalls, clearTool)
					return "", "", true, nil
				}
				return tc.raw, tc.tool, tc.ok, tc.readErr
			}
			t.Cleanup(func() { clipIO = origClipIO })

			code, logOut, rawStderr := captureRunUp(t, []string{
				"--from-clipboard",
				"--skip-bootstrap",
				"--log", tmp,
				"--pidfile", filepath.Join(tmp, "kgrun.pid"),
			})
			if code != 1 {
				t.Fatalf("exit=%d, want 1 (log=%q rawStderr=%q)", code, logOut, rawStderr)
			}
			if !strings.Contains(logOut, tc.wantSub) {
				t.Fatalf("log %q does not contain %q", logOut, tc.wantSub)
			}
			if tc.forbidSub != "" && strings.Contains(logOut, tc.forbidSub) {
				t.Fatalf("log %q leaked raw clipboard content %q", logOut, tc.forbidSub)
			}
			if strings.Contains(logOut, staleURL) || strings.Contains(logOut, "fakeStaleJwe") {
				t.Fatalf("log %q leaked stale URL", logOut)
			}
			if strings.Contains(logOut, "cannot open log file") {
				t.Fatalf("runUp unexpectedly fell back to stale KGRUN_URL_FILE: %q", logOut)
			}
			if len(clearCalls) != 0 {
				t.Fatalf("clipboard should not be cleared on failure, got clearCalls=%v", clearCalls)
			}
			gotFile, err := os.ReadFile(urlFile)
			if err != nil {
				t.Fatal(err)
			}
			if strings.TrimSpace(string(gotFile)) != staleURL {
				t.Fatalf("stale URL file was unexpectedly modified: got %q", string(gotFile))
			}
		})
	}
}

func TestRunUpFromClipboardValidOverridesStaleFile(t *testing.T) {
	staleURL := "https://kkb-production.jupyter-proxy.kaggle.net/k/111111/fakeStaleJwe.seg1.seg2.seg3/proxy"
	clipURL := "https://kkb-production.jupyter-proxy.kaggle.net/k/222222/fakeClipJwe.seg1.seg2.seg3/proxy"

	tmp := t.TempDir()
	urlFile := filepath.Join(tmp, "kgrun.url")
	if err := os.WriteFile(urlFile, []byte(staleURL+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	t.Setenv(secreturl.EnvVar, "")
	t.Setenv("KGRUN_URL_FILE", urlFile)
	t.Setenv("XDG_RUNTIME_DIR", "")

	var clearCalls []string
	origClipIO := clipIO
	clipIO = func(clearTool string) (string, string, bool, error) {
		if clearTool != "" {
			clearCalls = append(clearCalls, clearTool)
			return "", "", true, nil
		}
		return clipURL + "\n", "xclip", true, nil
	}
	t.Cleanup(func() { clipIO = origClipIO })

	// Passing a directory as --log makes runUp stop deterministically right after
	// resolving, saving the URL file, and clearing the clipboard, without
	// spawning a local proxy or touching the network.
	code, logOut, _ := captureRunUp(t, []string{
		"--from-clipboard",
		"--skip-bootstrap",
		"--log", tmp,
		"--pidfile", filepath.Join(tmp, "kgrun.pid"),
	})
	if code != 1 {
		t.Fatalf("exit=%d, want 1 at log open guard (log=%q)", code, logOut)
	}
	if !strings.Contains(logOut, "cannot open log file") {
		t.Fatalf("expected runUp to proceed past clipboard resolution to log open guard, got %q", logOut)
	}
	if strings.Contains(logOut, "fakeClipJwe") || strings.Contains(logOut, "fakeStaleJwe") {
		t.Fatalf("log %q leaked secret JWE", logOut)
	}
	if len(clearCalls) != 1 || clearCalls[0] != "xclip" {
		t.Fatalf("clearCalls=%v, want [xclip]", clearCalls)
	}
	gotFile, err := os.ReadFile(urlFile)
	if err != nil {
		t.Fatal(err)
	}
	if strings.TrimSpace(string(gotFile)) != clipURL {
		t.Fatalf("KGRUN_URL_FILE=%q, want clipboard URL", strings.TrimSpace(string(gotFile)))
	}
}

func TestRunSaveURLClipboard(t *testing.T) {
	validURL := "https://kkb-production.jupyter-proxy.kaggle.net/k/333333/fakeSaveJwe.seg1.seg2.seg3/proxy"

	tests := []struct {
		name      string
		raw       string
		tool      string
		ok        bool
		readErr   error
		wantCode  int
		wantSub   string
		forbidSub string
	}{
		{
			name:     "missing_clipboard_cli",
			ok:       false,
			wantCode: 1,
			wantSub:  "no clipboard CLI found",
		},
		{
			name:      "clipboard_read_error",
			tool:      "xclip",
			ok:        true,
			readErr:   errors.New("SECRET_SAVE_ERR"),
			wantCode:  1,
			wantSub:   "clipboard read failed",
			forbidSub: "SECRET_SAVE_ERR",
		},
		{
			name:      "invalid_clipboard_text",
			raw:       "invalid-SECRET_SAVE_RAW",
			tool:      "xclip",
			ok:        true,
			wantCode:  1,
			wantSub:   "invalid Kaggle Jupyter URL",
			forbidSub: "SECRET_SAVE_RAW",
		},
		{
			name:     "valid_clipboard_url",
			raw:      validURL,
			tool:     "xclip",
			ok:       true,
			wantCode: 0,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			tmp := t.TempDir()
			urlFile := filepath.Join(tmp, "kgrun.url")
			t.Setenv(secreturl.EnvVar, "")
			t.Setenv("KGRUN_URL_FILE", urlFile)
			t.Setenv("XDG_RUNTIME_DIR", "")

			devNull, err := os.Open(os.DevNull)
			if err != nil {
				t.Fatal(err)
			}
			origStdin := os.Stdin
			os.Stdin = devNull
			t.Cleanup(func() {
				os.Stdin = origStdin
				_ = devNull.Close()
			})

			var logBuf bytes.Buffer
			origLog := stderrLog
			stderrLog = newLogger(&logBuf)
			t.Cleanup(func() { stderrLog = origLog })

			var clearCalls []string
			origClipIO := clipIO
			clipIO = func(clearTool string) (string, string, bool, error) {
				if clearTool != "" {
					clearCalls = append(clearCalls, clearTool)
					return "", "", true, nil
				}
				return tc.raw, tc.tool, tc.ok, tc.readErr
			}
			t.Cleanup(func() { clipIO = origClipIO })

			code := runSaveURL(nil)
			logOut := logBuf.String()
			if code != tc.wantCode {
				t.Fatalf("exit=%d, want %d (log=%q)", code, tc.wantCode, logOut)
			}
			if tc.wantSub != "" && !strings.Contains(logOut, tc.wantSub) {
				t.Fatalf("log %q does not contain %q", logOut, tc.wantSub)
			}
			if tc.forbidSub != "" && strings.Contains(logOut, tc.forbidSub) {
				t.Fatalf("log %q leaked %q", logOut, tc.forbidSub)
			}
			if tc.wantCode == 0 {
				if len(clearCalls) != 1 || clearCalls[0] != "xclip" {
					t.Fatalf("clearCalls=%v, want [xclip]", clearCalls)
				}
				got, err := os.ReadFile(urlFile)
				if err != nil {
					t.Fatal(err)
				}
				if strings.TrimSpace(string(got)) != validURL {
					t.Fatalf("saved URL mismatch")
				}
			} else if len(clearCalls) != 0 {
				t.Fatalf("clipboard should not be cleared on error, got %v", clearCalls)
			}
		})
	}
}
