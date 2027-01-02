package main

import (
	"bytes"
	"io"
	"os"
	"path/filepath"
	"reflect"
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

func writeFakeClipBin(t *testing.T, dir, name, body string) {
	t.Helper()
	p := filepath.Join(dir, name)
	if err := os.WriteFile(p, []byte("#!/bin/sh\n"+body+"\n"), 0o755); err != nil {
		t.Fatalf("write fake %s: %v", name, err)
	}
}

func TestClipReadCmds(t *testing.T) {
	cases := []struct {
		name    string
		goos    string
		wayland bool
		want    [][]string
	}{
		{
			name:    "darwin_ignores_wayland_flag",
			goos:    "darwin",
			wayland: true,
			want:    [][]string{{"pbpaste"}},
		},
		{
			name:    "darwin_default",
			goos:    "darwin",
			wayland: false,
			want:    [][]string{{"pbpaste"}},
		},
		{
			name:    "linux_x11",
			goos:    "linux",
			wayland: false,
			want:    [][]string{{"xclip", "-o", "-selection", "clipboard"}, {"xsel", "-ob"}, {"wl-paste", "--no-newline"}},
		},
		{
			name:    "linux_wayland",
			goos:    "linux",
			wayland: true,
			want:    [][]string{{"wl-paste", "--no-newline"}, {"xclip", "-o", "-selection", "clipboard"}, {"xsel", "-ob"}},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := clipReadCmds(tc.goos, tc.wayland)
			if !reflect.DeepEqual(got, tc.want) {
				t.Fatalf("clipReadCmds(%q, %v) = %v, want %v", tc.goos, tc.wayland, got, tc.want)
			}
		})
	}
}

func TestClipIOFor(t *testing.T) {
	t.Run("darwin_read_and_clear", func(t *testing.T) {
		binDir := t.TempDir()
		logPath := filepath.Join(binDir, "clear.log")
		writeFakeClipBin(t, binDir, "pbpaste", `printf 'https://example.test/darwin'`)
		writeFakeClipBin(t, binDir, "pbcopy", `stdin="$(cat)"; printf 'pbcopy:%s:%s' "$*" "$stdin" > "`+logPath+`"`)
		t.Setenv("PATH", binDir)

		out, tool, ok, err := clipIOFor("darwin", false, "")
		if err != nil || !ok || tool != "pbpaste" || out != "https://example.test/darwin" {
			t.Fatalf("darwin read = (%q, %q, %v, %v)", out, tool, ok, err)
		}
		_, _, ok, err = clipIOFor("darwin", false, tool)
		if err != nil || !ok {
			t.Fatalf("darwin clear = (%v, %v), want (true, nil)", ok, err)
		}
		raw, rerr := os.ReadFile(logPath)
		if rerr != nil {
			t.Fatalf("read clear log: %v", rerr)
		}
		if string(raw) != "pbcopy::" {
			t.Fatalf("pbcopy log = %q, want %q", string(raw), "pbcopy::")
		}
	})

	t.Run("linux_x11_prefers_xclip_and_clears", func(t *testing.T) {
		binDir := t.TempDir()
		logPath := filepath.Join(binDir, "clear.log")
		writeFakeClipBin(t, binDir, "xclip", `if [ "$1" = "-o" ]; then printf 'xclip-url'; else printf 'xclip:%s' "$*" > "`+logPath+`"; fi`)
		writeFakeClipBin(t, binDir, "wl-paste", `printf 'wl-url'`)
		t.Setenv("PATH", binDir)

		out, tool, ok, err := clipIOFor("linux", false, "")
		if err != nil || !ok || tool != "xclip" || out != "xclip-url" {
			t.Fatalf("linux x11 read = (%q, %q, %v, %v)", out, tool, ok, err)
		}
		_, _, ok, err = clipIOFor("linux", false, tool)
		if err != nil || !ok {
			t.Fatalf("linux x11 clear = (%v, %v)", ok, err)
		}
		raw, rerr := os.ReadFile(logPath)
		if rerr != nil {
			t.Fatalf("read clear log: %v", rerr)
		}
		if string(raw) != "xclip:-i -selection clipboard" {
			t.Fatalf("xclip clear log = %q", string(raw))
		}
	})

	t.Run("linux_wayland_prefers_wl_paste_and_clears", func(t *testing.T) {
		binDir := t.TempDir()
		logPath := filepath.Join(binDir, "clear.log")
		writeFakeClipBin(t, binDir, "xclip", `printf 'xclip-url'`)
		writeFakeClipBin(t, binDir, "wl-paste", `printf 'wl-url'`)
		writeFakeClipBin(t, binDir, "wl-copy", `printf 'wl-copy:%s' "$*" > "`+logPath+`"`)
		t.Setenv("PATH", binDir)

		out, tool, ok, err := clipIOFor("linux", true, "")
		if err != nil || !ok || tool != "wl-paste" || out != "wl-url" {
			t.Fatalf("linux wayland read = (%q, %q, %v, %v)", out, tool, ok, err)
		}
		_, _, ok, err = clipIOFor("linux", true, tool)
		if err != nil || !ok {
			t.Fatalf("linux wayland clear = (%v, %v)", ok, err)
		}
		raw, rerr := os.ReadFile(logPath)
		if rerr != nil {
			t.Fatalf("read clear log: %v", rerr)
		}
		if string(raw) != "wl-copy:--clear" {
			t.Fatalf("wl-copy clear log = %q", string(raw))
		}
	})

	t.Run("missing_binaries", func(t *testing.T) {
		t.Setenv("PATH", t.TempDir())
		for _, goos := range []string{"darwin", "linux"} {
			out, tool, ok, err := clipIOFor(goos, false, "")
			if err != nil || ok || tool != "" || out != "" {
				t.Fatalf("missing binaries (%s) = (%q, %q, %v, %v), want empty/false/nil", goos, out, tool, ok, err)
			}
		}
	})

	t.Run("unrecognized_clear_tool_does_not_panic", func(t *testing.T) {
		out, tool, ok, err := clipIOFor("darwin", false, "unknown-tool")
		if err != nil || ok || tool != "" || out != "" {
			t.Fatalf("unrecognized clearTool = (%q, %q, %v, %v), want empty/false/nil", out, tool, ok, err)
		}
	})
}
