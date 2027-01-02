package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

func assertPlainCLIError(t *testing.T, errOut string) {
	t.Helper()
	if !strings.Contains(errOut, "Error:") {
		t.Fatalf("expected plain-text 'Error:' prefix, got:\n%s", errOut)
	}
	for _, slogToken := range []string{"level=ERROR", "time=", "msg="} {
		if strings.Contains(errOut, slogToken) {
			t.Fatalf("unexpected slog formatting %q in CLI error output:\n%s", slogToken, errOut)
		}
	}
}

func TestKgrunTopLevelErrorsUseFormattedUsageWithoutSlog(t *testing.T) {
	cases := []struct {
		name    string
		args    []string
		wantErr string
	}{
		{
			name:    "no_args",
			args:    []string{"kgrun"},
			wantErr: "Error: missing command",
		},
		{
			name:    "unknown_command",
			args:    []string{"kgrun", "nonexistent-cmd"},
			wantErr: `Error: unknown command "nonexistent-cmd"`,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			code, out, errOut := runKgrunCaptured(t, tc.args)
			if code != 2 {
				t.Fatalf("exit=%d want 2 (out=%q err=%q)", code, out, errOut)
			}
			if out != "" {
				t.Fatalf("expected empty stdout, got %q", out)
			}
			assertPlainCLIError(t, errOut)
			if !strings.Contains(errOut, tc.wantErr) {
				t.Fatalf("stderr missing %q:\n%s", tc.wantErr, errOut)
			}
			if !strings.Contains(errOut, "Usage: kgrun") || !strings.Contains(errOut, "Commands:") {
				t.Fatalf("stderr missing formatted printTopLevelUsage:\n%s", errOut)
			}
			for _, cmd := range kgrunCommands() {
				if !strings.Contains(errOut, cmd.name) {
					t.Fatalf("stderr missing command %q:\n%s", cmd.name, errOut)
				}
			}
		})
	}
}

func TestKgrunSubcommandsInvalidFlagShowsExactErrorAndLiveFlags(t *testing.T) {
	cases := []struct {
		name      string
		args      []string
		wantFlags []string
	}{
		{
			name:      "serve",
			args:      []string{"kgrun", "serve", "--bad-flag"},
			wantFlags: []string{"-listen", "-idle-timeout", "-pidfile", "-read-stdin"},
		},
		{
			name:      "probe",
			args:      []string{"kgrun", "probe", "--bad-flag"},
			wantFlags: []string{"-json", "-timeout", "-read-stdin"},
		},
		{
			name:      "exec",
			args:      []string{"kgrun", "exec", "--bad-flag"},
			wantFlags: []string{"-timeout", "-detach", "-remote-timeout", "-stdin"},
		},
		{
			name:      "logs",
			args:      []string{"kgrun", "logs", "--bad-flag"},
			wantFlags: []string{"-log", "-remote-dir", "-poll-interval", "-source", "-tail"},
		},
		{
			name:      "stop",
			args:      []string{"kgrun", "stop", "--bad-flag"},
			wantFlags: []string{"-pidfile", "-keep-proxy", "-keep-kernel", "-vram-timeout"},
		},
		{
			name:      "status",
			args:      []string{"kgrun", "status", "--bad-flag"},
			wantFlags: []string{"-pidfile", "-listen", "-timeout", "-json"},
		},
		{
			name:      "build",
			args:      []string{"kgrun", "build", "--bad-flag"},
			wantFlags: []string{"-engine", "-compile-only", "-require-cache", "-patch-path"},
		},
		{
			name:      "qualify",
			args:      []string{"kgrun", "qualify", "--bad-flag"},
			wantFlags: []string{"-profile", "-dry-run", "-ring-mib", "-repeats"},
		},
		{
			name:      "verify",
			args:      []string{"kgrun", "verify", "--bad-flag"},
			wantFlags: []string{"-suite", "-proxy-url", "-vm-bin", "-nsys"},
		},
		{
			name:      "models_list",
			args:      []string{"kgrun", "models", "list", "--bad-flag"},
			wantFlags: []string{"-configs-dir", "-include-archived", "-engine", "-json"},
		},
		{
			name:      "models_sync_pi",
			args:      []string{"kgrun", "models", "sync-pi", "--bad-flag"},
			wantFlags: []string{"-agent-dir", "-context-length", "-pi-dir", "-models-file"},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			code, out, errOut := runKgrunCaptured(t, tc.args)
			if code != 2 {
				t.Fatalf("exit=%d want 2 (out=%q err=%q)", code, out, errOut)
			}
			if out != "" {
				t.Fatalf("expected empty stdout, got %q", out)
			}
			assertPlainCLIError(t, errOut)
			if !strings.Contains(errOut, "flag provided but not defined: -bad-flag") {
				t.Fatalf("stderr missing exact bad-flag parse error:\n%s", errOut)
			}
			if !strings.Contains(errOut, "Usage: kgrun") || !strings.Contains(errOut, "Flags:") {
				t.Fatalf("stderr missing live printCommandUsage block:\n%s", errOut)
			}
			for _, flagName := range tc.wantFlags {
				if !strings.Contains(errOut, flagName) {
					t.Fatalf("stderr missing registered flag %q:\n%s", flagName, errOut)
				}
			}
		})
	}
}

func TestKgrunServeAndModelsSyncPiSpecificValidationErrors(t *testing.T) {
	t.Run("serve_non_loopback", func(t *testing.T) {
		code, _, errOut := runKgrunCaptured(t, []string{"kgrun", "serve", "--listen", "0.0.0.0:18080"})
		if code != 2 {
			t.Fatalf("exit=%d want 2 (err=%q)", code, errOut)
		}
		assertPlainCLIError(t, errOut)
		if strings.Contains(errOut, "invalid flags or arguments") {
			t.Fatalf("got generic error message:\n%s", errOut)
		}
		if !strings.Contains(errOut, "loopback") {
			t.Fatalf("expected loopback listen error, got:\n%s", errOut)
		}
	})

	t.Run("serve_negative_idle_timeout", func(t *testing.T) {
		code, _, errOut := runKgrunCaptured(t, []string{"kgrun", "serve", "--idle-timeout", "-1s"})
		if code != 2 {
			t.Fatalf("exit=%d want 2 (err=%q)", code, errOut)
		}
		assertPlainCLIError(t, errOut)
		if !strings.Contains(errOut, "--idle-timeout") {
			t.Fatalf("expected --idle-timeout validation error, got:\n%s", errOut)
		}
	})

	t.Run("models_sync_pi_mutually_exclusive_targets", func(t *testing.T) {
		code, _, errOut := runKgrunCaptured(t, []string{"kgrun", "models", "sync-pi", "--models-file", "/tmp/models.json", "--pi-dir", "/tmp/pi"})
		if code != 2 {
			t.Fatalf("exit=%d want 2 (err=%q)", code, errOut)
		}
		assertPlainCLIError(t, errOut)
		if !strings.Contains(errOut, "--models-file cannot be combined with --pi-dir/--agent-dir") {
			t.Fatalf("expected specific conflict error, got:\n%s", errOut)
		}
		if strings.Contains(errOut, "Flags:") {
			t.Fatalf("did not expect full usage dump on mutually exclusive flags:\n%s", errOut)
		}
	})
}

func TestKgrunMissingURLRecoveryHintsAcrossSubcommands(t *testing.T) {
	t.Setenv(secreturl.EnvVar, "")
	t.Setenv("KGRUN_URL_FILE", "")
	t.Setenv("XDG_RUNTIME_DIR", t.TempDir())

	stderrCases := []struct {
		name string
		args []string
	}{
		{"serve", []string{"kgrun", "serve"}},
		{"probe", []string{"kgrun", "probe"}},
		{"exec", []string{"kgrun", "exec", "--", "echo", "hi"}},
		{"logs", []string{"kgrun", "logs"}},
		{"stop", []string{"kgrun", "stop"}},
		{"up", []string{"kgrun", "up"}},
		{"verify", []string{"kgrun", "verify"}},
	}

	for _, tc := range stderrCases {
		t.Run(tc.name, func(t *testing.T) {
			code, _, errOut := runKgrunCaptured(t, tc.args)
			if code != 1 {
				t.Fatalf("exit=%d want 1 (err=%q)", code, errOut)
			}
			assertPlainCLIError(t, errOut)
			if !strings.Contains(errOut, "Hint:") {
				t.Fatalf("expected Hint line for missing URL:\n%s", errOut)
			}
			if !strings.Contains(errOut, "kgrun save-url") || !strings.Contains(errOut, "kgrun up --from-clipboard") {
				t.Fatalf("expected recovery commands in stderr:\n%s", errOut)
			}
		})
	}

	t.Run("status", func(t *testing.T) {
		rep, code := executeStatus(context.Background(), []string{"kgrun", "status"}, statusOptions{
			pidPath: t.TempDir() + "/kgrun.pid",
			listen:  "127.0.0.1:1",
			timeout: 200 * time.Millisecond,
		})
		if code != 1 {
			t.Fatalf("exit=%d want 1", code)
		}
		b, err := json.Marshal(rep)
		if err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(rep.RemoteErr, "kgrun save-url") || !strings.Contains(rep.RemoteErr, "kgrun up --from-clipboard") {
			t.Fatalf("status remote_error missing recovery instructions: %s", string(b))
		}
	})
}

func TestKgrunForbiddenArgAndSessionExpiredHints(t *testing.T) {
	t.Run("forbidden_arg", func(t *testing.T) {
		code, out, errOut := runKgrunCaptured(t, []string{"kgrun", "probe", "https://kkb.kaggle.net/k/1/hdr.ek.iv.ct.tag/proxy"})
		if code != 2 {
			t.Fatalf("exit=%d want 2 (out=%q err=%q)", code, out, errOut)
		}
		assertPlainCLIError(t, errOut)
		if !strings.Contains(errOut, "process-list") || !strings.Contains(errOut, "Hint:") {
			t.Fatalf("expected plain-language forbidden-arg explanation and Hint:\n%s", errOut)
		}
		if !strings.Contains(errOut, "kgrun save-url") || !strings.Contains(errOut, secreturl.EnvVar) || !strings.Contains(errOut, "--read-stdin") {
			t.Fatalf("expected safe input methods in Hint:\n%s", errOut)
		}
		if strings.Contains(errOut, "hdr.ek.iv.ct.tag") {
			t.Fatalf("secret leaked in forbidden arg output:\n%s", errOut)
		}
	})

	t.Run("session_expired_scrubbed", func(t *testing.T) {
		sec, err := secreturl.Parse("https://kkb.kaggle.net/k/999/hdr.ek.iv.ct.tag/proxy")
		if err != nil {
			t.Fatal(err)
		}
		wrapped := fmt.Errorf("request to https://kkb.kaggle.net/k/999/hdr.ek.iv.ct.tag/proxy failed: %w", jws.ErrSessionExpired)
		var buf bytes.Buffer
		renderCLIError(&buf, scrubCLIError(sec, wrapped))
		got := buf.String()
		assertPlainCLIError(t, got)
		if !strings.Contains(got, "Hint:") || !strings.Contains(got, "kgrun save-url") || !strings.Contains(got, "kgrun up --from-clipboard") {
			t.Fatalf("expected session-expired refresh Hint, got:\n%s", got)
		}
		if strings.Contains(got, "hdr.ek.iv.ct.tag") {
			t.Fatalf("secret leaked in session expired error:\n%s", got)
		}
	})
}
