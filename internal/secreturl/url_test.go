package secreturl_test

import (
	"errors"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

func TestIsSessionExpiredIncludes401And403(t *testing.T) {
	expired := []int{
		http.StatusUnauthorized,
		http.StatusForbidden,
		http.StatusNotFound,
		http.StatusFound,
		http.StatusTemporaryRedirect,
	}
	for _, code := range expired {
		resp := &http.Response{StatusCode: code, Header: make(http.Header)}
		if !secreturl.IsSessionExpired(resp) {
			t.Fatalf("expected status %d to be treated as session expired", code)
		}
	}
	okResp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": {"application/json"}}}
	if secreturl.IsSessionExpired(okResp) {
		t.Fatalf("expected 200 JSON not to be session expired")
	}
	badGateway := &http.Response{StatusCode: http.StatusBadGateway, Header: http.Header{"Content-Type": {"application/json"}}}
	if secreturl.IsSessionExpired(badGateway) {
		t.Fatalf("expected 502 not to be session expired")
	}
}

func TestRejectExecArgs(t *testing.T) {
	allow := [][]string{
		{"kgrun", "exec", "--", "curl", "-fsS", "http://127.0.0.1:8080/health"},
		{"kgrun", "exec", "--", "curl", "http://localhost:8080/v1/models"},
		{"kgrun", "exec", "--", "curl", "http://[::1]:8080/health"},
		{"kgrun", "exec", "--timeout", "10s", "--", "ls", "/kaggle/input"},
	}
	for _, args := range allow {
		if err := secreturl.RejectExecArgs(args); err != nil {
			t.Fatalf("expected allowed %v, got %v", args, err)
		}
	}

	reject := [][]string{
		{"kgrun", "exec", "--", "curl", "https://example.invalid/foo"},
		{"kgrun", "exec", "--", "curl", "http://user:pass@127.0.0.1:8080/health"},
		{"kgrun", "exec", "--", "curl", "http://127.0.0.1:8080/proxy/8080/health"},
		{"kgrun", "exec", "--", "echo", "/k/12345/secret/proxy"},
		{"kgrun", "exec", "--", "echo", "foo.kaggle.net"},
		{"kgrun", "exec", "--", "echo", "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..IV01.CT02.TAG03"},
		{"kgrun", "exec", "--url", "http://127.0.0.1:8080"},
		{"kgrun", "exec", "http://127.0.0.1:8080"},
		{"kgrun", "exec", "--", "--token"},
	}
	for _, args := range reject {
		if err := secreturl.RejectExecArgs(args); err == nil {
			t.Fatalf("expected rejected %v", args)
		}
	}
}

func TestLoadMissingEnvVar(t *testing.T) {
	t.Setenv(secreturl.EnvVar, "")
	_, err := secreturl.Load(nil, strings.NewReader(""))
	if !errors.Is(err, secreturl.ErrMissingEnvVar) {
		t.Fatalf("err=%v want ErrMissingEnvVar", err)
	}
	if err.Error() != "missing "+secreturl.EnvVar {
		t.Fatalf("message changed: %q", err.Error())
	}
}

func TestResolve(t *testing.T) {
	const (
		validURL1 = "https://example.invalid/k/123/sent1.sent2.sent3.sent4.sent5/proxy"
		validURL2 = "https://example.invalid/k/456/sent6.sent7.sent8.sent9.sent0/proxy"
	)

	t.Run("env_wins_and_unsets", func(t *testing.T) {
		tmp := t.TempDir()
		urlFile := filepath.Join(tmp, "kgrun.url")
		if err := os.WriteFile(urlFile, []byte(validURL2+"\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		t.Setenv(secreturl.EnvVar, validURL1)
		t.Setenv("KGRUN_URL_FILE", urlFile)
		u, err := secreturl.Resolve(secreturl.ResolveOptions{})
		if err != nil {
			t.Fatalf("Resolve(env): %v", err)
		}
		if _, ok := os.LookupEnv(secreturl.EnvVar); ok {
			t.Fatalf("expected %s to be unset", secreturl.EnvVar)
		}
		var sb strings.Builder
		_ = u.WriteLine(&sb)
		if strings.TrimSpace(sb.String()) != validURL1 {
			t.Fatalf("got unexpected URL from env")
		}
	})

	t.Run("saved_file_0600", func(t *testing.T) {
		tmp := t.TempDir()
		urlFile := filepath.Join(tmp, "kgrun.url")
		if err := os.WriteFile(urlFile, []byte(validURL1+"\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		t.Setenv(secreturl.EnvVar, "")
		t.Setenv("KGRUN_URL_FILE", urlFile)
		t.Setenv("XDG_RUNTIME_DIR", "")
		u, err := secreturl.Resolve(secreturl.ResolveOptions{})
		if err != nil {
			t.Fatalf("Resolve(file): %v", err)
		}
		var sb strings.Builder
		_ = u.WriteLine(&sb)
		if strings.TrimSpace(sb.String()) != validURL1 {
			t.Fatalf("got unexpected URL from saved file")
		}
	})

	t.Run("missing_file_returns_ErrMissingEnvVar", func(t *testing.T) {
		t.Setenv(secreturl.EnvVar, "")
		t.Setenv("KGRUN_URL_FILE", filepath.Join(t.TempDir(), "does-not-exist.url"))
		t.Setenv("XDG_RUNTIME_DIR", "")
		_, err := secreturl.Resolve(secreturl.ResolveOptions{})
		if !errors.Is(err, secreturl.ErrMissingEnvVar) {
			t.Fatalf("err=%v want ErrMissingEnvVar", err)
		}
	})

	t.Run("bad_permissions_0644_fails_closed_without_stdin", func(t *testing.T) {
		tmp := t.TempDir()
		urlFile := filepath.Join(tmp, "kgrun.url")
		if err := os.WriteFile(urlFile, []byte(validURL1+"\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		t.Setenv(secreturl.EnvVar, "")
		t.Setenv("KGRUN_URL_FILE", urlFile)
		t.Setenv("XDG_RUNTIME_DIR", "")
		_, err := secreturl.Resolve(secreturl.ResolveOptions{
			ReadStdin: true,
			Stdin:     strings.NewReader(validURL2 + "\n"),
		})
		if err == nil || errors.Is(err, secreturl.ErrMissingEnvVar) {
			t.Fatalf("expected unsafe file error on 0644 file, got %v", err)
		}
	})

	t.Run("symlink_fails_closed_without_stdin", func(t *testing.T) {
		tmp := t.TempDir()
		target := filepath.Join(tmp, "target.url")
		if err := os.WriteFile(target, []byte(validURL1+"\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		sym := filepath.Join(tmp, "kgrun.url")
		if err := os.Symlink(target, sym); err != nil {
			t.Fatal(err)
		}
		t.Setenv(secreturl.EnvVar, "")
		t.Setenv("KGRUN_URL_FILE", sym)
		t.Setenv("XDG_RUNTIME_DIR", "")
		_, err := secreturl.Resolve(secreturl.ResolveOptions{
			ReadStdin: true,
			Stdin:     strings.NewReader(validURL2 + "\n"),
		})
		if err == nil || errors.Is(err, secreturl.ErrMissingEnvVar) {
			t.Fatalf("expected unsafe file error on symlink, got %v", err)
		}
	})

	t.Run("clipboard_fallthrough_to_saved_file", func(t *testing.T) {
		tmp := t.TempDir()
		urlFile := filepath.Join(tmp, "kgrun.url")
		if err := os.WriteFile(urlFile, []byte(validURL1+"\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		t.Setenv(secreturl.EnvVar, "")
		t.Setenv("KGRUN_URL_FILE", urlFile)
		t.Setenv("XDG_RUNTIME_DIR", "")
		u, err := secreturl.Resolve(secreturl.ResolveOptions{
			Clipboard: func() (*secreturl.SecretURL, error) { return nil, nil },
		})
		if err != nil {
			t.Fatalf("expected fallback to saved file, got %v", err)
		}
		var sb strings.Builder
		_ = u.WriteLine(&sb)
		if strings.TrimSpace(sb.String()) != validURL1 {
			t.Fatalf("got unexpected URL from saved file fallback")
		}
	})

	t.Run("unclosed_pipe_never_blocks_without_ReadStdin", func(t *testing.T) {
		t.Setenv(secreturl.EnvVar, "")
		t.Setenv("KGRUN_URL_FILE", "")
		t.Setenv("XDG_RUNTIME_DIR", "")
		pr, pw, err := os.Pipe()
		if err != nil {
			t.Fatal(err)
		}
		defer pr.Close()
		defer pw.Close()

		done := make(chan error, 1)
		go func() {
			_, rerr := secreturl.Resolve(secreturl.ResolveOptions{Stdin: pr})
			done <- rerr
		}()
		select {
		case rerr := <-done:
			if !errors.Is(rerr, secreturl.ErrMissingEnvVar) {
				t.Fatalf("err=%v want ErrMissingEnvVar", rerr)
			}
		case <-time.After(500 * time.Millisecond):
			t.Fatal("Resolve blocked on unclosed pipe when ReadStdin=false")
		}
	})
}
