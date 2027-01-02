package secreturl_test

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

func TestResolveClipboardPrecedence(t *testing.T) {
	const (
		validURL1 = "https://example.invalid/k/123/sent1.sent2.sent3.sent4.sent5/proxy"
		validURL2 = "https://example.invalid/k/456/sent6.sent7.sent8.sent9.sent0/proxy"
	)

	t.Run("clipboard_wins_over_env_and_unsets", func(t *testing.T) {
		tmp := t.TempDir()
		urlFile := filepath.Join(tmp, "kgrun.url")
		if err := os.WriteFile(urlFile, []byte(validURL1+"\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		t.Setenv(secreturl.EnvVar, validURL1)
		t.Setenv("KGRUN_URL_FILE", urlFile)
		t.Setenv("XDG_RUNTIME_DIR", "")

		clipURL, err := secreturl.Parse(validURL2)
		if err != nil {
			t.Fatal(err)
		}
		envPresentInClip := false
		u, err := secreturl.Resolve(secreturl.ResolveOptions{
			Clipboard: func() (*secreturl.SecretURL, error) {
				_, envPresentInClip = os.LookupEnv(secreturl.EnvVar)
				return clipURL, nil
			},
		})
		if err != nil {
			t.Fatalf("Resolve(clipboard): %v", err)
		}
		if envPresentInClip {
			t.Fatalf("expected %s to be unset before invoking Clipboard", secreturl.EnvVar)
		}
		if _, ok := os.LookupEnv(secreturl.EnvVar); ok {
			t.Fatalf("expected %s to remain unset", secreturl.EnvVar)
		}
		var sb strings.Builder
		_ = u.WriteLine(&sb)
		if strings.TrimSpace(sb.String()) != validURL2 {
			t.Fatalf("expected clipboard URL to win over env and saved file")
		}
	})

	t.Run("clipboard_error_propagates_immediately_and_unsets_env", func(t *testing.T) {
		tmp := t.TempDir()
		urlFile := filepath.Join(tmp, "kgrun.url")
		if err := os.WriteFile(urlFile, []byte(validURL1+"\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		t.Setenv(secreturl.EnvVar, validURL1)
		t.Setenv("KGRUN_URL_FILE", urlFile)
		t.Setenv("XDG_RUNTIME_DIR", "")

		clipErr := errors.New("clipboard read failed")
		envPresentInClip := false
		u, err := secreturl.Resolve(secreturl.ResolveOptions{
			Clipboard: func() (*secreturl.SecretURL, error) {
				_, envPresentInClip = os.LookupEnv(secreturl.EnvVar)
				return nil, clipErr
			},
		})
		if !errors.Is(err, clipErr) {
			t.Fatalf("err=%v want %v", err, clipErr)
		}
		if u != nil {
			t.Fatalf("expected nil SecretURL on clipboard error")
		}
		if envPresentInClip {
			t.Fatalf("expected %s to be unset before invoking Clipboard", secreturl.EnvVar)
		}
		if _, ok := os.LookupEnv(secreturl.EnvVar); ok {
			t.Fatalf("expected %s to be unset after clipboard error", secreturl.EnvVar)
		}
	})

	t.Run("clipboard_fallthrough_to_env", func(t *testing.T) {
		t.Setenv(secreturl.EnvVar, validURL1)
		t.Setenv("KGRUN_URL_FILE", "")
		t.Setenv("XDG_RUNTIME_DIR", "")
		u, err := secreturl.Resolve(secreturl.ResolveOptions{
			Clipboard: func() (*secreturl.SecretURL, error) { return nil, nil },
		})
		if err != nil {
			t.Fatalf("expected fallthrough to env, got %v", err)
		}
		if _, ok := os.LookupEnv(secreturl.EnvVar); ok {
			t.Fatalf("expected %s to be unset", secreturl.EnvVar)
		}
		var sb strings.Builder
		_ = u.WriteLine(&sb)
		if strings.TrimSpace(sb.String()) != validURL1 {
			t.Fatalf("got unexpected URL from env fallback")
		}
	})
}
