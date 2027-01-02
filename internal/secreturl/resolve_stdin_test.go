package secreturl_test

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

func TestResolveReadStdinDeadlines(t *testing.T) {
	const (
		validURL1 = "https://example.invalid/k/123/sent1.sent2.sent3.sent4.sent5/proxy"
		validURL2 = "https://example.invalid/k/456/sent6.sent7.sent8.sent9.sent0/proxy"
	)

	t.Run("unclosed_pipe_falls_through_to_saved_file", func(t *testing.T) {
		tmp := t.TempDir()
		urlFile := filepath.Join(tmp, "kgrun.url")
		if err := os.WriteFile(urlFile, []byte(validURL1+"\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		t.Setenv(secreturl.EnvVar, "")
		t.Setenv("KGRUN_URL_FILE", urlFile)
		t.Setenv("XDG_RUNTIME_DIR", "")
		pr, pw, err := os.Pipe()
		if err != nil {
			t.Fatal(err)
		}
		defer pr.Close()
		defer pw.Close()

		start := time.Now()
		u, rerr := secreturl.Resolve(secreturl.ResolveOptions{
			ReadStdin:    true,
			Stdin:        pr,
			StdinTimeout: 60 * time.Millisecond,
		})
		if rerr != nil {
			t.Fatalf("expected saved file fallback, got %v", rerr)
		}
		if elapsed := time.Since(start); elapsed > 500*time.Millisecond {
			t.Fatalf("elapsed=%v want <= 500ms", elapsed)
		}
		var sb strings.Builder
		_ = u.WriteLine(&sb)
		if strings.TrimSpace(sb.String()) != validURL1 {
			t.Fatalf("got unexpected URL from saved file fallback")
		}
	})

	t.Run("unclosed_pipe_respects_context_cancel", func(t *testing.T) {
		t.Setenv(secreturl.EnvVar, "")
		t.Setenv("KGRUN_URL_FILE", "")
		t.Setenv("XDG_RUNTIME_DIR", "")
		pr, pw, err := os.Pipe()
		if err != nil {
			t.Fatal(err)
		}
		defer pr.Close()
		defer pw.Close()

		ctx, cancel := context.WithCancel(context.Background())
		go func() {
			time.Sleep(50 * time.Millisecond)
			cancel()
		}()
		start := time.Now()
		_, rerr := secreturl.Resolve(secreturl.ResolveOptions{
			Context:      ctx,
			ReadStdin:    true,
			Stdin:        pr,
			StdinTimeout: 5 * time.Second,
		})
		if !errors.Is(rerr, context.Canceled) {
			t.Fatalf("err=%v want context.Canceled", rerr)
		}
		if elapsed := time.Since(start); elapsed > 500*time.Millisecond {
			t.Fatalf("cancel took %v", elapsed)
		}
	})

	t.Run("piped_stdin_reads_line_without_waiting_for_eof", func(t *testing.T) {
		t.Setenv(secreturl.EnvVar, "")
		t.Setenv("KGRUN_URL_FILE", "")
		t.Setenv("XDG_RUNTIME_DIR", "")
		pr, pw, err := os.Pipe()
		if err != nil {
			t.Fatal(err)
		}
		defer pr.Close()
		defer pw.Close()

		if _, err := pw.WriteString(validURL2 + "\n"); err != nil {
			t.Fatal(err)
		}
		start := time.Now()
		u, rerr := secreturl.Resolve(secreturl.ResolveOptions{
			ReadStdin:    true,
			Stdin:        pr,
			StdinTimeout: 2 * time.Second,
		})
		if rerr != nil {
			t.Fatalf("Resolve(pipe): %v", rerr)
		}
		if elapsed := time.Since(start); elapsed > 300*time.Millisecond {
			t.Fatalf("Resolve waited too long on newline-terminated pipe: %v", elapsed)
		}
		var sb strings.Builder
		_ = u.WriteLine(&sb)
		if strings.TrimSpace(sb.String()) != validURL2 {
			t.Fatalf("got unexpected URL from pipe")
		}
	})
}
