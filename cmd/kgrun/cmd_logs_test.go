package main

import (
	"bytes"
	"context"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

type syncLogBuf struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (b *syncLogBuf) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.Write(p)
}

func (b *syncLogBuf) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.String()
}

func TestScrubLogLineRedactsSecretsAndTokens(t *testing.T) {
	t.Parallel()
	sec, err := secreturl.Parse("https://kkb-production.jupyter-proxy.kaggle.net/k/98765/hdr.ek.iv.ct.tag/proxy")
	if err != nil {
		t.Fatal(err)
	}
	in := "url=https://kkb-production.jupyter-proxy.kaggle.net/k/98765/hdr.ek.iv.ct.tag/proxy/v1 " +
		"other=/k/111/other-jwe-blob/proxy Authorization: Bearer bearer_secret_99 " +
		"api_key=raw_key_88 hf_ABCDEFGH12345678 ghp_tok1234567890 sk-live1234567890ab"
	got := scrubLogLine(sec, in)
	for _, leak := range []string{
		"hdr.ek.iv.ct.tag", "other-jwe-blob", "bearer_secret_99",
		"raw_key_88", "hf_ABCDEFGH12345678", "ghp_tok1234567890", "sk-live1234567890ab",
	} {
		if strings.Contains(got, leak) {
			t.Fatalf("leaked %q in %q", leak, got)
		}
	}
	if !strings.Contains(got, secreturl.Redacted) {
		t.Fatalf("expected %s in %q", secreturl.Redacted, got)
	}
}

func TestScrubLogLineRedactsQuotedSecrets(t *testing.T) {
	t.Parallel()
	sec, err := secreturl.Parse("https://kkb-production.jupyter-proxy.kaggle.net/k/98765/hdr.ek.iv.ct.tag/proxy")
	if err != nil {
		t.Fatal(err)
	}
	leaks := []string{
		`api_key="raw_key_88"`,
		`"hf_token": "quotedhfvalue99"`,
		`"api_key": "jsonkeyvalue1", "ok": true`,
		`token: "colonquoted1"`,
		`token='singlequoted1'`,
		`access_token="accesstoken99"`,
		`proxy-token: "proxytoken99"`,
		`refresh_token="refreshtoken9"`,
		`Authorization: Bearer "bearerquoted1"`,
		`"Authorization": "Bearer jsonbearer1"`,
	}
	for _, in := range leaks {
		got := scrubLogLine(sec, in)
		if !strings.Contains(got, secreturl.Redacted) {
			t.Fatalf("input %q: expected %s in %q", in, secreturl.Redacted, got)
		}
		for _, leak := range []string{"raw_key_88", "quotedhfvalue99", "jsonkeyvalue1", "colonquoted1", "singlequoted1", "accesstoken99", "proxytoken99", "refreshtoken9", "bearerquoted1", "jsonbearer1"} {
			if strings.Contains(got, leak) {
				t.Fatalf("input %q: leaked %q in %q", in, leak, got)
			}
		}
	}
	exact := map[string]string{
		`"hf_token": "quotedhfvalue99"`:         `"hf_token": "[REDACTED]"`,
		`api_key="raw_key_88"`:                  `api_key="[REDACTED]"`,
		`Authorization: Bearer "bearerquoted1"`: `Authorization: Bearer "[REDACTED]"`,
		`"Authorization": "Bearer jsonbearer1"`: `"Authorization": "Bearer [REDACTED]"`,
	}
	for in, want := range exact {
		if got := scrubLogLine(sec, in); got != want {
			t.Fatalf("scrub(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestRunLogsLocalProxyAndDaemonTailFollowAndSymlink(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("XDG_RUNTIME_DIR", dir)
	t.Setenv("KGRUN_URL_FILE", "")
	logPath := filepath.Join(dir, "kgrun.log")
	content := strings.Join([]string{
		"line-1 old",
		"line-2 https://kkb.kaggle.net/k/123/secretjwe123/proxy/api",
		"line-3 Authorization: Bearer my_secret_token_42",
		"line-4 ready",
	}, "\n") + "\n"
	if err := os.WriteFile(logPath, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}

	for _, src := range []string{"proxy", "daemon"} {
		var out bytes.Buffer
		code := runLogsWithContext(context.Background(), []string{"kgrun", "logs"}, []string{"--source", src, "--tail", "3"}, &out)
		if code != 0 {
			t.Fatalf("source=%s: expected exit 0, got %d", src, code)
		}
		got := out.String()
		if strings.Contains(got, "line-1") || strings.Contains(got, "secretjwe123") || strings.Contains(got, "my_secret_token_42") {
			t.Fatalf("source=%s: unexpected output %q", src, got)
		}
		if !strings.Contains(got, "line-2") || !strings.Contains(got, "line-4 ready") {
			t.Fatalf("source=%s: missing expected lines in %q", src, got)
		}
	}

	// Bounded byte cap check.
	var capped bytes.Buffer
	code := runLogsWithContext(context.Background(), []string{"kgrun", "logs"}, []string{"--source", "proxy", "--tail", "10", "--max-bytes", "20"}, &capped)
	if code != 0 || len(capped.Bytes()) > 35 {
		t.Fatalf("expected bounded output, code=%d len=%d out=%q", code, len(capped.Bytes()), capped.String())
	}

	// Follow mode streams new lines and exits cleanly on cancel.
	var followOut syncLogBuf
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan int, 1)
	go func() {
		done <- runLogsWithContext(ctx, []string{"kgrun", "logs"}, []string{"--source", "proxy", "--tail", "1", "--follow", "--poll-interval", "15ms"}, &followOut)
	}()
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) && !strings.Contains(followOut.String(), "line-4 ready") {
		time.Sleep(10 * time.Millisecond)
	}
	f, err := os.OpenFile(logPath, os.O_WRONLY|os.O_APPEND, 0o600)
	if err != nil {
		t.Fatal(err)
	}
	_, _ = f.WriteString("line-5 api_key=secret_live_key_77\n")
	_ = f.Close()
	for time.Now().Before(deadline) && !strings.Contains(followOut.String(), "line-5") {
		time.Sleep(10 * time.Millisecond)
	}
	cancel()
	select {
	case code := <-done:
		if code != 0 {
			t.Fatalf("expected exit 0 on follow cancel, got %d", code)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for local proxy follow cancel")
	}
	if strings.Contains(followOut.String(), "secret_live_key_77") || !strings.Contains(followOut.String(), "[REDACTED]") {
		t.Fatalf("unexpected follow output: %q", followOut.String())
	}

	// Symlink target refused.
	symPath := filepath.Join(dir, "sym.log")
	if err := os.Symlink(logPath, symPath); err != nil {
		t.Fatal(err)
	}
	var symOut bytes.Buffer
	if code := runLogsWithContext(context.Background(), []string{"kgrun", "logs"}, []string{"--source", "proxy", "--log", symPath}, &symOut); code == 0 {
		t.Fatalf("expected non-zero exit for symlink log target")
	}
}

func TestRunLogsRejectsForbiddenArgsAndMissingSession(t *testing.T) {
	t.Setenv("KAGGLE_JUPYTER_URL", "")
	t.Setenv("KGRUN_URL_FILE", "")
	t.Setenv("XDG_RUNTIME_DIR", t.TempDir())

	// Secret URL in CLI args must be rejected by secreturl.RejectArgs in run().
	if code := run([]string{"kgrun", "logs", "--log", "https://kkb.kaggle.net/k/1/jwe/proxy"}); code != 2 {
		t.Fatalf("expected exit 2 for forbidden URL arg, got %d", code)
	}
	// Missing session URL for --source engine returns non-zero without side effects.
	var out bytes.Buffer
	if code := runLogsWithContext(context.Background(), []string{"kgrun", "logs"}, []string{"--source", "engine"}, &out); code == 0 {
		t.Fatalf("expected non-zero exit when KAGGLE_JUPYTER_URL is missing")
	}
	// Invalid flags return exit 2.
	for _, args := range [][]string{
		{"--source", "bogus"},
		{"--stream", "bogus"},
		{"--tail", "-1"},
		{"--max-bytes", "0"},
	} {
		if code := runLogsWithContext(context.Background(), []string{"kgrun", "logs"}, args, &out); code != 2 {
			t.Fatalf("args=%v: expected exit 2, got %d", args, code)
		}
	}
}
