package secreturl_test

import (
	"encoding/json"
	"errors"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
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

func TestResolveMissingEnvVar(t *testing.T) {
	t.Setenv(secreturl.EnvVar, "")
	_, err := secreturl.Resolve(secreturl.ResolveOptions{SkipFile: true, ReadStdin: true, Stdin: strings.NewReader("")})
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

	t.Run("unclosed_pipe_with_ReadStdin_times_out_to_ErrMissingEnvVar", func(t *testing.T) {
		t.Setenv(secreturl.EnvVar, "")
		t.Setenv("KGRUN_URL_FILE", "")
		t.Setenv("XDG_RUNTIME_DIR", "")
		pr, pw, err := os.Pipe()
		if err != nil {
			t.Fatal(err)
		}
		defer pr.Close()
		defer pw.Close()

		start := time.Now()
		_, rerr := secreturl.Resolve(secreturl.ResolveOptions{
			ReadStdin:    true,
			Stdin:        pr,
			StdinTimeout: 60 * time.Millisecond,
		})
		if !errors.Is(rerr, secreturl.ErrMissingEnvVar) {
			t.Fatalf("err=%v want ErrMissingEnvVar", rerr)
		}
		if elapsed := time.Since(start); elapsed > 500*time.Millisecond {
			t.Fatalf("elapsed=%v want <= 500ms", elapsed)
		}
	})
}
func TestSecretURLScrub(t *testing.T) {
	const (
		rawURL  = "https://example.kaggle.net/k/12345/eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..IV01.CT02.TAG03/proxy"
		jwe     = "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..IV01.CT02.TAG03"
		urlPath = "/k/12345/" + jwe + "/proxy"
	)
	u, err := secreturl.Parse(rawURL)
	if err != nil {
		t.Fatalf("Parse failed: %v", err)
	}

	cases := []struct {
		name string
		in   string
		want string
	}{
		{
			name: "empty",
			in:   "",
			want: "",
		},
		{
			name: "clean string",
			in:   `{"id":"chatcmpl-1","object":"chat.completion","choices":[{"message":{"content":"hello world"}}]}`,
			want: `{"id":"chatcmpl-1","object":"chat.completion","choices":[{"message":{"content":"hello world"}}]}`,
		},
		{
			name: "full base URL",
			in:   "GET " + rawURL + "/api/kernels failed",
			want: "GET " + secreturl.Redacted + "/api/kernels failed",
		},
		{
			name: "bare JWE token",
			in:   "token=" + jwe + " expired",
			want: "token=" + secreturl.Redacted + " expired",
		},
		{
			name: "URL path",
			in:   "path=" + urlPath + "/v1/models",
			want: "path=" + secreturl.Redacted + "/v1/models",
		},
		{
			name: "foreign jwe path",
			in:   "redirect to https://other.kaggle.net/k/99999/other-secret-token/proxy/api",
			want: "redirect to https://other.kaggle.net" + secreturl.Redacted + "/proxy/api",
		},
		{
			name: "base URL and foreign jwe path combined",
			in:   rawURL + " and /k/88888/foreign.jwe.tok/proxy",
			want: secreturl.Redacted + " and " + secreturl.Redacted + "/proxy",
		},
		{
			name: "slash k without second segment untouched",
			in:   "prefix /k/onlyone/ suffix",
			want: "prefix /k/onlyone/ suffix",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := u.Scrub(tc.in); got != tc.want {
				t.Fatalf("Scrub(%q) = %q, want %q", tc.in, got, tc.want)
			}
		})
	}
}

func TestSecretURLScrubPercentEncoded(t *testing.T) {
	const (
		rawURL      = "https://example.kaggle.net/k/12345/seg%2Eone%2Etwo/proxy"
		decodedJWE  = "seg.one.two"
		decodedPath = "/k/12345/seg.one.two/proxy"
	)
	u, err := secreturl.Parse(rawURL)
	if err != nil {
		t.Fatalf("Parse failed: %v", err)
	}

	cases := []struct {
		name string
		in   string
		want string
	}{
		{
			name: "encoded base URL",
			in:   "err: " + rawURL + "/api",
			want: "err: " + secreturl.Redacted + "/api",
		},
		{
			name: "decoded bare JWE",
			in:   "jwe=" + decodedJWE,
			want: "jwe=" + secreturl.Redacted,
		},
		{
			name: "decoded URL path",
			in:   "path=" + decodedPath,
			want: "path=" + secreturl.Redacted,
		},
		{
			name: "encoded path without host caught by regex",
			in:   "path=/k/12345/seg%2Eone%2Etwo/proxy",
			want: "path=" + secreturl.Redacted + "/proxy",
		},
		{
			name: "clean input",
			in:   "status ok 200",
			want: "status ok 200",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := u.Scrub(tc.in); got != tc.want {
				t.Fatalf("Scrub(%q) = %q, want %q", tc.in, got, tc.want)
			}
		})
	}
}

func TestSecretURLScrubZeroValue(t *testing.T) {
	var zero secreturl.SecretURL

	if got := zero.Scrub(""); got != "" {
		t.Fatalf("zero.Scrub(\"\") = %q, want \"\"", got)
	}
	const clean = "normal log line without secrets"
	if got := zero.Scrub(clean); got != clean {
		t.Fatalf("zero.Scrub(%q) = %q, want %q", clean, got, clean)
	}
	const foreign = "leak https://other.kaggle.net/k/77777/foreign-secret/proxy/v1"
	const wantForeign = "leak https://other.kaggle.net" + secreturl.Redacted + "/proxy/v1"
	if got := zero.Scrub(foreign); got != wantForeign {
		t.Fatalf("zero.Scrub(%q) = %q, want %q", foreign, got, wantForeign)
	}
}

func TestSecretURLScrubConcurrent(t *testing.T) {
	const (
		rawURL = "https://example.kaggle.net/k/12345/eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..IV01.CT02.TAG03/proxy"
		jwe    = "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..IV01.CT02.TAG03"
	)
	u, err := secreturl.Parse(rawURL)
	if err != nil {
		t.Fatalf("Parse failed: %v", err)
	}

	inputs := []struct {
		in   string
		want string
	}{
		{"", ""},
		{"clean payload 12345", "clean payload 12345"},
		{"url=" + rawURL, "url=" + secreturl.Redacted},
		{"tok=" + jwe, "tok=" + secreturl.Redacted},
		{"foreign=/k/111/abc/proxy", "foreign=" + secreturl.Redacted + "/proxy"},
	}

	var wg sync.WaitGroup
	for g := range 16 {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for i := range 200 {
				tc := inputs[(id+i)%len(inputs)]
				if got := u.Scrub(tc.in); got != tc.want {
					t.Errorf("goroutine %d iter %d: Scrub(%q) = %q, want %q", id, i, tc.in, got, tc.want)
					return
				}
			}
		}(g)
	}
	wg.Wait()
}

var benchScrubSink string

func BenchmarkSecretURLScrub(b *testing.B) {
	u, err := secreturl.Parse("https://example.kaggle.net/k/12345/eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..IV01.CT02.TAG03/proxy")
	if err != nil {
		b.Fatalf("Parse failed: %v", err)
	}

	path64 := "/v1/chat/completions?model=test-model&stream=false&req=012345678"
	jsonUnit := `{"id":"chatcmpl-0123456789","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"token "}}]},`
	json512K := "[" + strings.Repeat(jsonUnit, (512<<10)/len(jsonUnit)) + "{}]"
	logLine := "2026-01-01T00:00:00Z INFO worker=0 step=1024 loss=0.1234 tok_s=42.5 mem_mb=8192 status=ok\n"
	logs4M := strings.Repeat(logLine, (4<<20)/len(logLine))

	benchmarks := []struct {
		name    string
		payload string
	}{
		{"64B_path", path64},
		{"512KiB_clean_JSON", json512K},
		{"4MiB_clean_logs", logs4M},
	}

	for _, bm := range benchmarks {
		b.Run(bm.name, func(b *testing.B) {
			b.SetBytes(int64(len(bm.payload)))
			b.ReportAllocs()
			b.ResetTimer()
			var out string
			for range b.N {
				out = u.Scrub(bm.payload)
			}
			benchScrubSink = out
		})
	}
}

func TestSessionExpiredJSONRecoveryHints(t *testing.T) {
	var payload struct {
		Error struct {
			Code    string `json:"code"`
			Message string `json:"message"`
		} `json:"error"`
	}
	if err := json.Unmarshal([]byte(secreturl.SessionExpiredJSON), &payload); err != nil {
		t.Fatalf("invalid SessionExpiredJSON: %v", err)
	}
	if payload.Error.Code != "kaggle_session_expired" {
		t.Fatalf("code=%q want kaggle_session_expired", payload.Error.Code)
	}
	for _, hint := range []string{"kgrun save-url", "kgrun up --from-clipboard"} {
		if !strings.Contains(payload.Error.Message, hint) {
			t.Fatalf("message=%q missing %q", payload.Error.Message, hint)
		}
	}
}
