package tests

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

func TestHTTPClientGuardrails(t *testing.T) {
	t.Parallel()
	var gotUA string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotUA = r.Header.Get("User-Agent")
		switch {
		case strings.HasSuffix(r.URL.Path, "/redirect"):
			w.Header().Set("Location", "https://example.invalid"+sentinelPath+"/login")
			w.WriteHeader(http.StatusFound)
		case strings.HasSuffix(r.URL.Path, "/notfound"):
			w.WriteHeader(http.StatusNotFound)
		case strings.HasSuffix(r.URL.Path, "/html"):
			w.Header().Set("Content-Type", "text/html; charset=utf-8")
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte("<html>login</html>"))
		default:
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"ok":true}`))
		}
	}))
	defer srv.Close()

	localURL := srv.URL + sentinelPath
	u, err := secreturl.Parse(localURL)
	if err != nil {
		t.Fatalf("Parse localURL: %v", err)
	}
	client := u.HTTPClient(nil, 5*time.Second)

	// Force User-Agent even if caller overrides
	req, err := u.NewRequest(context.Background(), http.MethodGet, "/v1/models", "a=1", nil)
	if err != nil {
		t.Fatalf("NewRequest: %v", err)
	}
	req.Header.Set("User-Agent", "CustomAgent/1.0")
	resp, err := client.Do(req)
	if err != nil {
		t.Fatalf("Do ok: %v", err)
	}
	_ = resp.Body.Close()
	if gotUA != secreturl.UserAgent {
		t.Fatalf("expected forced User-Agent %q, got %q", secreturl.UserAgent, gotUA)
	}
	if secreturl.IsSessionExpired(resp) {
		t.Fatalf("expected 200 application/json not to be session expired")
	}

	// 302 redirect non-follow + scrubbed Location + IsSessionExpired
	req, _ = u.NewRequest(context.Background(), http.MethodGet, "/redirect", "", nil)
	resp, err = client.Do(req)
	if err != nil {
		t.Fatalf("Do redirect: %v", err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusFound {
		t.Fatalf("expected 302 not followed, got %d", resp.StatusCode)
	}
	assertNoLeak(t, "Location header", resp.Header.Get("Location"))
	if !secreturl.IsSessionExpired(resp) {
		t.Fatalf("expected 302 to be session expired")
	}

	// 404 & text/html -> session expired; nil -> session expired
	if !secreturl.IsSessionExpired(nil) {
		t.Fatalf("expected nil response to be session expired")
	}
	for _, p := range []string{"/notfound", "/html"} {
		req, _ = u.NewRequest(context.Background(), http.MethodGet, p, "", nil)
		resp, err = client.Do(req)
		if err != nil {
			t.Fatalf("Do %s: %v", p, err)
		}
		_ = resp.Body.Close()
		if !secreturl.IsSessionExpired(resp) {
			t.Fatalf("expected %s to be session expired", p)
		}
	}

	// Context canceled / deadline exceeded preserved while scrubbing URL
	ctxCanceled, cancel := context.WithCancel(context.Background())
	cancel()
	req, _ = u.NewRequest(ctxCanceled, http.MethodGet, "/v1/models", "", nil)
	_, err = client.Transport.RoundTrip(req) //nolint:bodyclose // request expected to fail with context.Canceled
	if err == nil {
		t.Fatalf("expected canceled error from RoundTrip")
	}
	assertNoLeak(t, "RoundTrip canceled error", err.Error())
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("expected errors.Is(err, context.Canceled) from RoundTrip, got %v", err)
	}
	_, err = client.Do(req) //nolint:bodyclose // request expected to fail with context.Canceled
	if err == nil {
		t.Fatalf("expected canceled error from Do")
	}
	err = u.ScrubError(err)
	assertNoLeak(t, "canceled error", err.Error())
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("expected errors.Is(err, context.Canceled), got %v", err)
	}

	ctxDeadline, cancelDeadline := context.WithDeadline(context.Background(), time.Now().Add(-time.Second))
	defer cancelDeadline()
	req, _ = u.NewRequest(ctxDeadline, http.MethodGet, "/v1/models", "", nil)
	_, err = client.Do(req) //nolint:bodyclose // request expected to fail with context.DeadlineExceeded
	if err == nil {
		t.Fatalf("expected deadline error")
	}
	err = u.ScrubError(err)
	assertNoLeak(t, "deadline error", err.Error())
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("expected errors.Is(err, context.DeadlineExceeded), got %v", err)
	}

	// Closed server (*url.Error) scrubbed
	srv.Close()
	req, _ = u.NewRequest(context.Background(), http.MethodGet, "/v1/models", "", nil)
	_, err = client.Do(req) //nolint:bodyclose // request expected to fail against closed server
	if err == nil {
		t.Fatalf("expected connection error on closed server")
	}
	err = u.ScrubError(err)
	assertNoLeak(t, "connection error", err.Error())
}

func TestRejectArgsAndLoad(t *testing.T) {
	badArgs := []string{
		"https://example.invalid/foo",
		"http://127.0.0.1/foo",
		"/k/123/abc",
		"/proxy",
		"foo.kaggle.net",
		"kaggle.com",
		"KAGGLE_JUPYTER_URL=x",
		"--url",
		"-url",
		"--url=x",
		"-url=x",
		"--jupyter-url",
		"--token",
		"-token",
		sentinelJWE,
	}
	for _, a := range badArgs {
		if err := secreturl.RejectArgs([]string{"kgrun", a}); err == nil {
			t.Fatalf("expected RejectArgs to reject %q", a)
		}
	}

	goodArgs := []string{
		"kgrun", "serve", "probe", "save-url",
		"--listen", "127.0.0.1:18080", "[::1]:18080",
		"--keepalive-interval", "5m",
		"--keepalive-comment-interval", "5s",
		"--model", "mellum", "--ctx", "65536", "--kv-type", "f16", "--reconfigure",
	}
	if err := secreturl.RejectArgs(goodArgs); err != nil {
		t.Fatalf("expected goodArgs allowed, got: %v", err)
	}

	// Env ingestion + immediate Unsetenv (valid)
	if err := os.Setenv(secreturl.EnvVar, sentinelURL); err != nil {
		t.Fatal(err)
	}
	u, err := secreturl.Resolve(secreturl.ResolveOptions{Args: []string{"kgrun", "probe"}, SkipFile: true})
	if err != nil {
		t.Fatalf("Resolve from valid env: %v", err)
	}
	if _, ok := os.LookupEnv(secreturl.EnvVar); ok {
		t.Fatalf("expected %s to be unset after valid Resolve", secreturl.EnvVar)
	}
	assertNoLeak(t, "loaded env String()", u.String())

	// Env ingestion + immediate Unsetenv (invalid)
	if err := os.Setenv(secreturl.EnvVar, "bad-value-"+sentinelJWE); err != nil {
		t.Fatal(err)
	}
	if _, err := secreturl.Resolve(secreturl.ResolveOptions{Args: []string{"kgrun", "probe"}, SkipFile: true}); err == nil {
		t.Fatalf("expected error for invalid env")
	} else {
		assertNoLeak(t, "invalid env error", err.Error())
	}
	if _, ok := os.LookupEnv(secreturl.EnvVar); ok {
		t.Fatalf("expected %s to be unset after invalid Load", secreturl.EnvVar)
	}

	// Stdin fallback
	_ = os.Unsetenv(secreturl.EnvVar)
	u, err = secreturl.Resolve(secreturl.ResolveOptions{Args: []string{"kgrun", "probe"}, SkipFile: true, ReadStdin: true, Stdin: strings.NewReader(sentinelURL + "\n")})
	if err != nil {
		t.Fatalf("Resolve from stdin: %v", err)
	}
	assertNoLeak(t, "loaded stdin String()", u.String())

	// Missing both
	if _, err := secreturl.Resolve(secreturl.ResolveOptions{Args: []string{"kgrun", "probe"}, SkipFile: true, ReadStdin: true, Stdin: strings.NewReader("   ")}); err == nil {
		t.Fatalf("expected error when both env and stdin empty")
	}

	// Args rejected before env read
	if err := os.Setenv(secreturl.EnvVar, sentinelURL); err != nil {
		t.Fatal(err)
	}
	defer func() { _ = os.Unsetenv(secreturl.EnvVar) }()
	if _, err := secreturl.Resolve(secreturl.ResolveOptions{Args: []string{"kgrun", "--url"}, SkipFile: true}); err == nil {
		t.Fatalf("expected Resolve to reject forbidden arg")
	}
}
