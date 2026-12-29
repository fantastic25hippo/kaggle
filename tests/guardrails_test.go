package tests

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"io"
	"io/fs"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

const (
	sentinelJWE  = "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..SENTINEL_IV_0001.SENTINEL_CT_0002.SENTINEL_TAG_0003"
	sentinelPath = "/k/12345678/" + sentinelJWE + "/proxy"
	sentinelURL  = "https://example.invalid" + sentinelPath
)

func repoRoot(t *testing.T) string {
	t.Helper()
	dir, err := os.Getwd()
	if err != nil {
		t.Fatalf("getwd: %v", err)
	}
	for {
		if _, err := os.Stat(filepath.Join(dir, "go.mod")); err == nil {
			return dir
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			t.Fatalf("could not locate go.mod from %s", dir)
		}
		dir = parent
	}
}

func assertNoLeak(t *testing.T, label, s string) {
	t.Helper()
	for _, needle := range []string{sentinelJWE, sentinelPath, sentinelURL, "SENTINEL_CT_0002", "SENTINEL_TAG_0003"} {
		if strings.Contains(s, needle) {
			t.Fatalf("%s leaked %q in: %s", label, needle, s)
		}
	}
}

func TestParseValidation(t *testing.T) {
	t.Parallel()
	valid := []string{
		sentinelURL,
		sentinelURL + "/",
		"  " + sentinelURL + "/  ",
		"http://127.0.0.1:8080" + sentinelPath,
		"http://[::1]:8080" + sentinelPath,
		"http://localhost:8080" + sentinelPath,
	}
	for _, raw := range valid {
		if _, err := secreturl.Parse(raw); err != nil {
			t.Fatalf("expected valid URL %q to parse, got: %v", raw, err)
		}
	}

	invalid := []string{
		"",
		"not a url",
		"http://example.invalid" + sentinelPath,
		"ftp://example.invalid" + sentinelPath,
		"https://user:pass@example.invalid" + sentinelPath,
		sentinelURL + "?token=abc",
		sentinelURL + "#frag",
		"https://example.invalid/k/12345678/" + sentinelJWE,
		"https://example.invalid/k/12345678/" + sentinelJWE + "/proxy/extra",
		"https://example.invalid/x/12345678/" + sentinelJWE + "/proxy",
		"https://example.invalid/k//" + sentinelJWE + "/proxy",
		"https://example.invalid/k/12345678/../proxy",
		"https://example.invalid/k/12345678/" + sentinelJWE + "/notproxy",
	}
	for _, raw := range invalid {
		_, err := secreturl.Parse(raw)
		if err == nil {
			t.Fatalf("expected invalid URL to be rejected: %q", raw)
		}
		assertNoLeak(t, "Parse error", err.Error())
		if raw != "" && len(raw) > 8 && strings.Contains(err.Error(), raw) {
			t.Fatalf("Parse error echoed raw input: %q", err.Error())
		}
	}
}

func TestSentinelZeroLeak(t *testing.T) {
	t.Parallel()
	u, err := secreturl.Parse(sentinelURL)
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}

	formatted := fmt.Sprintf("%s %v %#v %+v | %s %v %#v %+v", u, u, u, u, *u, *u, *u, *u)
	assertNoLeak(t, "fmt.Sprintf", formatted)
	if !strings.Contains(formatted, secreturl.Redacted) {
		t.Fatalf("expected redacted marker in %q", formatted)
	}

	jPtr, err := json.Marshal(u)
	if err != nil {
		t.Fatalf("json.Marshal(u): %v", err)
	}
	jVal, err := json.Marshal(*u)
	if err != nil {
		t.Fatalf("json.Marshal(*u): %v", err)
	}
	if string(jPtr) != `"[REDACTED]"` || string(jVal) != `"[REDACTED]"` {
		t.Fatalf("unexpected JSON: ptr=%s val=%s", jPtr, jVal)
	}

	var textBuf, jsonBuf bytes.Buffer
	slog.New(slog.NewTextHandler(&textBuf, nil)).Info("msg", "ptr", u, "val", *u)
	slog.New(slog.NewJSONHandler(&jsonBuf, nil)).Info("msg", "ptr", u, "val", *u)
	assertNoLeak(t, "slog text", textBuf.String())
	assertNoLeak(t, "slog json", jsonBuf.String())

	mt, err := u.MarshalText()
	if err != nil || string(mt) != secreturl.Redacted {
		t.Fatalf("MarshalText: %q, %v", mt, err)
	}

	// Scrub full URL, JWE, path, and arbitrary /k/<id>/<jwe>
	other := "leak at /k/99999/arbitrary_jwe_segment/proxy and " + sentinelURL
	scrubbed := u.Scrub(other)
	assertNoLeak(t, "Scrub", scrubbed)
	if strings.Contains(scrubbed, "arbitrary_jwe_segment") {
		t.Fatalf("Scrub missed arbitrary /k/<id>/<jwe>: %s", scrubbed)
	}

	// Panic recovery with Scrub
	func() {
		defer func() {
			r := recover()
			if r == nil {
				t.Fatalf("expected panic")
			}
			assertNoLeak(t, "panic scrub", u.Scrub(fmt.Sprint(r)))
		}()
		panic("boom " + sentinelURL)
	}()
}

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
	resp.Body.Close()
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
	resp.Body.Close()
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
		resp.Body.Close()
		if !secreturl.IsSessionExpired(resp) {
			t.Fatalf("expected %s to be session expired", p)
		}
	}

	// Context canceled / deadline exceeded preserved while scrubbing URL
	ctxCanceled, cancel := context.WithCancel(context.Background())
	cancel()
	req, _ = u.NewRequest(ctxCanceled, http.MethodGet, "/v1/models", "", nil)
	_, err = client.Transport.RoundTrip(req)
	if err == nil {
		t.Fatalf("expected canceled error from RoundTrip")
	}
	assertNoLeak(t, "RoundTrip canceled error", err.Error())
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("expected errors.Is(err, context.Canceled) from RoundTrip, got %v", err)
	}
	_, err = client.Do(req)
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
	_, err = client.Do(req)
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
	_, err = client.Do(req)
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
	u, err := secreturl.Load([]string{"kgrun", "probe"}, nil)
	if err != nil {
		t.Fatalf("Load from valid env: %v", err)
	}
	if _, ok := os.LookupEnv(secreturl.EnvVar); ok {
		t.Fatalf("expected %s to be unset after valid Load", secreturl.EnvVar)
	}
	assertNoLeak(t, "loaded env String()", u.String())

	// Env ingestion + immediate Unsetenv (invalid)
	if err := os.Setenv(secreturl.EnvVar, "bad-value-"+sentinelJWE); err != nil {
		t.Fatal(err)
	}
	if _, err := secreturl.Load([]string{"kgrun", "probe"}, nil); err == nil {
		t.Fatalf("expected error for invalid env")
	} else {
		assertNoLeak(t, "invalid env error", err.Error())
	}
	if _, ok := os.LookupEnv(secreturl.EnvVar); ok {
		t.Fatalf("expected %s to be unset after invalid Load", secreturl.EnvVar)
	}

	// Stdin fallback
	_ = os.Unsetenv(secreturl.EnvVar)
	u, err = secreturl.Load([]string{"kgrun", "probe"}, strings.NewReader(sentinelURL+"\n"))
	if err != nil {
		t.Fatalf("Load from stdin: %v", err)
	}
	assertNoLeak(t, "loaded stdin String()", u.String())

	// Missing both
	if _, err := secreturl.Load([]string{"kgrun", "probe"}, strings.NewReader("   ")); err == nil {
		t.Fatalf("expected error when both env and stdin empty")
	}

	// Args rejected before env read
	if err := os.Setenv(secreturl.EnvVar, sentinelURL); err != nil {
		t.Fatal(err)
	}
	defer os.Unsetenv(secreturl.EnvVar)
	if _, err := secreturl.Load([]string{"kgrun", "--url"}, nil); err == nil {
		t.Fatalf("expected Load to reject forbidden arg")
	}
}

func TestRuntimeURLFileSecurity(t *testing.T) {
	t.Setenv("KGRUN_URL_FILE", "")
	t.Setenv("XDG_RUNTIME_DIR", "")
	if got := secreturl.RuntimeURLPath(); got != "" {
		t.Fatalf("expected empty RuntimeURLPath, got %q", got)
	}
	t.Setenv("XDG_RUNTIME_DIR", "/run/user/1000")
	if got, want := secreturl.RuntimeURLPath(), filepath.Join("/run/user/1000", "kgrun.url"); got != want {
		t.Fatalf("RuntimeURLPath=%q, want %q", got, want)
	}
	t.Setenv("KGRUN_URL_FILE", "/custom/override.url")
	if got := secreturl.RuntimeURLPath(); got != "/custom/override.url" {
		t.Fatalf("RuntimeURLPath override=%q", got)
	}

	u, err := secreturl.Parse(sentinelURL)
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	path := filepath.Join(dir, "kgrun.url")
	if err := secreturl.SaveFile(path, u); err != nil {
		t.Fatalf("SaveFile: %v", err)
	}
	fi, err := os.Lstat(path)
	if err != nil {
		t.Fatal(err)
	}
	if fi.Mode().Perm() != 0600 {
		t.Fatalf("expected 0600 perms, got %o", fi.Mode().Perm())
	}
	loaded, err := secreturl.LoadFile(path)
	if err != nil {
		t.Fatalf("LoadFile: %v", err)
	}
	assertNoLeak(t, "loaded String()", loaded.String())

	// Bad permissions rejected on read
	if err := os.Chmod(path, 0644); err != nil {
		t.Fatal(err)
	}
	if _, err := secreturl.LoadFile(path); err == nil {
		t.Fatalf("expected 0644 file to be rejected on LoadFile")
	} else {
		assertNoLeak(t, "bad perms error", err.Error())
	}
	_ = os.Chmod(path, 0600)

	// Symlink rejected on both read and write
	target := filepath.Join(dir, "real.url")
	if err := os.WriteFile(target, []byte(sentinelURL+"\n"), 0600); err != nil {
		t.Fatal(err)
	}
	sym := filepath.Join(dir, "sym.url")
	if err := os.Symlink(target, sym); err != nil {
		t.Fatal(err)
	}
	if _, err := secreturl.LoadFile(sym); err == nil {
		t.Fatalf("expected symlink rejected on LoadFile")
	} else {
		assertNoLeak(t, "symlink load error", err.Error())
	}
	if err := secreturl.SaveFile(sym, u); err == nil {
		t.Fatalf("expected symlink rejected on SaveFile")
	} else {
		assertNoLeak(t, "symlink save error", err.Error())
	}
	if err := secreturl.SaveFile(path, nil); err == nil {
		t.Fatalf("expected nil SecretURL rejected on SaveFile")
	}
}

func TestValidateLoopbackListen(t *testing.T) {
	t.Parallel()
	accept := []string{"127.0.0.1:18080", "127.0.0.1:0", "[::1]:18080"}
	for _, addr := range accept {
		if err := secreturl.ValidateLoopbackListen(addr); err != nil {
			t.Fatalf("expected %q accepted, got %v", addr, err)
		}
	}
	reject := []string{
		":18080",
		"0.0.0.0:18080",
		"[::]:18080",
		"192.168.1.5:18080",
		"localhost:18080",
		"127.0.0.1:99999",
		"127.0.0.1:-1",
		"127.0.0.1:abc",
		"127.0.0.1",
	}
	for _, addr := range reject {
		if err := secreturl.ValidateLoopbackListen(addr); err == nil {
			t.Fatalf("expected %q rejected", addr)
		}
	}
}

func TestStaticToSLint(t *testing.T) {
	t.Parallel()
	root := repoRoot(t)
	banned := []*regexp.Regexp{
		regexp.MustCompile(`(?i)\bngrok\b`),
		regexp.MustCompile(`(?i)\bcloudflared\b`),
		regexp.MustCompile(`(?i)\bbore\b`),
		regexp.MustCompile(`(?i)\bfrp\b`),
		regexp.MustCompile(`(?i)\btmate\b`),
		regexp.MustCompile(`ssh\s+-R`),
		regexp.MustCompile(`0\.0\.0\.0`),
		regexp.MustCompile(`":[0-9]{2,5}"`),
		regexp.MustCompile(`(?i)\b(puppeteer|playwright|selenium|chromedriver|xdotool)\b`),
	}

	var targets []string
	err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			if d.Name() == ".git" {
				return filepath.SkipDir
			}
			return nil
		}
		if strings.HasSuffix(path, ".go") && !strings.HasSuffix(path, "_test.go") {
			targets = append(targets, path)
		}
		return nil
	})
	if err != nil {
		t.Fatalf("walk repo: %v", err)
	}

	shFiles, _ := filepath.Glob(filepath.Join(root, "kaggle", "*.sh"))
	targets = append(targets, shFiles...)

	configsDir := filepath.Join(root, "configs")
	if info, statErr := os.Stat(configsDir); statErr == nil && info.IsDir() {
		err = filepath.WalkDir(configsDir, func(path string, d fs.DirEntry, err error) error {
			if err != nil {
				return err
			}
			if !d.IsDir() && strings.HasSuffix(path, ".json") {
				targets = append(targets, path)
			}
			return nil
		})
		if err != nil {
			t.Fatalf("walk configs: %v", err)
		}
	}

	for _, f := range targets {
		data, err := os.ReadFile(f)
		if err != nil {
			t.Fatalf("read %s: %v", f, err)
		}
		for _, re := range banned {
			if loc := re.Find(data); loc != nil {
				t.Fatalf("ToS lint violation in %s: matched %q (%s)", f, string(loc), re.String())
			}
		}
	}
}

func TestRepoHygiene(t *testing.T) {
	t.Parallel()
	root := repoRoot(t)

	// Zero .py files & compute non-test Go LOC
	totalLOC := 0
	err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			if d.Name() == ".git" {
				return filepath.SkipDir
			}
			return nil
		}
		if strings.HasSuffix(path, ".py") {
			// Scoped exception: the t4x2 engine's fail-closed verifier and its
			// unit tests are Python by design (scripts/verify_e2e.py,
			// scripts/test_verify_e2e.py). Zero .py everywhere else.
			rel, _ := filepath.Rel(root, path)
			if strings.HasPrefix(rel, "t4x2-kaggle-engine/scripts/") {
				return nil
			}
			t.Fatalf("forbidden Python file: %s", path)
		}
		if strings.HasSuffix(path, ".go") && !strings.HasSuffix(path, "_test.go") {
			data, err := os.ReadFile(path)
			if err != nil {
				return err
			}
			// Strict per-file ceiling: raw newline count matching wc -l.
			if lineCount := bytes.Count(data, []byte("\n")); lineCount > 500 {
				rel, _ := filepath.Rel(root, path)
				t.Fatalf("non-test Go file %s has %d lines (max 500)", rel, lineCount)
			}
			sc := bufio.NewScanner(bytes.NewReader(data))
			for sc.Scan() {
				line := strings.TrimSpace(sc.Text())
				if line == "" || strings.HasPrefix(line, "//") {
					continue
				}
				totalLOC++
			}
			if err := sc.Err(); err != nil && err != io.EOF {
				return err
			}
		}
		return nil
	})
	if err != nil {
		t.Fatalf("walk hygiene: %v", err)
	}
	// Step 2 Control-Plane Collapse ratchet: permanently lowered 6200 -> 6050.
	maxGoLOC := 6050
	if totalLOC > maxGoLOC {
		t.Fatalf("non-test Go LOC %d exceeds budget %d", totalLOC, maxGoLOC)
	}

	// Final PR 4 ratchet: kaggle/*.sh <= 300 AND combined with supervisor.sh <= 285; zero awk JSON parsers.
	maxKaggleShLOC := 300
	shFiles, _ := filepath.Glob(filepath.Join(root, "kaggle", "*.sh"))
	awkJSONRe := regexp.MustCompile(`(?m)\bawk\b.*json|json.*\bawk\b`)
	totalShLOC := 0
	for _, p := range shFiles {
		data, err := os.ReadFile(p)
		if err != nil {
			t.Fatalf("read %s: %v", p, err)
		}
		src := string(data)
		totalShLOC += strings.Count(strings.TrimRight(src, "\n"), "\n") + 1
		if awkJSONRe.MatchString(src) {
			t.Fatalf("%s must not parse JSON with awk", p)
		}
	}
	if totalShLOC > maxKaggleShLOC {
		t.Fatalf("kaggle/*.sh LOC %d exceeds final PR 4 budget %d", totalShLOC, maxKaggleShLOC)
	}

	// Embedded supervisor script invariants: <= 285 lines, combined <= 285, zero awk JSON parsers, file-backed stderr.
	supPath := filepath.Join(root, "internal", "supervisor", "supervisor.sh")
	supData, err := os.ReadFile(supPath)
	if err != nil {
		t.Fatalf("read %s: %v", supPath, err)
	}
	supSrc := string(supData)
	supLines := strings.Count(strings.TrimRight(supSrc, "\n"), "\n") + 1
	if supLines > 285 {
		t.Fatalf("internal/supervisor/supervisor.sh has %d lines (max 285)", supLines)
	}
	if totalShLOC+supLines > 285 {
		t.Fatalf("combined kaggle/*.sh + supervisor.sh LOC %d exceeds budget 285", totalShLOC+supLines)
	}
	if awkJSONRe.MatchString(supSrc) {
		t.Fatalf("internal/supervisor/supervisor.sh must not parse JSON with awk")
	}
	if !strings.Contains(supSrc, `2>>"$ENGINE_ERR"`) && !strings.Contains(supSrc, `2>"$ENGINE_ERR"`) {
		t.Fatalf("internal/supervisor/supervisor.sh must redirect engine stderr to a file")
	}

	// Driver 580.178.04 negative assertion: forbid deprecated nvidia-smi fields in non-test supervisor/collect files.
	deprecatedSMI := []*regexp.Regexp{
		regexp.MustCompile(`clocks\.current\.mem\b`),
		regexp.MustCompile(`clocks\.max\.mem\b`),
		regexp.MustCompile(`clocks_throttle_reasons\.`),
	}
	for _, sub := range []string{"supervisor", "collect"} {
		subDir := filepath.Join(root, "internal", sub)
		_ = filepath.WalkDir(subDir, func(path string, d fs.DirEntry, err error) error {
			if err != nil || d.IsDir() || strings.HasSuffix(path, "_test.go") {
				return nil
			}
			data, rerr := os.ReadFile(path)
			if rerr != nil {
				return rerr
			}
			for _, re := range deprecatedSMI {
				if loc := re.Find(data); loc != nil {
					t.Errorf("deprecated nvidia-smi field %q in %s", string(loc), path)
				}
			}
			return nil
		})
	}

	// Inline Python probe literal cap: <= 40 lines per Python probe string literal in non-test *.go.
	const maxInlinePyLines = 40
	fset := token.NewFileSet()
	pyProbeMarker := regexp.MustCompile(`(?m)\b(import\s+(torch|os|sys|json|ctypes|resource|mmap|subprocess|time)|from\s+\w+\s+import|torch\.cuda|can_device_access_peer)\b`)
	err = filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			if d != nil && d.IsDir() && d.Name() == ".git" {
				return filepath.SkipDir
			}
			return err
		}
		if !strings.HasSuffix(path, ".go") || strings.HasSuffix(path, "_test.go") {
			return nil
		}
		fileAST, parseErr := parser.ParseFile(fset, path, nil, 0)
		if parseErr != nil {
			return parseErr
		}
		ast.Inspect(fileAST, func(n ast.Node) bool {
			lit, ok := n.(*ast.BasicLit)
			if !ok || lit.Kind != token.STRING {
				return true
			}
			val, unqErr := strconv.Unquote(lit.Value)
			if unqErr != nil {
				return true
			}
			if !pyProbeMarker.MatchString(val) {
				return true
			}
			lineCount := strings.Count(strings.TrimRight(val, "\n"), "\n") + 1
			if lineCount > maxInlinePyLines {
				pos := fset.Position(lit.Pos())
				t.Errorf("inline Python probe literal at %s:%d has %d lines (max %d)", path, pos.Line, lineCount, maxInlinePyLines)
			}
			return true
		})
		return nil
	})
	if err != nil {
		t.Fatalf("walk inline python check: %v", err)
	}

	// Zero external dependencies in go.mod
	goMod, err := os.ReadFile(filepath.Join(root, "go.mod"))
	if err != nil {
		t.Fatalf("read go.mod: %v", err)
	}
	if strings.Contains(string(goMod), "require") {
		t.Fatalf("go.mod must have zero external dependencies")
	}

	// AGENTS.md line count <= 15
	agents, err := os.ReadFile(filepath.Join(root, "AGENTS.md"))
	if err != nil {
		t.Fatalf("read AGENTS.md: %v", err)
	}
	lines := strings.Count(strings.TrimRight(string(agents), "\n"), "\n") + 1
	if lines > 15 {
		t.Fatalf("AGENTS.md has %d lines (max 15)", lines)
	}

	// Required Executable Test #3: README.md <= 25 lines, 1:1 cmd/* & internal/* parity, valid local markdown links.
	readmeBytes, err := os.ReadFile(filepath.Join(root, "README.md"))
	if err != nil {
		t.Fatalf("read README.md: %v", err)
	}
	readmeText := string(readmeBytes)
	readmeLines := strings.Count(strings.TrimRight(readmeText, "\n"), "\n") + 1
	if readmeLines > 25 {
		t.Fatalf("README.md has %d lines (max 25)", readmeLines)
	}

	diskDirs := map[string]bool{}
	for _, top := range []string{"cmd", "internal"} {
		entries, err := os.ReadDir(filepath.Join(root, top))
		if err != nil {
			t.Fatalf("read dir %s: %v", top, err)
		}
		for _, e := range entries {
			if e.IsDir() {
				diskDirs[top+"/"+e.Name()] = true
			}
		}
	}
	readmePkgRe := regexp.MustCompile(`\b(cmd|internal)/([a-zA-Z0-9._-]+)`)
	readmeDirs := map[string]bool{}
	for _, m := range readmePkgRe.FindAllStringSubmatch(readmeText, -1) {
		readmeDirs[m[1]+"/"+m[2]] = true
	}
	for d := range diskDirs {
		if !readmeDirs[d] {
			t.Errorf("README.md missing top-level package directory %s", d)
		}
	}
	for d := range readmeDirs {
		if !diskDirs[d] {
			t.Errorf("README.md lists non-existent package directory %s", d)
		}
	}

	mdLinkRe := regexp.MustCompile(`\[[^\]]+\]\(([^)]+)\)`)
	for _, m := range mdLinkRe.FindAllStringSubmatch(readmeText, -1) {
		target := strings.TrimSpace(m[1])
		if target == "" || strings.HasPrefix(target, "http://") || strings.HasPrefix(target, "https://") || strings.HasPrefix(target, "#") {
			continue
		}
		if idx := strings.IndexByte(target, '#'); idx >= 0 {
			target = target[:idx]
		}
		if target == "" {
			continue
		}
		if _, err := os.Stat(filepath.Join(root, filepath.FromSlash(target))); err != nil {
			t.Errorf("README.md broken local link %q: %v", m[1], err)
		}
	}
}
