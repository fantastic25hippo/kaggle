package tests

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io/fs"
	"log/slog"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"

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

var tosBannedPatterns = append([]lintPattern{
	{re: regexp.MustCompile(`(?i)\bngrok\b`), ci: true, needles: [][]byte{[]byte("ngrok")}},
	{re: regexp.MustCompile(`(?i)\bcloudflared\b`), ci: true, needles: [][]byte{[]byte("cloudflared")}},
	{re: regexp.MustCompile(`(?i)\bcolrun\b`), ci: true, needles: [][]byte{[]byte("colrun")}},
	{re: regexp.MustCompile(`(?i)\bbore\b`), ci: true, needles: [][]byte{[]byte("bore")}},
	{re: regexp.MustCompile(`(?i)\bfrp\b`), ci: true, needles: [][]byte{[]byte("frp")}},
	{re: regexp.MustCompile(`(?i)\btmate\b`), ci: true, needles: [][]byte{[]byte("tmate")}},
	{re: regexp.MustCompile(`(?i)\blocaltunnel\b`), ci: true, needles: [][]byte{[]byte("localtunnel")}},
	{re: regexp.MustCompile(`ssh\s+-R`), needles: [][]byte{[]byte("ssh")}},
	{re: regexp.MustCompile(`0\.0\.0\.0`), needles: [][]byte{[]byte("0.0.0.0")}},
	{re: regexp.MustCompile(`":[0-9]{2,5}"`), needles: [][]byte{[]byte(`":`)}},
	{re: regexp.MustCompile(`(?i)\b(puppeteer|playwright|selenium|chromedriver|xdotool)\b`), ci: true, needles: [][]byte{[]byte("puppeteer"), []byte("playwright"), []byte("selenium"), []byte("chromedriver"), []byte("xdotool")}},
	// Literal tensor invocation only: a JSON `"split_mode": "tensor"`
	// param, a separate `"--split-mode"` flag_map entry, or the
	// boot-log detection string "split-mode tensor" are not matches.
	{re: regexp.MustCompile(`--split-mode[=\s]+tensor\b`), needles: [][]byte{[]byte("--split-mode")}},
}, secretOrPIIPatterns...)

func firstToSViolation(data []byte) (string, string) {
	return firstLintPatternMatch(data, tosBannedPatterns)
}

func isStaticToSTarget(path string) bool {
	base := filepath.Base(path)
	slashPath := filepath.ToSlash(path)
	if base == "Makefile" || strings.Contains(slashPath, "/.githooks/") || strings.HasPrefix(slashPath, ".githooks/") {
		return true
	}
	switch filepath.Ext(base) {
	case ".go":
		return !strings.HasSuffix(base, "_test.go")
	case ".sh", ".patch", ".yml", ".yaml", ".toml":
		return true
	case ".cpp", ".hpp", ".c", ".h", ".cu":
		return !strings.HasPrefix(base, "test_") && !strings.HasSuffix(base, "_test.cpp")
	default:
		return false
	}
}

func TestStaticToSLint(t *testing.T) {
	t.Parallel()
	root := repoRoot(t)

	var targets []string
	seen := map[string]bool{}
	addTarget := func(p string) {
		if !seen[p] {
			seen[p] = true
			targets = append(targets, p)
		}
	}
	err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			if d.Name() == ".git" || d.Name() == "build" {
				return filepath.SkipDir
			}
			return nil
		}
		if isStaticToSTarget(path) {
			addTarget(path)
		}
		return nil
	})
	if err != nil {
		t.Fatalf("walk repo: %v", err)
	}

	configsDir := filepath.Join(root, "configs")
	if info, statErr := os.Stat(configsDir); statErr == nil && info.IsDir() {
		err = filepath.WalkDir(configsDir, func(path string, d fs.DirEntry, err error) error {
			if err != nil {
				return err
			}
			if !d.IsDir() && strings.HasSuffix(path, ".json") {
				addTarget(path)
			}
			return nil
		})
		if err != nil {
			t.Fatalf("walk configs: %v", err)
		}
	}

	for _, mustCover := range []string{
		filepath.Join(root, "internal", "supervisor", "supervisor.sh"),
		filepath.Join(root, "t4x2-kaggle-engine", "scripts", "persist_build_dataset.sh"),
		filepath.Join(root, "Makefile"),
	} {
		if !seen[mustCover] {
			t.Fatalf("expected ToS lint target %s to be scanned", mustCover)
		}
	}

	for _, f := range targets {
		data, err := os.ReadFile(f)
		if err != nil {
			t.Fatalf("read %s: %v", f, err)
		}
		if match, pat := firstToSViolation(data); match != "" {
			t.Fatalf("ToS lint violation in %s: matched %q (%s)", f, match, pat)
		}
	}
}

func TestStaticToSLintBlocksLocaltunnel(t *testing.T) {
	t.Parallel()
	match, _ := firstToSViolation([]byte("npx localtunnel --port 8080\n"))
	if match == "" {
		t.Fatal("expected localtunnel to trigger ToS lint")
	}
	// Synthetic .yml token must be caught via the shared secret list.
	ymlToken := "env:\n  TOKEN: ghp_1234567890abcdefghij1234\n"
	if m, _ := firstToSViolation([]byte(ymlToken)); m == "" {
		t.Fatalf("expected ToS/secret lint to reject synthetic .yml token %q", ymlToken)
	}
	for _, target := range []string{
		filepath.Join(".github", "workflows", "ci.yml"),
		"ci.yaml", "config.toml", filepath.Join(".githooks", "pre-commit"),
	} {
		if !isStaticToSTarget(target) {
			t.Fatalf("expected %s to be a ToS lint target", target)
		}
	}
}
