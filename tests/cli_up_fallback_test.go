package tests

import (
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

func TestCLIUpStructuredUTCLogging(t *testing.T) {
	t.Parallel()
	bin := buildKgrun(t)
	_, rawURL := newMockCLIServer(t, func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "/v1/models") {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"data":[{"id":"demo-model"}]}`))
			return
		}
		w.WriteHeader(http.StatusOK)
	})
	tmp := t.TempDir()
	pidfile := filepath.Join(tmp, "kgrun.pid")
	logfile := filepath.Join(tmp, "kgrun.log")
	addr := freeLoopbackAddr(t)
	killPidfileOnCleanup(t, pidfile)
	env := append(baseEnvWithoutURL(), "KGRUN_NO_SYSTEMD=1")
	stdout, stderr, code := runKgrun(t, bin, env, rawURL+"\n",
		"up", "--read-stdin", "--skip-bootstrap", "--listen", addr, "--pidfile", pidfile, "--log", logfile)
	if code != 0 {
		t.Fatalf("kgrun up failed exit=%d stdout=%q stderr=%q", code, stdout, stderr)
	}
	var out map[string]any
	if err := json.Unmarshal([]byte(strings.TrimSpace(stdout)), &out); err != nil {
		t.Fatalf("stdout must be pure JSON: %q (%v)", stdout, err)
	}
	if out["ready"] != true || out["listen"] != addr {
		t.Fatalf("unexpected up JSON: %q", stdout)
	}
	assertNoSecretLeak(t, rawURL, stdout, stderr)
	assertNoFileLeak(t, rawURL, pidfile, logfile)
	raw, err := os.ReadFile(logfile)
	if err != nil {
		t.Fatalf("read log: %v", err)
	}
	logText := string(raw)
	startLine := findLogLine(t, logText, "up_start")
	readyLine := findLogLine(t, logText, "up_ready")
	assertUTCTimestamp(t, "up_start", startLine)
	assertUTCTimestamp(t, "up_ready", readyLine)
	for _, want := range []string{"level=INFO", "listen=" + addr, "model=", "ctx=", "kv_type=", "reconfigure=", "skip_bootstrap=true"} {
		if !strings.Contains(startLine, want) {
			t.Fatalf("up_start line missing %q: %q", want, startLine)
		}
	}
	for _, want := range []string{"level=INFO", "listen=" + addr, "model=", "ctx=", "kv_type=", "bootstrapped=false", "launcher=setsid", "duration_ms="} {
		if !strings.Contains(readyLine, want) {
			t.Fatalf("up_ready line missing %q: %q", want, readyLine)
		}
	}
	if !regexp.MustCompile(`duration_ms=\d+`).MatchString(readyLine) {
		t.Fatalf("up_ready line missing numeric duration_ms: %q", readyLine)
	}
}

func TestCLIUpBootstrapFailureLoggedAndScrubbed(t *testing.T) {
	t.Parallel()
	bin := buildKgrun(t)
	_, rawURL := newMockCLIServer(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/html")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("<html>login</html>"))
	})
	tmp := t.TempDir()
	pidfile := filepath.Join(tmp, "kgrun.pid")
	logfile := filepath.Join(tmp, "kgrun.log")
	addr := freeLoopbackAddr(t)
	env := append(baseEnvWithoutURL(), "KGRUN_NO_SYSTEMD=1")
	stdout, stderr, code := runKgrun(t, bin, env, rawURL+"\n",
		"up", "--read-stdin", "--configs-dir", filepath.Join(repoRoot(t), "configs"), "--bootstrap-timeout", "2s", "--listen", addr, "--pidfile", pidfile, "--log", logfile)
	if code != 1 {
		t.Fatalf("expected exit 1 on bootstrap failure, got %d stdout=%q stderr=%q", code, stdout, stderr)
	}
	assertNoSecretLeak(t, rawURL, stdout, stderr)
	assertNoFileLeak(t, rawURL, logfile)
	raw, err := os.ReadFile(logfile)
	if err != nil {
		t.Fatalf("read log: %v", err)
	}
	logText := string(raw)
	_ = findLogLine(t, logText, "up_start")
	failLine := findLogLine(t, logText, "up_bootstrap_failed")
	assertUTCTimestamp(t, "up_bootstrap_failed", failLine)
	for _, want := range []string{"level=ERROR", "listen=" + addr, "model=", "duration_ms=", "err="} {
		if !strings.Contains(failLine, want) {
			t.Fatalf("up_bootstrap_failed line missing %q: %q", want, failLine)
		}
	}
	if strings.Contains(failLine, `err=""`) {
		t.Fatalf("up_bootstrap_failed err must be populated: %q", failLine)
	}
}

func envWithOverrides(overrides map[string]string) []string {
	var env []string
	for _, kv := range baseEnvWithoutURL() {
		k, _, _ := strings.Cut(kv, "=")
		if _, skip := overrides[k]; !skip {
			env = append(env, kv)
		}
	}
	for k, v := range overrides {
		if v != "" {
			env = append(env, k+"="+v)
		}
	}
	return env
}

func TestCLISaveURLAndUpRuntimeFallback(t *testing.T) {
	t.Parallel()
	bin := buildKgrun(t)
	okHandler := func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "/v1/models") {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"data":[{"id":"demo-model"}]}`))
			return
		}
		w.WriteHeader(http.StatusOK)
	}
	_, rawURL := newMockCLIServer(t, okHandler)
	_, freshURL := newMockCLIServer(t, okHandler)
	tmp := t.TempDir()
	urlFile := filepath.Join(tmp, "kgrun.url")
	clipState := filepath.Join(tmp, "clip.txt")
	mockBin := filepath.Join(tmp, "bin")
	if err := os.MkdirAll(mockBin, 0755); err != nil {
		t.Fatal(err)
	}
	xclipScript := "#!/bin/sh\nif [ \"$1\" = \"-o\" ]; then\n  cat \"" + clipState + "\"\nelse\n  cat > \"" + clipState + "\"\nfi\n"
	if err := os.WriteFile(filepath.Join(mockBin, "xclip"), []byte(xclipScript), 0755); err != nil {
		t.Fatal(err)
	}
	basePath := os.Getenv("PATH")

	// 1) save-url fails cleanly when neither KGRUN_URL_FILE nor XDG_RUNTIME_DIR is set.
	noDirEnv := envWithOverrides(map[string]string{"KGRUN_URL_FILE": "", "XDG_RUNTIME_DIR": "", secreturl.EnvVar: rawURL})
	stdout, stderr, code := runKgrun(t, bin, noDirEnv, "", "save-url")
	if code == 0 || strings.Contains(stdout, `"saved":true`) {
		t.Fatalf("expected save-url failure without runtime dir, got code=%d stdout=%q stderr=%q", code, stdout, stderr)
	}
	assertNoSecretLeak(t, rawURL, stdout, stderr)

	// 2) save-url from env writes 0600 file and echoes {"saved":true} only.
	envSave := envWithOverrides(map[string]string{"KGRUN_URL_FILE": urlFile, "XDG_RUNTIME_DIR": "", secreturl.EnvVar: rawURL})
	stdout, stderr, code = runKgrun(t, bin, envSave, "", "save-url")
	if code != 0 || strings.TrimSpace(stdout) != `{"saved":true}` {
		t.Fatalf("save-url env failed code=%d stdout=%q stderr=%q", code, stdout, stderr)
	}
	assertNoSecretLeak(t, rawURL, stdout, stderr)
	fi, err := os.Lstat(urlFile)
	if err != nil || fi.Mode().Perm() != 0600 {
		t.Fatalf("expected 0600 url file, err=%v mode=%v", err, fi)
	}

	// 3) save-url from stdin overwrites 0600 file.
	plainEnv := envWithOverrides(map[string]string{"KGRUN_URL_FILE": urlFile, "XDG_RUNTIME_DIR": "", "WAYLAND_DISPLAY": "", "PATH": mockBin + ":" + basePath, "KGRUN_NO_SYSTEMD": "1"})
	stdout, stderr, code = runKgrun(t, bin, plainEnv, freshURL+"\n", "save-url")
	if code != 0 || strings.TrimSpace(stdout) != `{"saved":true}` {
		t.Fatalf("save-url stdin failed code=%d stdout=%q stderr=%q", code, stdout, stderr)
	}
	assertNoSecretLeak(t, freshURL, stdout, stderr)

	// 4) save-url from clipboard clears clipboard and saves 0600 file.
	if err := os.WriteFile(clipState, []byte(rawURL), 0600); err != nil {
		t.Fatal(err)
	}
	stdout, stderr, code = runKgrun(t, bin, plainEnv, "", "save-url")
	if code != 0 || strings.TrimSpace(stdout) != `{"saved":true}` {
		t.Fatalf("save-url clipboard failed code=%d stdout=%q stderr=%q", code, stdout, stderr)
	}
	assertNoSecretLeak(t, rawURL, stdout, stderr)
	if after, _ := os.ReadFile(clipState); strings.TrimSpace(string(after)) != "" {
		t.Fatalf("expected clipboard cleared after save-url, got %q", string(after))
	}

	// 5) up --from-clipboard with multi-line prompt text fails loudly and keeps clipboard intact.
	promptText := "Line 1: hello\nLine 2: do not clear me"
	if err := os.WriteFile(clipState, []byte(promptText), 0600); err != nil {
		t.Fatal(err)
	}
	pidfile := filepath.Join(tmp, "kgrun.pid")
	logfile := filepath.Join(tmp, "kgrun.log")
	addr := freeLoopbackAddr(t)
	killPidfileOnCleanup(t, pidfile)
	stdout, stderr, code = runKgrun(t, bin, plainEnv, "", "up", "--from-clipboard", "--skip-bootstrap", "--listen", addr, "--pidfile", pidfile, "--log", logfile)
	if code != 1 {
		t.Fatalf("up --from-clipboard with invalid clipboard expected exit 1, got code=%d stdout=%q stderr=%q", code, stdout, stderr)
	}
	if !strings.Contains(stderr, "clipboard URL invalid") {
		t.Fatalf("expected clipboard parse error in stderr, got %q", stderr)
	}
	if strings.Contains(stdout, promptText) || strings.Contains(stderr, promptText) {
		t.Fatalf("raw clipboard text leaked in output: stdout=%q stderr=%q", stdout, stderr)
	}
	if after, _ := os.ReadFile(clipState); string(after) != promptText {
		t.Fatalf("non-URL clipboard was modified: got %q want %q", string(after), promptText)
	}
	assertNoSecretLeak(t, rawURL, stdout, stderr)

	// 6) up --from-clipboard with fresh URL overrides stale env and saved file and clears clipboard.
	if err := os.WriteFile(clipState, []byte(freshURL), 0600); err != nil {
		t.Fatal(err)
	}
	staleEnv := envWithOverrides(map[string]string{"KGRUN_URL_FILE": urlFile, "XDG_RUNTIME_DIR": "", "WAYLAND_DISPLAY": "", "PATH": mockBin + ":" + basePath, "KGRUN_NO_SYSTEMD": "1", secreturl.EnvVar: rawURL})
	addr2 := freeLoopbackAddr(t)
	stdout, stderr, code = runKgrun(t, bin, staleEnv, "", "up", "--from-clipboard", "--skip-bootstrap", "--listen", addr2, "--pidfile", pidfile, "--log", logfile)
	if code != 0 {
		t.Fatalf("up --from-clipboard override failed code=%d stdout=%q stderr=%q", code, stdout, stderr)
	}
	if after, _ := os.ReadFile(clipState); strings.TrimSpace(string(after)) != "" {
		t.Fatalf("expected clipboard cleared on fresh URL override, got %q", string(after))
	}
	if saved, _ := os.ReadFile(urlFile); strings.TrimSpace(string(saved)) != freshURL {
		t.Fatalf("expected runtime URL file updated to fresh URL")
	}
	assertNoSecretLeak(t, freshURL, stdout, stderr)
	assertNoSecretLeak(t, rawURL, stdout, stderr)
	assertNoFileLeak(t, freshURL, pidfile, logfile)

	// 7) up without --from-clipboard falls back to saved runtime URL file when env/stdin empty.
	addr3 := freeLoopbackAddr(t)
	stdout, stderr, code = runKgrun(t, bin, plainEnv, "", "up", "--skip-bootstrap", "--listen", addr3, "--pidfile", pidfile, "--log", logfile)
	if code != 0 {
		t.Fatalf("up fallback without --from-clipboard failed code=%d stdout=%q stderr=%q", code, stdout, stderr)
	}
	assertNoSecretLeak(t, freshURL, stdout, stderr)

	// 8) up persists URL from stdin, and skips cleanly when KGRUN_URL_FILE and XDG_RUNTIME_DIR unset.
	addr4 := freeLoopbackAddr(t)
	stdout, stderr, code = runKgrun(t, bin, plainEnv, rawURL+"\n", "up", "--read-stdin", "--skip-bootstrap", "--listen", addr4, "--pidfile", pidfile, "--log", logfile)
	if code != 0 {
		t.Fatalf("up stdin persist failed code=%d stdout=%q stderr=%q", code, stdout, stderr)
	}
	if saved, _ := os.ReadFile(urlFile); strings.TrimSpace(string(saved)) != rawURL {
		t.Fatalf("expected runtime URL file updated from stdin")
	}
	noDirUp := envWithOverrides(map[string]string{"KGRUN_URL_FILE": "", "XDG_RUNTIME_DIR": "", "KGRUN_NO_SYSTEMD": "1"})
	addr5 := freeLoopbackAddr(t)
	stdout, stderr, code = runKgrun(t, bin, noDirUp, rawURL+"\n", "up", "--read-stdin", "--skip-bootstrap", "--listen", addr5, "--pidfile", pidfile, "--log", logfile)
	if code != 0 {
		t.Fatalf("up without runtime dir failed code=%d stdout=%q stderr=%q", code, stdout, stderr)
	}
	assertNoSecretLeak(t, rawURL, stdout, stderr)

	// 9) Bad perms (0644) and symlink fail closed on up.
	_ = os.Chmod(urlFile, 0644)
	stdout, stderr, code = runKgrun(t, bin, plainEnv, "", "up", "--skip-bootstrap", "--listen", freeLoopbackAddr(t), "--pidfile", pidfile, "--log", logfile)
	if code == 0 {
		t.Fatalf("expected up to fail closed on 0644 runtime URL file")
	}
	assertNoSecretLeak(t, rawURL, stdout, stderr)
	sym := filepath.Join(tmp, "sym.url")
	_ = os.Symlink(urlFile, sym)
	symEnv := envWithOverrides(map[string]string{"KGRUN_URL_FILE": sym, "XDG_RUNTIME_DIR": "", "KGRUN_NO_SYSTEMD": "1"})
	stdout, stderr, code = runKgrun(t, bin, symEnv, rawURL+"\n", "up", "--read-stdin", "--skip-bootstrap", "--listen", freeLoopbackAddr(t), "--pidfile", pidfile, "--log", logfile)
	if code == 0 {
		t.Fatalf("expected up to fail closed on symlink runtime URL file")
	}
	assertNoSecretLeak(t, rawURL, stdout, stderr)
}

func mustJSON(v any) []byte {
	b, _ := json.Marshal(v)
	return b
}
