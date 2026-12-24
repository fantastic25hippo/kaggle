package tests

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"
)

const (
	wantEngineURL    = "https://huggingface.co/avgrocketman/colab-compile-cache/resolve/165e20b760de22163de47254fe7f63515e57f23e/cpp/llamacpp/7de1119f/t4-sm_75-cu130/llama-server-t4-sm_75-cu130-7de1119f.tar.gz"
	wantEngineSHA256 = "83d7c9d3e5573cdd4f9f95fb008a881c49b95aa0fa4741fc21f40d68a8850867"
	wantModelURL     = "https://huggingface.co/avgrocketman/Mellum2.1-12B-A2.5B-Thinking-GGUF/resolve/c5575f4ff6969b858a1c1c80b78a32c987aa99d9/Mellum2.1-12B-A2.5B-Thinking-Q4_K_M.gguf"
	wantModelSHA256  = "ecc4d5b8107fc219e23c494b2d107552137637b6c6002ee713e0ba8af7fa2755"
)

func bootstrapScriptPath(t *testing.T) string {
	t.Helper()
	return filepath.Join(repoRoot(t), "kaggle", "bootstrap.sh")
}

func TestBootstrapStatic(t *testing.T) {
	scriptPath := bootstrapScriptPath(t)
	info, err := os.Stat(scriptPath)
	if err != nil {
		t.Fatalf("stat %s: %v", scriptPath, err)
	}
	if info.Mode()&0o111 == 0 {
		t.Fatalf("%s must be executable (mode=%v)", scriptPath, info.Mode())
	}

	cmd := exec.Command("bash", "-n", scriptPath)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("bash -n failed: %v\n%s", err, out)
	}

	raw, err := os.ReadFile(scriptPath)
	if err != nil {
		t.Fatalf("read %s: %v", scriptPath, err)
	}
	src := string(raw)

	mustContain := []string{
		"#!/usr/bin/env bash",
		"set -euo pipefail",
		wantEngineURL,
		wantEngineSHA256,
		wantModelURL,
		wantModelSHA256,
		"/tmp/kgrun",
		"awk 'NR==1",
		"LD_LIBRARY_PATH",
		"nohup env CUDA_VISIBLE_DEVICES=0",
		"</dev/null",
		"-ngl 99",
		"-c 8192",
		"--jinja",
		"--host 127.0.0.1",
		"mkfifo",
		"sha256sum",
	}
	for _, s := range mustContain {
		if !strings.Contains(src, s) {
			t.Errorf("bootstrap.sh missing required token %q", s)
		}
	}

	mustNotContain := []*regexp.Regexp{
		regexp.MustCompile(`(?i)\bpython[0-9.]*\b`),
		regexp.MustCompile(`/dev/shm`),
		regexp.MustCompile(`/kaggle/working`),
		regexp.MustCompile(`head\s+-n\s*1`),
		regexp.MustCompile(`--split-mode\s+tensor`),
		regexp.MustCompile(`-sm\s+tensor`),
		regexp.MustCompile(`(?i)\b(ngrok|cloudflared|bore|frp|tmate)\b`),
		regexp.MustCompile(`ssh\s+-R`),
		regexp.MustCompile(`0\.0\.0\.0`),
	}
	for _, re := range mustNotContain {
		if loc := re.FindString(src); loc != "" {
			t.Errorf("bootstrap.sh contains forbidden pattern %q (%s)", loc, re.String())
		}
	}
}

type bootstrapHarness struct {
	t           *testing.T
	scriptPath  string
	binDir      string
	fixtureDir  string
	stateDir    string
	kgrunDir    string
	kgrunPort   string
	realSHA256  string
	engineBytes []byte
	modelBytes  []byte
}

func newBootstrapHarness(t *testing.T) *bootstrapHarness {
	t.Helper()
	root := t.TempDir()
	binDir := filepath.Join(root, "mockbin")
	fixtureDir := filepath.Join(root, "fixtures")
	stateDir := filepath.Join(root, "state")
	kgrunDir := filepath.Join(root, "kgrun")
	for _, d := range []string{binDir, fixtureDir, stateDir} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatalf("mkdir %s: %v", d, err)
		}
	}

	realSHA256, err := exec.LookPath("sha256sum")
	if err != nil {
		t.Fatalf("locate real sha256sum: %v", err)
	}

	engineBytes := makeFakeEngineTarball(t)
	modelBytes := []byte("fake-gguf-model-payload-v1")

	if err := os.WriteFile(filepath.Join(fixtureDir, "engine.tar.gz"), engineBytes, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(fixtureDir, "model.gguf"), modelBytes, 0o644); err != nil {
		t.Fatal(err)
	}

	engineRealHex := sha256Hex(engineBytes)
	modelRealHex := sha256Hex(modelBytes)

	mockCurl := `#!/usr/bin/env bash
set -euo pipefail
url=""
for arg in "$@"; do
  case "$arg" in
    http://*|https://*) url="$arg" ;;
  esac
done
printf '%s\n' "$url" >> "$STATE_DIR/curl.log"
case "$url" in
  */health)
    if [[ -f "$STATE_DIR/health.always200" ]]; then
      exit 0
    fi
    if [[ -f "$STATE_DIR/health.forcefail" ]]; then
      exit 22
    fi
    if [[ -f "$STATE_DIR/server.ready" ]]; then
      exit 0
    fi
    exit 22
    ;;
  "` + wantEngineURL + `")
    printf 'engine\n' >> "$STATE_DIR/downloads.log"
    if [[ -f "$STATE_DIR/corrupt.engine" ]]; then
      printf 'corrupted-engine-bytes'
      exit 0
    fi
    cat "$FIXTURE_DIR/engine.tar.gz"
    ;;
  "` + wantModelURL + `")
    printf 'model\n' >> "$STATE_DIR/downloads.log"
    if [[ -f "$STATE_DIR/corrupt.model" ]]; then
      printf 'corrupted-model-bytes'
      exit 0
    fi
    cat "$FIXTURE_DIR/model.gguf"
    ;;
  *)
    printf 'unexpected curl url: %s\n' "$url" >&2
    exit 99
    ;;
esac
`
	mockSHA := `#!/usr/bin/env bash
set -euo pipefail
printf 'called\n' >> "$STATE_DIR/sha256sum.log"
actual="$("$REAL_SHA256SUM" | awk 'NR==1 {print $1}')"
if [[ "$actual" == "` + engineRealHex + `" ]]; then
  printf '` + wantEngineSHA256 + `  -\n'
elif [[ "$actual" == "` + modelRealHex + `" ]]; then
  printf '` + wantModelSHA256 + `  -\n'
else
  printf '0000000000000000000000000000000000000000000000000000000000000000  -\n'
fi
`
	if err := os.WriteFile(filepath.Join(binDir, "curl"), []byte(mockCurl), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(binDir, "sha256sum"), []byte(mockSHA), 0o755); err != nil {
		t.Fatal(err)
	}

	h := &bootstrapHarness{
		t:           t,
		scriptPath:  bootstrapScriptPath(t),
		binDir:      binDir,
		fixtureDir:  fixtureDir,
		stateDir:    stateDir,
		kgrunDir:    kgrunDir,
		kgrunPort:   "18923",
		realSHA256:  realSHA256,
		engineBytes: engineBytes,
		modelBytes:  modelBytes,
	}
	t.Cleanup(h.killFakeServer)
	return h
}

func (h *bootstrapHarness) killFakeServer() {
	data, err := os.ReadFile(filepath.Join(h.stateDir, "server.pid"))
	if err != nil {
		return
	}
	pid, err := strconv.Atoi(strings.TrimSpace(string(data)))
	if err != nil || pid <= 0 {
		return
	}
	_ = syscall.Kill(pid, syscall.SIGKILL)
}

func (h *bootstrapHarness) run() (string, error) {
	h.t.Helper()
	cmd := exec.Command("bash", h.scriptPath)
	cmd.Env = append(os.Environ(),
		"PATH="+h.binDir+":"+os.Getenv("PATH"),
		"KGRUN_DIR="+h.kgrunDir,
		"KGRUN_PORT="+h.kgrunPort,
		"KGRUN_HEALTH_WAIT_SECS=5",
		"STATE_DIR="+h.stateDir,
		"FIXTURE_DIR="+h.fixtureDir,
		"REAL_SHA256SUM="+h.realSHA256,
	)
	out, err := cmd.CombinedOutput()
	return string(out), err
}

func makeFakeEngineTarball(t *testing.T) []byte {
	t.Helper()
	script := `#!/usr/bin/env bash
set -euo pipefail
printf 'launch\n' >> "$STATE_DIR/server.launches"
printf '%s\n' "$$" > "$STATE_DIR/server.pid"
printf 'CUDA_VISIBLE_DEVICES=%s\nLD_LIBRARY_PATH=%s\n' "${CUDA_VISIBLE_DEVICES:-}" "${LD_LIBRARY_PATH:-}" > "$STATE_DIR/server.env"
printf '%s\n' "$*" > "$STATE_DIR/server.args"
touch "$STATE_DIR/server.ready"
exec sleep 30
`
	var buf bytes.Buffer
	gzw := gzip.NewWriter(&buf)
	tw := tar.NewWriter(gzw)
	hdr := &tar.Header{
		Name: "pkg/llama-server",
		Mode: 0o755,
		Size: int64(len(script)),
	}
	if err := tw.WriteHeader(hdr); err != nil {
		t.Fatal(err)
	}
	if _, err := tw.Write([]byte(script)); err != nil {
		t.Fatal(err)
	}
	if err := tw.Close(); err != nil {
		t.Fatal(err)
	}
	if err := gzw.Close(); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func sha256Hex(b []byte) string {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

func readLines(t *testing.T, path string) []string {
	t.Helper()
	data, err := os.ReadFile(path)
	if os.IsNotExist(err) {
		return nil
	}
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
	trimmed := strings.TrimSpace(string(data))
	if trimmed == "" {
		return nil
	}
	return strings.Split(trimmed, "\n")
}

func TestBootstrapFreshRestartAndShortCircuit(t *testing.T) {
	h := newBootstrapHarness(t)

	// 1. Fresh run: downloads both, hashes via FIFO, unpacks, starts server.
	out, err := h.run()
	if err != nil {
		t.Fatalf("fresh run failed: %v\noutput:\n%s", err, out)
	}

	downloads := readLines(t, filepath.Join(h.stateDir, "downloads.log"))
	if len(downloads) != 2 {
		t.Fatalf("expected 2 downloads on fresh run, got %v", downloads)
	}
	if downloads[0] != "engine" || downloads[1] != "model" {
		t.Fatalf("unexpected download order: %v", downloads)
	}

	hashes := readLines(t, filepath.Join(h.stateDir, "sha256sum.log"))
	if len(hashes) != 2 {
		t.Fatalf("expected 2 sha256sum calls on fresh run, got %d", len(hashes))
	}

	envBytes, err := os.ReadFile(filepath.Join(h.stateDir, "server.env"))
	if err != nil {
		t.Fatalf("read server.env: %v", err)
	}
	envStr := string(envBytes)
	if !strings.Contains(envStr, "CUDA_VISIBLE_DEVICES=0") {
		t.Fatalf("expected CUDA_VISIBLE_DEVICES=0 in server.env, got:\n%s", envStr)
	}
	wantLibDir := filepath.Join(h.kgrunDir, "bin", "pkg")
	if !strings.Contains(envStr, wantLibDir) {
		t.Fatalf("expected LD_LIBRARY_PATH to contain %s, got:\n%s", wantLibDir, envStr)
	}

	argsBytes, err := os.ReadFile(filepath.Join(h.stateDir, "server.args"))
	if err != nil {
		t.Fatalf("read server.args: %v", err)
	}
	argsStr := string(argsBytes)
	for _, flag := range []string{"--host 127.0.0.1", "--port " + h.kgrunPort, "-ngl 99", "-c 8192", "--jinja"} {
		if !strings.Contains(argsStr, flag) {
			t.Fatalf("expected server args to contain %q, got: %s", flag, argsStr)
		}
	}

	// Verify unpacked marker exists.
	markerBytes, err := os.ReadFile(filepath.Join(h.kgrunDir, "bin", ".engine.unpacked"))
	if err != nil {
		t.Fatalf("expected .engine.unpacked marker: %v", err)
	}
	if strings.TrimSpace(string(markerBytes)) != wantEngineSHA256 {
		t.Fatalf("unexpected .engine.unpacked marker: %q", string(markerBytes))
	}

	// 2. Restart (intra-session cache hit): /health fails initially, markers present -> no re-download, no re-hash, relaunches server.
	h.killFakeServer()
	_ = os.Remove(filepath.Join(h.stateDir, "server.ready"))
	_ = os.Remove(filepath.Join(h.stateDir, "downloads.log"))
	_ = os.Remove(filepath.Join(h.stateDir, "sha256sum.log"))

	out, err = h.run()
	if err != nil {
		t.Fatalf("restart run failed: %v\noutput:\n%s", err, out)
	}
	if d := readLines(t, filepath.Join(h.stateDir, "downloads.log")); len(d) != 0 {
		t.Fatalf("expected 0 downloads on restart cache hit, got %v", d)
	}
	if s := readLines(t, filepath.Join(h.stateDir, "sha256sum.log")); len(s) != 0 {
		t.Fatalf("expected 0 sha256sum calls on restart cache hit, got %d", len(s))
	}
	if launches := readLines(t, filepath.Join(h.stateDir, "server.launches")); len(launches) != 2 {
		t.Fatalf("expected 2 total server launches after restart, got %d", len(launches))
	}

	// 3. /health 200 short-circuit: exits 0 immediately without download, hash, or relaunch.
	if err := os.WriteFile(filepath.Join(h.stateDir, "health.always200"), []byte("ok"), 0o644); err != nil {
		t.Fatal(err)
	}
	out, err = h.run()
	if err != nil {
		t.Fatalf("short-circuit run failed: %v\noutput:\n%s", err, out)
	}
	if d := readLines(t, filepath.Join(h.stateDir, "downloads.log")); len(d) != 0 {
		t.Fatalf("expected 0 downloads on short-circuit, got %v", d)
	}
	if s := readLines(t, filepath.Join(h.stateDir, "sha256sum.log")); len(s) != 0 {
		t.Fatalf("expected 0 sha256sum calls on short-circuit, got %d", len(s))
	}
	if launches := readLines(t, filepath.Join(h.stateDir, "server.launches")); len(launches) != 2 {
		t.Fatalf("expected server not relaunched on short-circuit, got %d launches", len(launches))
	}
}

func TestBootstrapSHA256Mismatch(t *testing.T) {
	for _, target := range []string{"engine", "model"} {
		t.Run(target, func(t *testing.T) {
			h := newBootstrapHarness(t)
			if err := os.WriteFile(filepath.Join(h.stateDir, "corrupt."+target), []byte("1"), 0o644); err != nil {
				t.Fatal(err)
			}

			out, err := h.run()
			if err == nil {
				t.Fatalf("expected non-zero exit on corrupted %s, got success:\n%s", target, out)
			}
			if launches := readLines(t, filepath.Join(h.stateDir, "server.launches")); len(launches) != 0 {
				t.Fatalf("expected server NOT launched on %s SHA256 mismatch, got %d launches", target, len(launches))
			}
			if target == "engine" {
				if _, err := os.Stat(filepath.Join(h.kgrunDir, "bin", ".engine.unpacked")); !os.IsNotExist(err) {
					t.Fatalf("expected .engine.unpacked marker NOT created on engine mismatch")
				}
			}
			if target == "model" {
				if _, err := os.Stat(filepath.Join(h.kgrunDir, "model.gguf.sha256")); !os.IsNotExist(err) {
					t.Fatalf("expected model marker NOT created on model mismatch")
				}
			}
		})
	}
}

func makeFakeHTTPServerTarball(t *testing.T) []byte {
	t.Helper()
	srcDir := t.TempDir()
	srcPath := filepath.Join(srcDir, "main.go")
	binPath := filepath.Join(srcDir, "llama-server")
	src := `package main

import (
	"fmt"
	"net/http"
	"os"
)

func main() {
	port := "8080"
	args := os.Args[1:]
	for i := 0; i+1 < len(args); i++ {
		if args[i] == "--port" {
			port = args[i+1]
		}
	}
	if sd := os.Getenv("STATE_DIR"); sd != "" {
		_ = os.WriteFile(sd+"/server.pid", []byte(fmt.Sprintf("%d\n", os.Getpid())), 0o644)
	}
	mux := http.NewServeMux()
	mux.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("{\"status\":\"ok\"}"))
	})
	_ = http.ListenAndServe("127.0.0.1:"+port, mux)
}
`
	if err := os.WriteFile(srcPath, []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}
	buildCmd := exec.Command("go", "build", "-o", binPath, srcPath)
	if out, err := buildCmd.CombinedOutput(); err != nil {
		t.Fatalf("build fake llama-server: %v\n%s", err, out)
	}
	binBytes, err := os.ReadFile(binPath)
	if err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	gzw := gzip.NewWriter(&buf)
	tw := tar.NewWriter(gzw)
	hdr := &tar.Header{
		Name: "pkg/llama-server",
		Mode: 0o755,
		Size: int64(len(binBytes)),
	}
	if err := tw.WriteHeader(hdr); err != nil {
		t.Fatal(err)
	}
	if _, err := tw.Write(binBytes); err != nil {
		t.Fatal(err)
	}
	if err := tw.Close(); err != nil {
		t.Fatal(err)
	}
	if err := gzw.Close(); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func TestBootstrapSurvivesSIGHUPAndClosedStdin(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("pick free port: %v", err)
	}
	port := strconv.Itoa(ln.Addr().(*net.TCPAddr).Port)
	_ = ln.Close()

	h := newBootstrapHarness(t)
	h.kgrunPort = port

	engineBytes := makeFakeHTTPServerTarball(t)
	if err := os.WriteFile(filepath.Join(h.fixtureDir, "engine.tar.gz"), engineBytes, 0o644); err != nil {
		t.Fatal(err)
	}
	engineRealHex := sha256Hex(engineBytes)
	mockSHA := `#!/usr/bin/env bash
set -euo pipefail
actual="$("$REAL_SHA256SUM" | awk 'NR==1 {print $1}')"
if [[ "$actual" == "` + engineRealHex + `" ]]; then
  printf '` + wantEngineSHA256 + `  -\n'
elif [[ "$actual" == "` + sha256Hex(h.modelBytes) + `" ]]; then
  printf '` + wantModelSHA256 + `  -\n'
else
  printf '0000000000000000000000000000000000000000000000000000000000000000  -\n'
fi
`
	if err := os.WriteFile(filepath.Join(h.binDir, "sha256sum"), []byte(mockSHA), 0o755); err != nil {
		t.Fatal(err)
	}

	realCurl, err := exec.LookPath("curl")
	if err != nil {
		t.Fatalf("locate real curl: %v", err)
	}
	mockCurl := `#!/usr/bin/env bash
set -euo pipefail
url=""
for arg in "$@"; do
  case "$arg" in
    http://*|https://*) url="$arg" ;;
  esac
done
case "$url" in
  */health)
    exec "` + realCurl + `" "$@"
    ;;
  "` + wantEngineURL + `")
    cat "$FIXTURE_DIR/engine.tar.gz"
    ;;
  "` + wantModelURL + `")
    cat "$FIXTURE_DIR/model.gguf"
    ;;
  *)
    printf 'unexpected curl url: %s\n' "$url" >&2
    exit 99
    ;;
esac
`
	if err := os.WriteFile(filepath.Join(h.binDir, "curl"), []byte(mockCurl), 0o755); err != nil {
		t.Fatal(err)
	}

	// Simulate `!curl ... | bash`: script bytes fed over stdin pipe which closes at EOF.
	scriptBytes, err := os.ReadFile(h.scriptPath)
	if err != nil {
		t.Fatalf("read bootstrap script: %v", err)
	}

	// Reset SIGHUP to SIG_DFL so the test is not masked if the parent runner ignores SIGHUP.
	cmd := exec.Command("env", "--default-signal=HUP", "bash")
	cmd.Stdin = bytes.NewReader(scriptBytes)
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	cmd.Env = append(os.Environ(),
		"PATH="+h.binDir+":"+os.Getenv("PATH"),
		"KGRUN_DIR="+h.kgrunDir,
		"KGRUN_PORT="+h.kgrunPort,
		"KGRUN_HEALTH_WAIT_SECS=5",
		"STATE_DIR="+h.stateDir,
		"FIXTURE_DIR="+h.fixtureDir,
		"REAL_SHA256SUM="+h.realSHA256,
	)
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("piped bootstrap run failed: %v\noutput:\n%s", err, out)
	}

	pidData, err := os.ReadFile(filepath.Join(h.stateDir, "server.pid"))
	if err != nil {
		t.Fatalf("read server.pid: %v", err)
	}
	pid, err := strconv.Atoi(strings.TrimSpace(string(pidData)))
	if err != nil || pid <= 0 {
		t.Fatalf("invalid server.pid %q: %v", string(pidData), err)
	}

	// Deliver SIGHUP to the launched server (simulating shell/cell hangup).
	if err := syscall.Kill(pid, syscall.SIGHUP); err != nil {
		t.Fatalf("send SIGHUP to pid %d: %v", pid, err)
	}
	time.Sleep(250 * time.Millisecond)

	if err := syscall.Kill(pid, 0); err != nil {
		t.Fatalf("fake server (pid=%d) did not survive SIGHUP: %v", pid, err)
	}

	stdinTarget, err := os.Readlink(fmt.Sprintf("/proc/%d/fd/0", pid))
	if err != nil {
		t.Fatalf("readlink /proc/%d/fd/0: %v", pid, err)
	}
	if stdinTarget != "/dev/null" {
		t.Fatalf("expected server stdin redirected to /dev/null, got %q", stdinTarget)
	}

	client := &http.Client{Timeout: 2 * time.Second}
	resp, err := client.Get("http://127.0.0.1:" + port + "/health")
	if err != nil {
		t.Fatalf("GET /health failed after SIGHUP: %v", err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("expected HTTP 200 on /health after SIGHUP, got %d", resp.StatusCode)
	}
}
