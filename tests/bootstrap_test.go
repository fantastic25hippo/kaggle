package tests

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"regexp"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"
)

const (
	wantEngineURL          = "https://huggingface.co/avgrocketman/colab-compile-cache/resolve/cf10fabb5c4f0b6b4fafe3ff6257c810902efa83/cpp/llamacpp/5090ef2/t4-sm_75-cu130/llama-server-t4-sm_75-cu130-5090ef2.tar.gz"
	wantEngineSHA256       = "d2e6b5a1e331d0db81199222dbd9a8ed2ad6d7817e2dbdffbe24aa8dfffc19f3"
	wantEngineBinarySHA256 = "7712c567c230d2f9f0caf95860c8bd8c087df28367b96ead6c55f13181223e2f"
	wantEngineDataset      = "zainzulu/kgrun-engine-t4"
	wantEngineInputPath    = "datasets/zainzulu/kgrun-engine-t4/llama-server-t4-sm_75-cu130-5090ef2.tar.gz"
	wantEngineBinaryPath   = "datasets/zainzulu/kgrun-engine-t4/llama-server"
	wantModelURL           = "https://huggingface.co/avgrocketman/Mellum2.1-12B-A2.5B-Thinking-GGUF/resolve/c5575f4ff6969b858a1c1c80b78a32c987aa99d9/Mellum2.1-12B-A2.5B-Thinking-Q4_K_M.gguf"
	wantModelSHA256        = "ecc4d5b8107fc219e23c494b2d107552137637b6c6002ee713e0ba8af7fa2755"
	wantModelInputPath     = "mellum2-1-12b-a2-5b-thinking-gguf/Mellum2.1-12B-A2.5B-Thinking-Q4_K_M.gguf"
	wantModelBURL          = "https://huggingface.co/avgrocketman/SecondTestModel-GGUF/resolve/0000000000000000000000000000000000000000/SecondTestModel-Q4_K_M.gguf"
	wantModelBSHA256       = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
	wantModelBInputPath    = "second-test-model-gguf/SecondTestModel-Q4_K_M.gguf"
	wantQwenURL            = "https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/resolve/4a3a39659678d382ccdb388bced90e5a711cd5ea/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"
	wantQwenSHA256         = "ac0e2c1189e055faa36eff361580e79c5bd6f8e76bffb4ce547f167d53e31a61"
	wantQwenSizeBytes      = int64(22134528992)
	wantQwenDataset        = "zainzulu/qwen3-6-35b-a3b-gguf"
	wantQwenInputPath      = "datasets/zainzulu/qwen3-6-35b-a3b-gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"
	wantManifestURL        = "https://raw.githubusercontent.com/fantastic25hippo/kaggle/main/kaggle/models.json"
)

type manifestEngine struct {
	URL              string `json:"url"`
	SHA256           string `json:"sha256"`
	BinarySHA256     string `json:"binary_sha256,omitempty"`
	KaggleInputPath  string `json:"kaggle_input_path"`
	KaggleBinaryPath string `json:"kaggle_binary_path,omitempty"`
	KaggleDataset    string `json:"kaggle_dataset,omitempty"`
}

type manifestModel struct {
	ID              string   `json:"id"`
	Name            string   `json:"name"`
	GGUFURL         string   `json:"gguf_url"`
	GGUFSHA256      string   `json:"gguf_sha256"`
	GGUFSizeBytes   int64    `json:"gguf_size_bytes,omitempty"`
	KaggleInputPath string   `json:"kaggle_input_path"`
	KaggleDataset   string   `json:"kaggle_dataset,omitempty"`
	CUDADevices     string   `json:"cuda_visible_devices"`
	SplitMode       string   `json:"split_mode"`
	NCtx            int      `json:"n_ctx"`
	MaxTokens       int      `json:"max_tokens"`
	KVType          string   `json:"kv_type"`
	Reasoning       bool     `json:"reasoning"`
	Input           []string `json:"input"`
	ExtraArgs       []string `json:"extra_args"`
}

type manifestSpec struct {
	SchemaVersion int             `json:"schema_version"`
	DefaultModel  string          `json:"default_model"`
	Engine        manifestEngine  `json:"engine"`
	Models        []manifestModel `json:"models"`
}

func defaultTestModel() manifestModel {
	return manifestModel{
		ID:              "mellum",
		Name:            "Mellum2.1-12B-A2.5B-Thinking",
		GGUFURL:         wantModelURL,
		GGUFSHA256:      wantModelSHA256,
		KaggleInputPath: wantModelInputPath,
		CUDADevices:     "0",
		SplitMode:       "none",
		NCtx:            65536,
		MaxTokens:       16384,
		KVType:          "f16",
		Reasoning:       true,
		Input:           []string{"text"},
		ExtraArgs:       []string{"--jinja", "--metrics"},
	}
}

func qwenTestModel() manifestModel {
	return manifestModel{
		ID:              "qwen3.6-35b-a3b",
		Name:            "Qwen3.6-35B-A3B-UD-Q4_K_M",
		GGUFURL:         wantQwenURL,
		GGUFSHA256:      wantQwenSHA256,
		GGUFSizeBytes:   wantQwenSizeBytes,
		KaggleInputPath: wantQwenInputPath,
		KaggleDataset:   wantQwenDataset,
		CUDADevices:     "0,1",
		SplitMode:       "layer",
		NCtx:            131072,
		MaxTokens:       16384,
		KVType:          "f16",
		Reasoning:       true,
		Input:           []string{"text"},
		ExtraArgs:       []string{"--jinja", "-np", "1", "--flash-attn", "on", "--metrics", "--spec-type", "ngram-mod"},
	}
}

func secondTestModel() manifestModel {
	return manifestModel{
		ID:              "second-model",
		Name:            "SecondTestModel-Q4",
		GGUFURL:         wantModelBURL,
		GGUFSHA256:      wantModelBSHA256,
		KaggleInputPath: wantModelBInputPath,
		CUDADevices:     "0,1",
		SplitMode:       "layer",
		NCtx:            32768,
		MaxTokens:       8192,
		KVType:          "f16",
		Reasoning:       false,
		Input:           []string{"text"},
		ExtraArgs:       []string{"--jinja"},
	}
}

func testManifestSpec() manifestSpec {
	return manifestSpec{
		SchemaVersion: 1,
		DefaultModel:  "mellum",
		Engine: manifestEngine{
			URL:             wantEngineURL,
			SHA256:          wantEngineSHA256,
			KaggleInputPath: wantEngineInputPath,
		},
		Models: []manifestModel{defaultTestModel(), secondTestModel()},
	}
}

func bootstrapScriptPath(t *testing.T) string {
	t.Helper()
	return filepath.Join(repoRoot(t), "kaggle", "bootstrap.sh")
}

func bootstrapManifestPath(t *testing.T) string {
	t.Helper()
	return filepath.Join(repoRoot(t), "kaggle", "models.json")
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
		"KGRUN_MANIFEST_FILE",
		"KGRUN_MANIFEST_URL",
		"KGRUN_REF",
		"KGRUN_MODEL",
		"KGRUN_CTX",
		"KGRUN_KV_TYPE",
		"KAGGLE_INPUT_DIR",
		"models.json",
		"active.env",
		"/tmp/kgrun",
		"awk",
		"sha256sum",
		"mkfifo",
		"stat -Lc",
		"curl -fsSL --retry 3",
		"LD_LIBRARY_PATH",
		"nohup env CUDA_VISIBLE_DEVICES",
		"</dev/null",
		"-ngl 99",
		"-ctk",
		"-ctv",
		"--split-mode layer",
		"--host 127.0.0.1",
		"python3",
		"kagglehub.dataset_download",
	}
	for _, s := range mustContain {
		if !strings.Contains(src, s) {
			t.Errorf("bootstrap.sh missing required token %q", s)
		}
	}

	mustNotContain := []*regexp.Regexp{
		regexp.MustCompile(`\bpython\b`),
		regexp.MustCompile(`(?i)(zainzulu|qwen|mellum)`),
		regexp.MustCompile(`\bjq\b`),
		regexp.MustCompile(`\bnode\b`),
		regexp.MustCompile(`/dev/shm`),
		regexp.MustCompile(`/kaggle/working`),
		regexp.MustCompile(`head\s+-n\s*1`),
		regexp.MustCompile(`--split-mode\s+tensor`),
		regexp.MustCompile(`-sm\s+tensor`),
		regexp.MustCompile(`(?i)\btensor\b`),
		regexp.MustCompile(`(?i)\b(ngrok|cloudflared|bore|frp|tmate)\b`),
		regexp.MustCompile(`ssh\s+-R`),
		regexp.MustCompile(`0\.0\.0\.0`),
		regexp.MustCompile(`":[0-9]{2,5}"`),
		regexp.MustCompile(`(?i)\b(puppeteer|playwright|selenium|chromedriver|xdotool)\b`),
	}
	for _, re := range mustNotContain {
		if loc := re.FindString(src); loc != "" {
			t.Errorf("bootstrap.sh contains forbidden pattern %q (%s)", loc, re.String())
		}
	}

	manifestPath := bootstrapManifestPath(t)
	manifestRaw, err := os.ReadFile(manifestPath)
	if err != nil {
		t.Fatalf("read %s: %v", manifestPath, err)
	}
	var got manifestSpec
	if err := json.Unmarshal(manifestRaw, &got); err != nil {
		t.Fatalf("models.json is not valid JSON: %v", err)
	}
	want := manifestSpec{
		SchemaVersion: 1,
		DefaultModel:  "mellum",
		Engine: manifestEngine{
			URL:              wantEngineURL,
			SHA256:           wantEngineSHA256,
			BinarySHA256:     wantEngineBinarySHA256,
			KaggleInputPath:  wantEngineInputPath,
			KaggleBinaryPath: wantEngineBinaryPath,
			KaggleDataset:    wantEngineDataset,
		},
		Models: []manifestModel{defaultTestModel(), qwenTestModel()},
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("models.json mismatch:\n got: %#v\nwant: %#v", got, want)
	}

	var rootObj map[string]json.RawMessage
	if err := json.Unmarshal(manifestRaw, &rootObj); err != nil {
		t.Fatal(err)
	}
	assertJSONKeys(t, "models.json root", rootObj, "schema_version", "default_model", "engine", "models")
	var engineObj map[string]json.RawMessage
	if err := json.Unmarshal(rootObj["engine"], &engineObj); err != nil {
		t.Fatal(err)
	}
	assertJSONKeys(t, "models.json engine", engineObj, "url", "sha256", "binary_sha256", "kaggle_input_path", "kaggle_binary_path", "kaggle_dataset")
	var modelsArr []map[string]json.RawMessage
	if err := json.Unmarshal(rootObj["models"], &modelsArr); err != nil {
		t.Fatal(err)
	}
	if len(modelsArr) != 2 {
		t.Fatalf("models.json models has %d entries, want 2", len(modelsArr))
	}
	baseModelKeys := []string{
		"id", "name", "gguf_url", "gguf_sha256", "kaggle_input_path",
		"cuda_visible_devices", "split_mode", "n_ctx", "max_tokens",
		"kv_type", "reasoning", "input", "extra_args",
	}
	assertJSONKeys(t, "models.json models[0]", modelsArr[0], baseModelKeys...)
	assertJSONKeys(t, "models.json models[1]", modelsArr[1], append(baseModelKeys, "gguf_size_bytes", "kaggle_dataset")...)
}

func assertJSONKeys(t *testing.T, label string, obj map[string]json.RawMessage, keys ...string) {
	t.Helper()
	if len(obj) != len(keys) {
		t.Fatalf("%s has %d keys, want %d (%v)", label, len(obj), len(keys), keys)
	}
	for _, k := range keys {
		if _, ok := obj[k]; !ok {
			t.Fatalf("%s missing key %q", label, k)
		}
	}
}

type bootstrapHarness struct {
	t                *testing.T
	root             string
	scriptPath       string
	binDir           string
	fixtureDir       string
	stateDir         string
	kgrunDir         string
	manifestPath     string
	kgrunPort        string
	realSHA256       string
	engineBytes      []byte
	modelBytes       []byte
	secondModelBytes []byte
	qwenModelBytes   []byte
}

func freePort(t *testing.T) string {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("pick free port: %v", err)
	}
	port := strconv.Itoa(ln.Addr().(*net.TCPAddr).Port)
	_ = ln.Close()
	return port
}

func newBootstrapHarness(t *testing.T) *bootstrapHarness {
	t.Helper()
	root := t.TempDir()
	binDir := filepath.Join(root, "mockbin")
	fixtureDir := filepath.Join(root, "fixtures")
	stateDir := filepath.Join(root, "state")
	kgrunDir := filepath.Join(root, "kgrun")
	manifestPath := filepath.Join(root, "models.json")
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
	modelBytes := []byte("GGUF-fake-model-payload-v1")
	secondModelBytes := []byte("GGUF-fake-model-payload-second-v1")
	qwenModelBytes := []byte("GGUF-fake-model-payload-qwen-v1")

	if err := os.WriteFile(filepath.Join(fixtureDir, "engine.tar.gz"), engineBytes, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(fixtureDir, "model.gguf"), modelBytes, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(fixtureDir, "second-model.gguf"), secondModelBytes, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(fixtureDir, "qwen.gguf"), qwenModelBytes, 0o644); err != nil {
		t.Fatal(err)
	}

	ms := testManifestSpec()
	prettyManifest, err := json.MarshalIndent(ms, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	minifiedManifest, err := json.Marshal(ms)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(manifestPath, append(prettyManifest, '\n'), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(fixtureDir, "manifest.json"), minifiedManifest, 0o644); err != nil {
		t.Fatal(err)
	}

	engineRealHex := sha256Hex(engineBytes)
	modelRealHex := sha256Hex(modelBytes)
	secondModelRealHex := sha256Hex(secondModelBytes)
	qwenModelRealHex := sha256Hex(qwenModelBytes)

	mockCurl := `#!/usr/bin/env bash
set -euo pipefail
url=""
out=""
prev=""
for arg in "$@"; do
  if [[ "$prev" == "-o" ]]; then out="$arg"; fi
  case "$arg" in
    http://*|https://*) url="$arg" ;;
  esac
  prev="$arg"
done
printf '%s\n' "$url" >> "$STATE_DIR/curl.log"
emit_fixture() {
  local src="$1"
  if [[ -n "$out" ]]; then
    cat "$src" > "$out"
  else
    cat "$src"
  fi
}
case "$url" in
  */health)
    if [[ -f "$STATE_DIR/health.always200" ]]; then
      exit 0
    fi
    if [[ -f "$STATE_DIR/health.forcefail" ]]; then
      exit 22
    fi
    if [[ -f "$STATE_DIR/server.ready" && -f "$STATE_DIR/server.pid" ]]; then
      pid="$(cat "$STATE_DIR/server.pid")"
      if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
        exit 0
      fi
    fi
    exit 22
    ;;
  http*models.json*)
    printf 'manifest\n' >> "$STATE_DIR/manifest.log"
    emit_fixture "$FIXTURE_DIR/manifest.json"
    ;;
  "` + wantEngineURL + `")
    printf 'engine\n' >> "$STATE_DIR/downloads.log"
    if [[ -f "$STATE_DIR/corrupt.engine" ]]; then
      printf 'corrupted-engine-bytes'
    else
      emit_fixture "$FIXTURE_DIR/engine.tar.gz"
    fi
    ;;
  "` + wantModelURL + `")
    printf 'model\n' >> "$STATE_DIR/downloads.log"
    if [[ -f "$STATE_DIR/corrupt.model" ]]; then
      printf 'corrupted-model-bytes'
    else
      emit_fixture "$FIXTURE_DIR/model.gguf"
    fi
    ;;
  "` + wantModelBURL + `")
    printf 'model-b\n' >> "$STATE_DIR/downloads.log"
    emit_fixture "$FIXTURE_DIR/second-model.gguf"
    ;;
  "` + wantQwenURL + `")
    printf 'model-qwen\n' >> "$STATE_DIR/downloads.log"
    emit_fixture "$FIXTURE_DIR/qwen.gguf"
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
elif [[ "$actual" == "` + secondModelRealHex + `" ]]; then
  printf '` + wantModelBSHA256 + `  -\n'
elif [[ "$actual" == "` + qwenModelRealHex + `" ]]; then
  printf '` + wantQwenSHA256 + `  -\n'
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
		t:                t,
		root:             root,
		scriptPath:       bootstrapScriptPath(t),
		binDir:           binDir,
		fixtureDir:       fixtureDir,
		stateDir:         stateDir,
		kgrunDir:         kgrunDir,
		manifestPath:     manifestPath,
		kgrunPort:        freePort(t),
		realSHA256:       realSHA256,
		engineBytes:      engineBytes,
		modelBytes:       modelBytes,
		secondModelBytes: secondModelBytes,
		qwenModelBytes:   qwenModelBytes,
	}
	t.Cleanup(h.killFakeServer)
	return h
}

func (h *bootstrapHarness) env(overrides ...string) []string {
	skip := map[string]bool{
		"STATE_DIR":        true,
		"FIXTURE_DIR":      true,
		"REAL_SHA256SUM":   true,
		"KAGGLE_INPUT_DIR": true,
	}
	m := map[string]string{}
	for _, kv := range os.Environ() {
		k, v, ok := strings.Cut(kv, "=")
		if !ok {
			continue
		}
		if strings.HasPrefix(k, "KGRUN_") || skip[k] {
			continue
		}
		m[k] = v
	}
	defaults := map[string]string{
		"PATH":                   h.binDir + ":" + os.Getenv("PATH"),
		"KGRUN_DIR":              h.kgrunDir,
		"KGRUN_PORT":             h.kgrunPort,
		"KGRUN_HEALTH_WAIT_SECS": "5",
		"KGRUN_MANIFEST_FILE":    h.manifestPath,
		"KAGGLE_INPUT_DIR":       filepath.Join(h.root, "no-kaggle-input"),
		"STATE_DIR":              h.stateDir,
		"FIXTURE_DIR":            h.fixtureDir,
		"REAL_SHA256SUM":         h.realSHA256,
	}
	for k, v := range defaults {
		m[k] = v
	}
	for _, kv := range overrides {
		k, v, ok := strings.Cut(kv, "=")
		if ok {
			m[k] = v
		}
	}
	out := make([]string, 0, len(m))
	for k, v := range m {
		out = append(out, k+"="+v)
	}
	return out
}

func (h *bootstrapHarness) runEnv(overrides ...string) (string, error) {
	h.t.Helper()
	cmd := exec.Command("bash", h.scriptPath)
	cmd.Env = h.env(overrides...)
	out, err := cmd.CombinedOutput()
	return string(out), err
}

func (h *bootstrapHarness) run() (string, error) {
	h.t.Helper()
	return h.runEnv()
}

func (h *bootstrapHarness) runPipedEnv(overrides ...string) (string, error) {
	h.t.Helper()
	scriptBytes, err := os.ReadFile(h.scriptPath)
	if err != nil {
		h.t.Fatalf("read bootstrap script: %v", err)
	}
	cmd := exec.Command("bash")
	cmd.Stdin = bytes.NewReader(scriptBytes)
	cmd.Env = h.env(append([]string{"KGRUN_MANIFEST_FILE="}, overrides...)...)
	out, err := cmd.CombinedOutput()
	return string(out), err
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

func (h *bootstrapHarness) serverPID() int {
	h.t.Helper()
	data, err := os.ReadFile(filepath.Join(h.stateDir, "server.pid"))
	if err != nil {
		h.t.Fatalf("read server.pid: %v", err)
	}
	pid, err := strconv.Atoi(strings.TrimSpace(string(data)))
	if err != nil || pid <= 0 {
		h.t.Fatalf("invalid server.pid %q: %v", string(data), err)
	}
	return pid
}

func (h *bootstrapHarness) serverArgs() string {
	h.t.Helper()
	data, err := os.ReadFile(filepath.Join(h.stateDir, "server.args"))
	if err != nil {
		h.t.Fatalf("read server.args: %v", err)
	}
	return string(data)
}

func (h *bootstrapHarness) serverEnv() string {
	h.t.Helper()
	data, err := os.ReadFile(filepath.Join(h.stateDir, "server.env"))
	if err != nil {
		h.t.Fatalf("read server.env: %v", err)
	}
	return string(data)
}

func (h *bootstrapHarness) downloads() []string {
	h.t.Helper()
	return readLines(h.t, filepath.Join(h.stateDir, "downloads.log"))
}

func (h *bootstrapHarness) hashes() []string {
	h.t.Helper()
	return readLines(h.t, filepath.Join(h.stateDir, "sha256sum.log"))
}

func (h *bootstrapHarness) launches() []string {
	h.t.Helper()
	return readLines(h.t, filepath.Join(h.stateDir, "server.launches"))
}

func (h *bootstrapHarness) curlURLs() []string {
	h.t.Helper()
	return readLines(h.t, filepath.Join(h.stateDir, "curl.log"))
}

func (h *bootstrapHarness) resetLogs() {
	_ = os.Remove(filepath.Join(h.stateDir, "downloads.log"))
	_ = os.Remove(filepath.Join(h.stateDir, "sha256sum.log"))
	_ = os.Remove(filepath.Join(h.stateDir, "manifest.log"))
	_ = os.Remove(filepath.Join(h.stateDir, "curl.log"))
}

func parseEnvFile(t *testing.T, path string) map[string]string {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
	out := map[string]string{}
	for _, line := range strings.Split(strings.TrimSpace(string(data)), "\n") {
		if line == "" {
			continue
		}
		k, v, ok := strings.Cut(line, "=")
		if ok {
			out[k] = v
		}
	}
	return out
}

func activeEnv(t *testing.T, h *bootstrapHarness) map[string]string {
	t.Helper()
	return parseEnvFile(t, filepath.Join(h.kgrunDir, "active.env"))
}

func assertPIDAlive(t *testing.T, pid int) {
	t.Helper()
	if err := syscall.Kill(pid, 0); err != nil {
		t.Fatalf("expected pid %d alive, got: %v", pid, err)
	}
}

func waitPIDGone(t *testing.T, pid int) {
	t.Helper()
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		if err := syscall.Kill(pid, 0); err != nil {
			return
		}
		if status, err := os.ReadFile(fmt.Sprintf("/proc/%d/status", pid)); err == nil && strings.Contains(string(status), "State:\tZ") {
			return
		}
		time.Sleep(50 * time.Millisecond)
	}
	t.Fatalf("expected pid %d to be gone", pid)
}

func writeKaggleInputFile(t *testing.T, inputDir, rel string, data []byte) string {
	t.Helper()
	p := filepath.Join(inputDir, filepath.FromSlash(rel))
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		t.Fatalf("mkdir %s: %v", filepath.Dir(p), err)
	}
	if err := os.WriteFile(p, data, 0o644); err != nil {
		t.Fatalf("write %s: %v", p, err)
	}
	return p
}

func assertNoNonHealthCurls(t *testing.T, h *bootstrapHarness) {
	t.Helper()
	for _, u := range h.curlURLs() {
		if !strings.HasSuffix(u, "/health") {
			t.Fatalf("expected zero downloads/manifest fetches, saw curl URL %q", u)
		}
	}
	if d := h.downloads(); len(d) != 0 {
		t.Fatalf("expected zero downloads, got %v", d)
	}
}

func fakeEngineServerScript() string {
	return `#!/usr/bin/env bash
set -euo pipefail
printf 'launch\n' >> "$STATE_DIR/server.launches"
printf '%s\n' "$$" > "$STATE_DIR/server.pid"
printf 'CUDA_VISIBLE_DEVICES=%s\nLD_LIBRARY_PATH=%s\n' "${CUDA_VISIBLE_DEVICES:-}" "${LD_LIBRARY_PATH:-}" > "$STATE_DIR/server.env"
printf '%s\n' "$*" > "$STATE_DIR/server.args"
printf 'fake-llama-server stdout boot line\n'
printf 'fake-llama-server stderr boot line\n' >&2
touch "$STATE_DIR/server.ready"
exec -a llama-server sleep 300
`
}

func makeFakeEngineTarball(t *testing.T) []byte {
	t.Helper()
	return makeTarballWithLlamaServer(t, fakeEngineServerScript())
}

func makeTarballWithLlamaServer(t *testing.T, script string) []byte {
	t.Helper()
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

func writeModifiedManifest(t *testing.T, mutate func(*manifestSpec)) string {
	t.Helper()
	ms := testManifestSpec()
	mutate(&ms)
	data, err := json.MarshalIndent(ms, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	p := filepath.Join(t.TempDir(), "models.json")
	if err := os.WriteFile(p, data, 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestBootstrapFreshRestartAndShortCircuit(t *testing.T) {
	h := newBootstrapHarness(t)

	// 1. Fresh run via script-adjacent kaggle/models.json (zero manifest network).
	out, err := h.runEnv("KGRUN_MANIFEST_FILE=")
	if err != nil {
		t.Fatalf("fresh run failed: %v\noutput:\n%s", err, out)
	}

	downloads := h.downloads()
	if len(downloads) != 2 {
		t.Fatalf("expected 2 downloads on fresh run, got %v", downloads)
	}
	if downloads[0] != "engine" || downloads[1] != "model" {
		t.Fatalf("unexpected download order: %v", downloads)
	}

	hashes := h.hashes()
	if len(hashes) != 2 {
		t.Fatalf("expected 2 sha256sum calls on fresh run, got %d", len(hashes))
	}

	cachedModel := filepath.Join(h.kgrunDir, "models", "mellum", "model.gguf")
	cachedData, err := os.ReadFile(cachedModel)
	if err != nil {
		t.Fatalf("expected per-model cached GGUF at %s: %v", cachedModel, err)
	}
	if !bytes.Equal(cachedData, h.modelBytes) {
		t.Fatalf("cached model content mismatch")
	}

	envStr := h.serverEnv()
	if !strings.Contains(envStr, "CUDA_VISIBLE_DEVICES=0") {
		t.Fatalf("expected CUDA_VISIBLE_DEVICES=0 in server.env, got:\n%s", envStr)
	}
	wantLibDir := filepath.Join(h.kgrunDir, "bin", "pkg")
	if !strings.Contains(envStr, wantLibDir) {
		t.Fatalf("expected LD_LIBRARY_PATH to contain %s, got:\n%s", wantLibDir, envStr)
	}

	argsStr := h.serverArgs()
	for _, flag := range []string{
		"--host 127.0.0.1",
		"--port " + h.kgrunPort,
		"-ngl 99",
		"-c 65536",
		"-ctk f16",
		"-ctv f16",
		"--jinja",
		"-m " + cachedModel,
	} {
		if !strings.Contains(argsStr, flag) {
			t.Fatalf("expected server args to contain %q, got: %s", flag, argsStr)
		}
	}
	if strings.Contains(argsStr, "--split-mode") {
		t.Fatalf("split_mode=none must not pass --split-mode, got: %s", argsStr)
	}

	markerBytes, err := os.ReadFile(filepath.Join(h.kgrunDir, "bin", ".engine.unpacked"))
	if err != nil {
		t.Fatalf("expected .engine.unpacked marker: %v", err)
	}
	if strings.TrimSpace(string(markerBytes)) != wantEngineSHA256 {
		t.Fatalf("unexpected .engine.unpacked marker: %q", string(markerBytes))
	}

	pid := h.serverPID()
	act := activeEnv(t, h)
	wantActive := map[string]string{
		"PID":                  strconv.Itoa(pid),
		"MODEL":                "mellum",
		"CTX":                  "65536",
		"KV_TYPE":              "f16",
		"SPLIT_MODE":           "none",
		"CUDA_VISIBLE_DEVICES": "0",
		"PORT":                 h.kgrunPort,
		"ENGINE_SHA256":        wantEngineSHA256,
		"MODEL_SHA256":         wantModelSHA256,
	}
	for k, want := range wantActive {
		if act[k] != want {
			t.Fatalf("active.env[%s] = %q, want %q (active=%v)", k, act[k], want, act)
		}
	}

	// 2. Restart (intra-session cache hit): /health fails initially, markers present -> no re-download, no re-hash, relaunches server.
	h.killFakeServer()
	_ = os.Remove(filepath.Join(h.stateDir, "server.ready"))
	h.resetLogs()

	out, err = h.run()
	if err != nil {
		t.Fatalf("restart run failed: %v\noutput:\n%s", err, out)
	}
	if d := h.downloads(); len(d) != 0 {
		t.Fatalf("expected 0 downloads on restart cache hit, got %v", d)
	}
	if s := h.hashes(); len(s) != 0 {
		t.Fatalf("expected 0 sha256sum calls on restart cache hit, got %d", len(s))
	}
	if launches := h.launches(); len(launches) != 2 {
		t.Fatalf("expected 2 total server launches after restart, got %d", len(launches))
	}
	restartedPID := h.serverPID()
	if restartedPID == pid {
		t.Fatalf("expected restart to launch a new PID, still %d", restartedPID)
	}
	if got := activeEnv(t, h)["PID"]; got != strconv.Itoa(restartedPID) {
		t.Fatalf("active.env PID = %q, want %d", got, restartedPID)
	}

	// 3. /health 200 with matching active.env short-circuits with zero downloads/hashes/restarts.
	if err := os.WriteFile(filepath.Join(h.stateDir, "health.always200"), []byte("ok"), 0o644); err != nil {
		t.Fatal(err)
	}
	h.resetLogs()
	out, err = h.run()
	if err != nil {
		t.Fatalf("short-circuit run failed: %v\noutput:\n%s", err, out)
	}
	if d := h.downloads(); len(d) != 0 {
		t.Fatalf("expected 0 downloads on short-circuit, got %v", d)
	}
	if s := h.hashes(); len(s) != 0 {
		t.Fatalf("expected 0 sha256sum calls on short-circuit, got %d", len(s))
	}
	if launches := h.launches(); len(launches) != 2 {
		t.Fatalf("expected server not relaunched on short-circuit, got %d launches", len(launches))
	}
	if gotPID := h.serverPID(); gotPID != restartedPID {
		t.Fatalf("short-circuit changed server PID from %d to %d", restartedPID, gotPID)
	}
	assertPIDAlive(t, restartedPID)
}

func TestBootstrapKaggleInputLocalFirst(t *testing.T) {
	t.Run("exact_path_and_fast_path", func(t *testing.T) {
		h := newBootstrapHarness(t)
		inputDir := filepath.Join(h.root, "kaggle-input-exact")
		enginePath := writeKaggleInputFile(t, inputDir, wantEngineInputPath, h.engineBytes)
		modelPath := writeKaggleInputFile(t, inputDir, wantModelInputPath, h.modelBytes)

		out, err := h.runEnv("KAGGLE_INPUT_DIR=" + inputDir)
		if err != nil {
			t.Fatalf("local-first run failed: %v\noutput:\n%s", err, out)
		}
		assertNoNonHealthCurls(t, h)
		if hashes := h.hashes(); len(hashes) != 1 {
			t.Fatalf("expected 1 local sha256sum call (engine only; model uses fast verify), got %d", len(hashes))
		}
		if launches := h.launches(); len(launches) != 1 {
			t.Fatalf("expected 1 launch, got %d", len(launches))
		}

		argsStr := h.serverArgs()
		if !strings.Contains(argsStr, "-m "+modelPath) {
			t.Fatalf("expected server -m to use local input path %q, got: %s", modelPath, argsStr)
		}
		cacheModel := filepath.Join(h.kgrunDir, "models", "mellum", "model.gguf")
		if strings.Contains(argsStr, cacheModel) {
			t.Fatalf("server args must not point at cache path %q", cacheModel)
		}
		if _, err := os.Stat(cacheModel); !os.IsNotExist(err) {
			t.Fatalf("expected NO copy of GGUF into %s", cacheModel)
		}
		if _, err := os.Stat(filepath.Join(h.kgrunDir, "engine.tar.gz")); !os.IsNotExist(err) {
			t.Fatalf("expected NO copy of engine tarball into KGRUN_DIR")
		}
		if _, err := os.Stat(filepath.Join(h.kgrunDir, "bin", ".engine.unpacked")); err != nil {
			t.Fatalf("expected engine unpacked marker: %v", err)
		}
		marker := filepath.Join(h.kgrunDir, "models", "mellum", "input.verified")
		markerData, err := os.ReadFile(marker)
		if err != nil {
			t.Fatalf("expected input.verified marker %s: %v", marker, err)
		}
		if !strings.Contains(string(markerData), wantModelSHA256) || !strings.Contains(string(markerData), modelPath) {
			t.Fatalf("unexpected input.verified marker content: %q", string(markerData))
		}
		if engineMarker, err := os.ReadFile(filepath.Join(h.kgrunDir, "engine.local.verified")); err == nil {
			if !strings.Contains(string(engineMarker), enginePath) {
				t.Fatalf("unexpected engine.local.verified marker: %q", string(engineMarker))
			}
		}

		// Second run: unchanged local file stats -> markers fast-path, zero re-hash.
		h.killFakeServer()
		_ = os.Remove(filepath.Join(h.stateDir, "server.ready"))
		h.resetLogs()

		out, err = h.runEnv("KAGGLE_INPUT_DIR=" + inputDir)
		if err != nil {
			t.Fatalf("second local-first run failed: %v\noutput:\n%s", err, out)
		}
		assertNoNonHealthCurls(t, h)
		if hashes := h.hashes(); len(hashes) != 0 {
			t.Fatalf("expected 0 sha256sum calls on verified-marker fast path, got %d", len(hashes))
		}
		if launches := h.launches(); len(launches) != 2 {
			t.Fatalf("expected relaunch on restart, got %d launches", len(launches))
		}
		if _, err := os.Stat(cacheModel); !os.IsNotExist(err) {
			t.Fatalf("expected still NO copy of GGUF into %s", cacheModel)
		}
	})

	t.Run("basename_fallback", func(t *testing.T) {
		h := newBootstrapHarness(t)
		inputDir := filepath.Join(h.root, "kaggle-input-nested")
		// Not at the exact kaggle_input_path; discovered by basename under datasets/models nesting.
		writeKaggleInputFile(t, inputDir, "datasets/owner/engine/llama-server-t4-sm_75-cu130-5090ef2.tar.gz", h.engineBytes)
		modelPath := writeKaggleInputFile(t, inputDir, "models/owner/slug/Mellum2.1-12B-A2.5B-Thinking-Q4_K_M.gguf", h.modelBytes)

		out, err := h.runEnv("KAGGLE_INPUT_DIR=" + inputDir)
		if err != nil {
			t.Fatalf("basename fallback run failed: %v\noutput:\n%s", err, out)
		}
		assertNoNonHealthCurls(t, h)
		if hashes := h.hashes(); len(hashes) != 1 {
			t.Fatalf("expected 1 local sha256sum call (engine only; model uses fast verify), got %d", len(hashes))
		}
		argsStr := h.serverArgs()
		if !strings.Contains(argsStr, "-m "+modelPath) {
			t.Fatalf("expected server -m to use nested local path %q, got: %s", modelPath, argsStr)
		}
		cacheModel := filepath.Join(h.kgrunDir, "models", "mellum", "model.gguf")
		if _, err := os.Stat(cacheModel); !os.IsNotExist(err) {
			t.Fatalf("expected NO copy of GGUF into %s", cacheModel)
		}
	})

	t.Run("corrupt_input_fails", func(t *testing.T) {
		h := newBootstrapHarness(t)
		inputDir := filepath.Join(h.root, "kaggle-input-corrupt")
		writeKaggleInputFile(t, inputDir, wantEngineInputPath, h.engineBytes)
		writeKaggleInputFile(t, inputDir, wantModelInputPath, []byte("corrupt-model-bytes"))

		out, err := h.runEnv("KAGGLE_INPUT_DIR=" + inputDir)
		if err == nil {
			t.Fatalf("expected non-zero exit on corrupt kaggle input, got success:\n%s", out)
		}
		if !strings.Contains(strings.ToLower(out), "magic") {
			t.Fatalf("expected GGUF magic header error on default fast verify, got:\n%s", out)
		}
		if launches := h.launches(); len(launches) != 0 {
			t.Fatalf("expected server NOT launched on corrupt input, got %d launches", len(launches))
		}
		marker := filepath.Join(h.kgrunDir, "models", "mellum", "input.verified")
		if _, err := os.Stat(marker); !os.IsNotExist(err) {
			t.Fatalf("expected input.verified marker NOT created on mismatch")
		}
		if d := h.downloads(); len(d) != 0 {
			t.Fatalf("expected zero downloads on corrupt local input, got %v", d)
		}
	})

	t.Run("absent_input_falls_back_to_hf", func(t *testing.T) {
		h := newBootstrapHarness(t)
		inputDir := filepath.Join(h.root, "absent-kaggle-input")
		_ = os.RemoveAll(inputDir)
		out, err := h.runEnv("KAGGLE_INPUT_DIR=" + inputDir)
		if err != nil {
			t.Fatalf("absent input fallback run failed: %v\noutput:\n%s", err, out)
		}
		downloads := h.downloads()
		if len(downloads) != 2 || downloads[0] != "engine" || downloads[1] != "model" {
			t.Fatalf("expected HF downloads engine,model, got %v", downloads)
		}
		cacheModel := filepath.Join(h.kgrunDir, "models", "mellum", "model.gguf")
		if data, err := os.ReadFile(cacheModel); err != nil || !bytes.Equal(data, h.modelBytes) {
			t.Fatalf("expected downloaded cache model at %s (err=%v)", cacheModel, err)
		}
		if argsStr := h.serverArgs(); !strings.Contains(argsStr, "-m "+cacheModel) {
			t.Fatalf("expected server -m to use cache path %q, got: %s", cacheModel, argsStr)
		}
	})
}

func TestBootstrapReconfigureAndMultiModel(t *testing.T) {
	h := newBootstrapHarness(t)

	out, err := h.run()
	if err != nil {
		t.Fatalf("initial run failed: %v\noutput:\n%s", err, out)
	}
	pid1 := h.serverPID()
	if launches := h.launches(); len(launches) != 1 {
		t.Fatalf("expected 1 initial launch, got %d", len(launches))
	}
	if !strings.Contains(h.serverArgs(), "-c 65536") {
		t.Fatalf("expected initial -c 65536, got: %s", h.serverArgs())
	}

	// Reconfigure CTX 65536 -> 131072: stop old server, relaunch with new ctx.
	h.resetLogs()
	out, err = h.runEnv("KGRUN_CTX=131072")
	if err != nil {
		t.Fatalf("reconfigure ctx run failed: %v\noutput:\n%s", err, out)
	}
	if d := h.downloads(); len(d) != 0 {
		t.Fatalf("expected 0 downloads on ctx reconfigure, got %v", d)
	}
	if s := h.hashes(); len(s) != 0 {
		t.Fatalf("expected 0 sha256sum calls on ctx reconfigure, got %d", len(s))
	}
	if launches := h.launches(); len(launches) != 2 {
		t.Fatalf("expected 2 total launches after ctx reconfigure, got %d", len(launches))
	}
	pid2 := h.serverPID()
	if pid2 == pid1 {
		t.Fatalf("expected new PID after reconfigure, still %d", pid2)
	}
	waitPIDGone(t, pid1)
	argsStr := h.serverArgs()
	if !strings.Contains(argsStr, "-c 131072") {
		t.Fatalf("expected reconfigured args to contain -c 131072, got: %s", argsStr)
	}
	if strings.Contains(argsStr, "-c 65536") {
		t.Fatalf("old ctx flag still present: %s", argsStr)
	}
	act := activeEnv(t, h)
	if act["CTX"] != "131072" || act["PID"] != strconv.Itoa(pid2) || act["MODEL"] != "mellum" {
		t.Fatalf("unexpected active.env after ctx reconfigure: %v", act)
	}

	// Idempotent no-op: same KGRUN_CTX=131072 with healthy matching server.
	h.resetLogs()
	beforeLaunches := len(h.launches())
	out, err = h.runEnv("KGRUN_CTX=131072")
	if err != nil {
		t.Fatalf("idempotent ctx run failed: %v\noutput:\n%s", err, out)
	}
	if d := h.downloads(); len(d) != 0 {
		t.Fatalf("expected 0 downloads on idempotent run, got %v", d)
	}
	if s := h.hashes(); len(s) != 0 {
		t.Fatalf("expected 0 sha256sum calls on idempotent run, got %d", len(s))
	}
	if launches := h.launches(); len(launches) != beforeLaunches {
		t.Fatalf("expected no relaunch on idempotent run, launches %d -> %d", beforeLaunches, len(launches))
	}
	if got := h.serverPID(); got != pid2 {
		t.Fatalf("expected same PID %d on idempotent run, got %d", pid2, got)
	}
	assertPIDAlive(t, pid2)

	// Switch to second model: cuda 0,1 + split_mode layer + per-model cache dir.
	h.resetLogs()
	out, err = h.runEnv("KGRUN_MODEL=second-model")
	if err != nil {
		t.Fatalf("second-model run failed: %v\noutput:\n%s", err, out)
	}
	downloads := h.downloads()
	if len(downloads) != 1 || downloads[0] != "model-b" {
		t.Fatalf("expected only model-b download, got %v", downloads)
	}
	if s := h.hashes(); len(s) != 1 {
		t.Fatalf("expected 1 sha256sum call for model-b download, got %d", len(s))
	}
	if launches := h.launches(); len(launches) != 3 {
		t.Fatalf("expected 3 total launches after model switch, got %d", len(launches))
	}
	pid3 := h.serverPID()
	if pid3 == pid2 {
		t.Fatalf("expected new PID after model switch, still %d", pid3)
	}
	waitPIDGone(t, pid2)

	cacheB := filepath.Join(h.kgrunDir, "models", "second-model", "model.gguf")
	if data, err := os.ReadFile(cacheB); err != nil || !bytes.Equal(data, h.secondModelBytes) {
		t.Fatalf("expected second-model cache at %s (err=%v)", cacheB, err)
	}
	if _, err := os.Stat(filepath.Join(h.kgrunDir, "models", "mellum", "model.gguf")); err != nil {
		t.Fatalf("expected mellum cache preserved: %v", err)
	}
	argsStr = h.serverArgs()
	for _, flag := range []string{
		"-m " + cacheB,
		"-c 32768",
		"-ctk f16",
		"-ctv f16",
		"--split-mode layer",
		"--jinja",
		"--host 127.0.0.1",
	} {
		if !strings.Contains(argsStr, flag) {
			t.Fatalf("expected second-model args to contain %q, got: %s", flag, argsStr)
		}
	}
	if envStr := h.serverEnv(); !strings.Contains(envStr, "CUDA_VISIBLE_DEVICES=0,1") {
		t.Fatalf("expected CUDA_VISIBLE_DEVICES=0,1 in server.env, got:\n%s", envStr)
	}
	act = activeEnv(t, h)
	wantActive := map[string]string{
		"PID":                  strconv.Itoa(pid3),
		"MODEL":                "second-model",
		"CTX":                  "32768",
		"KV_TYPE":              "f16",
		"SPLIT_MODE":           "layer",
		"CUDA_VISIBLE_DEVICES": "0,1",
		"PORT":                 h.kgrunPort,
		"ENGINE_SHA256":        wantEngineSHA256,
		"MODEL_SHA256":         wantModelBSHA256,
	}
	for k, want := range wantActive {
		if act[k] != want {
			t.Fatalf("active.env[%s] = %q, want %q (active=%v)", k, act[k], want, act)
		}
	}
}

func TestBootstrapRejectsInvalidKVAndInputs(t *testing.T) {
	t.Run("kv_q8_0_fresh", func(t *testing.T) {
		h := newBootstrapHarness(t)
		out, err := h.runEnv("KGRUN_KV_TYPE=q8_0")
		if err == nil {
			t.Fatalf("expected non-zero exit for q8_0 kv_type, got success:\n%s", out)
		}
		lower := strings.ToLower(out)
		if !strings.Contains(lower, "kv") && !strings.Contains(lower, "f16") {
			t.Fatalf("expected clear kv_type/f16 error, got:\n%s", out)
		}
		if launches := h.launches(); len(launches) != 0 {
			t.Fatalf("expected server not launched on invalid kv_type, got %d launches", len(launches))
		}
		if d := h.downloads(); len(d) != 0 {
			t.Fatalf("expected zero downloads on invalid kv_type, got %v", d)
		}
		if _, err := os.Stat(filepath.Join(h.kgrunDir, "active.env")); !os.IsNotExist(err) {
			t.Fatalf("active.env must not be written on invalid kv_type")
		}
	})

	t.Run("kv_q8_0_does_not_kill_healthy_server", func(t *testing.T) {
		h := newBootstrapHarness(t)
		out, err := h.run()
		if err != nil {
			t.Fatalf("initial run failed: %v\noutput:\n%s", err, out)
		}
		pid := h.serverPID()
		out, err = h.runEnv("KGRUN_KV_TYPE=q8_0")
		if err == nil {
			t.Fatalf("expected non-zero exit for q8_0 kv_type, got success:\n%s", out)
		}
		assertPIDAlive(t, pid)
		if launches := h.launches(); len(launches) != 1 {
			t.Fatalf("expected existing server untouched, launches=%d", len(launches))
		}
		if got := activeEnv(t, h)["PID"]; got != strconv.Itoa(pid) {
			t.Fatalf("active.env PID changed from %d to %q on rejected config", pid, got)
		}
	})

	t.Run("invalid_manifest_kv_type", func(t *testing.T) {
		h := newBootstrapHarness(t)
		manifest := writeModifiedManifest(t, func(m *manifestSpec) {
			m.Models[0].KVType = "q8_0"
		})
		out, err := h.runEnv("KGRUN_MANIFEST_FILE=" + manifest)
		if err == nil {
			t.Fatalf("expected non-zero exit for manifest kv_type q8_0, got success:\n%s", out)
		}
		if launches := h.launches(); len(launches) != 0 {
			t.Fatalf("expected server not launched on invalid manifest kv_type, got %d", len(launches))
		}
	})

	t.Run("invalid_manifest_split_mode", func(t *testing.T) {
		h := newBootstrapHarness(t)
		manifest := writeModifiedManifest(t, func(m *manifestSpec) {
			m.Models[0].SplitMode = "weird-mode"
		})
		out, err := h.runEnv("KGRUN_MANIFEST_FILE=" + manifest)
		if err == nil {
			t.Fatalf("expected non-zero exit for invalid split_mode, got success:\n%s", out)
		}
		if !strings.Contains(strings.ToLower(out), "split") {
			t.Fatalf("expected clear split_mode error, got:\n%s", out)
		}
		if launches := h.launches(); len(launches) != 0 {
			t.Fatalf("expected server not launched on invalid split_mode, got %d", len(launches))
		}
	})

	t.Run("unknown_model", func(t *testing.T) {
		h := newBootstrapHarness(t)
		out, err := h.runEnv("KGRUN_MODEL=does-not-exist")
		if err == nil {
			t.Fatalf("expected non-zero exit for unknown model, got success:\n%s", out)
		}
		if !strings.Contains(strings.ToLower(out), "model") {
			t.Fatalf("expected clear unknown-model error, got:\n%s", out)
		}
		if launches := h.launches(); len(launches) != 0 {
			t.Fatalf("expected server not launched for unknown model, got %d", len(launches))
		}
		if d := h.downloads(); len(d) != 0 {
			t.Fatalf("expected zero downloads for unknown model, got %v", d)
		}
	})

	t.Run("invalid_model_id", func(t *testing.T) {
		h := newBootstrapHarness(t)
		out, err := h.runEnv("KGRUN_MODEL=../evil")
		if err == nil {
			t.Fatalf("expected non-zero exit for invalid model id, got success:\n%s", out)
		}
		if launches := h.launches(); len(launches) != 0 {
			t.Fatalf("expected server not launched for invalid model id, got %d", len(launches))
		}
	})

	t.Run("bad_ctx", func(t *testing.T) {
		for _, val := range []string{"511", "0", "notanint", "-1"} {
			t.Run(val, func(t *testing.T) {
				h := newBootstrapHarness(t)
				out, err := h.runEnv("KGRUN_CTX=" + val)
				if err == nil {
					t.Fatalf("expected non-zero exit for KGRUN_CTX=%s, got success:\n%s", val, out)
				}
				if !strings.Contains(strings.ToLower(out), "ctx") {
					t.Fatalf("expected clear ctx error for %s, got:\n%s", val, out)
				}
				if launches := h.launches(); len(launches) != 0 {
					t.Fatalf("expected server not launched for bad ctx %s, got %d", val, len(launches))
				}
				if d := h.downloads(); len(d) != 0 {
					t.Fatalf("expected zero downloads for bad ctx %s, got %v", val, d)
				}
			})
		}
	})

	t.Run("missing_manifest_file", func(t *testing.T) {
		h := newBootstrapHarness(t)
		missing := filepath.Join(h.root, "does-not-exist-models.json")
		out, err := h.runEnv("KGRUN_MANIFEST_FILE=" + missing)
		if err == nil {
			t.Fatalf("expected non-zero exit for missing manifest file, got success:\n%s", out)
		}
		if !strings.Contains(strings.ToLower(out), "manifest") {
			t.Fatalf("expected clear manifest error, got:\n%s", out)
		}
		if launches := h.launches(); len(launches) != 0 {
			t.Fatalf("expected server not launched for missing manifest, got %d", len(launches))
		}
	})

	t.Run("remote_manifest_piped", func(t *testing.T) {
		h := newBootstrapHarness(t)
		out, err := h.runPipedEnv()
		if err != nil {
			t.Fatalf("piped remote-manifest bootstrap failed: %v\noutput:\n%s", err, out)
		}
		manifestCalls := readLines(t, filepath.Join(h.stateDir, "manifest.log"))
		if len(manifestCalls) != 1 {
			t.Fatalf("expected 1 remote manifest fetch, got %v", manifestCalls)
		}
		foundManifestURL := false
		for _, u := range h.curlURLs() {
			if u == wantManifestURL {
				foundManifestURL = true
			}
		}
		if !foundManifestURL {
			t.Fatalf("expected curl to fetch default manifest URL %q, got URLs: %v", wantManifestURL, h.curlURLs())
		}
		downloads := h.downloads()
		if len(downloads) != 2 || downloads[0] != "engine" || downloads[1] != "model" {
			t.Fatalf("expected downloads engine,model from piped bootstrap, got %v", downloads)
		}
		if launches := h.launches(); len(launches) != 1 {
			t.Fatalf("expected 1 launch from piped bootstrap, got %d", len(launches))
		}
		argsStr := h.serverArgs()
		if !strings.Contains(argsStr, "-c 65536") || !strings.Contains(argsStr, "--jinja") {
			t.Fatalf("unexpected server args from piped bootstrap: %s", argsStr)
		}
		if act := activeEnv(t, h); act["MODEL"] != "mellum" || act["CTX"] != "65536" {
			t.Fatalf("unexpected active.env from piped bootstrap: %v", act)
		}
	})

	t.Run("remote_manifest_url_override", func(t *testing.T) {
		h := newBootstrapHarness(t)
		customURL := "https://manifest.test/custom/models.json"
		out, err := h.runPipedEnv("KGRUN_MANIFEST_URL="+customURL, "KGRUN_KV_TYPE=q8_0")
		if err == nil {
			t.Fatalf("expected rejection after custom manifest fetch, got success:\n%s", out)
		}
		if manifestCalls := readLines(t, filepath.Join(h.stateDir, "manifest.log")); len(manifestCalls) != 1 {
			t.Fatalf("expected custom manifest fetch, got %v", manifestCalls)
		}
		found := false
		for _, u := range h.curlURLs() {
			if u == customURL {
				found = true
			}
		}
		if !found {
			t.Fatalf("expected curl log to contain %q, got %v", customURL, h.curlURLs())
		}
		if launches := h.launches(); len(launches) != 0 {
			t.Fatalf("expected no launch on rejected remote config, got %d", len(launches))
		}
	})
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
			if !strings.Contains(strings.ToLower(out), "sha256 mismatch") {
				t.Fatalf("expected sha256 mismatch error for %s, got:\n%s", target, out)
			}
			if launches := h.launches(); len(launches) != 0 {
				t.Fatalf("expected server NOT launched on %s SHA256 mismatch, got %d launches", target, len(launches))
			}
			if target == "engine" {
				if _, err := os.Stat(filepath.Join(h.kgrunDir, "bin", ".engine.unpacked")); !os.IsNotExist(err) {
					t.Fatalf("expected .engine.unpacked marker NOT created on engine mismatch")
				}
			}
			if target == "model" {
				marker := filepath.Join(h.kgrunDir, "models", "mellum", "model.gguf.sha256")
				if _, err := os.Stat(marker); !os.IsNotExist(err) {
					t.Fatalf("expected model cache marker NOT created on model mismatch")
				}
				cacheModel := filepath.Join(h.kgrunDir, "models", "mellum", "model.gguf")
				if _, err := os.Stat(cacheModel); !os.IsNotExist(err) {
					t.Fatalf("expected model cache file NOT created on model mismatch")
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
	port := freePort(t)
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
out=""
prev=""
for arg in "$@"; do
  if [[ "$prev" == "-o" ]]; then out="$arg"; fi
  case "$arg" in
    http://*|https://*) url="$arg" ;;
  esac
  prev="$arg"
done
case "$url" in
  */health)
    exec "` + realCurl + `" "$@"
    ;;
  http*models.json*)
    if [[ -n "$out" ]]; then
      cat "$FIXTURE_DIR/manifest.json" > "$out"
    else
      cat "$FIXTURE_DIR/manifest.json"
    fi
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
	cmd.Env = h.env("KGRUN_MANIFEST_FILE=")
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("piped bootstrap run failed: %v\noutput:\n%s", err, out)
	}

	pid := h.serverPID()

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

func readServerLog(t *testing.T, h *bootstrapHarness) string {
	t.Helper()
	data, err := os.ReadFile(filepath.Join(h.kgrunDir, "llama-server.log"))
	if err != nil {
		t.Fatalf("read llama-server.log: %v", err)
	}
	return string(data)
}

func findLogLineByEvent(t *testing.T, logText, event, stage string) string {
	t.Helper()
	for _, line := range strings.Split(logText, "\n") {
		if !strings.HasPrefix(line, "[kgrun-bootstrap] ") {
			continue
		}
		if !strings.Contains(line, " event="+event) && !strings.Contains(line, " event="+event+" ") {
			continue
		}
		if stage != "" && !strings.Contains(line, " stage="+stage+" ") && !strings.HasSuffix(line, " stage="+stage) {
			continue
		}
		return line
	}
	t.Fatalf("no log line for event=%s stage=%s in:\n%s", event, stage, logText)
	return ""
}

func assertLogContainsFields(t *testing.T, line string, fields ...string) {
	t.Helper()
	for _, f := range fields {
		if !strings.Contains(line, f) {
			t.Errorf("log line missing %q: %s", f, line)
		}
	}
}

var utcTimestampRE = regexp.MustCompile(`^\[kgrun-bootstrap\] ts=\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z `)

func assertReadyHasTimings(t *testing.T, line string) {
	t.Helper()
	for _, key := range []string{"engine_ms", "model_resolve_ms", "model_verify_ms", "llama_ready_ms", "total_ms"} {
		re := regexp.MustCompile(`\b` + key + `=([0-9]+)\b`)
		m := re.FindStringSubmatch(line)
		if len(m) != 2 {
			t.Errorf("ready line missing integer %s=: %s", key, line)
		}
	}
}

func assertNoSecretsInLog(t *testing.T, logText string) {
	t.Helper()
	for _, needle := range []string{"http://", "https://", "hf_", "Authorization", "token="} {
		if strings.Contains(logText, needle) {
			t.Fatalf("llama-server.log leaked %q:\n%s", needle, logText)
		}
	}
}

func TestBootstrapStartupHeaderAndArtifactSources(t *testing.T) {
	t.Run("fresh_hf", func(t *testing.T) {
		h := newBootstrapHarness(t)
		out, err := h.run()
		if err != nil {
			t.Fatalf("fresh HF run failed: %v\noutput:\n%s", err, out)
		}
		logText := readServerLog(t, h)

		startup := findLogLineByEvent(t, logText, "startup", "")
		if !utcTimestampRE.MatchString(startup) {
			t.Errorf("startup line missing UTC RFC3339 ts: %s", startup)
		}
		assertLogContainsFields(t, startup,
			"model=mellum",
			"n_ctx=65536",
			"kv_type=f16",
			"cuda_visible_devices=0",
			"split_mode=none",
			"engine_source=hf",
			"model_source=hf",
		)

		ready := findLogLineByEvent(t, logText, "ready", "")
		if !utcTimestampRE.MatchString(ready) {
			t.Errorf("ready line missing UTC RFC3339 ts: %s", ready)
		}
		assertLogContainsFields(t, ready,
			"model=mellum",
			"n_ctx=65536",
			"kv_type=f16",
			"engine_source=hf",
			"model_source=hf",
		)
		assertReadyHasTimings(t, ready)

		if !strings.Contains(logText, "fake-llama-server stdout boot line") {
			t.Errorf("llama-server stdout line not preserved in log:\n%s", logText)
		}
		if !strings.Contains(logText, "fake-llama-server stderr boot line") {
			t.Errorf("llama-server stderr line not preserved in log:\n%s", logText)
		}
		assertNoSecretsInLog(t, logText)
	})

	t.Run("restart_cache", func(t *testing.T) {
		h := newBootstrapHarness(t)
		if out, err := h.run(); err != nil {
			t.Fatalf("fresh run failed: %v\noutput:\n%s", err, out)
		}
		h.killFakeServer()
		_ = os.Remove(filepath.Join(h.stateDir, "server.ready"))
		h.resetLogs()

		out, err := h.run()
		if err != nil {
			t.Fatalf("cached restart run failed: %v\noutput:\n%s", err, out)
		}
		logText := readServerLog(t, h)
		startup := findLogLineByEvent(t, logText, "startup", "")
		assertLogContainsFields(t, startup,
			"engine_source=cache",
			"model_source=cache",
		)
		ready := findLogLineByEvent(t, logText, "ready", "")
		assertLogContainsFields(t, ready,
			"engine_source=cache",
			"model_source=cache",
		)
		assertReadyHasTimings(t, ready)
		assertNoSecretsInLog(t, logText)
	})

	t.Run("kaggle_input_sources", func(t *testing.T) {
		h := newBootstrapHarness(t)
		inputDir := filepath.Join(h.root, "kaggle-input-sources")
		writeKaggleInputFile(t, inputDir, wantEngineInputPath, h.engineBytes)
		writeKaggleInputFile(t, inputDir, wantModelInputPath, h.modelBytes)

		out, err := h.runEnv("KAGGLE_INPUT_DIR=" + inputDir)
		if err != nil {
			t.Fatalf("kaggle input run failed: %v\noutput:\n%s", err, out)
		}
		logText := readServerLog(t, h)
		startup := findLogLineByEvent(t, logText, "startup", "")
		assertLogContainsFields(t, startup,
			"engine_source=kaggle_input",
			"model_source=kaggle_input",
		)
		ready := findLogLineByEvent(t, logText, "ready", "")
		assertLogContainsFields(t, ready,
			"engine_source=kaggle_input",
			"model_source=kaggle_input",
		)
		assertReadyHasTimings(t, ready)
		assertNoSecretsInLog(t, logText)
	})
}

func TestBootstrapVRAMTelemetry(t *testing.T) {
	h := newBootstrapHarness(t)
	fakeSMI := `#!/usr/bin/env bash
set -euo pipefail
if [[ $# -eq 0 ]]; then
  printf '| NVIDIA-SMI 570.124.06    Driver Version: 570.124.06    CUDA Version: 13.0 |\n'
  exit 0
fi
case "$*" in
  *--query-gpu*)
    count_file="$STATE_DIR/vram.count"
    n=0
    if [[ -f "$count_file" ]]; then n="$(cat "$count_file")"; fi
    n=$((n + 1))
    printf '%s\n' "$n" > "$count_file"
    if [[ "$n" -eq 1 ]]; then
      printf '0, Tesla T4, 128, 15360, 570.124.06\n'
    else
      printf '0, Tesla T4, 11420, 15360, 570.124.06\n'
    fi
    ;;
esac
`
	if err := os.WriteFile(filepath.Join(h.binDir, "nvidia-smi"), []byte(fakeSMI), 0o755); err != nil {
		t.Fatal(err)
	}

	out, err := h.run()
	if err != nil {
		t.Fatalf("run with fake nvidia-smi failed: %v\noutput:\n%s", err, out)
	}
	logText := readServerLog(t, h)

	pre := findLogLineByEvent(t, logText, "vram_snapshot", "pre_launch")
	assertLogContainsFields(t, pre,
		"gpu=0",
		`name="Tesla T4"`,
		"vram_used_mib=128",
		"vram_total_mib=15360",
		"driver=570.124.06",
		"cuda=13.0",
	)
	post := findLogLineByEvent(t, logText, "vram_snapshot", "post_health")
	assertLogContainsFields(t, post,
		"gpu=0",
		`name="Tesla T4"`,
		"vram_used_mib=11420",
		"vram_total_mib=15360",
		"driver=570.124.06",
		"cuda=13.0",
	)

	startupIdx := strings.Index(logText, " event=startup ")
	preIdx := strings.Index(logText, " stage=pre_launch ")
	serverIdx := strings.Index(logText, "fake-llama-server stdout boot line")
	postIdx := strings.Index(logText, " stage=post_health ")
	readyIdx := strings.Index(logText, " event=ready ")
	if !(startupIdx >= 0 && preIdx > startupIdx && serverIdx > preIdx && postIdx > serverIdx && readyIdx > postIdx) {
		t.Fatalf("unexpected log ordering (startup=%d pre=%d server=%d post=%d ready=%d):\n%s",
			startupIdx, preIdx, serverIdx, postIdx, readyIdx, logText)
	}
}

func restrictedPathWithoutNvidiaSmi(t *testing.T, h *bootstrapHarness) string {
	t.Helper()
	dir := t.TempDir()
	tools := []string{
		"awk", "bash", "cat", "chmod", "date", "dirname", "env", "find",
		"gzip", "mkdir", "mkfifo", "mktemp", "mv", "nohup", "rm", "sleep", "stat",
		"tail", "tar", "tee", "touch", "tr",
	}
	for _, name := range tools {
		p, err := exec.LookPath(name)
		if err != nil {
			t.Fatalf("locate %s: %v", name, err)
		}
		if err := os.Symlink(p, filepath.Join(dir, name)); err != nil {
			t.Fatalf("symlink %s: %v", name, err)
		}
	}
	for _, name := range []string{"curl", "sha256sum"} {
		data, err := os.ReadFile(filepath.Join(h.binDir, name))
		if err != nil {
			t.Fatalf("read stub %s: %v", name, err)
		}
		if err := os.WriteFile(filepath.Join(dir, name), data, 0o755); err != nil {
			t.Fatalf("write stub %s: %v", name, err)
		}
	}
	return dir
}

func TestBootstrapVRAMTelemetrySkipsWhenNvidiaSmiAbsent(t *testing.T) {
	h := newBootstrapHarness(t)
	restricted := restrictedPathWithoutNvidiaSmi(t, h)

	out, err := h.runEnv("PATH=" + restricted)
	if err != nil {
		t.Fatalf("run without nvidia-smi failed: %v\noutput:\n%s", err, out)
	}
	logText := readServerLog(t, h)
	pre := findLogLineByEvent(t, logText, "vram_snapshot", "pre_launch")
	assertLogContainsFields(t, pre, "status=skipped", "reason=nvidia_smi_absent")
	post := findLogLineByEvent(t, logText, "vram_snapshot", "post_health")
	assertLogContainsFields(t, post, "status=skipped", "reason=nvidia_smi_absent")
	if launches := h.launches(); len(launches) != 1 {
		t.Fatalf("expected 1 server launch, got %d", len(launches))
	}
}

func TestBootstrapQwenRepoManifestLocalFirst(t *testing.T) {
	h := newBootstrapHarness(t)
	inputDir := filepath.Join(h.root, "kaggle-input-qwen")
	writeKaggleInputFile(t, inputDir, wantEngineInputPath, h.engineBytes)
	qwenPath := writeKaggleInputFile(t, inputDir, wantQwenInputPath, h.qwenModelBytes)

	repoRaw, err := os.ReadFile(bootstrapManifestPath(t))
	if err != nil {
		t.Fatalf("read repo manifest: %v", err)
	}
	var ms manifestSpec
	if err := json.Unmarshal(repoRaw, &ms); err != nil {
		t.Fatalf("unmarshal repo manifest: %v", err)
	}
	// Adjust gguf_size_bytes to match the small synthetic test payload (exact 22GB value is verified in TestBootstrapStatic).
	ms.Models[1].GGUFSizeBytes = int64(len(h.qwenModelBytes))
	adjustedRaw, err := json.MarshalIndent(ms, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	adjustedManifest := filepath.Join(h.root, "qwen-manifest.json")
	if err := os.WriteFile(adjustedManifest, adjustedRaw, 0o644); err != nil {
		t.Fatal(err)
	}

	out, err := h.runEnv(
		"KGRUN_MANIFEST_FILE="+adjustedManifest,
		"KGRUN_MODEL=qwen3.6-35b-a3b",
		"KAGGLE_INPUT_DIR="+inputDir,
	)
	if err != nil {
		t.Fatalf("qwen repo manifest run failed: %v\noutput:\n%s", err, out)
	}
	assertNoNonHealthCurls(t, h)
	if hashes := h.hashes(); len(hashes) != 1 {
		t.Fatalf("expected 1 local sha256sum call (engine only; qwen uses fast verify), got %d", len(hashes))
	}
	if launches := h.launches(); len(launches) != 1 {
		t.Fatalf("expected 1 launch, got %d", len(launches))
	}

	argsStr := h.serverArgs()
	for _, flag := range []string{
		"-m " + qwenPath,
		"-c 131072",
		"-ctk f16",
		"-ctv f16",
		"--split-mode layer",
		"--jinja",
		"-np 1",
		"--host 127.0.0.1",
	} {
		if !strings.Contains(argsStr, flag) {
			t.Fatalf("expected qwen server args to contain %q, got: %s", flag, argsStr)
		}
	}
	if envStr := h.serverEnv(); !strings.Contains(envStr, "CUDA_VISIBLE_DEVICES=0,1") {
		t.Fatalf("expected CUDA_VISIBLE_DEVICES=0,1 in server.env, got:\n%s", envStr)
	}
	cacheQwen := filepath.Join(h.kgrunDir, "models", "qwen3.6-35b-a3b", "model.gguf")
	if _, err := os.Stat(cacheQwen); !os.IsNotExist(err) {
		t.Fatalf("expected NO copy of qwen GGUF into %s", cacheQwen)
	}

	act := activeEnv(t, h)
	for k, want := range map[string]string{
		"MODEL":                "qwen3.6-35b-a3b",
		"CTX":                  "131072",
		"KV_TYPE":              "f16",
		"SPLIT_MODE":           "layer",
		"CUDA_VISIBLE_DEVICES": "0,1",
		"MODEL_SHA256":         wantQwenSHA256,
	} {
		if act[k] != want {
			t.Fatalf("active.env[%s] = %q, want %q (active=%v)", k, act[k], want, act)
		}
	}

	logText := readServerLog(t, h)
	startup := findLogLineByEvent(t, logText, "startup", "")
	assertLogContainsFields(t, startup,
		"model=qwen3.6-35b-a3b",
		"n_ctx=131072",
		"kv_type=f16",
		"cuda_visible_devices=0,1",
		"split_mode=layer",
		"engine_source=kaggle_input",
		"model_source=kaggle_input",
	)
	ready := findLogLineByEvent(t, logText, "ready", "")
	assertReadyHasTimings(t, ready)
	assertNoSecretsInLog(t, logText)
}

func installMockPython3(t *testing.T, h *bootstrapHarness) (string, string) {
	t.Helper()
	engineDir := filepath.Join(h.root, "kagglehub-engine")
	modelDir := filepath.Join(h.root, "kagglehub-model")
	for _, d := range []string{engineDir, modelDir} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatalf("mkdir %s: %v", d, err)
		}
	}
	engineBytes, err := os.ReadFile(filepath.Join(h.fixtureDir, "engine.tar.gz"))
	if err != nil {
		t.Fatal(err)
	}
	modelBytes, err := os.ReadFile(filepath.Join(h.fixtureDir, "model.gguf"))
	if err != nil {
		t.Fatal(err)
	}
	engineDest := filepath.Join(engineDir, filepath.Base(wantEngineInputPath))
	if err := os.WriteFile(engineDest, engineBytes, 0o644); err != nil {
		t.Fatal(err)
	}
	modelDest := filepath.Join(modelDir, filepath.Base(wantModelInputPath))
	if err := os.WriteFile(modelDest, modelBytes, 0o644); err != nil {
		t.Fatal(err)
	}

	script := `#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' "$*" >> "$STATE_DIR/python3.log"
handle="${@: -1}"
printf '%s\n' "$handle" >> "$STATE_DIR/python3.handles"
case "$handle" in
  owner/engine) printf '%s\n' "` + engineDir + `" ;;
  owner/model) printf '%s\n' "` + modelDir + `" ;;
  owner/fail) exit 1 ;;
  *) exit 2 ;;
esac
`
	if err := os.WriteFile(filepath.Join(h.binDir, "python3"), []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	return engineDir, modelDir
}

func TestBootstrapKaggleDatasetAutomount(t *testing.T) {
	t.Run("empty_input_model_and_engine_automount", func(t *testing.T) {
		h := newBootstrapHarness(t)
		_, modelDir := installMockPython3(t, h)
		manifest := writeModifiedManifest(t, func(m *manifestSpec) {
			m.Engine.KaggleDataset = "owner/engine"
			m.Models[0].KaggleDataset = "owner/model"
		})
		inputDir := filepath.Join(h.root, "empty-kaggle-input")
		if err := os.MkdirAll(inputDir, 0o755); err != nil {
			t.Fatal(err)
		}

		out, err := h.runEnv("KGRUN_MANIFEST_FILE="+manifest, "KAGGLE_INPUT_DIR="+inputDir)
		if err != nil {
			t.Fatalf("automount run failed: %v\noutput:\n%s", err, out)
		}
		assertNoNonHealthCurls(t, h)
		if hashes := h.hashes(); len(hashes) != 1 {
			t.Fatalf("expected 1 sha256sum call (engine only; model uses fast verify), got %d", len(hashes))
		}
		pythonCalls := readLines(t, filepath.Join(h.stateDir, "python3.log"))
		if len(pythonCalls) != 2 {
			t.Fatalf("expected 2 python3 dataset_download calls, got %v", pythonCalls)
		}
		for _, call := range pythonCalls {
			if !strings.Contains(call, "kagglehub.dataset_download") {
				t.Fatalf("python3 call missing kagglehub.dataset_download: %s", call)
			}
		}
		handles := readLines(t, filepath.Join(h.stateDir, "python3.handles"))
		if len(handles) != 2 || handles[0] != "owner/engine" || handles[1] != "owner/model" {
			t.Fatalf("unexpected python3 handles: %v", handles)
		}

		modelPath := filepath.Join(modelDir, filepath.Base(wantModelInputPath))
		argsStr := h.serverArgs()
		if !strings.Contains(argsStr, "-m "+modelPath) {
			t.Fatalf("expected server -m %q, got: %s", modelPath, argsStr)
		}
		cacheModel := filepath.Join(h.kgrunDir, "models", "mellum", "model.gguf")
		if _, err := os.Stat(cacheModel); !os.IsNotExist(err) {
			t.Fatalf("expected NO copy of model into cache %s", cacheModel)
		}
		logText := readServerLog(t, h)
		startup := findLogLineByEvent(t, logText, "startup", "")
		assertLogContainsFields(t, startup,
			"engine_source=kaggle_input",
			"model_source=kaggle_input",
		)
		assertNoSecretsInLog(t, logText)
	})

	t.Run("model_automount_without_engine_dataset", func(t *testing.T) {
		h := newBootstrapHarness(t)
		_, modelDir := installMockPython3(t, h)
		manifest := writeModifiedManifest(t, func(m *manifestSpec) {
			m.Models[0].KaggleDataset = "owner/model"
		})
		inputDir := filepath.Join(h.root, "empty-kaggle-input")
		if err := os.MkdirAll(inputDir, 0o755); err != nil {
			t.Fatal(err)
		}

		out, err := h.runEnv("KGRUN_MANIFEST_FILE="+manifest, "KAGGLE_INPUT_DIR="+inputDir)
		if err != nil {
			t.Fatalf("model automount run failed: %v\noutput:\n%s", err, out)
		}
		downloads := h.downloads()
		if len(downloads) != 1 || downloads[0] != "engine" {
			t.Fatalf("expected only engine HF download, got %v", downloads)
		}
		modelPath := filepath.Join(modelDir, filepath.Base(wantModelInputPath))
		if argsStr := h.serverArgs(); !strings.Contains(argsStr, "-m "+modelPath) {
			t.Fatalf("expected server -m %q, got: %s", modelPath, argsStr)
		}
		calls := readLines(t, filepath.Join(h.stateDir, "python3.log"))
		if len(calls) != 1 || !strings.Contains(calls[0], "kagglehub.dataset_download") {
			t.Fatalf("expected 1 python3 kagglehub.dataset_download call, got %v", calls)
		}
		if handles := readLines(t, filepath.Join(h.stateDir, "python3.handles")); len(handles) != 1 || handles[0] != "owner/model" {
			t.Fatalf("unexpected python3 handles: %v", handles)
		}
		logText := readServerLog(t, h)
		startup := findLogLineByEvent(t, logText, "startup", "")
		assertLogContainsFields(t, startup,
			"engine_source=hf",
			"model_source=kaggle_input",
		)
	})

	t.Run("kagglehub_failure_falls_back_to_hf", func(t *testing.T) {
		h := newBootstrapHarness(t)
		installMockPython3(t, h)
		manifest := writeModifiedManifest(t, func(m *manifestSpec) {
			m.Models[0].KaggleDataset = "owner/fail"
		})
		inputDir := filepath.Join(h.root, "empty-kaggle-input")
		if err := os.MkdirAll(inputDir, 0o755); err != nil {
			t.Fatal(err)
		}

		out, err := h.runEnv("KGRUN_MANIFEST_FILE="+manifest, "KAGGLE_INPUT_DIR="+inputDir)
		if err != nil {
			t.Fatalf("kagglehub failure fallback run failed: %v\noutput:\n%s", err, out)
		}
		downloads := h.downloads()
		if len(downloads) != 2 || downloads[0] != "engine" || downloads[1] != "model" {
			t.Fatalf("expected HF fallback downloads engine,model, got %v", downloads)
		}
		if handles := readLines(t, filepath.Join(h.stateDir, "python3.handles")); len(handles) != 1 || handles[0] != "owner/fail" {
			t.Fatalf("unexpected python3 handles: %v", handles)
		}
		cacheModel := filepath.Join(h.kgrunDir, "models", "mellum", "model.gguf")
		if data, err := os.ReadFile(cacheModel); err != nil || !bytes.Equal(data, h.modelBytes) {
			t.Fatalf("expected HF fallback cache model at %s (err=%v)", cacheModel, err)
		}
		logText := readServerLog(t, h)
		startup := findLogLineByEvent(t, logText, "startup", "")
		assertLogContainsFields(t, startup,
			"engine_source=hf",
			"model_source=hf",
		)
	})

	t.Run("omitted_kaggle_dataset_skips_python3", func(t *testing.T) {
		h := newBootstrapHarness(t)
		installMockPython3(t, h)
		inputDir := filepath.Join(h.root, "empty-kaggle-input")
		if err := os.MkdirAll(inputDir, 0o755); err != nil {
			t.Fatal(err)
		}

		out, err := h.runEnv("KAGGLE_INPUT_DIR=" + inputDir)
		if err != nil {
			t.Fatalf("omitted dataset run failed: %v\noutput:\n%s", err, out)
		}
		if _, err := os.Stat(filepath.Join(h.stateDir, "python3.log")); !os.IsNotExist(err) {
			t.Fatalf("python3 must not be invoked when kaggle_dataset is omitted")
		}
		downloads := h.downloads()
		if len(downloads) != 2 || downloads[0] != "engine" || downloads[1] != "model" {
			t.Fatalf("expected HF downloads engine,model, got %v", downloads)
		}
		logText := readServerLog(t, h)
		startup := findLogLineByEvent(t, logText, "startup", "")
		assertLogContainsFields(t, startup,
			"engine_source=hf",
			"model_source=hf",
		)
	})

	t.Run("invalid_kaggle_dataset_handle_skips_python3", func(t *testing.T) {
		h := newBootstrapHarness(t)
		installMockPython3(t, h)
		manifest := writeModifiedManifest(t, func(m *manifestSpec) {
			m.Models[0].KaggleDataset = "../owner/model"
		})
		inputDir := filepath.Join(h.root, "empty-kaggle-input")
		if err := os.MkdirAll(inputDir, 0o755); err != nil {
			t.Fatal(err)
		}

		out, err := h.runEnv("KGRUN_MANIFEST_FILE="+manifest, "KAGGLE_INPUT_DIR="+inputDir)
		if err != nil {
			t.Fatalf("invalid handle fallback run failed: %v\noutput:\n%s", err, out)
		}
		if _, err := os.Stat(filepath.Join(h.stateDir, "python3.log")); !os.IsNotExist(err) {
			t.Fatalf("python3 must not be invoked for an invalid dataset handle")
		}
		downloads := h.downloads()
		if len(downloads) != 2 || downloads[0] != "engine" || downloads[1] != "model" {
			t.Fatalf("expected HF downloads engine,model, got %v", downloads)
		}
	})
}

func installMockBinarySHA(t *testing.T, h *bootstrapHarness, binBytes []byte) {
	t.Helper()
	engineRealHex := sha256Hex(h.engineBytes)
	binRealHex := sha256Hex(binBytes)
	modelRealHex := sha256Hex(h.modelBytes)
	mockSHA := `#!/usr/bin/env bash
set -euo pipefail
printf 'called\n' >> "$STATE_DIR/sha256sum.log"
actual="$("$REAL_SHA256SUM" | awk 'NR==1 {print $1}')"
if [[ "$actual" == "` + engineRealHex + `" ]]; then
  printf '` + wantEngineSHA256 + `  -\n'
elif [[ "$actual" == "` + binRealHex + `" ]]; then
  printf '` + wantEngineBinarySHA256 + `  -\n'
elif [[ "$actual" == "` + modelRealHex + `" ]]; then
  printf '` + wantModelSHA256 + `  -\n'
else
  printf '0000000000000000000000000000000000000000000000000000000000000000  -\n'
fi
`
	if err := os.WriteFile(filepath.Join(h.binDir, "sha256sum"), []byte(mockSHA), 0o755); err != nil {
		t.Fatal(err)
	}
}

func TestBootstrapUnpackedEngineBinaryAndFallback(t *testing.T) {
	t.Run("unpacked_binary_and_so_copy", func(t *testing.T) {
		h := newBootstrapHarness(t)
		binBytes := []byte(fakeEngineServerScript())
		installMockBinarySHA(t, h, binBytes)

		inputDir := filepath.Join(h.root, "kaggle-input-unpacked")
		writeKaggleInputFile(t, inputDir, wantEngineBinaryPath, binBytes)
		soDir := filepath.Dir(wantEngineBinaryPath)
		writeKaggleInputFile(t, inputDir, filepath.Join(soDir, "libtest.so.1"), []byte("fake-so-content"))
		writeKaggleInputFile(t, inputDir, wantModelInputPath, h.modelBytes)

		manifest := writeModifiedManifest(t, func(m *manifestSpec) {
			m.Engine.BinarySHA256 = wantEngineBinarySHA256
			m.Engine.KaggleBinaryPath = wantEngineBinaryPath
		})

		out, err := h.runEnv("KGRUN_MANIFEST_FILE="+manifest, "KAGGLE_INPUT_DIR="+inputDir)
		if err != nil {
			t.Fatalf("unpacked binary run failed: %v\noutput:\n%s", err, out)
		}
		assertNoNonHealthCurls(t, h)
		if hashes := h.hashes(); len(hashes) != 1 {
			t.Fatalf("expected 1 sha256sum call (unpacked binary only), got %d", len(hashes))
		}
		copiedBin := filepath.Join(h.kgrunDir, "bin", "llama-server")
		if info, err := os.Stat(copiedBin); err != nil || info.Mode()&0o111 == 0 {
			t.Fatalf("expected executable llama-server at %s (err=%v)", copiedBin, err)
		}
		copiedSO := filepath.Join(h.kgrunDir, "bin", "libtest.so.1")
		soData, err := os.ReadFile(copiedSO)
		if err != nil || string(soData) != "fake-so-content" {
			t.Fatalf("expected copied sibling .so at %s (err=%v, data=%q)", copiedSO, err, string(soData))
		}
		markerBytes, err := os.ReadFile(filepath.Join(h.kgrunDir, "bin", ".engine.unpacked"))
		if err != nil {
			t.Fatalf("expected .engine.unpacked marker: %v", err)
		}
		if strings.TrimSpace(string(markerBytes)) != wantEngineBinarySHA256 {
			t.Fatalf("expected .engine.unpacked to contain %q, got %q", wantEngineBinarySHA256, strings.TrimSpace(string(markerBytes)))
		}
		logText := readServerLog(t, h)
		startup := findLogLineByEvent(t, logText, "startup", "")
		assertLogContainsFields(t, startup,
			"engine_source=kaggle_input",
			"model_source=kaggle_input",
		)
		ready := findLogLineByEvent(t, logText, "ready", "")
		assertReadyHasTimings(t, ready)
	})

	t.Run("unpacked_binary_sha_mismatch", func(t *testing.T) {
		h := newBootstrapHarness(t)
		binBytes := []byte(fakeEngineServerScript())
		installMockBinarySHA(t, h, binBytes)

		inputDir := filepath.Join(h.root, "kaggle-input-bad-bin")
		writeKaggleInputFile(t, inputDir, wantEngineBinaryPath, []byte("corrupted-binary-payload"))
		writeKaggleInputFile(t, inputDir, wantModelInputPath, h.modelBytes)

		manifest := writeModifiedManifest(t, func(m *manifestSpec) {
			m.Engine.BinarySHA256 = wantEngineBinarySHA256
			m.Engine.KaggleBinaryPath = wantEngineBinaryPath
		})

		out, err := h.runEnv("KGRUN_MANIFEST_FILE="+manifest, "KAGGLE_INPUT_DIR="+inputDir)
		if err == nil {
			t.Fatalf("expected non-zero exit on binary_sha256 mismatch, got success:\n%s", out)
		}
		if !strings.Contains(strings.ToLower(out), "sha256 mismatch") {
			t.Fatalf("expected sha256 mismatch error, got:\n%s", out)
		}
		if launches := h.launches(); len(launches) != 0 {
			t.Fatalf("expected server NOT launched on binary mismatch, got %d", len(launches))
		}
		if _, err := os.Stat(filepath.Join(h.kgrunDir, "bin", ".engine.unpacked")); !os.IsNotExist(err) {
			t.Fatalf("expected .engine.unpacked NOT created on binary mismatch")
		}
	})

	t.Run("unpacked_binary_warm_cache_reuse", func(t *testing.T) {
		h := newBootstrapHarness(t)
		binBytes := []byte(fakeEngineServerScript())
		installMockBinarySHA(t, h, binBytes)

		inputDir := filepath.Join(h.root, "kaggle-input-warm-bin")
		writeKaggleInputFile(t, inputDir, wantEngineBinaryPath, binBytes)
		writeKaggleInputFile(t, inputDir, wantModelInputPath, h.modelBytes)

		manifest := writeModifiedManifest(t, func(m *manifestSpec) {
			m.Engine.BinarySHA256 = wantEngineBinarySHA256
			m.Engine.KaggleBinaryPath = wantEngineBinaryPath
		})

		if out, err := h.runEnv("KGRUN_MANIFEST_FILE="+manifest, "KAGGLE_INPUT_DIR="+inputDir); err != nil {
			t.Fatalf("initial unpacked binary run failed: %v\noutput:\n%s", err, out)
		}

		h.killFakeServer()
		_ = os.Remove(filepath.Join(h.stateDir, "server.ready"))
		h.resetLogs()

		out, err := h.runEnv("KGRUN_MANIFEST_FILE="+manifest, "KAGGLE_INPUT_DIR="+inputDir)
		if err != nil {
			t.Fatalf("warm cache restart after unpacked binary failed: %v\noutput:\n%s", err, out)
		}
		assertNoNonHealthCurls(t, h)
		if hashes := h.hashes(); len(hashes) != 0 {
			t.Fatalf("expected 0 sha256sum calls on warm cache reuse, got %d", len(hashes))
		}
		logText := readServerLog(t, h)
		startup := findLogLineByEvent(t, logText, "startup", "")
		assertLogContainsFields(t, startup,
			"engine_source=cache",
			"model_source=kaggle_input",
		)
	})

	t.Run("unpacked_binary_absent_falls_back_to_tarball", func(t *testing.T) {
		h := newBootstrapHarness(t)
		inputDir := filepath.Join(h.root, "kaggle-input-tarball-only")
		writeKaggleInputFile(t, inputDir, wantEngineInputPath, h.engineBytes)
		writeKaggleInputFile(t, inputDir, wantModelInputPath, h.modelBytes)

		manifest := writeModifiedManifest(t, func(m *manifestSpec) {
			m.Engine.BinarySHA256 = wantEngineBinarySHA256
			m.Engine.KaggleBinaryPath = wantEngineBinaryPath
		})

		out, err := h.runEnv("KGRUN_MANIFEST_FILE="+manifest, "KAGGLE_INPUT_DIR="+inputDir)
		if err != nil {
			t.Fatalf("tarball fallback run failed: %v\noutput:\n%s", err, out)
		}
		assertNoNonHealthCurls(t, h)
		logText := readServerLog(t, h)
		startup := findLogLineByEvent(t, logText, "startup", "")
		assertLogContainsFields(t, startup, "engine_source=kaggle_input")
		markerBytes, err := os.ReadFile(filepath.Join(h.kgrunDir, "bin", ".engine.unpacked"))
		if err != nil {
			t.Fatalf("expected .engine.unpacked marker: %v", err)
		}
		if strings.TrimSpace(string(markerBytes)) != wantEngineSHA256 {
			t.Fatalf("expected tarball sha256 in .engine.unpacked, got %q", strings.TrimSpace(string(markerBytes)))
		}
	})

	t.Run("unpacked_binary_absent_falls_back_to_hf", func(t *testing.T) {
		h := newBootstrapHarness(t)
		inputDir := filepath.Join(h.root, "kaggle-input-empty")
		if err := os.MkdirAll(inputDir, 0o755); err != nil {
			t.Fatal(err)
		}

		manifest := writeModifiedManifest(t, func(m *manifestSpec) {
			m.Engine.BinarySHA256 = wantEngineBinarySHA256
			m.Engine.KaggleBinaryPath = wantEngineBinaryPath
		})

		out, err := h.runEnv("KGRUN_MANIFEST_FILE="+manifest, "KAGGLE_INPUT_DIR="+inputDir)
		if err != nil {
			t.Fatalf("HF fallback run failed: %v\noutput:\n%s", err, out)
		}
		downloads := h.downloads()
		if len(downloads) != 2 || downloads[0] != "engine" || downloads[1] != "model" {
			t.Fatalf("expected HF downloads engine,model, got %v", downloads)
		}
		logText := readServerLog(t, h)
		startup := findLogLineByEvent(t, logText, "startup", "")
		assertLogContainsFields(t, startup, "engine_source=hf", "model_source=hf")
	})

	t.Run("unpacked_binary_missing_binary_sha_fails", func(t *testing.T) {
		h := newBootstrapHarness(t)
		binBytes := []byte(fakeEngineServerScript())
		inputDir := filepath.Join(h.root, "kaggle-input-no-sha")
		writeKaggleInputFile(t, inputDir, wantEngineBinaryPath, binBytes)
		writeKaggleInputFile(t, inputDir, wantModelInputPath, h.modelBytes)

		manifest := writeModifiedManifest(t, func(m *manifestSpec) {
			m.Engine.KaggleBinaryPath = wantEngineBinaryPath
			m.Engine.BinarySHA256 = ""
		})

		out, err := h.runEnv("KGRUN_MANIFEST_FILE="+manifest, "KAGGLE_INPUT_DIR="+inputDir)
		if err == nil {
			t.Fatalf("expected non-zero exit when binary_sha256 is empty, got success:\n%s", out)
		}
		if !strings.Contains(strings.ToLower(out), "binary_sha256") {
			t.Fatalf("expected binary_sha256 error, got:\n%s", out)
		}
		if launches := h.launches(); len(launches) != 0 {
			t.Fatalf("expected server NOT launched when binary_sha256 is missing, got %d", len(launches))
		}
	})
}

func TestBootstrapFastLocalGGUFVerificationAndTimings(t *testing.T) {
	t.Run("fast_verify_skips_sha256sum", func(t *testing.T) {
		h := newBootstrapHarness(t)
		inputDir := filepath.Join(h.root, "kaggle-input-fast")
		writeKaggleInputFile(t, inputDir, wantEngineInputPath, h.engineBytes)
		writeKaggleInputFile(t, inputDir, wantModelInputPath, h.modelBytes)

		manifest := writeModifiedManifest(t, func(m *manifestSpec) {
			m.Models[0].GGUFSizeBytes = int64(len(h.modelBytes))
		})

		out, err := h.runEnv("KGRUN_MANIFEST_FILE="+manifest, "KAGGLE_INPUT_DIR="+inputDir)
		if err != nil {
			t.Fatalf("fast local GGUF verify run failed: %v\noutput:\n%s", err, out)
		}
		if hashes := h.hashes(); len(hashes) != 1 {
			t.Fatalf("expected 1 sha256sum call (engine only; model must NOT invoke sha256sum), got %d", len(hashes))
		}
		logText := readServerLog(t, h)
		ready := findLogLineByEvent(t, logText, "ready", "")
		assertReadyHasTimings(t, ready)
	})

	t.Run("wrong_size_rejected", func(t *testing.T) {
		h := newBootstrapHarness(t)
		inputDir := filepath.Join(h.root, "kaggle-input-wrong-size")
		writeKaggleInputFile(t, inputDir, wantEngineInputPath, h.engineBytes)
		writeKaggleInputFile(t, inputDir, wantModelInputPath, h.modelBytes)

		manifest := writeModifiedManifest(t, func(m *manifestSpec) {
			m.Models[0].GGUFSizeBytes = int64(len(h.modelBytes)) + 100
		})

		out, err := h.runEnv("KGRUN_MANIFEST_FILE="+manifest, "KAGGLE_INPUT_DIR="+inputDir)
		if err == nil {
			t.Fatalf("expected non-zero exit on size mismatch, got success:\n%s", out)
		}
		if !strings.Contains(strings.ToLower(out), "size mismatch") {
			t.Fatalf("expected size mismatch error, got:\n%s", out)
		}
		if launches := h.launches(); len(launches) != 0 {
			t.Fatalf("expected server NOT launched on size mismatch, got %d", len(launches))
		}
	})

	t.Run("bad_magic_rejected", func(t *testing.T) {
		h := newBootstrapHarness(t)
		inputDir := filepath.Join(h.root, "kaggle-input-bad-magic")
		badBytes := bytes.Repeat([]byte("X"), len(h.modelBytes))
		writeKaggleInputFile(t, inputDir, wantEngineInputPath, h.engineBytes)
		writeKaggleInputFile(t, inputDir, wantModelInputPath, badBytes)

		manifest := writeModifiedManifest(t, func(m *manifestSpec) {
			m.Models[0].GGUFSizeBytes = int64(len(badBytes))
		})

		out, err := h.runEnv("KGRUN_MANIFEST_FILE="+manifest, "KAGGLE_INPUT_DIR="+inputDir)
		if err == nil {
			t.Fatalf("expected non-zero exit on bad GGUF magic, got success:\n%s", out)
		}
		if !strings.Contains(strings.ToLower(out), "magic") {
			t.Fatalf("expected GGUF magic error, got:\n%s", out)
		}
		if launches := h.launches(); len(launches) != 0 {
			t.Fatalf("expected server NOT launched on bad magic, got %d", len(launches))
		}
	})

	t.Run("strict_local_sha_verifies_hash", func(t *testing.T) {
		h := newBootstrapHarness(t)
		inputDir := filepath.Join(h.root, "kaggle-input-strict-ok")
		writeKaggleInputFile(t, inputDir, wantEngineInputPath, h.engineBytes)
		writeKaggleInputFile(t, inputDir, wantModelInputPath, h.modelBytes)

		out, err := h.runEnv("KAGGLE_INPUT_DIR="+inputDir, "KGRUN_STRICT_LOCAL_SHA=1")
		if err != nil {
			t.Fatalf("strict local SHA run failed: %v\noutput:\n%s", err, out)
		}
		if hashes := h.hashes(); len(hashes) != 2 {
			t.Fatalf("expected 2 sha256sum calls with KGRUN_STRICT_LOCAL_SHA=1 (engine+model), got %d", len(hashes))
		}
	})

	t.Run("strict_local_sha_mismatch_rejected", func(t *testing.T) {
		h := newBootstrapHarness(t)
		inputDir := filepath.Join(h.root, "kaggle-input-strict-bad")
		writeKaggleInputFile(t, inputDir, wantEngineInputPath, h.engineBytes)
		writeKaggleInputFile(t, inputDir, wantModelInputPath, []byte("GGUF-corrupt-payload"))

		out, err := h.runEnv("KAGGLE_INPUT_DIR="+inputDir, "KGRUN_STRICT_LOCAL_SHA=1")
		if err == nil {
			t.Fatalf("expected non-zero exit on strict local SHA mismatch, got success:\n%s", out)
		}
		if !strings.Contains(strings.ToLower(out), "sha256 mismatch") {
			t.Fatalf("expected sha256 mismatch error with KGRUN_STRICT_LOCAL_SHA=1, got:\n%s", out)
		}
		if launches := h.launches(); len(launches) != 0 {
			t.Fatalf("expected server NOT launched on strict SHA mismatch, got %d", len(launches))
		}
	})
}

type telemetryGPUEntry struct {
	Index        int    `json:"index"`
	Name         string `json:"name"`
	VRAMUsedMiB  int    `json:"vram_used_mib"`
	VRAMFreeMiB  int    `json:"vram_free_mib"`
	VRAMTotalMiB int    `json:"vram_total_mib"`
	Driver       string `json:"driver"`
	CUDA         string `json:"cuda"`
}

func assertTelemetryBootRequiredKeys(t *testing.T, raw []byte) map[string]json.RawMessage {
	t.Helper()
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(raw, &obj); err != nil {
		t.Fatalf("telemetry_boot.json is not valid JSON: %v\n%s", err, string(raw))
	}
	assertJSONKeys(t, "telemetry_boot.json", obj,
		"ts_utc",
		"model_id",
		"n_ctx",
		"kv_type",
		"split_mode",
		"cuda_visible_devices",
		"engine_source",
		"model_source",
		"engine_ms",
		"model_resolve_ms",
		"model_verify_ms",
		"llama_ready_ms",
		"total_ms",
		"flash_attn",
		"spec_type",
		"metrics_enabled",
		"gpus",
		"hardware_profile",
	)
	return obj
}

func assertNoTelemetryTempFiles(t *testing.T, dir string) {
	t.Helper()
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatalf("readdir %s: %v", dir, err)
	}
	for _, e := range entries {
		if strings.HasPrefix(e.Name(), ".telemetry_boot.json.tmp.") {
			t.Fatalf("leftover telemetry temp file: %s", e.Name())
		}
	}
}

func TestBootstrapTelemetryBootJSON(t *testing.T) {
	t.Run("with_nvidia_smi", func(t *testing.T) {
		h := newBootstrapHarness(t)
		fakeSMI := `#!/usr/bin/env bash
set -euo pipefail
if [[ $# -eq 0 ]]; then
  printf '| NVIDIA-SMI 570.124.06    Driver Version: 570.124.06    CUDA Version: 13.0 |\n'
  exit 0
fi
case "$*" in
  *--query-gpu*)
    count_file="$STATE_DIR/vram.count"
    n=0
    if [[ -f "$count_file" ]]; then n="$(cat "$count_file")"; fi
    n=$((n + 1))
    printf '%s\n' "$n" > "$count_file"
    if [[ "$n" -eq 1 ]]; then
      printf '0, Tesla T4, 128, 15360, 570.124.06, 15232\n'
      printf '1, Tesla T4, 64, 15360, 570.124.06, 15296\n'
    else
      printf '0, Tesla T4, 12645, 15360, 570.124.06, 2715\n'
      printf '1, Tesla T4, 12097, 15360, 570.124.06, 3263\n'
    fi
    ;;
esac
`
		if err := os.WriteFile(filepath.Join(h.binDir, "nvidia-smi"), []byte(fakeSMI), 0o755); err != nil {
			t.Fatal(err)
		}
		manifest := writeModifiedManifest(t, func(m *manifestSpec) {
			m.Models[0].ExtraArgs = []string{"--jinja", "--flash-attn", "on", "--metrics", "--spec-type", "ngram-mod"}
		})

		out, err := h.runEnv("KGRUN_MANIFEST_FILE=" + manifest)
		if err != nil {
			t.Fatalf("run failed: %v\noutput:\n%s", err, out)
		}
		assertNoTelemetryTempFiles(t, h.kgrunDir)

		raw, err := os.ReadFile(filepath.Join(h.kgrunDir, "telemetry_boot.json"))
		if err != nil {
			t.Fatalf("read telemetry_boot.json: %v", err)
		}
		obj := assertTelemetryBootRequiredKeys(t, raw)

		var modelID, kvType, splitMode, flashAttn, specType string
		var nCtx int
		var metricsEnabled bool
		var gpus []telemetryGPUEntry
		if err := json.Unmarshal(obj["model_id"], &modelID); err != nil {
			t.Fatal(err)
		}
		if err := json.Unmarshal(obj["n_ctx"], &nCtx); err != nil {
			t.Fatal(err)
		}
		if err := json.Unmarshal(obj["kv_type"], &kvType); err != nil {
			t.Fatal(err)
		}
		if err := json.Unmarshal(obj["split_mode"], &splitMode); err != nil {
			t.Fatal(err)
		}
		if err := json.Unmarshal(obj["flash_attn"], &flashAttn); err != nil {
			t.Fatal(err)
		}
		if err := json.Unmarshal(obj["spec_type"], &specType); err != nil {
			t.Fatal(err)
		}
		if err := json.Unmarshal(obj["metrics_enabled"], &metricsEnabled); err != nil {
			t.Fatal(err)
		}
		if err := json.Unmarshal(obj["gpus"], &gpus); err != nil {
			t.Fatalf("unmarshal gpus: %v", err)
		}
		if modelID != "mellum" || nCtx != 65536 || kvType != "f16" || splitMode != "none" {
			t.Fatalf("unexpected boot metadata: model=%s n_ctx=%d kv=%s split=%s", modelID, nCtx, kvType, splitMode)
		}
		if flashAttn != "on" || specType != "ngram-mod" || !metricsEnabled {
			t.Fatalf("unexpected telemetry flags: flash_attn=%q spec_type=%q metrics_enabled=%v", flashAttn, specType, metricsEnabled)
		}
		if len(gpus) != 2 {
			t.Fatalf("expected 2 gpu entries, got %d: %+v", len(gpus), gpus)
		}
		wantGPU0 := telemetryGPUEntry{Index: 0, Name: "Tesla T4", VRAMUsedMiB: 12645, VRAMFreeMiB: 2715, VRAMTotalMiB: 15360, Driver: "570.124.06", CUDA: "13.0"}
		wantGPU1 := telemetryGPUEntry{Index: 1, Name: "Tesla T4", VRAMUsedMiB: 12097, VRAMFreeMiB: 3263, VRAMTotalMiB: 15360, Driver: "570.124.06", CUDA: "13.0"}
		if gpus[0] != wantGPU0 || gpus[1] != wantGPU1 {
			t.Fatalf("unexpected gpus:\n got: %+v\nwant: %+v %+v", gpus, wantGPU0, wantGPU1)
		}
	})

	t.Run("without_nvidia_smi", func(t *testing.T) {
		h := newBootstrapHarness(t)
		restricted := restrictedPathWithoutNvidiaSmi(t, h)
		manifest := writeModifiedManifest(t, func(m *manifestSpec) {
			m.Models[0].ExtraArgs = []string{"--jinja"}
		})

		out, err := h.runEnv("PATH="+restricted, "KGRUN_MANIFEST_FILE="+manifest)
		if err != nil {
			t.Fatalf("run without nvidia-smi failed: %v\noutput:\n%s", err, out)
		}
		assertNoTelemetryTempFiles(t, h.kgrunDir)

		raw, err := os.ReadFile(filepath.Join(h.kgrunDir, "telemetry_boot.json"))
		if err != nil {
			t.Fatalf("read telemetry_boot.json: %v", err)
		}
		obj := assertTelemetryBootRequiredKeys(t, raw)

		var gpus []telemetryGPUEntry
		if err := json.Unmarshal(obj["gpus"], &gpus); err != nil {
			t.Fatalf("unmarshal gpus: %v", err)
		}
		if gpus == nil || len(gpus) != 0 {
			t.Fatalf("expected empty JSON array gpus=[], got raw=%s", string(obj["gpus"]))
		}
		var flashAttn, specType string
		var metricsEnabled bool
		if err := json.Unmarshal(obj["flash_attn"], &flashAttn); err != nil {
			t.Fatal(err)
		}
		if err := json.Unmarshal(obj["spec_type"], &specType); err != nil {
			t.Fatal(err)
		}
		if err := json.Unmarshal(obj["metrics_enabled"], &metricsEnabled); err != nil {
			t.Fatal(err)
		}
		if flashAttn != "auto" || specType != "none" || !metricsEnabled {
			t.Fatalf("unexpected defaults: flash_attn=%q spec_type=%q metrics_enabled=%v", flashAttn, specType, metricsEnabled)
		}
	})
}

func countArgToken(argsStr, token string) int {
	n := 0
	for _, tok := range strings.Fields(argsStr) {
		if tok == token {
			n++
		}
	}
	return n
}

func TestBootstrapMetricsFlagDeduplication(t *testing.T) {
	cases := []struct {
		name      string
		extraArgs []string
	}{
		{name: "already_in_extra_args", extraArgs: []string{"--jinja", "--metrics"}},
		{name: "omitted_from_extra_args", extraArgs: []string{"--jinja"}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			h := newBootstrapHarness(t)
			manifest := writeModifiedManifest(t, func(m *manifestSpec) {
				m.Models[0].ExtraArgs = tc.extraArgs
			})
			out, err := h.runEnv("KGRUN_MANIFEST_FILE=" + manifest)
			if err != nil {
				t.Fatalf("run failed: %v\noutput:\n%s", err, out)
			}
			argsStr := h.serverArgs()
			if got := countArgToken(argsStr, "--metrics"); got != 1 {
				t.Fatalf("expected --metrics exactly once in server args, got %d: %s", got, argsStr)
			}
		})
	}
}

func TestBootstrapDmonLoggerLifecycleAndRotation(t *testing.T) {
	h := newBootstrapHarness(t)
	dmonPIDLog := filepath.Join(h.stateDir, "dmon.pids.log")
	dmonPIDFile := filepath.Join(h.kgrunDir, "dmon.pid")
	dmonCSV := filepath.Join(h.kgrunDir, "dmon.csv")

	t.Cleanup(func() {
		if data, err := os.ReadFile(dmonPIDFile); err == nil {
			if pid, err := strconv.Atoi(strings.TrimSpace(string(data))); err == nil && pid > 0 {
				_ = syscall.Kill(pid, syscall.SIGKILL)
			}
		}
		if lines := readLines(t, dmonPIDLog); len(lines) > 0 {
			for _, ln := range lines {
				if pid, err := strconv.Atoi(strings.TrimSpace(ln)); err == nil && pid > 0 {
					_ = syscall.Kill(pid, syscall.SIGKILL)
				}
			}
		}
	})

	fakeSMI := `#!/usr/bin/env bash
set -euo pipefail
if [[ $# -eq 0 ]]; then
  printf '| NVIDIA-SMI 570.124.06    Driver Version: 570.124.06    CUDA Version: 13.0 |\n'
  exit 0
fi
case "${1:-}" in
  dmon)
    printf '%s\n' "$$" >> "$STATE_DIR/dmon.pids.log"
    printf '%s\n' "$*" >> "$STATE_DIR/dmon.args.log"
    printf '0 65 59 62 35 42\n'
    exec -a nvidia-smi sleep 300
    ;;
esac
case "$*" in
  *--query-gpu*)
    printf '0, Tesla T4, 128, 15360, 570.124.06, 15232\n'
    ;;
esac
`
	if err := os.WriteFile(filepath.Join(h.binDir, "nvidia-smi"), []byte(fakeSMI), 0o755); err != nil {
		t.Fatal(err)
	}

	// Pre-seed dmon.csv slightly over 5 MiB to verify rotation.
	if err := os.MkdirAll(h.kgrunDir, 0o755); err != nil {
		t.Fatal(err)
	}
	oversized := bytes.Repeat([]byte("old\n"), (5242880/4)+16)
	if err := os.WriteFile(dmonCSV, oversized, 0o644); err != nil {
		t.Fatal(err)
	}

	out, err := h.runEnv("KGRUN_TELEMETRY=1")
	if err != nil {
		t.Fatalf("run with KGRUN_TELEMETRY=1 failed: %v\noutput:\n%s", err, out)
	}

	rotInfo, err := os.Stat(dmonCSV + ".1")
	if err != nil {
		t.Fatalf("expected rotated dmon.csv.1: %v", err)
	}
	if rotInfo.Size() != int64(len(oversized)) {
		t.Fatalf("rotated dmon.csv.1 size = %d, want %d", rotInfo.Size(), len(oversized))
	}

	pidData, err := os.ReadFile(dmonPIDFile)
	if err != nil {
		t.Fatalf("expected dmon.pid: %v", err)
	}
	dmonPID, err := strconv.Atoi(strings.TrimSpace(string(pidData)))
	if err != nil || dmonPID <= 0 {
		t.Fatalf("invalid dmon.pid %q: %v", string(pidData), err)
	}
	assertPIDAlive(t, dmonPID)

	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if data, err := os.ReadFile(dmonCSV); err == nil && strings.Contains(string(data), "0 65 59 62 35 42") {
			break
		}
		time.Sleep(50 * time.Millisecond)
	}
	csvData, err := os.ReadFile(dmonCSV)
	if err != nil || !strings.Contains(string(csvData), "0 65 59 62 35 42") {
		t.Fatalf("expected dmon.csv sample row, err=%v data=%q", err, string(csvData))
	}
	dmonArgs := readLines(t, filepath.Join(h.stateDir, "dmon.args.log"))
	if len(dmonArgs) != 1 || !strings.Contains(dmonArgs[0], "-o DT") {
		t.Fatalf("expected nvidia-smi dmon invocation with -o DT, got %v", dmonArgs)
	}

	// Reconfigure server with KGRUN_TELEMETRY=0: old dmon PID must be terminated and dmon.pid removed.
	out, err = h.runEnv("KGRUN_CTX=131072", "KGRUN_TELEMETRY=0")
	if err != nil {
		t.Fatalf("reconfigure run failed: %v\noutput:\n%s", err, out)
	}
	waitPIDGone(t, dmonPID)
	if _, err := os.Stat(dmonPIDFile); !os.IsNotExist(err) {
		t.Fatalf("expected dmon.pid removed after reconfigure stop")
	}
	if pids := readLines(t, dmonPIDLog); len(pids) != 1 {
		t.Fatalf("expected no new dmon launch when KGRUN_TELEMETRY=0, got pids=%v", pids)
	}
	if _, err := os.Stat(filepath.Join(h.kgrunDir, ".dmon.fifo")); !os.IsNotExist(err) {
		t.Fatalf("expected .dmon.fifo removed after reconfigure stop")
	}
}

func waitNoDmonRotatorFor(t *testing.T, dmonCSV string) {
	t.Helper()
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		entries, err := os.ReadDir("/proc")
		if err != nil {
			return
		}
		found := false
		for _, e := range entries {
			if !e.IsDir() {
				continue
			}
			if _, err := strconv.Atoi(e.Name()); err != nil {
				continue
			}
			cmdBytes, err := os.ReadFile(filepath.Join("/proc", e.Name(), "cmdline"))
			if err != nil {
				continue
			}
			cmdline := string(cmdBytes)
			if strings.Contains(cmdline, "kgrun-dmon-rotator") && strings.Contains(cmdline, dmonCSV) {
				found = true
				break
			}
		}
		if !found {
			return
		}
		time.Sleep(50 * time.Millisecond)
	}
	t.Fatalf("orphan kgrun-dmon-rotator still alive for %s", dmonCSV)
}

func TestBootstrapDmonLoggerMidSessionRotation(t *testing.T) {
	h := newBootstrapHarness(t)
	dmonPIDLog := filepath.Join(h.stateDir, "dmon.pids.log")
	dmonPIDFile := filepath.Join(h.kgrunDir, "dmon.pid")
	dmonCSV := filepath.Join(h.kgrunDir, "dmon.csv")
	dmonFIFO := filepath.Join(h.kgrunDir, ".dmon.fifo")

	t.Cleanup(func() {
		if data, err := os.ReadFile(dmonPIDFile); err == nil {
			if pid, err := strconv.Atoi(strings.TrimSpace(string(data))); err == nil && pid > 0 {
				_ = syscall.Kill(pid, syscall.SIGKILL)
			}
		}
		if lines := readLines(t, dmonPIDLog); len(lines) > 0 {
			for _, ln := range lines {
				if pid, err := strconv.Atoi(strings.TrimSpace(ln)); err == nil && pid > 0 {
					_ = syscall.Kill(pid, syscall.SIGKILL)
				}
			}
		}
	})

	fakeSMI := `#!/usr/bin/env bash
set -euo pipefail
if [[ $# -eq 0 ]]; then
  printf '| NVIDIA-SMI 570.124.06    Driver Version: 570.124.06    CUDA Version: 13.0 |\n'
  exit 0
fi
case "${1:-}" in
  dmon)
    printf '%s\n' "$$" >> "$STATE_DIR/dmon.pids.log"
    for i in 1 2 3 4 5 6 7; do
      printf '0 65 59 62 35 42 sample-line-%d-payload-pad\n' "$i"
    done
    exec -a nvidia-smi sleep 300
    ;;
esac
case "$*" in
  *--query-gpu*)
    printf '0, Tesla T4, 128, 15360, 570.124.06, 15232\n'
    ;;
esac
`
	if err := os.WriteFile(filepath.Join(h.binDir, "nvidia-smi"), []byte(fakeSMI), 0o755); err != nil {
		t.Fatal(err)
	}

	out, err := h.runEnv("KGRUN_TELEMETRY=1", "KGRUN_DMON_MAX_BYTES=128")
	if err != nil {
		t.Fatalf("run with KGRUN_DMON_MAX_BYTES=128 failed: %v\noutput:\n%s", err, out)
	}

	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		_, rotErr := os.Stat(dmonCSV + ".1")
		csvBytes, csvErr := os.ReadFile(dmonCSV)
		if rotErr == nil && csvErr == nil && strings.Contains(string(csvBytes), "sample-line-7") {
			break
		}
		time.Sleep(50 * time.Millisecond)
	}

	if _, err := os.Stat(dmonCSV + ".1"); err != nil {
		t.Fatalf("expected mid-session rotated dmon.csv.1: %v", err)
	}
	csvInfo, err := os.Stat(dmonCSV)
	if err != nil {
		t.Fatalf("expected active dmon.csv: %v", err)
	}
	if csvInfo.Size() > 160 {
		t.Fatalf("expected bounded active dmon.csv after mid-session rotation, got %d bytes", csvInfo.Size())
	}

	pidData, err := os.ReadFile(dmonPIDFile)
	if err != nil {
		t.Fatalf("expected dmon.pid: %v", err)
	}
	dmonPID, err := strconv.Atoi(strings.TrimSpace(string(pidData)))
	if err != nil || dmonPID <= 0 {
		t.Fatalf("invalid dmon.pid %q: %v", string(pidData), err)
	}
	assertPIDAlive(t, dmonPID)

	out, err = h.runEnv("KGRUN_CTX=131072", "KGRUN_TELEMETRY=0")
	if err != nil {
		t.Fatalf("reconfigure stop failed: %v\noutput:\n%s", err, out)
	}
	waitPIDGone(t, dmonPID)
	waitNoDmonRotatorFor(t, dmonCSV)
	if _, err := os.Stat(dmonPIDFile); !os.IsNotExist(err) {
		t.Fatalf("expected dmon.pid removed after reconfigure stop")
	}
	if _, err := os.Stat(dmonFIFO); !os.IsNotExist(err) {
		t.Fatalf("expected .dmon.fifo removed after reconfigure stop")
	}
}

type hardwareTopoLink struct {
	GPUA int    `json:"gpu_a"`
	GPUB int    `json:"gpu_b"`
	Link string `json:"link"`
}

type hardwareHostInfo struct {
	CPUCores        int    `json:"cpu_cores"`
	CPUModel        string `json:"cpu_model"`
	RAMTotalMiB     int    `json:"ram_total_mib"`
	RAMAvailableMiB int    `json:"ram_available_mib"`
}

type hardwareGPUInfo struct {
	Index                 int     `json:"index"`
	Name                  string  `json:"name"`
	PCIBusID              string  `json:"pci_bus_id"`
	PCIeGenCurrent        int     `json:"pcie_gen_current"`
	PCIeGenMax            int     `json:"pcie_gen_max"`
	PCIeWidthCurrent      int     `json:"pcie_width_current"`
	PCIeWidthMax          int     `json:"pcie_width_max"`
	PowerLimitW           float64 `json:"power_limit_w"`
	PowerDefaultLimitW    float64 `json:"power_default_limit_w"`
	ClocksMaxSMMHz        int     `json:"clocks_max_sm_mhz"`
	ClocksMaxMemMHz       int     `json:"clocks_max_mem_mhz"`
	ClocksCurrentSMMHz    int     `json:"clocks_current_sm_mhz"`
	ClocksCurrentMemMHz   int     `json:"clocks_current_mem_mhz"`
	TempGPUC              int     `json:"temp_gpu_c"`
	ThrottleReasonsActive string  `json:"throttle_reasons_active"`
	ThrottleSWPowerCap    bool    `json:"throttle_sw_power_cap"`
	ThrottleHWThermal     bool    `json:"throttle_hw_thermal"`
	ThrottleHWPowerBrake  bool    `json:"throttle_hw_power_brake"`
}

type hardwareProfilePayload struct {
	NvidiaSMIAvailable bool               `json:"nvidia_smi_available"`
	TopoMatrix         string             `json:"topo_matrix"`
	TopoLinks          []hardwareTopoLink `json:"topo_links"`
	GPUs               []hardwareGPUInfo  `json:"gpus"`
	Host               hardwareHostInfo   `json:"host"`
}

func TestBootstrapHardwareProfile(t *testing.T) {
	t.Run("with_nvidia_smi", func(t *testing.T) {
		h := newBootstrapHarness(t)
		fakeSMI := `#!/usr/bin/env bash
set -euo pipefail
if [[ $# -eq 0 ]]; then
  printf '| NVIDIA-SMI 570.124.06    Driver Version: 570.124.06    CUDA Version: 13.0 |\n'
  exit 0
fi
if [[ "${1:-}" == "topo" && "${2:-}" == "-m" ]]; then
  printf '\033[1m\tGPU0\tGPU1\tCPU Affinity\tNUMA Affinity\033[0m\n'
  printf 'GPU0\t X \tPHB\t0-3\t0\n'
  printf 'GPU1\tPHB\t X \t0-3\t0\n'
  printf '\nLegend:\n  X    = Self\n  PHB  = Connection traversing PCIe as well as a PCIe Host Bridge\n'
  exit 0
fi
case "$*" in
  *pcie.link.gen.current*)
    printf '0, Tesla T4, 00000000:00:04.0, 3, 3, 16, 16, 70.00, 70.00, 1590, 5001, 1590, 5001, 64, 0x0000000000000004, Active, Not Active, Not Active\n'
    printf '1, Tesla T4, 00000000:00:05.0, [N/A], 3, 16, [Not Supported], 70.00, N/A, 1590, 5001, [N/A], 5001, 62, [N/A], Not Active, Not Active, Active\n'
    ;;
  *--query-gpu*)
    printf '0, Tesla T4, 128, 15360, 570.124.06, 15232\n'
    printf '1, Tesla T4, 64, 15360, 570.124.06, 15296\n'
    ;;
esac
`
		if err := os.WriteFile(filepath.Join(h.binDir, "nvidia-smi"), []byte(fakeSMI), 0o755); err != nil {
			t.Fatal(err)
		}

		out, err := h.runEnv()
		if err != nil {
			t.Fatalf("run failed: %v\noutput:\n%s", err, out)
		}
		assertNoTelemetryTempFiles(t, h.kgrunDir)

		raw, err := os.ReadFile(filepath.Join(h.kgrunDir, "telemetry_boot.json"))
		if err != nil {
			t.Fatalf("read telemetry_boot.json: %v", err)
		}
		obj := assertTelemetryBootRequiredKeys(t, raw)

		var hp hardwareProfilePayload
		if err := json.Unmarshal(obj["hardware_profile"], &hp); err != nil {
			t.Fatalf("unmarshal hardware_profile: %v\nraw=%s", err, string(obj["hardware_profile"]))
		}
		if !hp.NvidiaSMIAvailable {
			t.Fatalf("expected nvidia_smi_available=true")
		}
		if strings.Contains(hp.TopoMatrix, "\x1b[") {
			t.Fatalf("expected ANSI sequences stripped from topo_matrix, got %q", hp.TopoMatrix)
		}
		if !strings.Contains(hp.TopoMatrix, "PHB") {
			t.Fatalf("expected PHB in topo_matrix, got %q", hp.TopoMatrix)
		}
		wantLinks := []hardwareTopoLink{{GPUA: 0, GPUB: 1, Link: "PHB"}}
		if !reflect.DeepEqual(hp.TopoLinks, wantLinks) {
			t.Fatalf("topo_links mismatch:\n got: %+v\nwant: %+v", hp.TopoLinks, wantLinks)
		}
		if len(hp.GPUs) != 2 {
			t.Fatalf("expected 2 hardware gpu entries, got %d: %+v", len(hp.GPUs), hp.GPUs)
		}
		g0 := hp.GPUs[0]
		if g0.Index != 0 || g0.Name != "Tesla T4" || g0.PCIBusID != "00000000:00:04.0" {
			t.Fatalf("unexpected gpu0 identity: %+v", g0)
		}
		if g0.PCIeGenCurrent != 3 || g0.PCIeGenMax != 3 || g0.PCIeWidthCurrent != 16 || g0.PCIeWidthMax != 16 {
			t.Fatalf("unexpected gpu0 PCIe: %+v", g0)
		}
		if g0.PowerLimitW != 70 || g0.PowerDefaultLimitW != 70 || g0.ClocksMaxSMMHz != 1590 || g0.ClocksMaxMemMHz != 5001 {
			t.Fatalf("unexpected gpu0 power/clocks: %+v", g0)
		}
		if g0.ClocksCurrentSMMHz != 1590 || g0.ClocksCurrentMemMHz != 5001 || g0.TempGPUC != 64 {
			t.Fatalf("unexpected gpu0 current clocks/temp: %+v", g0)
		}
		if g0.ThrottleReasonsActive != "0x0000000000000004" || !g0.ThrottleSWPowerCap || g0.ThrottleHWThermal || g0.ThrottleHWPowerBrake {
			t.Fatalf("unexpected gpu0 throttle flags: %+v", g0)
		}
		// GPU 1 verifies [N/A] / [Not Supported] / N/A degradation
		g1 := hp.GPUs[1]
		if g1.PCIeGenCurrent != 0 || g1.PCIeWidthMax != 0 || g1.PowerDefaultLimitW != 0 || g1.ClocksCurrentSMMHz != 0 {
			t.Fatalf("expected [N/A] numeric fields coerced to 0 on gpu1, got %+v", g1)
		}
		if g1.ThrottleReasonsActive != "" || g1.ThrottleSWPowerCap || g1.ThrottleHWThermal || !g1.ThrottleHWPowerBrake {
			t.Fatalf("unexpected gpu1 throttle flags: %+v", g1)
		}
		if hp.Host.CPUCores <= 0 || hp.Host.RAMTotalMiB <= 0 {
			t.Fatalf("expected positive host cpu_cores and ram_total_mib, got %+v", hp.Host)
		}
	})

	t.Run("without_nvidia_smi", func(t *testing.T) {
		h := newBootstrapHarness(t)
		restricted := restrictedPathWithoutNvidiaSmi(t, h)
		out, err := h.runEnv("PATH=" + restricted)
		if err != nil {
			t.Fatalf("run without nvidia-smi failed: %v\noutput:\n%s", err, out)
		}
		assertNoTelemetryTempFiles(t, h.kgrunDir)

		raw, err := os.ReadFile(filepath.Join(h.kgrunDir, "telemetry_boot.json"))
		if err != nil {
			t.Fatalf("read telemetry_boot.json: %v", err)
		}
		obj := assertTelemetryBootRequiredKeys(t, raw)

		var hp hardwareProfilePayload
		if err := json.Unmarshal(obj["hardware_profile"], &hp); err != nil {
			t.Fatalf("unmarshal hardware_profile: %v\nraw=%s", err, string(obj["hardware_profile"]))
		}
		if hp.NvidiaSMIAvailable {
			t.Fatalf("expected nvidia_smi_available=false")
		}
		if hp.TopoMatrix != "" {
			t.Fatalf("expected empty topo_matrix, got %q", hp.TopoMatrix)
		}
		if hp.TopoLinks == nil || len(hp.TopoLinks) != 0 {
			t.Fatalf("expected empty topo_links array, got %+v", hp.TopoLinks)
		}
		if hp.GPUs == nil || len(hp.GPUs) != 0 {
			t.Fatalf("expected empty gpus array, got %+v", hp.GPUs)
		}
		if hp.Host.CPUCores <= 0 || hp.Host.RAMTotalMiB <= 0 {
			t.Fatalf("expected positive host cpu_cores and ram_total_mib without nvidia-smi, got %+v", hp.Host)
		}
	})
}

func TestBootstrapFlashAttnLogFallback(t *testing.T) {
	cases := []struct {
		name     string
		logLines string
		want     string
	}{
		{
			name:     "offloaded_and_offset_with_auto",
			logLines: "llama_model_load: offloaded 41/41 layers to GPU\nllama_init: offset=16\ncommon_init_from_params: flash_attn_type = auto\n",
			want:     "on",
		},
		{
			name:     "offloaded_with_enabled",
			logLines: "llama_model_load: offloaded 41/41 layers to GPU\ncommon_init_from_params: flash_attn = enabled\n",
			want:     "on",
		},
		{
			name:     "explicit_off",
			logLines: "common_init_from_params: flash_attn = off\n",
			want:     "off",
		},
		{
			name:     "explicit_zero",
			logLines: "common_init_from_params: flash_attn = 0\n",
			want:     "off",
		},
		{
			name:     "explicit_disabled",
			logLines: "common_init_from_params: flash_attn_type = disabled\n",
			want:     "off",
		},
		{
			name:     "auto_disabled",
			logLines: "common_init_from_params: flash_attn_type = auto (disabled)\n",
			want:     "off",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			h := newBootstrapHarness(t)
			logScript := `#!/usr/bin/env bash
set -euo pipefail
printf 'launch\n' >> "$STATE_DIR/server.launches"
printf '%s\n' "$$" > "$STATE_DIR/server.pid"
printf 'CUDA_VISIBLE_DEVICES=%s\nLD_LIBRARY_PATH=%s\n' "${CUDA_VISIBLE_DEVICES:-}" "${LD_LIBRARY_PATH:-}" > "$STATE_DIR/server.env"
printf '%s\n' "$*" > "$STATE_DIR/server.args"
cat << 'EOF_LOG'
` + tc.logLines + `EOF_LOG
touch "$STATE_DIR/server.ready"
exec -a llama-server sleep 300
`
			tarBytes := makeTarballWithLlamaServer(t, logScript)
			engineRealHex := sha256Hex(tarBytes)
			if err := os.WriteFile(filepath.Join(h.fixtureDir, "engine.tar.gz"), tarBytes, 0o644); err != nil {
				t.Fatal(err)
			}
			modelRealHex := sha256Hex(h.modelBytes)
			mockSHA := `#!/usr/bin/env bash
set -euo pipefail
actual="$("$REAL_SHA256SUM" | awk 'NR==1 {print $1}')"
if [[ "$actual" == "` + engineRealHex + `" ]]; then
  printf '` + wantEngineSHA256 + `  -\n'
elif [[ "$actual" == "` + modelRealHex + `" ]]; then
  printf '` + wantModelSHA256 + `  -\n'
else
  printf '0000000000000000000000000000000000000000000000000000000000000000  -\n'
fi
`
			if err := os.WriteFile(filepath.Join(h.binDir, "sha256sum"), []byte(mockSHA), 0o755); err != nil {
				t.Fatal(err)
			}
			manifest := writeModifiedManifest(t, func(m *manifestSpec) {
				m.Models[0].ExtraArgs = []string{"--jinja"}
			})

			out, err := h.runEnv("KGRUN_MANIFEST_FILE=" + manifest)
			if err != nil {
				t.Fatalf("run failed: %v\noutput:\n%s", err, out)
			}
			raw, err := os.ReadFile(filepath.Join(h.kgrunDir, "telemetry_boot.json"))
			if err != nil {
				t.Fatalf("read telemetry_boot.json: %v", err)
			}
			obj := assertTelemetryBootRequiredKeys(t, raw)
			var got string
			if err := json.Unmarshal(obj["flash_attn"], &got); err != nil {
				t.Fatal(err)
			}
			if got != tc.want {
				t.Fatalf("flash_attn = %q, want %q (log=%q)", got, tc.want, tc.logLines)
			}
		})
	}
}

func TestBootstrapDmonRotatorNoOrphanOnImmediateExit(t *testing.T) {
	h := newBootstrapHarness(t)
	dmonCSV := filepath.Join(h.kgrunDir, "dmon.csv")
	dmonPIDFile := filepath.Join(h.kgrunDir, "dmon.pid")
	rotatorPIDFile := filepath.Join(h.kgrunDir, "dmon-rotator.pid")
	dmonFIFO := filepath.Join(h.kgrunDir, ".dmon.fifo")

	t.Cleanup(func() {
		for _, pf := range []string{dmonPIDFile, rotatorPIDFile} {
			if data, err := os.ReadFile(pf); err == nil {
				if pid, err := strconv.Atoi(strings.TrimSpace(string(data))); err == nil && pid > 0 {
					_ = syscall.Kill(pid, syscall.SIGKILL)
				}
			}
		}
	})

	fakeSMI := `#!/usr/bin/env bash
set -euo pipefail
if [[ $# -eq 0 ]]; then
  printf '| NVIDIA-SMI 570.124.06    Driver Version: 570.124.06    CUDA Version: 13.0 |\n'
  exit 0
fi
if [[ "${1:-}" == "dmon" ]]; then
  exit 0
fi
case "$*" in
  *--query-gpu*)
    printf '0, Tesla T4, 128, 15360, 570.124.06, 15232\n'
    ;;
esac
`
	if err := os.WriteFile(filepath.Join(h.binDir, "nvidia-smi"), []byte(fakeSMI), 0o755); err != nil {
		t.Fatal(err)
	}

	out, err := h.runEnv("KGRUN_TELEMETRY=1")
	if err != nil {
		t.Fatalf("run with immediate-exit dmon failed: %v\noutput:\n%s", err, out)
	}
	if _, err := os.Stat(rotatorPIDFile); err != nil {
		t.Fatalf("expected dmon-rotator.pid created by start_dmon_logger: %v", err)
	}

	out, err = h.runEnv("KGRUN_CTX=131072", "KGRUN_TELEMETRY=0")
	if err != nil {
		t.Fatalf("reconfigure stop failed: %v\noutput:\n%s", err, out)
	}
	waitNoDmonRotatorFor(t, dmonCSV)
	for _, p := range []string{dmonPIDFile, rotatorPIDFile, dmonFIFO} {
		if _, err := os.Stat(p); !os.IsNotExist(err) {
			t.Fatalf("expected %s removed after stop_dmon_logger", p)
		}
	}
}
