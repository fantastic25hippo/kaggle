package main

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/collect"
	"github.com/fantastic25hippo/kaggle/internal/config"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
	"github.com/fantastic25hippo/kaggle/internal/supervisor"
)

func TestUpTimingsMSAllFieldsPresent(t *testing.T) {
	raw, err := json.Marshal(upTimingsMS{})
	if err != nil {
		t.Fatal(err)
	}
	var m map[string]any
	if err := json.Unmarshal(raw, &m); err != nil {
		t.Fatal(err)
	}
	want := []string{
		"ensure_kernel_ms",
		"config_load_ms",
		"collect_gpu_ms",
		"plan_compile_ms",
		"check_existing_ms",
		"stop_existing_ms",
		"stage_files_ms",
		"supervisor_start_ms",
		"local_proxy_ms",
		"v1_models_ready_ms",
		"total_ms",
	}
	if len(m) != len(want) {
		t.Fatalf("got %d timing fields, want %d: %s", len(m), len(want), string(raw))
	}
	for _, k := range want {
		if _, ok := m[k]; !ok {
			t.Fatalf("missing timing key %q in %s", k, string(raw))
		}
	}
}

func TestPopulateModelLoadStats(t *testing.T) {
	ba := &collect.BootArtifact{
		TimingsMS: map[string]int{"launch_to_ready": 10000},
	}
	bundle := &config.Bundle{
		Models: map[string]config.Model{
			"demo-model": {
				Artifact: config.ModelArtifact{
					Files: []config.ArtifactFile{
						{SizeBytes: 1 << 30},
						{SizeBytes: 1 << 30},
					},
				},
			},
		},
	}
	populateModelLoadStats(ba, bundle, "demo-model")
	if ba.ModelSizeBytes != 2<<30 {
		t.Fatalf("ModelSizeBytes = %d, want %d", ba.ModelSizeBytes, 2<<30)
	}
	if ba.EffectiveLoadGiBS <= 0 {
		t.Fatalf("EffectiveLoadGiBS = %f, want > 0", ba.EffectiveLoadGiBS)
	}
}

func TestCheckV1ModelsReady(t *testing.T) {
	status := http.StatusOK
	body := `{"data":[{"id":"demo-model-a"}]}`
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/models" {
			http.NotFound(w, r)
			return
		}
		w.WriteHeader(status)
		_, _ = w.Write([]byte(body))
	}))
	defer srv.Close()
	listen := strings.TrimPrefix(srv.URL, "http://")

	if !checkV1ModelsReady(listen, "demo-model-a") {
		t.Fatalf("expected matching model id to return true")
	}
	if !checkV1ModelsReady(listen, "") {
		t.Fatalf("expected empty expectedModelID with non-empty data to return true")
	}
	if checkV1ModelsReady(listen, "missing-model") {
		t.Fatalf("expected missing model id to return false")
	}
	status = http.StatusServiceUnavailable
	if checkV1ModelsReady(listen, "demo-model-a") {
		t.Fatalf("expected non-200 status to return false")
	}
}

func TestResolveRunsDir(t *testing.T) {
	custom := filepath.Join(t.TempDir(), "custom-runs")
	t.Setenv("KGRUN_RUNS_DIR", custom)
	t.Setenv("XDG_STATE_HOME", filepath.Join(t.TempDir(), "xdg"))
	got, err := resolveRunsDir()
	if err != nil || got != custom {
		t.Fatalf("KGRUN_RUNS_DIR: got (%q, %v), want %q", got, err, custom)
	}

	xdg := filepath.Join(t.TempDir(), "xdg-state")
	t.Setenv("KGRUN_RUNS_DIR", "")
	t.Setenv("XDG_STATE_HOME", xdg)
	want := filepath.Join(xdg, "kgrun", "runs")
	got, err = resolveRunsDir()
	if err != nil || got != want {
		t.Fatalf("XDG_STATE_HOME: got (%q, %v), want %q", got, err, want)
	}
}

func TestSaveRunArtifactsSecurityRedactionCapAndPrune(t *testing.T) {
	base := t.TempDir()
	runsDir := filepath.Join(base, "runs")

	// Construct synthetic URL/JWE via concatenation so static secret scans stay clean.
	jwe := "fake" + "JwePart" + ".abc123"
	rawURL := "https://" + "kkb-production.jupyter-proxy.kaggle.net/k/987654/" + jwe + "/proxy"
	sec, err := secreturl.Parse(rawURL)
	if err != nil {
		t.Fatal(err)
	}

	oversized := "HEAD_MARK " + rawURL + "\n" + strings.Repeat("x", supervisor.MaxEngineStderrBytes+4096) + "\nTAIL_MARK " + jwe
	resp := upResponse{
		Ready:      true,
		Listen:     "127.0.0.1:18080",
		ModelID:    "model-via-" + rawURL,
		LocalBound: true,
	}

	runDir, err := saveRunArtifacts(runsDir, "20261226T000001.000001Z", sec, resp, oversized)
	if err != nil {
		t.Fatalf("saveRunArtifacts failed: %v", err)
	}
	if fi, err := os.Lstat(runsDir); err != nil || fi.Mode().Perm() != 0o700 {
		t.Fatalf("runsDir perm=%v err=%v, want 0700", fi.Mode().Perm(), err)
	}
	if fi, err := os.Lstat(runDir); err != nil || fi.Mode().Perm() != 0o700 {
		t.Fatalf("runDir perm=%v err=%v, want 0700", fi.Mode().Perm(), err)
	}

	for _, name := range []string{"up.json", "engine_startup.log"} {
		p := filepath.Join(runDir, name)
		fi, err := os.Lstat(p)
		if err != nil || fi.Mode().Perm() != 0o600 {
			t.Fatalf("%s perm=%v err=%v, want 0600", name, fi.Mode().Perm(), err)
		}
		data, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		text := string(data)
		if strings.Contains(text, jwe) || strings.Contains(text, rawURL) {
			t.Fatalf("%s leaked unredacted secret", name)
		}
		if name == "engine_startup.log" && len(data) > supervisor.MaxEngineStderrBytes {
			t.Fatalf("engine_startup.log size %d exceeds %d", len(data), supervisor.MaxEngineStderrBytes)
		}
	}

	// Refuse runID == ".".
	if _, err := saveRunArtifacts(runsDir, ".", sec, resp, "ok"); err == nil {
		t.Fatalf("expected runID '.' to be refused")
	}

	// Refuse symlinked parent directory.
	linkParent := filepath.Join(base, "symlink-parent")
	if err := os.Symlink(runsDir, linkParent); err != nil {
		t.Fatal(err)
	}
	if _, err := saveRunArtifacts(filepath.Join(linkParent, "runs"), "20261226T000002.000000Z", sec, resp, "ok"); err == nil {
		t.Fatalf("expected symlinked parent directory to be refused")
	}

	// Verify sec == nil fallback scrubbing and cap under redaction expansion.
	expandToken := "/k" + "/a/b "
	expandLog := "/k/123/" + "secret_jwe" + "/proxy " + strings.Repeat(expandToken, (supervisor.MaxEngineStderrBytes/len(expandToken))+100)
	nilDir, err := saveRunArtifacts(runsDir, "20261226T000002.500000Z", nil, resp, expandLog)
	if err != nil {
		t.Fatalf("saveRunArtifacts(sec=nil) failed: %v", err)
	}
	nilLogBytes, err := os.ReadFile(filepath.Join(nilDir, "engine_startup.log"))
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(nilLogBytes), "secret_jwe") {
		t.Fatalf("engine_startup.log leaked secret when sec == nil")
	}
	if len(nilLogBytes) > supervisor.MaxEngineStderrBytes {
		t.Fatalf("engine_startup.log size %d exceeds %d after redaction expansion", len(nilLogBytes), supervisor.MaxEngineStderrBytes)
	}

	// Refuse symlink runsDir.
	linkRuns := filepath.Join(base, "runs-link")
	if err := os.Symlink(runsDir, linkRuns); err != nil {
		t.Fatal(err)
	}
	if _, err := saveRunArtifacts(linkRuns, "20261226T000002.000001Z", sec, resp, "ok"); err == nil {
		t.Fatalf("expected symlink runsDir to be refused")
	}

	// Refuse symlink runDir.
	realTarget := filepath.Join(base, "target-dir")
	if err := os.MkdirAll(realTarget, 0o700); err != nil {
		t.Fatal(err)
	}
	linkRun := filepath.Join(runsDir, "20261226T000003.000001Z")
	if err := os.Symlink(realTarget, linkRun); err != nil {
		t.Fatal(err)
	}
	if _, err := saveRunArtifacts(runsDir, "20261226T000003.000001Z", sec, resp, "ok"); err == nil {
		t.Fatalf("expected symlink runDir to be refused")
	}
	_ = os.Remove(linkRun)

	// Refuse symlink file inside runDir.
	symRunID := "20261226T000004.000001Z"
	symRunDir := filepath.Join(runsDir, symRunID)
	if err := os.MkdirAll(symRunDir, 0o700); err != nil {
		t.Fatal(err)
	}
	targetFile := filepath.Join(base, "outside.json")
	if err := os.WriteFile(targetFile, []byte("{}"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(targetFile, filepath.Join(symRunDir, "up.json")); err != nil {
		t.Fatal(err)
	}
	if _, err := saveRunArtifacts(runsDir, symRunID, sec, resp, "ok"); err == nil {
		t.Fatalf("expected symlink up.json to be refused")
	}

	// Verify 20-run auto-pruning: create 25 fresh runs in a clean dir.
	pruneDir := filepath.Join(base, "prune-runs")
	for i := 1; i <= 25; i++ {
		id := "20261226T0000" + strconv.Itoa(10+i) + ".000000Z"
		if _, err := saveRunArtifacts(pruneDir, id, sec, resp, "log"); err != nil {
			t.Fatalf("save run %d: %v", i, err)
		}
	}
	entries, err := os.ReadDir(pruneDir)
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != maxSavedRuns {
		t.Fatalf("got %d saved runs after pruning, want %d", len(entries), maxSavedRuns)
	}
	if entries[0].Name() != "20261226T000016.000000Z" {
		t.Fatalf("oldest remaining run = %q, want 20261226T000016.000000Z", entries[0].Name())
	}
}
