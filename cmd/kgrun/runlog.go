package main

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/secreturl"
	"github.com/fantastic25hippo/kaggle/internal/supervisor"
)

const maxSavedRuns = 20

var runLogJWERe = regexp.MustCompile(`/k/[^/\s"'?#]+/[^/\s"'?#]+`)

type upTimingsMS struct {
	EnsureKernelMS    int64 `json:"ensure_kernel_ms"`
	ConfigLoadMS      int64 `json:"config_load_ms"`
	CollectGPUMS      int64 `json:"collect_gpu_ms"`
	PlanCompileMS     int64 `json:"plan_compile_ms"`
	CheckExistingMS   int64 `json:"check_existing_ms"`
	StopExistingMS    int64 `json:"stop_existing_ms"`
	StageFilesMS      int64 `json:"stage_files_ms"`
	SupervisorStartMS int64 `json:"supervisor_start_ms"`
	LocalProxyMS      int64 `json:"local_proxy_ms"`
	V1ModelsReadyMS   int64 `json:"v1_models_ready_ms"`
	TotalMS           int64 `json:"total_ms"`
}

func checkV1ModelsReady(listen, expectedModelID string) bool {
	if listen == "" {
		return false
	}
	client := &http.Client{Timeout: 5 * time.Second}
	resp, err := client.Get("http://" + listen + "/v1/models")
	if err != nil {
		return false
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return false
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		return false
	}
	var payload struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if err := json.Unmarshal(body, &payload); err != nil {
		return false
	}
	if expectedModelID == "" {
		return len(payload.Data) > 0
	}
	for _, entry := range payload.Data {
		if entry.ID == expectedModelID {
			return true
		}
	}
	expectedBase := filepath.Base(expectedModelID)
	for _, entry := range payload.Data {
		if strings.EqualFold(entry.ID, expectedModelID) ||
			strings.EqualFold(filepath.Base(entry.ID), expectedBase) {
			return true
		}
	}
	return false
}

func resolveRunsDir() (string, error) {
	if dir := os.Getenv("KGRUN_RUNS_DIR"); dir != "" {
		return dir, nil
	}
	if xdg := os.Getenv("XDG_STATE_HOME"); xdg != "" {
		return filepath.Join(xdg, "kgrun", "runs"), nil
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(home, ".local", "state", "kgrun", "runs"), nil
}

func ensureRealDir0700(path string) error {
	if fi, err := os.Lstat(path); err == nil {
		if fi.Mode()&os.ModeSymlink != 0 {
			return fmt.Errorf("refusing symlink directory: %s", path)
		}
		if !fi.IsDir() {
			return fmt.Errorf("not a directory: %s", path)
		}
	} else if !os.IsNotExist(err) {
		return err
	} else if err := os.MkdirAll(path, 0o700); err != nil {
		return err
	}
	fi, err := os.Lstat(path)
	if err != nil {
		return err
	}
	if fi.Mode()&os.ModeSymlink != 0 || !fi.IsDir() {
		return fmt.Errorf("refusing non-directory or symlink: %s", path)
	}
	return os.Chmod(path, 0o700)
}

func saveRunArtifacts(runsDir, runID string, sec *secreturl.SecretURL, resp upResponse, engineLog string) (string, error) {
	if runsDir == "" || runID == "" {
		return "", fmt.Errorf("runsDir and runID are required")
	}
	if strings.Contains(runID, "/") || strings.Contains(runID, `\`) || strings.Contains(runID, "..") {
		return "", fmt.Errorf("invalid runID: %q", runID)
	}
	if err := ensureRealDir0700(runsDir); err != nil {
		return "", err
	}
	runDir := filepath.Join(runsDir, runID)
	if err := ensureRealDir0700(runDir); err != nil {
		return "", err
	}
	scrub := func(s string) string {
		if sec != nil {
			return sec.Scrub(s)
		}
		return runLogJWERe.ReplaceAllString(s, secreturl.Redacted)
	}

	rawJSON, err := json.MarshalIndent(resp, "", "  ")
	if err != nil {
		return "", err
	}
	scrubbedJSON := scrub(string(rawJSON) + "\n")
	if err := writeFileNoFollow(filepath.Join(runDir, "up.json"), []byte(scrubbedJSON), 0o600); err != nil {
		return "", err
	}

	boundedLog := supervisor.BoundHeadTail(engineLog, supervisor.MaxEngineStderrBytes)
	scrubbedLog := scrub(boundedLog)
	if err := writeFileNoFollow(filepath.Join(runDir, "engine_startup.log"), []byte(scrubbedLog), 0o600); err != nil {
		return "", err
	}

	entries, err := os.ReadDir(runsDir)
	if err == nil {
		var dirs []string
		for _, entry := range entries {
			p := filepath.Join(runsDir, entry.Name())
			fi, lerr := os.Lstat(p)
			if lerr == nil && fi.IsDir() && fi.Mode()&os.ModeSymlink == 0 {
				dirs = append(dirs, entry.Name())
			}
		}
		sort.Strings(dirs)
		if len(dirs) > maxSavedRuns {
			for _, old := range dirs[:len(dirs)-maxSavedRuns] {
				_ = os.RemoveAll(filepath.Join(runsDir, old))
			}
		}
	}
	return runDir, nil
}
