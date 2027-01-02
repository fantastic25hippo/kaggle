package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"syscall"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/httpbody"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
	"github.com/fantastic25hippo/kaggle/internal/supervisor"
)

const maxSavedRuns = 20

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
	return checkV1ModelsReadyContext(context.Background(), listen, expectedModelID)
}

func checkV1ModelsReadyContext(ctx context.Context, listen, expectedModelID string) bool {
	if listen == "" {
		return false
	}
	client := &http.Client{Timeout: 5 * time.Second}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, "http://"+listen+"/v1/models", nil)
	if err != nil {
		return false
	}
	if tok := os.Getenv("KGRUN_BEARER_TOKEN"); tok != "" {
		req.Header.Set("Authorization", "Bearer "+tok)
	}
	resp, err := client.Do(req)
	if err != nil {
		return false
	}
	defer httpbody.DrainAndClose(resp.Body)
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
	clean := filepath.Clean(path)
	if clean == "" || clean == "." {
		return fmt.Errorf("invalid directory path: %q", path)
	}
	cur := ""
	if filepath.IsAbs(clean) {
		cur = string(filepath.Separator)
	}
	for _, part := range strings.Split(strings.TrimPrefix(clean, string(filepath.Separator)), string(filepath.Separator)) {
		if part == "" || part == "." {
			continue
		}
		cur = filepath.Join(cur, part)
		if fi, err := os.Lstat(cur); err == nil {
			if fi.Mode()&os.ModeSymlink != 0 || !fi.IsDir() {
				return fmt.Errorf("refusing symlink or non-directory: %s", cur)
			}
		} else if os.IsNotExist(err) {
			if err := os.Mkdir(cur, 0o700); err != nil {
				return err
			}
		} else {
			return err
		}
	}
	f, err := os.OpenFile(clean, os.O_RDONLY|syscall.O_DIRECTORY|syscall.O_NOFOLLOW, 0)
	if err != nil {
		return err
	}
	defer f.Close()
	return f.Chmod(0o700)
}

func saveRunArtifacts(runsDir, runID string, sec *secreturl.SecretURL, resp upResponse, engineLog string) (string, error) {
	if runsDir == "" || runID == "" || runID == "." {
		return "", fmt.Errorf("runsDir and valid runID are required")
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
		return secreturl.ScrubJWEPath(s)
	}

	rawJSON, err := json.MarshalIndent(resp, "", "  ")
	if err != nil {
		return "", err
	}
	scrubbedJSON := scrub(string(rawJSON) + "\n")
	if err := writeFileNoFollow(filepath.Join(runDir, "up.json"), []byte(scrubbedJSON), 0o600); err != nil {
		return "", err
	}

	scrubbedLog := supervisor.BoundHeadTail(scrub(engineLog), supervisor.MaxEngineStderrBytes)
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
