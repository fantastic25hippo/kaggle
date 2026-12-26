package supervisor

import (
	"bytes"
	"context"
	"crypto/sha256"
	_ "embed"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"path"
	"sort"
	"strings"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/config"
	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/plan"
)

const (
	DefaultRemoteDir        = "/tmp/kgrun"
	DefaultChunkBytes       = 32768
	DefaultHealthTimeoutSec = 120
	DefaultEnginePort       = 8080
	MaxEngineStderrBytes    = 65536
)

const truncationMarker = "\n... [truncated] ...\n"

//go:embed supervisor.sh
var Script string

// ScriptSHA256 returns the lowercase hex SHA-256 of the embedded supervisor script.
func ScriptSHA256() string {
	sum := sha256.Sum256([]byte(Script))
	return hex.EncodeToString(sum[:])
}

// StageConfig controls remote staging location and chunk size.
type StageConfig struct {
	RemoteDir        string
	ChunkBytes       int
	HealthTimeoutSec int
	EnginePort       int
}

func (c StageConfig) withDefaults() StageConfig {
	if c.RemoteDir == "" {
		c.RemoteDir = DefaultRemoteDir
	}
	if c.ChunkBytes <= 0 {
		c.ChunkBytes = DefaultChunkBytes
	}
	if c.HealthTimeoutSec <= 0 {
		c.HealthTimeoutSec = DefaultHealthTimeoutSec
	}
	if c.EnginePort <= 0 {
		c.EnginePort = DefaultEnginePort
	}
	return c
}

// TimingsMS mirrors timings_ms inside remote boot.json.
type TimingsMS struct {
	Probe         int64 `json:"probe"`
	Stage         int64 `json:"stage"`
	LaunchToReady int64 `json:"launch_to_ready"`
	Total         int64 `json:"total"`
}

// BootState mirrors the remote supervisor boot.json state file.
type BootState struct {
	State             string    `json:"state"`
	PlanSHA256        string    `json:"plan_sha256"`
	HardwareID        string    `json:"hardware_id"`
	EngineID          string    `json:"engine_id"`
	EngineVersion     string    `json:"engine_version"`
	ModelID           string    `json:"model_id"`
	EngineSource      string    `json:"engine_source"`
	ModelSource       string    `json:"model_source"`
	VerifyMode        string    `json:"verify_mode"`
	ModelSizeBytes    int64     `json:"model_size_bytes,omitempty"`
	StderrSink        string    `json:"stderr_sink"`
	BootID            string    `json:"boot_id"`
	PID               int       `json:"pid"`
	PGID              int       `json:"pgid"`
	PIDStarttime      string    `json:"pid_starttime"`
	DmonPID           int       `json:"dmon_pid,omitempty"`
	DmonStarttime     string    `json:"dmon_starttime,omitempty"`
	VRAMPreMiB        []int     `json:"vram_pre_mib"`
	VRAMPostMiB       []int     `json:"vram_post_mib"`
	TimingsMS         TimingsMS `json:"timings_ms"`
	StageFilesMS      int64     `json:"stage_files_ms,omitempty"`
	SupervisorStartMS int64     `json:"supervisor_start_ms,omitempty"`
	Error             string    `json:"error,omitempty"`
	StderrTail        string    `json:"stderr_tail,omitempty"`
}

// StageAndStart stages supervisor.sh, plan.env, argv, and plan.json in base64 chunks,
// verifies remote sha256sum on every file, invokes supervisor.sh start, and parses BootState.
func StageAndStart(ctx context.Context, client *jws.Client, kernelID string, p *plan.RunPlan, bundle *config.Bundle, cfg StageConfig) (*BootState, error) {
	if client == nil {
		return nil, errors.New("nil jws client")
	}
	if p == nil {
		return nil, errors.New("nil run plan")
	}
	if bundle == nil {
		return nil, errors.New("nil config bundle")
	}
	cfg = cfg.withDefaults()

	eng, ok := bundle.Engines[p.EngineID]
	if !ok {
		return nil, fmt.Errorf("unknown engine %q in bundle", p.EngineID)
	}
	model, ok := bundle.Models[p.ModelID]
	if !ok {
		return nil, fmt.Errorf("unknown model %q in bundle", p.ModelID)
	}

	planJSON, err := json.MarshalIndent(p, "", "  ")
	if err != nil {
		return nil, fmt.Errorf("marshal plan.json: %w", err)
	}
	planEnv := buildPlanEnv(p, eng, model, cfg)
	argvText := buildArgvFile(p, eng, model)

	files := []struct {
		name string
		data []byte
		mode string
	}{
		{name: "supervisor.sh", data: []byte(Script), mode: "0755"},
		{name: "plan.env", data: []byte(planEnv), mode: "0600"},
		{name: "argv", data: []byte(argvText), mode: "0600"},
		{name: "plan.json", data: append(planJSON, '\n'), mode: "0600"},
	}

	tStage := time.Now()
	if _, err := client.ExecShell(ctx, kernelID, fmt.Sprintf("mkdir -p %s/state", shellQuote(cfg.RemoteDir)), 30*time.Second); err != nil {
		return nil, fmt.Errorf("mkdir remote dir: %w", err)
	}

	for _, f := range files {
		remotePath := path.Join(cfg.RemoteDir, f.name)
		if err := stageFile(ctx, client, kernelID, remotePath, f.data, f.mode, cfg.ChunkBytes); err != nil {
			return nil, fmt.Errorf("stage %s: %w", f.name, err)
		}
	}
	stageFilesMS := time.Since(tStage).Milliseconds()

	startCmd := fmt.Sprintf("KGRUN_REMOTE_DIR=%s bash %s start",
		shellQuote(cfg.RemoteDir),
		shellQuote(path.Join(cfg.RemoteDir, "supervisor.sh")),
	)
	tStart := time.Now()
	res, err := client.ExecShell(ctx, kernelID, startCmd, time.Duration(cfg.HealthTimeoutSec+60)*time.Second)
	supervisorStartMS := time.Since(tStart).Milliseconds()
	if err != nil {
		return nil, fmt.Errorf("exec supervisor start: %w", err)
	}

	var bs BootState
	out := strings.TrimSpace(res.Stdout)
	if unmarshalErr := json.Unmarshal([]byte(out), &bs); unmarshalErr != nil {
		return nil, fmt.Errorf("invalid supervisor boot.json (exit=%d): %w (stderr=%s)", res.ExitCode, unmarshalErr, strings.TrimSpace(res.Stderr))
	}
	bs.StageFilesMS = stageFilesMS
	bs.SupervisorStartMS = supervisorStartMS
	if res.ExitCode != 0 || bs.State == "FAILED" {
		msg := bs.Error
		if msg == "" {
			msg = fmt.Sprintf("supervisor exited %d", res.ExitCode)
		}
		return &bs, fmt.Errorf("supervisor start failed: %s", msg)
	}
	return &bs, nil
}

// BoundHeadTail keeps head and tail of raw within maxBytes separated by a truncation marker.
func BoundHeadTail(raw string, maxBytes int) string {
	if maxBytes <= 0 {
		maxBytes = MaxEngineStderrBytes
	}
	if len(raw) <= maxBytes {
		return raw
	}
	if maxBytes < len(truncationMarker) {
		return raw[:maxBytes]
	}
	rem := maxBytes - len(truncationMarker)
	head := rem / 2
	tail := rem - head
	return raw[:head] + truncationMarker + raw[len(raw)-tail:]
}

// FetchEngineStderrSnippet fetches a bounded head+tail snippet of remote engine.stderr.log.
func FetchEngineStderrSnippet(ctx context.Context, client *jws.Client, kernelID, remoteDir string, maxBytes int) (string, error) {
	if client == nil {
		return "", errors.New("nil jws client")
	}
	if remoteDir == "" {
		remoteDir = DefaultRemoteDir
	}
	if maxBytes <= 0 {
		maxBytes = MaxEngineStderrBytes
	}
	half := (maxBytes - 32) / 2
	if half < 1 {
		half = 1
	}
	logPath := path.Join(remoteDir, "state", "engine.stderr.log")
	script := fmt.Sprintf(
		"f=%s; if [[ -f \"$f\" && ! -L \"$f\" ]]; then sz=$(stat -c %%s \"$f\" 2>/dev/null || wc -c < \"$f\" 2>/dev/null || echo 0); sz=${sz//[[:space:]]/}; [[ \"$sz\" =~ ^[0-9]+$ ]] || sz=0; if (( sz <= %d )); then cat \"$f\"; else head -c %d \"$f\"; printf '\\n... [truncated] ...\\n'; tail -c %d \"$f\"; fi; fi",
		shellQuote(logPath), maxBytes, half, half,
	)
	res, err := client.ExecShell(ctx, kernelID, script, 15*time.Second)
	if err != nil {
		return "", err
	}
	if res.ExitCode != 0 {
		return "", fmt.Errorf("fetch engine stderr exited %d: %s", res.ExitCode, strings.TrimSpace(res.Stderr))
	}
	return BoundHeadTail(res.Stdout, maxBytes), nil
}

func stageFile(ctx context.Context, client *jws.Client, kernelID, remotePath string, data []byte, mode string, chunkBytes int) error {
	b64Path := remotePath + ".b64"
	if _, err := client.ExecShell(ctx, kernelID, fmt.Sprintf(": > %s", shellQuote(b64Path)), 30*time.Second); err != nil {
		return err
	}

	encoded := base64.StdEncoding.EncodeToString(data)
	for off := 0; off < len(encoded); off += chunkBytes {
		end := off + chunkBytes
		if end > len(encoded) {
			end = len(encoded)
		}
		cmd := fmt.Sprintf("printf '%%s' %s >> %s", shellQuote(encoded[off:end]), shellQuote(b64Path))
		res, err := client.ExecShell(ctx, kernelID, cmd, 30*time.Second)
		if err != nil {
			return err
		}
		if res.ExitCode != 0 {
			return fmt.Errorf("chunk write failed (exit=%d): %s", res.ExitCode, strings.TrimSpace(res.Stderr))
		}
	}

	sum := sha256.Sum256(data)
	wantSHA := hex.EncodeToString(sum[:])
	finalize := fmt.Sprintf("base64 -d %s > %s && rm -f %s && chmod %s %s && sha256sum %s | cut -d' ' -f1",
		shellQuote(b64Path), shellQuote(remotePath), shellQuote(b64Path), mode, shellQuote(remotePath), shellQuote(remotePath))
	res, err := client.ExecShell(ctx, kernelID, finalize, 30*time.Second)
	if err != nil {
		return err
	}
	if res.ExitCode != 0 {
		return fmt.Errorf("finalize failed (exit=%d): %s", res.ExitCode, strings.TrimSpace(res.Stderr))
	}
	gotSHA := strings.ToLower(strings.TrimSpace(res.Stdout))
	if gotSHA != wantSHA {
		return fmt.Errorf("sha256 mismatch for %s: got %s want %s", remotePath, gotSHA, wantSHA)
	}
	return nil
}

func buildPlanEnv(p *plan.RunPlan, eng config.Engine, model config.Model, cfg StageConfig) string {
	var buf bytes.Buffer
	writeKV := func(k, v string) {
		fmt.Fprintf(&buf, "%s=%s\n", k, shellQuote(v))
	}
	writeKV("PLAN_SHA256", p.PlanSHA256)
	writeKV("HARDWARE_ID", p.HardwareID)
	writeKV("ENGINE_ID", p.EngineID)
	writeKV("ENGINE_VERSION", p.EngineVersion)
	writeKV("MODEL_ID", p.ModelID)
	writeKV("HEALTH_PATH", eng.Runtime.HealthPath)
	writeKV("HEALTH_TIMEOUT_S", fmt.Sprintf("%d", cfg.HealthTimeoutSec))
	writeKV("ENGINE_PORT", fmt.Sprintf("%d", cfg.EnginePort))

	binName := path.Base(eng.Artifacts.KaggleBinaryPath)
	if binName == "" || binName == "." {
		binName = eng.Kind
	}
	writeKV("ENGINE_BIN_NAME", binName)
	writeKV("ENGINE_INPUT_BIN", eng.Artifacts.KaggleBinaryPath)
	writeKV("ENGINE_INPUT_ARCHIVE", eng.Artifacts.KaggleInputPath)
	writeKV("ENGINE_HF_URL", eng.Artifacts.HFURL)
	writeKV("ENGINE_ARCHIVE_SHA256", eng.Artifacts.ArchiveSHA256)
	writeKV("ENGINE_BINARY_SHA256", eng.Artifacts.BinarySHA256)

	modelFileName := ""
	modelSHA := ""
	modelSize := int64(0)
	modelMagic := ""
	if len(model.Artifact.Files) > 0 {
		f := model.Artifact.Files[0]
		modelFileName = path.Base(f.Path)
		modelSHA = f.SHA256
		modelSize = f.SizeBytes
		modelMagic = f.MagicHex
	}
	writeKV("MODEL_FILE_NAME", modelFileName)
	writeKV("MODEL_INPUT_PATH", model.Artifact.KaggleInputPath)
	writeKV("MODEL_HF_URL", model.Artifact.URL)
	writeKV("MODEL_VERIFY_MODE", model.Artifact.VerifyMode)
	writeKV("MODEL_SHA256", modelSHA)
	writeKV("MODEL_SIZE_BYTES", fmt.Sprintf("%d", modelSize))
	writeKV("MODEL_MAGIC_HEX", modelMagic)

	envKeys := make([]string, 0, len(p.Env))
	for k := range p.Env {
		envKeys = append(envKeys, k)
	}
	sort.Strings(envKeys)
	for _, k := range envKeys {
		fmt.Fprintf(&buf, "export %s=%s\n", k, shellQuote(p.Env[k]))
	}
	return buf.String()
}

func buildArgvFile(p *plan.RunPlan, eng config.Engine, model config.Model) string {
	placeholderTarget := ""
	if model.Artifact.KaggleInputPath != "" {
		placeholderTarget = model.Artifact.KaggleInputPath
	}
	var lines []string
	for _, a := range p.Argv {
		if placeholderTarget != "" && a == placeholderTarget {
			lines = append(lines, "__MODEL_PATH__")
			continue
		}
		lines = append(lines, a)
	}
	_ = eng
	return strings.Join(lines, "\n") + "\n"
}

func shellQuote(s string) string {
	return "'" + strings.ReplaceAll(s, "'", `'\''`) + "'"
}
