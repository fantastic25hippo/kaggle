package supervisor

import (
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"path"
	"strings"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/config"
	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/plan"
	"github.com/fantastic25hippo/kaggle/internal/shellquote"
)

const (
	DefaultRemoteDir        = "/tmp/kgrun"
	DefaultHealthTimeoutSec = 120
	DefaultEnginePort       = 8080
	MaxEngineStderrBytes    = 65536
	truncationMarker        = "\n... [truncated] ...\n"
	reusedMarker            = "__KGRUN_REUSED__"
)

// StageConfig controls remote staging location, timeouts, and reuse policy.
type StageConfig struct {
	RemoteDir        string
	HealthTimeoutSec int
	EnginePort       int
	Force            bool
	// VMBinPath is the local kgrun-vm binary to stage before starting. Empty
	// auto-locates ($KGRUN_VM_BIN or sibling of os.Executable()).
	VMBinPath string
	// OnPhase, if non-nil, is called on stage_vm_bin, stage_files, and
	// supervisor_start transitions without changing the ExecShell protocol.
	OnPhase     func(phase string)
	vmBinRemote string
}

func (c StageConfig) reportPhase(phase string) {
	if c.OnPhase != nil {
		c.OnPhase(phase)
	}
}

func (c StageConfig) withDefaults() StageConfig {
	c.RemoteDir = cmp.Or(c.RemoteDir, DefaultRemoteDir)
	c.HealthTimeoutSec = cmp.Or(max(c.HealthTimeoutSec, 0), DefaultHealthTimeoutSec)
	c.EnginePort = cmp.Or(max(c.EnginePort, 0), DefaultEnginePort)
	return c
}

// TimingsMS mirrors timings_ms inside remote boot.json.
type TimingsMS struct {
	Probe         int64 `json:"probe"`
	Stage         int64 `json:"stage"`
	Prewarm       int64 `json:"prewarm,omitempty"`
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
	CmdlineMatch      string    `json:"cmdline_match,omitempty"`
	DmonPID           int       `json:"dmon_pid,omitempty"`
	DmonStarttime     string    `json:"dmon_starttime,omitempty"`
	DmonCmdlineMatch  string    `json:"dmon_cmdline_match,omitempty"`
	VRAMPreMiB        []int     `json:"vram_pre_mib"`
	VRAMPostMiB       []int     `json:"vram_post_mib"`
	TimingsMS         TimingsMS `json:"timings_ms"`
	StageFilesMS      int64     `json:"stage_files_ms,omitempty"`
	SupervisorStartMS int64     `json:"supervisor_start_ms,omitempty"`
	Error             string    `json:"error,omitempty"`
	StderrTail        string    `json:"stderr_tail,omitempty"`
	Reused            bool      `json:"-"`
}

type supervisorMeta struct {
	HealthPath          string `json:"health_path"`
	HealthTimeoutSec    int    `json:"health_timeout_sec"`
	EnginePort          int    `json:"engine_port"`
	EngineBinName       string `json:"engine_bin_name"`
	EngineInputBin      string `json:"engine_input_bin"`
	EngineInputArchive  string `json:"engine_input_archive"`
	EngineHFURL         string `json:"engine_hf_url"`
	EngineArchiveSHA256 string `json:"engine_archive_sha256"`
	EngineBinarySHA256  string `json:"engine_binary_sha256"`
	ModelFileName       string `json:"model_file_name"`
	ModelInputPath      string `json:"model_input_path"`
	ModelHFURL          string `json:"model_hf_url"`
	ModelVerifyMode     string `json:"model_verify_mode"`
	ModelSHA256         string `json:"model_sha256"`
	ModelSizeBytes      int64  `json:"model_size_bytes"`
	ModelMagicHex       string `json:"model_magic_hex"`
}

type stagedPlan struct {
	*plan.RunPlan
	Supervisor supervisorMeta `json:"supervisor"`
}

func buildStagedPlanJSON(p *plan.RunPlan, eng config.Engine, model config.Model, cfg StageConfig) ([]byte, error) {
	binName := path.Base(eng.Artifacts.KaggleBinaryPath)
	if binName == "" || binName == "." {
		binName = eng.Kind
	}
	mf, ms, mz, mm := "", "", int64(0), ""
	if len(model.Artifact.Files) > 0 {
		f := model.Artifact.Files[0]
		mf, ms, mz, mm = path.Base(f.Path), f.SHA256, f.SizeBytes, f.MagicHex
	}
	sp := stagedPlan{
		RunPlan: p,
		Supervisor: supervisorMeta{
			HealthPath:          cmp.Or(eng.Runtime.HealthPath, "/health"),
			HealthTimeoutSec:    cfg.HealthTimeoutSec,
			EnginePort:          cfg.EnginePort,
			EngineBinName:       binName,
			EngineInputBin:      eng.Artifacts.KaggleBinaryPath,
			EngineInputArchive:  eng.Artifacts.KaggleInputPath,
			EngineHFURL:         eng.Artifacts.HFURL,
			EngineArchiveSHA256: eng.Artifacts.ArchiveSHA256,
			EngineBinarySHA256:  eng.Artifacts.BinarySHA256,
			ModelFileName:       mf,
			ModelInputPath:      model.Artifact.KaggleInputPath,
			ModelHFURL:          model.Artifact.URL,
			ModelVerifyMode:     cmp.Or(model.Artifact.VerifyMode, "sha256"),
			ModelSHA256:         ms,
			ModelSizeBytes:      mz,
			ModelMagicHex:       mm,
		},
	}
	raw, err := json.MarshalIndent(sp, "", "  ")
	if err != nil {
		return nil, err
	}
	return append(raw, '\n'), nil
}

// StageAndStart stages kgrun-vm (via Jupyter REST PUT /api/contents) and
// plan.json, then invokes `kgrun-vm supervise start` on the VM.
func StageAndStart(ctx context.Context, client *jws.Client, kernelID string, p *plan.RunPlan, bundle *config.Bundle, cfg StageConfig) (*BootState, error) {
	if client == nil || p == nil || bundle == nil {
		return nil, errors.New("nil jws client, run plan, or config bundle")
	}
	cfg = cfg.withDefaults()
	if err := jws.ValidateRemoteDir(cfg.RemoteDir); err != nil {
		return nil, err
	}
	eng, ok := bundle.Engines[p.EngineID]
	if !ok {
		return nil, fmt.Errorf("unknown engine %q in bundle", p.EngineID)
	}
	model, ok := bundle.Models[p.ModelID]
	if !ok {
		return nil, fmt.Errorf("unknown model %q in bundle", p.ModelID)
	}
	vmLocal := cfg.VMBinPath
	if vmLocal == "" {
		if located, lokErr := LocateVMBin(); lokErr == nil {
			vmLocal = located
		}
	}
	if vmLocal != "" {
		cfg.reportPhase("stage_vm_bin")
		staged, serr := StageVMBin(ctx, client, kernelID, vmLocal, VMBinStageOptions{RemoteDir: cfg.RemoteDir})
		if serr != nil {
			return nil, fmt.Errorf("stage kgrun-vm: %w", serr)
		}
		cfg.vmBinRemote = staged
	}
	planJSON, err := buildStagedPlanJSON(p, eng, model, cfg)
	if err != nil {
		return nil, fmt.Errorf("marshal plan.json: %w", err)
	}
	planB64 := base64.StdEncoding.EncodeToString(planJSON)
	planSum := sha256.Sum256(planJSON)
	planSHA := hex.EncodeToString(planSum[:])
	planRemote := path.Join(cfg.RemoteDir, "plan.json")

	var sb strings.Builder
	fmt.Fprintf(&sb, "mkdir -p %s\n", shellquote.Quote(path.Join(cfg.RemoteDir, "state")))
	fmt.Fprintf(&sb, "printf '%%s' %s | base64 -d > %s && chmod 0600 %s && [ \"$(sha256sum %s | cut -d' ' -f1)\" = %s ] || exit 1\n",
		shellquote.Quote(planB64), shellquote.Quote(planRemote), shellquote.Quote(planRemote), shellquote.Quote(planRemote), shellquote.Quote(planSHA))

	forceFlag := ""
	if cfg.Force {
		forceFlag = " --force"
	}
	if cfg.vmBinRemote != "" {
		fmt.Fprintf(&sb, "KGRUN_REMOTE_DIR=%s %s supervise start --remote-dir %s --plan %s%s\n",
			shellquote.Quote(cfg.RemoteDir), shellquote.Quote(cfg.vmBinRemote), shellquote.Quote(cfg.RemoteDir), shellquote.Quote(planRemote), forceFlag)
	} else {
		binDirQ := shellquote.Quote(path.Join(cfg.RemoteDir, "bin"))
		fmt.Fprintf(&sb, "vmbin=$(ls %s/%s-* 2>/dev/null | head -n1); [ -x \"$vmbin\" ] || { echo 'missing staged kgrun-vm binary' >&2; exit 127; }; KGRUN_REMOTE_DIR=%s \"$vmbin\" supervise start --remote-dir %s --plan %s%s\n",
			binDirQ, VMBinName, shellquote.Quote(cfg.RemoteDir), shellquote.Quote(cfg.RemoteDir), shellquote.Quote(planRemote), forceFlag)
	}

	cfg.reportPhase("stage_files")
	cfg.reportPhase("supervisor_start")
	tStart := time.Now()
	startTimeout := time.Duration(cfg.HealthTimeoutSec+60) * time.Second
	res, err := client.ExecShell(ctx, kernelID, sb.String(), startTimeout)
	if err != nil {
		return nil, fmt.Errorf("exec supervisor start: %w", err)
	}
	return parseBootResponse(res, 0, time.Since(tStart).Milliseconds())
}

func parseBootResponse(res *jws.ExecResult, stageMS, startMS int64) (*BootState, error) {
	out := strings.TrimSpace(res.Stdout)
	after, reused := strings.CutPrefix(out, reusedMarker)
	if reused {
		out = strings.TrimSpace(after)
	}
	var bs BootState
	if err := json.Unmarshal([]byte(out), &bs); err != nil {
		return nil, fmt.Errorf("invalid supervisor boot.json (exit=%d): %w (stderr=%s)", res.ExitCode, err, strings.TrimSpace(res.Stderr))
	}
	bs.Reused, bs.StageFilesMS, bs.SupervisorStartMS = reused, stageMS, startMS
	if res.ExitCode != 0 || bs.State == "FAILED" {
		return &bs, fmt.Errorf("supervisor start failed: %s", cmp.Or(bs.Error, fmt.Sprintf("supervisor exited %d", res.ExitCode)))
	}
	return &bs, nil
}

// BoundHeadTail keeps head and tail of raw within maxBytes separated by a truncation marker.
func BoundHeadTail(raw string, maxBytes int) string {
	maxBytes = cmp.Or(max(maxBytes, 0), MaxEngineStderrBytes)
	if len(raw) <= maxBytes {
		return raw
	}
	if maxBytes < len(truncationMarker) {
		return raw[:maxBytes]
	}
	rem := maxBytes - len(truncationMarker)
	return raw[:rem/2] + truncationMarker + raw[len(raw)-(rem-rem/2):]
}

// FetchEngineStderrSnippet fetches a bounded head+tail snippet of remote engine.stderr.log.
func FetchEngineStderrSnippet(ctx context.Context, client *jws.Client, kernelID, remoteDir string, maxBytes int) (string, error) {
	if client == nil {
		return "", errors.New("nil jws client")
	}
	remoteDir = cmp.Or(remoteDir, DefaultRemoteDir)
	if err := jws.ValidateRemoteDir(remoteDir); err != nil {
		return "", err
	}
	maxBytes = cmp.Or(max(maxBytes, 0), MaxEngineStderrBytes)
	half := max(1, (maxBytes-32)/2)
	script := fmt.Sprintf(
		"f=%s; if [[ -f \"$f\" && ! -L \"$f\" ]]; then sz=$(stat -c %%s \"$f\" 2>/dev/null || wc -c < \"$f\" 2>/dev/null || echo 0); sz=${sz//[[:space:]]/}; [[ \"$sz\" =~ ^[0-9]+$ ]] || sz=0; if (( sz <= %d )); then cat \"$f\"; else head -c %d \"$f\"; printf '\\n... [truncated] ...\\n'; tail -c %d \"$f\"; fi; fi",
		shellquote.Quote(path.Join(remoteDir, "state", "engine.stderr.log")), maxBytes, half, half,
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
