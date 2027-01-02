package supervisor

import (
	"bytes"
	"cmp"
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
	"github.com/fantastic25hippo/kaggle/internal/shellquote"
)

const (
	DefaultRemoteDir        = "/tmp/kgrun"
	DefaultChunkBytes       = 32768
	DefaultHealthTimeoutSec = 120
	DefaultEnginePort       = 8080
	MaxEngineStderrBytes    = 65536
	truncationMarker        = "\n... [truncated] ...\n"
	reusedMarker            = "__KGRUN_REUSED__"
	v1ModelsMarker          = "__KGRUN_V1_MODELS__"
)

//go:embed supervisor.sh
var Script string

// ScriptSHA256 returns the lowercase hex SHA-256 of the embedded supervisor script.
func ScriptSHA256() string {
	sum := sha256.Sum256([]byte(Script))
	return hex.EncodeToString(sum[:])
}

// StageConfig controls remote staging location, chunk threshold, and reuse policy.
type StageConfig struct {
	RemoteDir        string
	ChunkBytes       int
	HealthTimeoutSec int
	EnginePort       int
	Force            bool
	// VMBinPath is the local kgrun-vm binary to stage before starting. Empty
	// means auto-locate ($KGRUN_VM_BIN or sibling of os.Executable()); when
	// no binary is available staging is skipped and supervisor.sh
	// falls back to curl health checks (no prewarm without kgrun-vm).
	VMBinPath string
	// VMBinChunkBytes overrides ChunkBytes for the kgrun-vm upload only
	// (live-gate benchmarking of chunk sizes / transports).
	VMBinChunkBytes int
	// OnPhase, if non-nil, is called on stage_vm_bin, stage_files, and
	// supervisor_start transitions without changing the ExecShell protocol.
	OnPhase     func(phase string)
	vmBinRemote string
	vmBinSHA    string
}

func (c StageConfig) reportPhase(phase string) {
	if c.OnPhase != nil {
		c.OnPhase(phase)
	}
}

func (c StageConfig) withDefaults() StageConfig {
	c.RemoteDir = cmp.Or(c.RemoteDir, DefaultRemoteDir)
	c.ChunkBytes = cmp.Or(max(c.ChunkBytes, 0), DefaultChunkBytes)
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
	DmonPID           int       `json:"dmon_pid,omitempty"`
	DmonStarttime     string    `json:"dmon_starttime,omitempty"`
	VRAMPreMiB        []int     `json:"vram_pre_mib"`
	VRAMPostMiB       []int     `json:"vram_post_mib"`
	TimingsMS         TimingsMS `json:"timings_ms"`
	StageFilesMS      int64     `json:"stage_files_ms,omitempty"`
	SupervisorStartMS int64     `json:"supervisor_start_ms,omitempty"`
	Error             string    `json:"error,omitempty"`
	StderrTail        string    `json:"stderr_tail,omitempty"`
	Reused            bool      `json:"-"`
	V1ModelsJSON      string    `json:"-"`
}

type stagedFile struct{ name, mode, b64, sha string }

// StageAndStart stages supervisor.sh, plan.env, argv, and plan.json in a single
// idempotent JWS ExecShell call (falling back to chunked writes when totalB64 > ChunkBytes).
// When a local kgrun-vm binary is available, its cache check is folded into the
// reuse preamble (zero extra ExecShell dials on cache hit / noop) and REST
// finalization is folded into the StageAndStart script on cache miss.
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
	// Resolve local kgrun-vm (when available/configured) so plan.env exports
	// KGRUN_VM_BIN and the preamble checks its executable + SHA-256 in-band
	// without opening a separate pre-check ExecShell dial.
	vmLocal := cfg.VMBinPath
	if vmLocal == "" {
		if located, lokErr := LocateVMBin(); lokErr == nil {
			vmLocal = located
		}
	}
	if vmLocal != "" {
		if _, err := checkExecutable(vmLocal); err != nil {
			return nil, fmt.Errorf("stage kgrun-vm: %w", err)
		}
		vmSHA, err := sha256FileHex(vmLocal)
		if err != nil {
			return nil, fmt.Errorf("stage kgrun-vm: hash %s: %w", vmLocal, err)
		}
		cfg.vmBinRemote = RemoteVMBinPath(cfg.RemoteDir, vmSHA)
		cfg.vmBinSHA = vmSHA
	}
	planJSON, err := json.MarshalIndent(p, "", "  ")
	if err != nil {
		return nil, fmt.Errorf("marshal plan.json: %w", err)
	}
	files, totalB64 := []stagedFile(nil), 0
	for _, r := range []struct {
		name, mode string
		data       []byte
	}{
		{"supervisor.sh", "0755", []byte(Script)}, {"plan.env", "0600", []byte(buildPlanEnv(p, eng, model, cfg))},
		{"argv", "0600", []byte(buildArgvFile(p, model))}, {"plan.json", "0600", append(planJSON, '\n')},
	} {
		b64, sum := base64.StdEncoding.EncodeToString(r.data), sha256.Sum256(r.data)
		files = append(files, stagedFile{r.name, r.mode, b64, hex.EncodeToString(sum[:])})
		totalB64 += len(b64)
	}
	v1Capture := v1ModelsCaptureSnippet(cfg.EnginePort)
	startCmd := fmt.Sprintf("KGRUN_REMOTE_DIR=%s bash %s start && %s", shellquote.Quote(cfg.RemoteDir), shellquote.Quote(path.Join(cfg.RemoteDir, "supervisor.sh")), v1Capture)
	startTimeout := time.Duration(cfg.HealthTimeoutSec+60) * time.Second
	preamble := preambleScript(cfg, p, eng)

	uploadVMBin := func(forceChunked bool) (string, error) {
		cfg.reportPhase("stage_vm_bin")
		vmOpts := VMBinStageOptions{
			RemoteDir:  cfg.RemoteDir,
			ChunkBytes: cmp.Or(cfg.VMBinChunkBytes, cfg.ChunkBytes),
		}.withDefaults()
		if !forceChunked {
			if putter, ok := any(client).(contentsPutter); ok {
				if err := putVMBinREST(ctx, putter, vmLocal, cfg.vmBinRemote); err == nil {
					return vmBinRESTFinalizeSnippet(cfg.vmBinRemote, cfg.vmBinSHA), nil
				}
			}
		}
		if _, err := execShellOK(ctx, client, kernelID, "mkdir -p "+shellquote.Quote(path.Dir(cfg.vmBinRemote)), vmOpts.Timeout, "mkdir vm bin dir"); err != nil {
			return "", fmt.Errorf("stage kgrun-vm: %w", err)
		}
		if err := uploadVMBinChunked(ctx, client, kernelID, vmLocal, cfg.vmBinRemote, vmOpts); err != nil {
			return "", err
		}
		if err := verifyStagedVMBin(ctx, client, kernelID, cfg.vmBinRemote, cfg.vmBinSHA, vmOpts.Timeout); err != nil {
			return "", err
		}
		return "", nil
	}

	if totalB64 <= cfg.ChunkBytes {
		var body strings.Builder
		for _, f := range files {
			rp := path.Join(cfg.RemoteDir, f.name)
			fmt.Fprintf(&body, "printf '%%s' %s | base64 -d > %s && chmod %s %s && [ \"$(sha256sum %s | cut -d' ' -f1)\" = %s ] || exit 1\n",
				shellquote.Quote(f.b64), shellquote.Quote(rp), f.mode, shellquote.Quote(rp), shellquote.Quote(rp), shellquote.Quote(f.sha))
		}
		body.WriteString(startCmd + "\n")
		vmFinalize := ""
		for attempt := 0; attempt < 3; attempt++ {
			cfg.reportPhase("stage_files")
			cfg.reportPhase("supervisor_start")
			tStart := time.Now()
			res, err := client.ExecShell(ctx, kernelID, vmFinalize+preamble+body.String(), startTimeout)
			if err != nil {
				return nil, fmt.Errorf("exec supervisor start: %w", err)
			}
			out := strings.TrimSpace(res.Stdout)
			if vmLocal != "" && out == vmMissingMarker && attempt == 0 {
				vmFinalize, err = uploadVMBin(false)
				if err != nil {
					return nil, err
				}
				continue
			}
			if vmLocal != "" && out == vmRESTFailMarker && vmFinalize != "" {
				vmFinalize, err = uploadVMBin(true)
				if err != nil {
					return nil, err
				}
				continue
			}
			return parseBootResponse(res, 0, time.Since(tStart).Milliseconds())
		}
		return nil, errors.New("stage kgrun-vm: exceeded upload retries")
	}

	vmFinalize := ""
	tStage := time.Now()
	for attempt := 0; attempt < 3; attempt++ {
		cfg.reportPhase("stage_files")
		preRes, err := client.ExecShell(ctx, kernelID, vmFinalize+preamble, 30*time.Second)
		if err != nil {
			return nil, fmt.Errorf("mkdir remote dir: %w", err)
		}
		if preRes.ExitCode != 0 {
			return nil, fmt.Errorf("mkdir remote dir exited %d: %s", preRes.ExitCode, strings.TrimSpace(preRes.Stderr))
		}
		trimmed := strings.TrimSpace(preRes.Stdout)
		if vmLocal != "" && trimmed == vmMissingMarker && attempt == 0 {
			vmFinalize, err = uploadVMBin(false)
			if err != nil {
				return nil, err
			}
			continue
		}
		if vmLocal != "" && trimmed == vmRESTFailMarker && vmFinalize != "" {
			vmFinalize, err = uploadVMBin(true)
			if err != nil {
				return nil, err
			}
			continue
		}
		if strings.HasPrefix(trimmed, reusedMarker) {
			return parseBootResponse(preRes, time.Since(tStage).Milliseconds(), 0)
		}
		break
	}
	for _, f := range files {
		if err := stageFile(ctx, client, kernelID, path.Join(cfg.RemoteDir, f.name), f, cfg.ChunkBytes); err != nil {
			return nil, fmt.Errorf("stage %s: %w", f.name, err)
		}
	}
	cfg.reportPhase("supervisor_start")
	stageMS, tStart := time.Since(tStage).Milliseconds(), time.Now()
	res, err := client.ExecShell(ctx, kernelID, startCmd, startTimeout)
	if err != nil {
		return nil, fmt.Errorf("exec supervisor start: %w", err)
	}
	return parseBootResponse(res, stageMS, time.Since(tStart).Milliseconds())
}

func v1ModelsCaptureSnippet(enginePort int) string {
	v1ModelsURL := fmt.Sprintf("http://127.0.0.1:%d/v1/models", enginePort)
	return fmt.Sprintf("{ printf '\\n%s\\n'; curl -sS -f --max-time 2 %s 2>/dev/null || true; }", v1ModelsMarker, shellquote.Quote(v1ModelsURL))
}

func preambleScript(cfg StageConfig, p *plan.RunPlan, eng config.Engine) string {
	var b strings.Builder
	fmt.Fprintf(&b, "RD=%s\nBOOT=\"$RD/state/boot.json\"\n", shellquote.Quote(cfg.RemoteDir))
	if cfg.vmBinRemote != "" {
		if cfg.vmBinSHA != "" {
			fmt.Fprintf(&b, "vm_ok=0; if [ -x %s ] && [ \"$(sha256sum %s 2>/dev/null | cut -d' ' -f1)\" = %s ]; then vm_ok=1; fi\n",
				shellquote.Quote(cfg.vmBinRemote), shellquote.Quote(cfg.vmBinRemote), shellquote.Quote(cfg.vmBinSHA))
		} else {
			fmt.Fprintf(&b, "vm_ok=0; if [ -x %s ]; then vm_ok=1; fi\n", shellquote.Quote(cfg.vmBinRemote))
		}
	}
	if !cfg.Force {
		healthURL := fmt.Sprintf("http://127.0.0.1:%d%s", cfg.EnginePort, cmp.Or(eng.Runtime.HealthPath, "/health"))
		b.WriteString("hurl=" + shellquote.Quote(healthURL) + "\n")
		// Hardened reuse health check: require HTTP 200 AND a valid JSON
		// object/array body (curl -fsS alone would accept any 2xx body).
		b.WriteString(`hbody="$(mktemp)"; hcode="$(curl -sS --max-time 2 -o "$hbody" -w '%{http_code}' "$hurl" 2>/dev/null || printf '000')"; hok=0; if [ "$hcode" = "200" ] && python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if isinstance(d,(dict,list)) else 1)' "$hbody" 2>/dev/null; then hok=1; fi; rm -f "$hbody"` + "\n")
		cond := fmt.Sprintf(`[[ -f "$BOOT" ]] && grep -Fq '"state":"READY"' "$BOOT" && grep -Fq %s "$BOOT" && [ "$hok" = "1" ]`,
			shellquote.Quote(fmt.Sprintf(`"plan_sha256":"%s"`, p.PlanSHA256)))
		if cfg.vmBinRemote != "" {
			cond += ` && [ "$vm_ok" = "1" ]`
		}
		fmt.Fprintf(&b, "if %s; then printf '%s\\n'; cat \"$BOOT\"; %s; exit 0; fi\n", cond, reusedMarker, v1ModelsCaptureSnippet(cfg.EnginePort))
	}
	if cfg.vmBinRemote != "" {
		fmt.Fprintf(&b, "if [ \"$vm_ok\" != \"1\" ]; then printf '%s\\n'; exit 0; fi\n", vmMissingMarker)
	}
	return b.String() + "mkdir -p \"$RD/state\"\n"
}

func parseBootResponse(res *jws.ExecResult, stageMS, startMS int64) (*BootState, error) {
	out := strings.TrimSpace(res.Stdout)
	after, reused := strings.CutPrefix(out, reusedMarker)
	if reused {
		out = strings.TrimSpace(after)
	}
	var v1ModelsJSON string
	if before, v1Part, found := strings.Cut(out, v1ModelsMarker); found {
		out = strings.TrimSpace(before)
		v1ModelsJSON = strings.TrimSpace(v1Part)
	}
	var bs BootState
	if err := json.Unmarshal([]byte(out), &bs); err != nil {
		return nil, fmt.Errorf("invalid supervisor boot.json (exit=%d): %w (stderr=%s)", res.ExitCode, err, strings.TrimSpace(res.Stderr))
	}
	bs.Reused, bs.StageFilesMS, bs.SupervisorStartMS, bs.V1ModelsJSON = reused, stageMS, startMS, v1ModelsJSON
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

func stageFile(ctx context.Context, client *jws.Client, kernelID, rp string, f stagedFile, chunkBytes int) error {
	b64p := rp + ".b64"
	run := func(label, cmd string) (*jws.ExecResult, error) {
		res, err := client.ExecShell(ctx, kernelID, cmd, 30*time.Second)
		if err != nil {
			return nil, err
		}
		if res.ExitCode != 0 {
			return nil, fmt.Errorf("%s failed (exit=%d): %s", label, res.ExitCode, strings.TrimSpace(res.Stderr))
		}
		return res, nil
	}
	if _, err := run("truncate", ": > "+shellquote.Quote(b64p)); err != nil {
		return err
	}
	for off := 0; off < len(f.b64); off += chunkBytes {
		if _, err := run("chunk write", fmt.Sprintf("printf '%%s' %s >> %s", shellquote.Quote(f.b64[off:min(off+chunkBytes, len(f.b64))]), shellquote.Quote(b64p))); err != nil {
			return err
		}
	}
	res, err := run("finalize", fmt.Sprintf("base64 -d %s > %s && rm -f %s && chmod %s %s && sha256sum %s | cut -d' ' -f1",
		shellquote.Quote(b64p), shellquote.Quote(rp), shellquote.Quote(b64p), f.mode, shellquote.Quote(rp), shellquote.Quote(rp)))
	if err != nil {
		return err
	}
	if got := strings.ToLower(strings.TrimSpace(res.Stdout)); got != f.sha {
		return fmt.Errorf("sha256 mismatch for %s: got %s want %s", rp, got, f.sha)
	}
	return nil
}

func buildPlanEnv(p *plan.RunPlan, eng config.Engine, model config.Model, cfg StageConfig) string {
	var buf bytes.Buffer
	binName := path.Base(eng.Artifacts.KaggleBinaryPath)
	if binName == "" || binName == "." {
		binName = eng.Kind
	}
	mf, ms, mz, mm := "", "", int64(0), ""
	if len(model.Artifact.Files) > 0 {
		f := model.Artifact.Files[0]
		mf, ms, mz, mm = path.Base(f.Path), f.SHA256, f.SizeBytes, f.MagicHex
	}
	if cfg.vmBinRemote != "" {
		fmt.Fprintf(&buf, "KGRUN_VM_BIN=%s\n", shellquote.Quote(cfg.vmBinRemote))
	}
	for _, kv := range [][2]string{
		{"PLAN_SHA256", p.PlanSHA256}, {"HARDWARE_ID", p.HardwareID}, {"ENGINE_ID", p.EngineID}, {"ENGINE_VERSION", p.EngineVersion}, {"MODEL_ID", p.ModelID},
		{"HEALTH_PATH", eng.Runtime.HealthPath}, {"HEALTH_TIMEOUT_S", fmt.Sprintf("%d", cfg.HealthTimeoutSec)}, {"ENGINE_PORT", fmt.Sprintf("%d", cfg.EnginePort)}, {"ENGINE_BIN_NAME", binName},
		{"ENGINE_INPUT_BIN", eng.Artifacts.KaggleBinaryPath}, {"ENGINE_INPUT_ARCHIVE", eng.Artifacts.KaggleInputPath}, {"ENGINE_HF_URL", eng.Artifacts.HFURL}, {"ENGINE_ARCHIVE_SHA256", eng.Artifacts.ArchiveSHA256},
		{"ENGINE_BINARY_SHA256", eng.Artifacts.BinarySHA256}, {"MODEL_FILE_NAME", mf}, {"MODEL_INPUT_PATH", model.Artifact.KaggleInputPath}, {"MODEL_HF_URL", model.Artifact.URL},
		{"MODEL_VERIFY_MODE", model.Artifact.VerifyMode}, {"MODEL_SHA256", ms}, {"MODEL_SIZE_BYTES", fmt.Sprintf("%d", mz)}, {"MODEL_MAGIC_HEX", mm},
	} {
		fmt.Fprintf(&buf, "%s=%s\n", kv[0], shellquote.Quote(kv[1]))
	}
	keys := make([]string, 0, len(p.Env))
	for k := range p.Env {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		fmt.Fprintf(&buf, "export %s=%s\n", k, shellquote.Quote(p.Env[k]))
	}
	return buf.String()
}

func buildArgvFile(p *plan.RunPlan, model config.Model) string {
	lines := make([]string, len(p.Argv))
	for i, a := range p.Argv {
		if model.Artifact.KaggleInputPath != "" && a == model.Artifact.KaggleInputPath {
			a = "__MODEL_PATH__"
		}
		lines[i] = a
	}
	return strings.Join(lines, "\n") + "\n"
}
