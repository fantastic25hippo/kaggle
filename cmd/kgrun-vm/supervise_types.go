package main

import "encoding/json"

const (
	defaultRemoteDir        = "/tmp/kgrun"
	defaultInputRoot        = "/kaggle/input"
	defaultHealthPath       = "/health"
	defaultHealthTimeoutSec = 120
	defaultEnginePort       = 8080
	reusedMarker            = "__KGRUN_REUSED__"
)

// supervisorPlan is the JSON schema written to <remoteDir>/plan.json by kgrun
// and consumed by `kgrun-vm supervise start`. Top-level fields mirror
// plan.RunPlan for backwards compatibility.
type supervisorPlan struct {
	PlanSHA256    string            `json:"plan_sha256"`
	HardwareID    string            `json:"hardware_id"`
	EngineID      string            `json:"engine_id"`
	EngineKind    string            `json:"engine_kind"`
	EngineVersion string            `json:"engine_version"`
	ModelID       string            `json:"model_id"`
	Argv          []string          `json:"argv"`
	Env           map[string]string `json:"env"`
	Supervisor    supervisorMeta    `json:"supervisor"`
}

// supervisorMeta carries engine/model artifact and runtime parameters for
// `kgrun-vm supervise start`.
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

type bootTimingsMS struct {
	Probe         int64 `json:"probe"`
	Stage         int64 `json:"stage"`
	Prewarm       int64 `json:"prewarm"`
	LaunchToReady int64 `json:"launch_to_ready"`
	Total         int64 `json:"total"`
}

// bootState mirrors supervisor.BootState plus cmdline_match and
// dmon_cmdline_match, preserving exact boot.json schema parity.
type bootState struct {
	State            string        `json:"state"`
	PlanSHA256       string        `json:"plan_sha256"`
	HardwareID       string        `json:"hardware_id"`
	EngineID         string        `json:"engine_id"`
	EngineVersion    string        `json:"engine_version"`
	ModelID          string        `json:"model_id"`
	EngineSource     string        `json:"engine_source"`
	ModelSource      string        `json:"model_source"`
	VerifyMode       string        `json:"verify_mode"`
	ModelSizeBytes   int64         `json:"model_size_bytes"`
	StderrSink       string        `json:"stderr_sink"`
	BootID           string        `json:"boot_id"`
	PID              int           `json:"pid"`
	PGID             int           `json:"pgid"`
	PIDStarttime     string        `json:"pid_starttime"`
	CmdlineMatch     string        `json:"cmdline_match"`
	DmonPID          int           `json:"dmon_pid"`
	DmonStarttime    string        `json:"dmon_starttime"`
	DmonCmdlineMatch string        `json:"dmon_cmdline_match"`
	VRAMPreMiB       []int         `json:"vram_pre_mib"`
	VRAMPostMiB      []int         `json:"vram_post_mib"`
	TimingsMS        bootTimingsMS `json:"timings_ms"`
	Error            string        `json:"error"`
	StderrTail       string        `json:"stderr_tail"`
}

// superviseStopResult is the typed JSON output of `kgrun-vm supervise stop`.
type superviseStopResult struct {
	KilledEngine    bool  `json:"killed_engine"`
	KilledDmon      bool  `json:"killed_dmon"`
	RefusedMismatch bool  `json:"refused_mismatch,omitempty"`
	PIDAbsent       bool  `json:"pid_absent"`
	VRAMUsedMiB     []int `json:"vram_used_mib,omitempty"`
	VRAMOK          bool  `json:"vram_ok"`
}

// superviseStatusResult is the typed JSON output of `kgrun-vm supervise status`.
type superviseStatusResult struct {
	Boot json.RawMessage `json:"boot,omitempty"`
	GPU  json.RawMessage `json:"gpu,omitempty"`
}
