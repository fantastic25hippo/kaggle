package config

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"
)

const (
	SchemaVersion = 2
	StderrFile    = "file"
)

type Defaults struct {
	SchemaVersion   int     `json:"schema_version"`
	DefaultHardware string  `json:"default_hardware"`
	DefaultEngine   string  `json:"default_engine"`
	DefaultModel    *string `json:"default_model"`
	DefaultSuite    string  `json:"default_suite"`
	ProxyListen     string  `json:"proxy_listen"`
	ProviderID      string  `json:"provider_id"`
	IdleTimeout     string  `json:"idle_timeout,omitempty"`
}

type Hardware struct {
	SchemaVersion         int               `json:"schema_version"`
	ID                    string            `json:"id"`
	Arch                  string            `json:"arch"`
	GPUCount              int               `json:"gpu_count"`
	VRAMPerGPUMiB         int               `json:"vram_per_gpu_mib"`
	VRAMSafetyHeadroomMiB int               `json:"vram_safety_headroom_mib"`
	TDPW                  int               `json:"tdp_w"`
	IdleVRAMToleranceMiB  int               `json:"idle_vram_tolerance_mib"`
	HostRAMCeilingMiB     *int              `json:"host_ram_ceiling_mib"`
	HostRAMHeadroomMiB    int               `json:"host_ram_headroom_mib"`
	EngineCap20GuardMiB   int               `json:"engine_cap20_guard_mib,omitempty"`
	RingMinMiB            int               `json:"ring_min_mib,omitempty"`
	PinnedHardCapMiB      int               `json:"pinned_hard_cap_mib,omitempty"`
	PureReadBWGBSPerGPU   float64           `json:"pure_read_bw_gb_s_per_gpu,omitempty"`
	PureReadBWGBSDual     float64           `json:"pure_read_bw_gb_s_dual,omitempty"`
	FP16C16FTFLOPSDual    float64           `json:"fp16_c16f_tflops_dual,omitempty"`
	FP16C32FTFLOPSDual    float64           `json:"fp16_c32f_tflops_dual,omitempty"`
	Defaults              map[string]string `json:"defaults"`
}

func (h Hardware) SafetyCeilingMiB() int {
	return h.VRAMPerGPUMiB - h.VRAMSafetyHeadroomMiB
}

type OverrideBlock struct {
	Params    map[string]any    `json:"params,omitempty"`
	ExtraArgs []string          `json:"extra_args,omitempty"`
	Env       map[string]string `json:"env,omitempty"`
}

type EngineArtifacts struct {
	KaggleDataset    string `json:"kaggle_dataset"`
	KaggleInputPath  string `json:"kaggle_input_path"`
	KaggleBinaryPath string `json:"kaggle_binary_path"`
	HFURL            string `json:"hf_url"`
	ArchiveSHA256    string `json:"archive_sha256"`
	BinarySHA256     string `json:"binary_sha256"`
}

// BuildCacheConfig optionally describes a persisted compiled-engine cache
// archive mounted on the VM as a Kaggle dataset (e.g. bin/ + incremental
// build tree), so `kgrun build` can skip a cold compile when the archive is
// present and its SHA-256 verifies. ArchiveSHA256 may be empty (pending
// live verification); a non-empty value must be 64-hex.
type BuildCacheConfig struct {
	KaggleDataset string `json:"kaggle_dataset"`
	ArchiveName   string `json:"archive_name"`
	ArchiveSHA256 string `json:"archive_sha256"`
}

type EngineRuntime struct {
	HealthPath  string              `json:"health_path"`
	MetricsPath string              `json:"metrics_path"`
	OpenAIBase  string              `json:"openai_base"`
	StderrSink  string              `json:"stderr_sink"`
	Defaults    map[string]any      `json:"defaults"`
	DefaultArgs []string            `json:"default_args"`
	DefaultEnv  map[string]string   `json:"default_env"`
	FlagMap     map[string][]string `json:"flag_map"`
}

type EngineCapabilities struct {
	TensorSplit   bool `json:"tensor_split"`
	SpecDecode    bool `json:"spec_decode"`
	ParallelSlots bool `json:"parallel_slots"`
}

type Engine struct {
	SchemaVersion          int                      `json:"schema_version"`
	ID                     string                   `json:"id"`
	Kind                   string                   `json:"kind"`
	Version                string                   `json:"version"`
	Commit                 string                   `json:"commit"`
	ArtifactFormats        []string                 `json:"artifact_formats"`
	AllowedKVTypesByArch   map[string][]string      `json:"allowed_kv_types_by_arch"`
	DisallowedDtypesByArch map[string][]string      `json:"disallowed_dtypes_by_arch"`
	Artifacts              EngineArtifacts          `json:"artifacts"`
	BuildCache             *BuildCacheConfig        `json:"build_cache,omitempty"`
	Runtime                EngineRuntime            `json:"runtime"`
	P2POverrides           map[string]OverrideBlock `json:"p2p_overrides"`
	MetricMap              map[string]string        `json:"metric_map"`
	Capabilities           EngineCapabilities       `json:"capabilities"`
}

type Suite struct {
	SchemaVersion          int     `json:"schema_version"`
	ID                     string  `json:"id"`
	FixtureID              string  `json:"fixture_id"`
	FixtureSHA256          *string `json:"fixture_sha256"`
	ToolCallMaxTokens      int     `json:"tool_call_max_tokens"`
	MinToolParity          string  `json:"min_tool_parity"`
	MinSoakTurns           int     `json:"min_soak_turns"`
	ExperimentalVRAMBarMiB int     `json:"experimental_vram_bar_mib"`
}

type ArtifactFile struct {
	Path      string `json:"path"`
	SHA256    string `json:"sha256"`
	SizeBytes int64  `json:"size_bytes"`
	MagicHex  string `json:"magic_hex,omitempty"`
}

type ModelArtifact struct {
	Format          string         `json:"format"`
	URL             string         `json:"url"`
	Files           []ArtifactFile `json:"files"`
	KaggleDataset   string         `json:"kaggle_dataset"`
	KaggleInputPath string         `json:"kaggle_input_path"`
	VerifyMode      string         `json:"verify_mode"`
}

type MemoryBudget struct {
	WeightsBytes     int64 `json:"weights_bytes"`
	MaxNCtx          int   `json:"max_n_ctx"`
	RecommendedNCtx  int   `json:"recommended_n_ctx"`
	DefaultMaxTokens int   `json:"default_max_tokens"`
	MaxVRAMPerGPUMiB int   `json:"max_vram_per_gpu_mib"`
}

type ModelCapabilities struct {
	Reasoning   bool     `json:"reasoning"`
	ToolCalling bool     `json:"tool_calling"`
	Input       []string `json:"input"`
}

type Model struct {
	SchemaVersion      int                      `json:"schema_version"`
	ID                 string                   `json:"id"`
	DisplayName        string                   `json:"display_name"`
	ServedModelID      string                   `json:"served_model_id"`
	Status             string                   `json:"status"`
	CompatibleEngines  []string                 `json:"compatible_engines"`
	ActiveBytesPerTok  *int64                   `json:"active_bytes_per_tok,omitempty"`
	ActiveGFLOPsPerTok *float64                 `json:"active_gflops_per_tok,omitempty"`
	Artifact           ModelArtifact            `json:"artifact"`
	MemoryBudget       MemoryBudget             `json:"memory_budget"`
	Capabilities       ModelCapabilities        `json:"capabilities"`
	EngineOverrides    map[string]OverrideBlock `json:"engine_overrides"`
}

type LoadOptions struct {
	IncludeArchived bool
}

type Bundle struct {
	Defaults   Defaults
	Hardware   map[string]Hardware
	Engines    map[string]Engine
	Suites     map[string]Suite
	Models     map[string]Model
	configsDir string
}

// VRAMLimits returns the hardware hard safety ceiling and the suite experimental bar (in MiB/GPU).
func (b *Bundle) VRAMLimits(hardwareID, suiteID string) (safetyCeilingMiB, experimentalBarMiB int, err error) {
	hw, err := b.LookupHardware(hardwareID)
	if err != nil {
		return 0, 0, err
	}
	su, err := b.LookupSuite(suiteID)
	if err != nil {
		return 0, 0, err
	}
	return hw.SafetyCeilingMiB(), su.ExperimentalVRAMBarMiB, nil
}

// Load reads and strictly validates a v2 configs directory.
func Load(configsDir string, opts LoadOptions) (*Bundle, error) {
	b := &Bundle{
		Hardware:   map[string]Hardware{},
		Engines:    map[string]Engine{},
		Suites:     map[string]Suite{},
		Models:     map[string]Model{},
		configsDir: configsDir,
	}
	if err := decodeFile(filepath.Join(configsDir, "defaults.json"), &b.Defaults); err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, MissingConfigsError(configsDir, err)
		}
		return nil, err
	}
	if raw := strings.TrimSpace(b.Defaults.IdleTimeout); raw != "" {
		d, err := time.ParseDuration(raw)
		if err != nil || d < 0 {
			return nil, fmt.Errorf("defaults.json: invalid idle_timeout %q", raw)
		}
	}
	if err := loadDir(filepath.Join(configsDir, "hardware"), func(p string) error {
		var h Hardware
		if err := decodeFile(p, &h); err != nil {
			return err
		}
		if err := validateHardware(h); err != nil {
			return fmt.Errorf("%s: %w", p, err)
		}
		if _, dup := b.Hardware[h.ID]; dup {
			return fmt.Errorf("%s: duplicate hardware id %q", p, h.ID)
		}
		b.Hardware[h.ID] = h
		return nil
	}); err != nil {
		return nil, err
	}
	if err := loadDir(filepath.Join(configsDir, "engines"), func(p string) error {
		var e Engine
		if err := decodeFile(p, &e); err != nil {
			return err
		}
		normalizeParams(e.Runtime.Defaults)
		for k, ov := range e.P2POverrides {
			normalizeParams(ov.Params)
			e.P2POverrides[k] = ov
		}
		if err := validateEngine(e); err != nil {
			return fmt.Errorf("%s: %w", p, err)
		}
		if _, dup := b.Engines[e.ID]; dup {
			return fmt.Errorf("%s: duplicate engine id %q", p, e.ID)
		}
		b.Engines[e.ID] = e
		return nil
	}); err != nil {
		return nil, err
	}
	if err := loadDir(filepath.Join(configsDir, "suites"), func(p string) error {
		var s Suite
		if err := decodeFile(p, &s); err != nil {
			return err
		}
		if err := validateSuite(s); err != nil {
			return fmt.Errorf("%s: %w", p, err)
		}
		if _, dup := b.Suites[s.ID]; dup {
			return fmt.Errorf("%s: duplicate suite id %q", p, s.ID)
		}
		b.Suites[s.ID] = s
		return nil
	}); err != nil {
		return nil, err
	}

	modelDirs := []string{filepath.Join(configsDir, "models")}
	if opts.IncludeArchived {
		modelDirs = append(modelDirs, filepath.Join(configsDir, "models", "archive"))
	}
	for _, md := range modelDirs {
		if _, err := os.Stat(md); os.IsNotExist(err) && strings.HasSuffix(md, string(filepath.Separator)+"archive") {
			continue
		}
		if err := loadDir(md, func(p string) error {
			var m Model
			if err := decodeFile(p, &m); err != nil {
				return err
			}
			for k, ov := range m.EngineOverrides {
				normalizeParams(ov.Params)
				m.EngineOverrides[k] = ov
			}
			if err := validateModel(m); err != nil {
				return fmt.Errorf("%s: %w", p, err)
			}
			if _, dup := b.Models[m.ID]; dup {
				return fmt.Errorf("%s: duplicate model id %q", p, m.ID)
			}
			b.Models[m.ID] = m
			return nil
		}); err != nil {
			return nil, err
		}
	}

	if err := validateBundle(b); err != nil {
		return nil, err
	}
	return b, nil
}
