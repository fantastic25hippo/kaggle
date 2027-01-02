package plan

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"maps"
	"slices"
	"sort"
	"strings"

	"github.com/fantastic25hippo/kaggle/internal/config"
)

type Request struct {
	HardwareID            string
	EngineID              string
	ModelID               string
	SuiteID               string
	LiveP2P               bool
	CtxOverride           int
	ParallelSlotsOverride int
	ParamOverrides        map[string]any
	ExtraArgs             []string
	EnvOverrides          map[string]string
}

type RunPlan struct {
	SchemaVersion          int               `json:"schema_version"`
	HardwareID             string            `json:"hardware_id"`
	EngineID               string            `json:"engine_id"`
	EngineKind             string            `json:"engine_kind"`
	EngineVersion          string            `json:"engine_version"`
	ModelID                string            `json:"model_id"`
	ServedModelID          string            `json:"served_model_id"`
	SuiteID                string            `json:"suite_id"`
	LiveP2P                bool              `json:"live_p2p"`
	ArtifactFormat         string            `json:"artifact_format"`
	ArtifactSHAs           []string          `json:"artifact_shas"`
	StderrSink             string            `json:"stderr_sink"`
	VRAMSafetyCeilingMiB   int               `json:"vram_safety_ceiling_mib"`
	ExperimentalVRAMBarMiB int               `json:"experimental_vram_bar_mib"`
	Params                 map[string]any    `json:"params"`
	Argv                   []string          `json:"argv"`
	Env                    map[string]string `json:"env"`
	PlanSHA256             string            `json:"plan_sha256"`
}

type resolvedEntities struct {
	hw    config.Hardware
	eng   config.Engine
	su    config.Suite
	model config.Model
}

func resolveEntities(bundle *config.Bundle, req Request) (resolvedEntities, error) {
	if bundle == nil {
		return resolvedEntities{}, fmt.Errorf("nil config bundle")
	}

	hwID := firstNonEmpty(req.HardwareID, bundle.Defaults.DefaultHardware)
	engID := firstNonEmpty(req.EngineID, bundle.Defaults.DefaultEngine)
	suiteID := firstNonEmpty(req.SuiteID, bundle.Defaults.DefaultSuite)
	modelID := req.ModelID
	if modelID == "" && bundle.Defaults.DefaultModel != nil {
		modelID = *bundle.Defaults.DefaultModel
	}
	if modelID == "" {
		return resolvedEntities{}, fmt.Errorf("model id is required (defaults.default_model is null)")
	}

	hw, err := bundle.LookupHardware(hwID)
	if err != nil {
		return resolvedEntities{}, err
	}
	eng, err := bundle.LookupEngine(engID)
	if err != nil {
		return resolvedEntities{}, err
	}
	su, err := bundle.LookupSuite(suiteID)
	if err != nil {
		return resolvedEntities{}, err
	}
	model, err := bundle.LookupModel(modelID)
	if err != nil {
		return resolvedEntities{}, err
	}
	if !slices.Contains(model.CompatibleEngines, eng.ID) {
		return resolvedEntities{}, fmt.Errorf("model %q is not compatible with engine %q (compatible engines: %s)", model.ID, eng.ID, strings.Join(model.CompatibleEngines, ", "))
	}
	if !slices.Contains(eng.ArtifactFormats, model.Artifact.Format) {
		return resolvedEntities{}, fmt.Errorf("model %q format %q is not supported by engine %q (supported formats: %s)", model.ID, model.Artifact.Format, eng.ID, strings.Join(eng.ArtifactFormats, ", "))
	}
	if model.MemoryBudget.MaxVRAMPerGPUMiB > hw.SafetyCeilingMiB() {
		return resolvedEntities{}, fmt.Errorf("model %q max_vram_per_gpu_mib (%d) exceeds hardware %q safety ceiling (%d MiB)", model.ID, model.MemoryBudget.MaxVRAMPerGPUMiB, hw.ID, hw.SafetyCeilingMiB())
	}

	return resolvedEntities{hw: hw, eng: eng, su: su, model: model}, nil
}

func mergeAndValidate(ent resolvedEntities, req Request, liveP2P bool) (map[string]any, []string, map[string]string, error) {
	hw, eng, model := ent.hw, ent.eng, ent.model
	params := map[string]any{}
	env := map[string]string{}
	extraArgs := append([]string(nil), eng.Runtime.DefaultArgs...)

	// 1. hardware.defaults + engine.runtime.defaults
	for k, v := range hw.Defaults {
		env[strings.ToUpper(k)] = v
	}
	maps.Copy(env, eng.Runtime.DefaultEnv)
	maps.Copy(params, eng.Runtime.Defaults)

	// 2. engine.p2p_overrides[live_p2p]
	p2pKey := "false"
	if liveP2P {
		p2pKey = "true"
	}
	applyOverride(eng.P2POverrides[p2pKey], params, env, &extraArgs)

	// 3. model.engine_overrides[engine.kind]
	applyOverride(model.EngineOverrides[eng.Kind], params, env, &extraArgs)

	// 4. model.engine_overrides[engine.id]
	applyOverride(model.EngineOverrides[eng.ID], params, env, &extraArgs)

	// 5. CLI overrides
	for k, v := range req.ParamOverrides {
		params[k] = v
	}
	if req.CtxOverride != 0 {
		params["ctx_size"] = req.CtxOverride
	}
	if req.ParallelSlotsOverride != 0 {
		params["parallel_slots"] = req.ParallelSlotsOverride
	}
	extraArgs = append(extraArgs, req.ExtraArgs...)
	maps.Copy(env, req.EnvOverrides)
	for src, dst := range map[string]string{"ubatch_size": "ubatch", "parallel": "parallel_slots"} {
		if v, ok := params[src]; ok && len(eng.Runtime.FlagMap[dst]) > 0 && len(eng.Runtime.FlagMap[src]) == 0 {
			params[dst] = v
		}
	}

	// Populate defaults derived from model budget if not explicitly set.
	if _, ok := params["ctx_size"]; !ok {
		params["ctx_size"] = model.MemoryBudget.RecommendedNCtx
	}
	if _, ok := params["alias"]; !ok {
		if _, hasAliasFlag := eng.Runtime.FlagMap["alias"]; hasAliasFlag {
			params["alias"] = model.ServedModelID
		}
	}
	if _, ok := params["model_path"]; !ok && model.Artifact.KaggleInputPath != "" {
		if _, hasModelFlag := eng.Runtime.FlagMap["model_path"]; hasModelFlag {
			params["model_path"] = model.Artifact.KaggleInputPath
		}
	}

	// Re-validate merged params, ctx, parallel_slots, arch rules, and ToS.
	ctxVal, ok := config.AsInt(params["ctx_size"])
	if !ok || ctxVal < 512 || ctxVal > model.MemoryBudget.MaxNCtx {
		return nil, nil, nil, fmt.Errorf("invalid --ctx %v: must be in [512, %d]", params["ctx_size"], model.MemoryBudget.MaxNCtx)
	}
	if rawSlots, exists := params["parallel_slots"]; exists {
		slots, ok := config.AsInt(rawSlots)
		if !ok {
			return nil, nil, nil, fmt.Errorf("invalid parallel_slots %v", rawSlots)
		}
		if err := config.ValidateParallelSlots(eng, slots); err != nil {
			return nil, nil, nil, err
		}
	}
	argv := renderArgv(eng.Runtime.FlagMap, params, extraArgs)
	if err := config.ValidateArchParams(hw, eng, params, argv, env); err != nil {
		return nil, nil, nil, err
	}
	if err := config.ValidateToS(argv, env); err != nil {
		return nil, nil, nil, err
	}
	return params, argv, env, nil
}

// ValidateLocal performs local preflight validation of hardware, engine, suite,
// model, compatibility, artifact format, VRAM ceiling, --ctx, --kv-type,
// parallel slots, architecture rules, and ToS rules without requiring a live GPU
// probe. When LiveP2P is unknown, parameter combinations valid under at least
// one P2P mode are accepted to avoid false positives.
func ValidateLocal(bundle *config.Bundle, req Request) error {
	ent, err := resolveEntities(bundle, req)
	if err != nil {
		return err
	}
	_, _, _, errFalse := mergeAndValidate(ent, req, false)
	if errFalse == nil {
		return nil
	}
	_, _, _, errTrue := mergeAndValidate(ent, req, true)
	if errTrue == nil {
		return nil
	}
	return errFalse
}

// Compile resolves hardware, engine, p2p override, model overrides, and CLI overrides
// into a canonical, deterministic RunPlan with a content-addressed plan_sha256.
func Compile(bundle *config.Bundle, req Request) (*RunPlan, error) {
	ent, err := resolveEntities(bundle, req)
	if err != nil {
		return nil, err
	}
	params, argv, env, err := mergeAndValidate(ent, req, req.LiveP2P)
	if err != nil {
		return nil, err
	}
	hw, eng, su, model := ent.hw, ent.eng, ent.su, ent.model

	// Collect sorted artifact SHAs (engine + all model files).
	var shas []string
	if eng.Artifacts.ArchiveSHA256 != "" {
		shas = append(shas, eng.Artifacts.ArchiveSHA256)
	}
	if eng.Artifacts.BinarySHA256 != "" {
		shas = append(shas, eng.Artifacts.BinarySHA256)
	}
	for _, f := range model.Artifact.Files {
		shas = append(shas, f.SHA256)
	}
	sort.Strings(shas)

	rp := &RunPlan{
		SchemaVersion:          config.SchemaVersion,
		HardwareID:             hw.ID,
		EngineID:               eng.ID,
		EngineKind:             eng.Kind,
		EngineVersion:          eng.Version,
		ModelID:                model.ID,
		ServedModelID:          model.ServedModelID,
		SuiteID:                su.ID,
		LiveP2P:                req.LiveP2P,
		ArtifactFormat:         model.Artifact.Format,
		ArtifactSHAs:           shas,
		StderrSink:             eng.Runtime.StderrSink,
		VRAMSafetyCeilingMiB:   hw.SafetyCeilingMiB(),
		ExperimentalVRAMBarMiB: su.ExperimentalVRAMBarMiB,
		Params:                 params,
		Argv:                   argv,
		Env:                    env,
	}
	hash, err := computeHash(rp)
	if err != nil {
		return nil, err
	}
	rp.PlanSHA256 = hash
	return rp, nil
}

func applyOverride(ov config.OverrideBlock, params map[string]any, env map[string]string, extraArgs *[]string) {
	maps.Copy(params, ov.Params)
	maps.Copy(env, ov.Env)
	*extraArgs = append(*extraArgs, ov.ExtraArgs...)
}

func renderArgv(flagMap map[string][]string, params map[string]any, extraArgs []string) []string {
	// Track flags emitted by params so duplicate default/extra args are stripped.
	paramFlags := map[string]bool{}
	keys := make([]string, 0, len(params))
	for k := range params {
		keys = append(keys, k)
	}
	sort.Strings(keys)

	var paramArgv []string
	for _, k := range keys {
		flags := flagMap[k]
		if len(flags) == 0 {
			continue
		}
		val := fmt.Sprint(params[k])
		for _, fl := range flags {
			paramFlags[fl] = true
			paramArgv = append(paramArgv, fl, val)
		}
	}

	// Deduplicate extraArgs without dropping flags while orphaning values or
	// eating positional args after duplicate boolean flags.
	type flagPair struct{ flag, val string }
	seenBool := map[string]bool{}
	seenPair := map[flagPair]bool{}
	var argv []string
	for i := 0; i < len(extraArgs); i++ {
		tok := extraArgs[i]
		if paramFlags[tok] {
			if i+1 < len(extraArgs) && !strings.HasPrefix(extraArgs[i+1], "-") {
				i++
			}
			continue
		}
		if strings.HasPrefix(tok, "-") {
			hasVal := i+1 < len(extraArgs) && !strings.HasPrefix(extraArgs[i+1], "-")
			if hasVal {
				if seenBool[tok] {
					continue
				}
				p := flagPair{flag: tok, val: extraArgs[i+1]}
				if seenPair[p] {
					i++
					continue
				}
				seenPair[p] = true
				argv = append(argv, tok, extraArgs[i+1])
				i++
				continue
			}
			if seenBool[tok] {
				continue
			}
			seenBool[tok] = true
		}
		argv = append(argv, tok)
	}
	return append(argv, paramArgv...)
}

func computeHash(rp *RunPlan) (string, error) {
	cp := *rp
	cp.PlanSHA256 = ""
	b, err := json.Marshal(cp)
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:]), nil
}

func firstNonEmpty(vals ...string) string {
	for _, v := range vals {
		if v != "" {
			return v
		}
	}
	return ""
}
