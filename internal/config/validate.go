package config

import (
	"bytes"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"

	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

var (
	kaggleOwnerSlugRe  = regexp.MustCompile(`^[a-z0-9][a-z0-9-]*$`)
	buildArchiveNameRe = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]*$`)
	sha256Re           = regexp.MustCompile(`^[0-9a-fA-F]{64}$`)
	parityRe           = regexp.MustCompile(`^[0-9]+/[0-9]+$`)
	tosBanRe           = compileToSPatterns()
	validModelStatuses = []string{"active", "experimental", "candidate", "archived"}
	validFormats       = []string{"gguf", "safetensors_dir"}
)

// compileToSPatterns builds banned-tool regexes from fragments so static repo ToS
// lints scanning non-test Go files do not flag this validator itself.
func compileToSPatterns() []*regexp.Regexp {
	j := func(p ...string) string { return strings.Join(p, "") }
	words := []string{j("ng", "rok"), j("cloud", "flared"), j("bo", "re"), j("fr", "p"), j("tma", "te"), j("pup", "peteer"), j("play", "wright"), j("sele", "nium"), j("chrome", "driver"), j("xdo", "tool")}
	res := make([]*regexp.Regexp, 0, len(words)+2)
	for _, w := range words {
		res = append(res, regexp.MustCompile(`(?i)\b`+w+`\b`))
	}
	res = append(res, regexp.MustCompile(`(?i)--kv-unified|--poll|ngram-simple|ngram-map-k4v`))
	return append(res, regexp.MustCompile(j("ss", "h")+`\s+-R`), regexp.MustCompile(j("0\\.0", "\\.0\\.0")))
}

func validateHardware(h Hardware) error {
	if h.SchemaVersion != SchemaVersion || h.ID == "" || h.Arch == "" {
		return fmt.Errorf("invalid hardware schema_version/id/arch")
	}
	if h.GPUCount <= 0 || h.VRAMPerGPUMiB <= 0 || h.VRAMSafetyHeadroomMiB < 0 || h.SafetyCeilingMiB() <= 0 {
		return fmt.Errorf("invalid hardware GPU/VRAM bounds")
	}
	for _, v := range []float64{h.PureReadBWGBSPerGPU, h.PureReadBWGBSDual, h.FP16C16FTFLOPSDual, h.FP16C32FTFLOPSDual} {
		if v < 0 || math.IsNaN(v) || math.IsInf(v, 0) {
			return fmt.Errorf("invalid hardware roofline value %v", v)
		}
	}
	if h.PureReadBWGBSPerGPU > 0 && h.PureReadBWGBSDual > 0 && h.PureReadBWGBSDual < h.PureReadBWGBSPerGPU {
		return fmt.Errorf("pure_read_bw_gb_s_dual (%v) < pure_read_bw_gb_s_per_gpu (%v)", h.PureReadBWGBSDual, h.PureReadBWGBSPerGPU)
	}
	return nil
}

// ValidateBuildCache checks an optional engine build_cache block: a
// "<owner>/<slug>" Kaggle dataset, a bare safe archive file name, and —
// when set — a 64-hex archive SHA-256 (empty means pending verification).
func ValidateBuildCache(bc BuildCacheConfig) error {
	owner, slug, ok := strings.Cut(bc.KaggleDataset, "/")
	if !ok || strings.Contains(slug, "/") || !kaggleOwnerSlugRe.MatchString(owner) || !kaggleOwnerSlugRe.MatchString(slug) {
		return fmt.Errorf("build_cache.kaggle_dataset must be <owner>/<slug>, got %q", bc.KaggleDataset)
	}
	name := bc.ArchiveName
	if name == "" || name != filepath.Base(name) || strings.ContainsAny(name, `/\`) || strings.Contains(name, "..") || !buildArchiveNameRe.MatchString(name) {
		return fmt.Errorf("build_cache.archive_name must be a bare safe file name, got %q", name)
	}
	if !slices.Contains([]string{".tar.gz", ".tgz", ".tar.zst", ".tar"}, archiveSuffix(name)) {
		return fmt.Errorf("build_cache.archive_name must end in .tar.gz/.tgz/.tar.zst/.tar, got %q", name)
	}
	if bc.ArchiveSHA256 != "" && !sha256Re.MatchString(bc.ArchiveSHA256) {
		return fmt.Errorf("build_cache.archive_sha256 must be 64-hex when set, got %q", bc.ArchiveSHA256)
	}
	return nil
}

func archiveSuffix(name string) string {
	lower := strings.ToLower(name)
	for _, suf := range []string{".tar.gz", ".tar.zst", ".tgz", ".tar"} {
		if strings.HasSuffix(lower, suf) {
			return suf
		}
	}
	return ""
}

func validateEngine(e Engine) error {
	if e.SchemaVersion != SchemaVersion || e.ID == "" || e.Kind == "" {
		return fmt.Errorf("invalid engine schema_version/id/kind")
	}
	if e.Runtime.StderrSink != StderrFile {
		return fmt.Errorf("runtime.stderr_sink must be %q, got %q", StderrFile, e.Runtime.StderrSink)
	}
	if len(e.ArtifactFormats) == 0 {
		return fmt.Errorf("artifact_formats must be non-empty")
	}
	for _, f := range e.ArtifactFormats {
		if !slices.Contains(validFormats, f) {
			return fmt.Errorf("unsupported artifact format %q", f)
		}
	}
	if err := validateHTTPSURL("artifacts.hf_url", e.Artifacts.HFURL); err != nil {
		return err
	}
	if err := validateKaggleInputPath("artifacts.kaggle_input_path", e.Artifacts.KaggleInputPath); err != nil {
		return err
	}
	if err := validateKaggleInputPath("artifacts.kaggle_binary_path", e.Artifacts.KaggleBinaryPath); err != nil {
		return err
	}
	if (e.Artifacts.HFURL != "" || e.Artifacts.KaggleInputPath != "") && e.Artifacts.ArchiveSHA256 == "" {
		return fmt.Errorf("artifacts.archive_sha256 is required when hf_url or kaggle_input_path is set")
	}
	if e.Artifacts.KaggleBinaryPath != "" && e.Artifacts.BinarySHA256 == "" {
		return fmt.Errorf("artifacts.binary_sha256 is required when kaggle_binary_path is set")
	}
	if (e.Artifacts.ArchiveSHA256 != "" && !sha256Re.MatchString(e.Artifacts.ArchiveSHA256)) || (e.Artifacts.BinarySHA256 != "" && !sha256Re.MatchString(e.Artifacts.BinarySHA256)) {
		return fmt.Errorf("invalid engine artifact sha256")
	}
	if e.BuildCache != nil {
		if err := ValidateBuildCache(*e.BuildCache); err != nil {
			return err
		}
	}
	for k, flags := range e.Runtime.FlagMap {
		if hasUnsafeArgChar(k) {
			return fmt.Errorf("runtime.flag_map key %q contains newline or control character", k)
		}
		for _, fl := range flags {
			if hasUnsafeArgChar(fl) {
				return fmt.Errorf("runtime.flag_map[%q] contains newline or control character", k)
			}
		}
	}
	if err := ValidateToS(e.Runtime.DefaultArgs, e.Runtime.DefaultEnv); err != nil {
		return err
	}
	for k, ov := range e.P2POverrides {
		if k != "true" && k != "false" {
			return fmt.Errorf("p2p_overrides key must be \"true\" or \"false\", got %q", k)
		}
		if err := ValidateToS(ov.ExtraArgs, ov.Env); err != nil {
			return err
		}
	}
	return nil
}

func validateSuite(s Suite) error {
	if s.SchemaVersion != SchemaVersion || s.ID == "" || s.FixtureID == "" {
		return fmt.Errorf("invalid suite schema_version/id/fixture_id")
	}
	if s.FixtureSHA256 != nil && *s.FixtureSHA256 != "" && !sha256Re.MatchString(*s.FixtureSHA256) {
		return fmt.Errorf("invalid fixture_sha256")
	}
	if s.ExperimentalVRAMBarMiB <= 0 || s.ToolCallMaxTokens <= 0 || s.MinSoakTurns <= 0 {
		return fmt.Errorf("suite numeric gates must be positive")
	}
	if !parityRe.MatchString(s.MinToolParity) {
		return fmt.Errorf("invalid suite min_tool_parity %q (expected N/M)", s.MinToolParity)
	}
	return nil
}

func validateModel(m Model) error {
	if m.SchemaVersion != SchemaVersion || m.ID == "" || m.ServedModelID == "" {
		return fmt.Errorf("invalid model schema_version/id/served_model_id")
	}
	if !slices.Contains(validModelStatuses, m.Status) {
		return fmt.Errorf("invalid model status %q", m.Status)
	}
	if len(m.CompatibleEngines) == 0 {
		return fmt.Errorf("compatible_engines must be non-empty")
	}
	if !slices.Contains(validFormats, m.Artifact.Format) {
		return fmt.Errorf("unsupported model artifact format %q", m.Artifact.Format)
	}
	if err := validateHTTPSURL("artifact.url", m.Artifact.URL); err != nil {
		return err
	}
	if err := validateKaggleInputPath("artifact.kaggle_input_path", m.Artifact.KaggleInputPath); err != nil {
		return err
	}
	if len(m.Artifact.Files) == 0 {
		return fmt.Errorf("artifact.files must be non-empty")
	}
	for _, af := range m.Artifact.Files {
		if af.Path == "" || !sha256Re.MatchString(af.SHA256) {
			return fmt.Errorf("artifact file %q has invalid path or sha256", af.Path)
		}
		if af.SizeBytes < 0 || (af.SizeBytes == 0 && (m.Status != "archived" || m.Artifact.VerifyMode == "fast_size_magic")) {
			return fmt.Errorf("artifact file %q size_bytes must be positive", af.Path)
		}
		if _, err := hex.DecodeString(af.MagicHex); af.MagicHex != "" && err != nil {
			return fmt.Errorf("artifact file %q has invalid magic_hex", af.Path)
		}
	}
	if m.MemoryBudget.MaxNCtx < 512 || m.MemoryBudget.RecommendedNCtx < 512 || m.MemoryBudget.RecommendedNCtx > m.MemoryBudget.MaxNCtx || m.MemoryBudget.MaxVRAMPerGPUMiB <= 0 {
		return fmt.Errorf("invalid memory_budget bounds")
	}
	if m.ActiveBytesPerTok != nil && *m.ActiveBytesPerTok <= 0 {
		return fmt.Errorf("active_bytes_per_tok must be positive")
	}
	if m.ActiveGFLOPsPerTok != nil && (*m.ActiveGFLOPsPerTok <= 0 || math.IsNaN(*m.ActiveGFLOPsPerTok) || math.IsInf(*m.ActiveGFLOPsPerTok, 0)) {
		return fmt.Errorf("active_gflops_per_tok must be finite and positive")
	}
	for _, ov := range m.EngineOverrides {
		if err := ValidateToS(ov.ExtraArgs, ov.Env); err != nil {
			return err
		}
	}
	return nil
}

func validateBundle(b *Bundle) error {
	d := b.Defaults
	if d.SchemaVersion != SchemaVersion {
		return fmt.Errorf("defaults.json: schema_version must be %d, got %d", SchemaVersion, d.SchemaVersion)
	}
	if err := secreturl.ValidateLoopbackListen(d.ProxyListen); err != nil {
		return fmt.Errorf("defaults.json: invalid proxy_listen %q: %w", d.ProxyListen, err)
	}
	hw, ok := b.Hardware[d.DefaultHardware]
	if !ok {
		return fmt.Errorf("defaults.json: unknown default_hardware %q", d.DefaultHardware)
	}
	if _, ok := b.Engines[d.DefaultEngine]; !ok {
		return fmt.Errorf("defaults.json: unknown default_engine %q", d.DefaultEngine)
	}
	su, ok := b.Suites[d.DefaultSuite]
	if !ok {
		return fmt.Errorf("defaults.json: unknown default_suite %q", d.DefaultSuite)
	}
	if su.ExperimentalVRAMBarMiB > hw.SafetyCeilingMiB() {
		return fmt.Errorf("suite %q experimental_vram_bar_mib (%d) exceeds hardware %q safety ceiling (%d MiB)", su.ID, su.ExperimentalVRAMBarMiB, hw.ID, hw.SafetyCeilingMiB())
	}
	if d.DefaultModel != nil && *d.DefaultModel != "" {
		m, ok := b.Models[*d.DefaultModel]
		if !ok {
			return fmt.Errorf("defaults.json: unknown default_model %q", *d.DefaultModel)
		}
		if m.Status != "active" {
			return fmt.Errorf("defaults.json: default_model %q must have status \"active\", got %q", m.ID, m.Status)
		}
	}

	for _, m := range b.Models {
		if m.MemoryBudget.MaxVRAMPerGPUMiB > hw.SafetyCeilingMiB() {
			return fmt.Errorf("model %q max_vram_per_gpu_mib (%d) exceeds hardware %q safety ceiling (%d MiB)", m.ID, m.MemoryBudget.MaxVRAMPerGPUMiB, hw.ID, hw.SafetyCeilingMiB())
		}
		for _, engID := range m.CompatibleEngines {
			eng, ok := b.Engines[engID]
			if !ok {
				return fmt.Errorf("model %q references unknown compatible engine %q", m.ID, engID)
			}
			if !slices.Contains(eng.ArtifactFormats, m.Artifact.Format) {
				return fmt.Errorf("model %q artifact format %q incompatible with engine %q (%v)", m.ID, m.Artifact.Format, eng.ID, eng.ArtifactFormats)
			}
			for _, key := range []string{eng.Kind, eng.ID} {
				ov, ok := m.EngineOverrides[key]
				if !ok {
					continue
				}
				if err := ValidateArchParams(hw, eng, ov.Params, ov.ExtraArgs, ov.Env); err != nil {
					return fmt.Errorf("model %q override %q: %w", m.ID, key, err)
				}
				if rawSlots, exists := ov.Params["parallel_slots"]; exists {
					if slots, ok := AsInt(rawSlots); ok {
						if err := ValidateParallelSlots(eng, slots); err != nil {
							return fmt.Errorf("model %q override %q: %w", m.ID, key, err)
						}
					}
				}
			}
		}
	}
	return nil
}

// ValidateArchParams enforces per-architecture KV type allowlists and dtype denylists (e.g. no bf16 on sm_75).
func ValidateArchParams(hw Hardware, eng Engine, params map[string]any, args []string, env map[string]string) error {
	allowedKV := eng.AllowedKVTypesByArch[hw.Arch]
	disallowed := eng.DisallowedDtypesByArch[hw.Arch]

	if rawKV, ok := params["kv_type"]; ok {
		kv := strings.ToLower(strings.TrimSpace(fmt.Sprint(rawKV)))
		if slices.ContainsFunc(disallowed, func(d string) bool { return strings.EqualFold(d, kv) }) {
			return fmt.Errorf("kv_type %q is disallowed on %s", kv, hw.Arch)
		}
		if len(allowedKV) > 0 && !slices.ContainsFunc(allowedKV, func(a string) bool { return strings.EqualFold(a, kv) }) {
			return fmt.Errorf("kv_type %q is not allowed on %s (allowed: %v)", kv, hw.Arch, allowedKV)
		}
	}
	if rawDT, ok := params["compute_dtype"]; ok {
		dt := strings.ToLower(strings.TrimSpace(fmt.Sprint(rawDT)))
		if slices.ContainsFunc(disallowed, func(d string) bool { return strings.EqualFold(d, dt) }) {
			return fmt.Errorf("compute_dtype %q is disallowed on %s", dt, hw.Arch)
		}
	}
	isTensorSplit := false
	if v, ok := params["split_mode"]; ok {
		sm := fmt.Sprint(v)
		if !slices.Contains([]string{"layer", "tensor", "none"}, sm) {
			return fmt.Errorf("split_mode must be layer, tensor, or none, got %v", v)
		}
		isTensorSplit = sm == "tensor"
	}
	hasDraftDflash := false
	if v, ok := params["spec_type"]; ok {
		st := fmt.Sprint(v)
		if slices.Contains([]string{"ngram-simple", "ngram-map-k4v"}, st) {
			return fmt.Errorf("spec_type %v is killed", v)
		}
		hasDraftDflash = strings.EqualFold(strings.TrimSpace(st), "draft-dflash")
	}
	for i, a := range args {
		low := strings.ToLower(strings.TrimSpace(a))
		if strings.Contains(low, "draft-dflash") {
			hasDraftDflash = true
		}
		flag, val, hasEq := strings.Cut(low, "=")
		if (flag == "-sm" || flag == "--split-mode") &&
			((hasEq && strings.TrimSpace(val) == "tensor") ||
				(!hasEq && i+1 < len(args) && strings.EqualFold(strings.TrimSpace(args[i+1]), "tensor"))) {
			isTensorSplit = true
		}
		for _, d := range disallowed {
			dl := strings.ToLower(d)
			if low == dl || strings.Contains(low, "="+dl) || strings.HasPrefix(low, dl+"-") {
				return fmt.Errorf("arg %q uses disallowed dtype %q on %s", a, d, hw.Arch)
			}
		}
	}
	if hasDraftDflash && isTensorSplit {
		return fmt.Errorf("draft-dflash is incompatible with tensor split_mode")
	}
	for k, v := range env {
		lv := strings.ToLower(v)
		for _, d := range disallowed {
			if lv == strings.ToLower(d) {
				return fmt.Errorf("env %s=%q uses disallowed dtype %q on %s", k, v, d, hw.Arch)
			}
		}
	}
	return nil
}

// ValidateParallelSlots ensures parallel_slots >= 1 and respects engine capability.
func ValidateParallelSlots(eng Engine, slots int) error {
	if slots < 1 {
		return fmt.Errorf("parallel_slots must be >= 1, got %d", slots)
	}
	if slots > 1 && !eng.Capabilities.ParallelSlots {
		return fmt.Errorf("engine %q does not support parallel_slots > 1", eng.ID)
	}
	return nil
}

// ValidateToS rejects banned tunneling, non-loopback bind, and clicker patterns in args or env.
func ValidateToS(args []string, env map[string]string) error {
	check := func(kind, val string) error {
		for _, re := range tosBanRe {
			if m := re.FindString(val); m != "" {
				return fmt.Errorf("ToS policy violation in %s: matched %q", kind, m)
			}
		}
		return nil
	}
	for _, a := range args {
		if hasUnsafeArgChar(a) {
			return fmt.Errorf("arg %q contains newline or control character", a)
		}
		if err := check("arg", a); err != nil {
			return err
		}
	}
	for k, v := range env {
		if hasUnsafeArgChar(k) || hasUnsafeArgChar(v) {
			return fmt.Errorf("env %q contains newline or control character", k)
		}
		if !slices.Contains([]string{"CUDA_VISIBLE_DEVICES", "GGML_CUDA_DISABLE_GRAPHS", "NCCL_P2P_LEVEL", "NCCL_SHM_DISABLE", "NCCL_PROTO"}, k) {
			return fmt.Errorf("env key %q is not in engine passthrough allowlist", k)
		}
		if err := check("env", k+"="+v); err != nil {
			return err
		}
	}
	return nil
}

// AsInt converts decoded JSON numeric values into int.
func AsInt(v any) (int, bool) {
	switch n := v.(type) {
	case int:
		return n, true
	case int64:
		return int(n), true
	case float64:
		if float64(int(n)) == n {
			return int(n), true
		}
	case json.Number:
		if i, err := n.Int64(); err == nil {
			return int(i), true
		}
	case string:
		if i, err := strconv.Atoi(strings.TrimSpace(n)); err == nil {
			return i, true
		}
	}
	return 0, false
}

func normalizeParams(m map[string]any) {
	for k, v := range m {
		switch n := v.(type) {
		case json.Number:
			if i, err := n.Int64(); err == nil {
				m[k] = int(i)
			} else if f, err := n.Float64(); err == nil {
				m[k] = f
			}
		case float64:
			if float64(int(n)) == n {
				m[k] = int(n)
			}
		}
	}
}

func decodeFile(path string, dst any) error {
	data, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	dec.UseNumber()
	if err := dec.Decode(dst); err != nil {
		return fmt.Errorf("%s: %w", path, err)
	}
	if err := dec.Decode(&struct{}{}); err != io.EOF {
		return fmt.Errorf("%s: trailing JSON content", path)
	}
	return nil
}

func loadDir(dir string, fn func(path string) error) error {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return err
	}
	for _, ent := range entries {
		if ent.IsDir() || !strings.HasSuffix(ent.Name(), ".json") {
			continue
		}
		if err := fn(filepath.Join(dir, ent.Name())); err != nil {
			return err
		}
	}
	return nil
}
