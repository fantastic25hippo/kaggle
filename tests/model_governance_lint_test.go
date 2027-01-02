package tests

import (
	"encoding/json"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"testing"
)

const (
	engineRegistryRel  = "t4x2-kaggle-engine/models/registry.cpp"
	engineHooksPatch   = "t4x2-kaggle-engine/patches/ggml_t4x2_hooks.patch"
	engineModelsPrefix = "t4x2-kaggle-engine/models/"
)

var (
	patchArchCaseRe    = regexp.MustCompile(`^case\s+LLM_ARCH_[A-Z0-9_]+\s*:(\s*//.*)?$`)
	patchArchBoolRe    = regexp.MustCompile(`^const\s+bool\s+is_[a-z0-9_]+\s*=\s*.*LLM_ARCH_[A-Z0-9_]+\s*;$`)
	patchArchIfRe      = regexp.MustCompile(`^if\s*\(\s*is_nemochonk\s*\)\s*\{$`)
	patchArchCommentRe = regexp.MustCompile(`^//\s*T4X2:\s*NemoChonk\s+TP=2\s+split\s+rules\.$`)
)

func loadModelConfigIDs(t *testing.T, root string) []string {
	t.Helper()
	seen := map[string]bool{}
	modelsDir := filepath.Join(root, "configs", "models")
	err := filepath.WalkDir(modelsDir, func(path string, d fs.DirEntry, werr error) error {
		if werr != nil || d.IsDir() || !strings.HasSuffix(path, ".json") {
			return werr
		}
		raw, rerr := os.ReadFile(path)
		if rerr != nil {
			return rerr
		}
		var cfg struct {
			ID string `json:"id"`
		}
		if jerr := json.Unmarshal(raw, &cfg); jerr != nil {
			return fmt.Errorf("parse %s: %w", path, jerr)
		}
		if id := strings.ToLower(strings.TrimSpace(cfg.ID)); id != "" {
			seen[id] = true
		}
		return nil
	})
	if err != nil {
		t.Fatalf("walk configs/models: %v", err)
	}
	ids := make([]string, 0, len(seen))
	for id := range seen {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	return ids
}

func discoverPluginArches(root string) (map[string]bool, error) {
	modelsDir := filepath.Join(root, "t4x2-kaggle-engine", "models")
	entries, err := os.ReadDir(modelsDir)
	if err != nil {
		return nil, err
	}
	arches := map[string]bool{}
	for _, ent := range entries {
		if !ent.IsDir() {
			continue
		}
		arch := ent.Name()
		pluginHeader := filepath.Join(modelsDir, arch, arch+"_plugin.hpp")
		if _, statErr := os.Stat(pluginHeader); statErr == nil {
			arches[arch] = true
		}
	}
	return arches, nil
}

func isEngineModelGovernanceTarget(rel string) bool {
	slash := filepath.ToSlash(rel)
	base := filepath.Base(slash)
	if strings.HasPrefix(slash, ".git/") ||
		(strings.HasPrefix(base, "test_") && strings.HasSuffix(base, ".cpp")) ||
		strings.HasSuffix(base, "_test.cpp") {
		return false
	}
	if slash == engineRegistryRel {
		return true
	}
	if strings.HasPrefix(slash, engineModelsPrefix) {
		return false
	}
	if strings.HasPrefix(slash, "t4x2-kaggle-engine/patches/") && strings.HasSuffix(slash, ".patch") {
		return true
	}
	for _, prefix := range []string{
		"t4x2-kaggle-engine/src/",
		"t4x2-kaggle-engine/runtime/",
		"t4x2-kaggle-engine/obs/",
	} {
		if strings.HasPrefix(slash, prefix) {
			switch filepath.Ext(slash) {
			case ".cpp", ".hpp", ".c", ".h", ".cu", ".in":
				return true
			}
		}
	}
	return false
}

func isAllowlistedRegistryLine(trimmed string, pluginArches map[string]bool) bool {
	for arch := range pluginArches {
		if trimmed == fmt.Sprintf(`#include "%s/%s_plugin.hpp"`, arch, arch) {
			return true
		}
		factoryRe := regexp.MustCompile(`^\{\s*"` + regexp.QuoteMeta(arch) + `"\s*,\s*&make_` + regexp.QuoteMeta(arch) + `_descriptor\s*\},?$`)
		if factoryRe.MatchString(trimmed) {
			return true
		}
	}
	return false
}

func isAllowlistedPatchLine(rel, addedText string) bool {
	if rel != engineHooksPatch {
		return false
	}
	trimmed := strings.TrimSpace(addedText)
	return patchArchCaseRe.MatchString(trimmed) ||
		patchArchBoolRe.MatchString(trimmed) ||
		patchArchIfRe.MatchString(trimmed) ||
		patchArchCommentRe.MatchString(trimmed)
}

func compileCaseInsensitivePatterns(tokens []string) []*regexp.Regexp {
	patterns := make([]*regexp.Regexp, 0, len(tokens))
	for _, tok := range tokens {
		patterns = append(patterns, regexp.MustCompile(`(?i)`+regexp.QuoteMeta(tok)))
	}
	return patterns
}

func scanEngineModelGovernance(root string, relFiles, tokens, configIDs []string, pluginArches map[string]bool) ([]string, int) {
	tokenPatterns := compileCaseInsensitivePatterns(tokens)
	idPatterns := compileCaseInsensitivePatterns(configIDs)

	var errs []string
	scanned := 0
	for _, rawRel := range relFiles {
		rel := filepath.ToSlash(rawRel)
		if !isEngineModelGovernanceTarget(rel) {
			continue
		}
		data, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(rel)))
		if err != nil {
			errs = append(errs, fmt.Sprintf("read %s: %v", rel, err))
			continue
		}
		scanned++
		lines := strings.Split(string(data), "\n")
		isPatch := strings.HasPrefix(rel, "t4x2-kaggle-engine/patches/") && strings.HasSuffix(rel, ".patch")
		isRegistry := rel == engineRegistryRel

		for idx, line := range lines {
			lineNo := idx + 1
			if isPatch {
				if !strings.HasPrefix(line, "+") || strings.HasPrefix(line, "+++") {
					continue
				}
				added := strings.TrimPrefix(line, "+")
				matchedID := false
				for _, re := range idPatterns {
					if loc := re.FindString(added); loc != "" {
						errs = append(errs, fmt.Sprintf("hardcoded model config ID in %s:%d: matched %q", rel, lineNo, loc))
						matchedID = true
					}
				}
				if matchedID || isAllowlistedPatchLine(rel, added) {
					continue
				}
				for _, re := range tokenPatterns {
					if loc := re.FindString(added); loc != "" {
						errs = append(errs, fmt.Sprintf("hardcoded model token in %s:%d: matched %q", rel, lineNo, loc))
					}
				}
				continue
			}

			if isRegistry && isAllowlistedRegistryLine(strings.TrimSpace(line), pluginArches) {
				continue
			}
			for _, re := range tokenPatterns {
				if loc := re.FindString(line); loc != "" {
					errs = append(errs, fmt.Sprintf("hardcoded model token in %s:%d: matched %q", rel, lineNo, loc))
				}
			}
		}
	}
	return errs, scanned
}

func TestEngineModelGovernance(t *testing.T) {
	t.Parallel()
	root := repoRoot(t)
	tokens := loadModelTokens(t, root)
	configIDs := loadModelConfigIDs(t, root)
	pluginArches, err := discoverPluginArches(root)
	if err != nil {
		t.Fatalf("discover plugin arches: %v", err)
	}
	if !pluginArches["nemochonk"] || !pluginArches["qwen35moe"] {
		t.Fatalf("expected nemochonk and qwen35moe plugin directories, got %v", pluginArches)
	}

	errs, scanned := scanEngineModelGovernance(root, trackedFiles(t, root), tokens, configIDs, pluginArches)
	if scanned == 0 {
		t.Fatal("expected to scan at least one C++ engine source/patch/registry file")
	}
	if len(errs) != 0 {
		t.Fatalf("engine model governance violations:\n%s", strings.Join(errs, "\n"))
	}
}

func TestEngineModelGovernanceTargetsAndFixtures(t *testing.T) {
	t.Parallel()
	root := repoRoot(t)
	tokens := loadModelTokens(t, root)
	configIDs := loadModelConfigIDs(t, root)
	pluginArches := map[string]bool{"nemochonk": true, "qwen35moe": true}

	// Verify exclusions: C++ tests and models/<arch>/ plugin directories.
	for _, excluded := range []string{
		"t4x2-kaggle-engine/obs/tests/test_obs.cpp",
		"t4x2-kaggle-engine/runtime/tests/foo_test.cpp",
		"t4x2-kaggle-engine/models/nemochonk/nemochonk_plugin.cpp",
		"t4x2-kaggle-engine/models/qwen35moe/qwen35moe_plugin.hpp",
	} {
		if isEngineModelGovernanceTarget(excluded) {
			t.Fatalf("expected %s to be excluded from model-agnostic scan", excluded)
		}
	}

	// Negative fixtures across src/, runtime/, obs/, patches/, and models/registry.cpp.
	negCases := []struct {
		name    string
		rel     string
		content string
		wantSub string
	}{
		{
			name:    "src hardcoded model token",
			rel:     "t4x2-kaggle-engine/src/t4x2_engine_main.cpp",
			content: "const char * model = \"nemochonk\";\n",
			wantSub: "t4x2-kaggle-engine/src/t4x2_engine_main.cpp:1",
		},
		{
			name:    "runtime hardcoded model token",
			rel:     "t4x2-kaggle-engine/runtime/capacity_planner.cpp",
			content: "// special case for muse-glimmer\n",
			wantSub: "t4x2-kaggle-engine/runtime/capacity_planner.cpp:1",
		},
		{
			name:    "obs hardcoded model token",
			rel:     "t4x2-kaggle-engine/obs/telemetry.cpp",
			content: "if (family == \"mellum\") return 1;\n",
			wantSub: "t4x2-kaggle-engine/obs/telemetry.cpp:1",
		},
		{
			name:    "patch hardcoded config ID in hooks patch",
			rel:     engineHooksPatch,
			content: "+++ b/src/llama-arch.cpp\n+const char * id = \"qwen3.6-35b-a3b-ud-q4km\";\n",
			wantSub: engineHooksPatch + ":2",
		},
		{
			name:    "patch config ID on LLM_ARCH line",
			rel:     engineHooksPatch,
			content: "+        case LLM_ARCH_NEMOCHONK: // qwen3.6-35b-a3b-ud-q4km\n",
			wantSub: engineHooksPatch + ":1",
		},
		{
			name:    "patch non-allowlisted model token in hooks patch",
			rel:     engineHooksPatch,
			content: "+        if (name == \"nemochonk\") return true;\n",
			wantSub: engineHooksPatch + ":1",
		},
		{
			name:    "patch LLM_ARCH hook outside ggml_t4x2_hooks.patch",
			rel:     "t4x2-kaggle-engine/patches/other.patch",
			content: "+        case LLM_ARCH_NEMOCHONK:\n",
			wantSub: "t4x2-kaggle-engine/patches/other.patch:1",
		},
		{
			name:    "registry non-factory model logic",
			rel:     engineRegistryRel,
			content: "if (arch == \"nemochonk\") { return nullptr; }\n",
			wantSub: engineRegistryRel + ":1",
		},
		{
			name:    "registry include for non-existent plugin dir",
			rel:     engineRegistryRel,
			content: "#include \"mellum/mellum_plugin.hpp\"\n",
			wantSub: engineRegistryRel + ":1",
		},
	}

	for _, tc := range negCases {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			full := filepath.Join(dir, filepath.FromSlash(tc.rel))
			if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(full, []byte(tc.content), 0o644); err != nil {
				t.Fatal(err)
			}
			errs, scanned := scanEngineModelGovernance(dir, []string{tc.rel}, tokens, configIDs, pluginArches)
			if scanned != 1 {
				t.Fatalf("expected scanned=1 for %s, got %d", tc.rel, scanned)
			}
			joined := strings.Join(errs, "\n")
			if len(errs) == 0 || !strings.Contains(joined, tc.wantSub) {
				t.Fatalf("expected violation containing %q, got %v", tc.wantSub, errs)
			}
		})
	}

	// Positive control: allowlisted registry lines and upstream LLM_ARCH_* hook lines pass.
	dir := t.TempDir()
	posFiles := map[string]string{
		engineRegistryRel: "#include \"nemochonk/nemochonk_plugin.hpp\"\n        { \"nemochonk\", &make_nemochonk_descriptor },\n",
		engineHooksPatch: strings.Join([]string{
			"+++ b/src/llama-arch.cpp",
			"-        case LLM_ARCH_NEMOCHONK:",
			"         case LLM_ARCH_MELLUM: // context line",
			"+        case LLM_ARCH_NEMOCHONK: // T4X2: enable SPLIT_MODE_TENSOR",
			"+    const bool is_nemochonk = ud->model->arch == LLM_ARCH_NEMOCHONK;",
			"+        if (is_nemochonk) {",
			"+            // T4X2: NemoChonk TP=2 split rules.",
		}, "\n") + "\n",
		"t4x2-kaggle-engine/models/nemochonk/nemochonk_plugin.cpp": "const char * arch = \"nemochonk\";\n",
		"t4x2-kaggle-engine/obs/tests/test_obs.cpp":                "const char * m = \"qwen36\";\n",
	}
	rels := make([]string, 0, len(posFiles))
	for rel, content := range posFiles {
		full := filepath.Join(dir, filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(full, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
		rels = append(rels, rel)
	}
	if errs, _ := scanEngineModelGovernance(dir, rels, tokens, configIDs, pluginArches); len(errs) != 0 {
		t.Fatalf("positive fixture falsely flagged:\n%s", strings.Join(errs, "\n"))
	}
}
