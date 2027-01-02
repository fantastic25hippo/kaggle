package tests

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

type designCommitParityOptions struct {
	docPath      string
	defaultsPath string
	enginesDir   string
}

type defaultsEngineConfig struct {
	DefaultEngine string `json:"default_engine"`
}

type engineCommitConfig struct {
	Commit string `json:"commit"`
}

var designPinnedCommitRe = regexp.MustCompile(`llama\.cpp\s*@\s*([A-Za-z0-9._-]+)`)

// runDesignCommitParityLint verifies that DESIGN.md pins the exact upstream
// commit declared by configs/defaults.json -> configs/engines/<default_engine>.json.
func runDesignCommitParityLint(root string, opts designCommitParityOptions) []string {
	docPath := opts.docPath
	if docPath == "" {
		docPath = filepath.Join(root, "t4x2-kaggle-engine", "DESIGN.md")
	}
	defaultsPath := opts.defaultsPath
	if defaultsPath == "" {
		defaultsPath = filepath.Join(root, "configs", "defaults.json")
	}
	enginesDir := opts.enginesDir
	if enginesDir == "" {
		enginesDir = filepath.Join(root, "configs", "engines")
	}

	defaultsBytes, err := os.ReadFile(defaultsPath)
	if err != nil {
		return []string{fmt.Sprintf("design_parity_lint: read defaults %s: %v", defaultsPath, err)}
	}
	var defaults defaultsEngineConfig
	if err := json.Unmarshal(defaultsBytes, &defaults); err != nil {
		return []string{fmt.Sprintf("design_parity_lint: parse defaults %s: %v", defaultsPath, err)}
	}
	engineID := strings.TrimSpace(defaults.DefaultEngine)
	if engineID == "" {
		return []string{fmt.Sprintf("design_parity_lint: empty default_engine in %s", defaultsPath)}
	}

	enginePath := filepath.Join(enginesDir, engineID+".json")
	engineBytes, err := os.ReadFile(enginePath)
	if err != nil {
		return []string{fmt.Sprintf("design_parity_lint: read engine config %s: %v", enginePath, err)}
	}
	var engine engineCommitConfig
	if err := json.Unmarshal(engineBytes, &engine); err != nil {
		return []string{fmt.Sprintf("design_parity_lint: parse engine config %s: %v", enginePath, err)}
	}
	expectedCommit := strings.TrimSpace(engine.Commit)
	if expectedCommit == "" {
		return []string{fmt.Sprintf("design_parity_lint: empty commit in %s", enginePath)}
	}

	docBytes, err := os.ReadFile(docPath)
	if err != nil {
		return []string{fmt.Sprintf("design_parity_lint: read doc %s: %v", docPath, err)}
	}
	docText := string(docBytes)

	var errs []string
	pins := designPinnedCommitRe.FindAllStringSubmatch(docText, -1)
	for _, m := range pins {
		got := m[1]
		if got != expectedCommit {
			errs = append(errs, fmt.Sprintf(
				"design_parity_lint: %s commit mismatch: got %q, want %q (from %s)",
				docPath, got, expectedCommit, enginePath,
			))
		}
	}
	if !strings.Contains(docText, expectedCommit) {
		if len(errs) == 0 {
			errs = append(errs, fmt.Sprintf(
				"design_parity_lint: %s missing pinned engine commit %q (from %s)",
				docPath, expectedCommit, enginePath,
			))
		}
	}
	return errs
}

func TestDesignDocCommitParity(t *testing.T) {
	t.Parallel()
	root := repoRoot(t)

	// Positive: real repository DESIGN.md matches configs/defaults.json -> configs/engines/<default_engine>.json.
	if errs := runDesignCommitParityLint(root, designCommitParityOptions{}); len(errs) != 0 {
		t.Fatalf("real DESIGN.md commit parity failed: %v", errs)
	}

	dir := t.TempDir()
	enginesDir := filepath.Join(dir, "engines")
	if err := os.MkdirAll(enginesDir, 0o755); err != nil {
		t.Fatal(err)
	}

	const goodCommit = "7635c1fd4ea1183536bbefe7bf1f2d5aafafdad9"
	const altCommit = "deadbeef00112233445566778899aabbccddeeff"

	defaultsPath := docLintWrite(t, dir, "defaults.json", `{"default_engine":"llamacpp-test"}`)
	docLintWrite(t, enginesDir, "llamacpp-test.json", fmt.Sprintf(`{"id":"llamacpp-test","commit":%q}`, goodCommit))

	// Positive fixture: matching commit in temporary DESIGN.md.
	goodDoc := docLintWrite(t, dir, "good_DESIGN.md",
		fmt.Sprintf("# Design\n\nPinned upstream `ggml-org/llama.cpp @ %s` (`DOCUMENTED`).\n", goodCommit))
	if errs := runDesignCommitParityLint(root, designCommitParityOptions{
		docPath:      goodDoc,
		defaultsPath: defaultsPath,
		enginesDir:   enginesDir,
	}); len(errs) != 0 {
		t.Fatalf("positive fixture failed: %v", errs)
	}

	// Negative fixture 1: mismatched commit hash in DESIGN.md shows both actual and expected.
	badDoc := docLintWrite(t, dir, "bad_DESIGN.md",
		fmt.Sprintf("# Design\n\nPinned upstream `ggml-org/llama.cpp @ %s` (`DOCUMENTED`).\n", altCommit))
	errs := runDesignCommitParityLint(root, designCommitParityOptions{
		docPath:      badDoc,
		defaultsPath: defaultsPath,
		enginesDir:   enginesDir,
	})
	joined := strings.Join(errs, "\n")
	if !strings.Contains(joined, altCommit) || !strings.Contains(joined, goodCommit) {
		t.Fatalf("mismatched DESIGN.md commit: expected error with got %q and want %q, got %v", altCommit, goodCommit, errs)
	}

	// Negative fixture 2: missing commit pin in DESIGN.md fails with clear message.
	missingDoc := docLintWrite(t, dir, "missing_DESIGN.md", "# Design\n\nPinned upstream `ggml-org/llama.cpp`.\n")
	errs = runDesignCommitParityLint(root, designCommitParityOptions{
		docPath:      missingDoc,
		defaultsPath: defaultsPath,
		enginesDir:   enginesDir,
	})
	joined = strings.Join(errs, "\n")
	if !strings.Contains(joined, "missing pinned engine commit") || !strings.Contains(joined, goodCommit) {
		t.Fatalf("missing commit pin: expected missing-commit error with %q, got %v", goodCommit, errs)
	}

	// Negative fixture 3: engine JSON commit updated while DESIGN.md still cites old commit.
	bumpedDefaults := docLintWrite(t, dir, "defaults_bumped.json", `{"default_engine":"llamacpp-bumped"}`)
	docLintWrite(t, enginesDir, "llamacpp-bumped.json", fmt.Sprintf(`{"id":"llamacpp-bumped","commit":%q}`, altCommit))
	errs = runDesignCommitParityLint(root, designCommitParityOptions{
		docPath:      goodDoc,
		defaultsPath: bumpedDefaults,
		enginesDir:   enginesDir,
	})
	joined = strings.Join(errs, "\n")
	if !strings.Contains(joined, goodCommit) || !strings.Contains(joined, altCommit) {
		t.Fatalf("mismatched engine JSON commit: expected error with got %q and want %q, got %v", goodCommit, altCommit, errs)
	}

	// Negative fixture 4: empty default_engine or empty commit fails closed.
	emptyDefaults := docLintWrite(t, dir, "defaults_empty.json", `{"default_engine":""}`)
	errs = runDesignCommitParityLint(root, designCommitParityOptions{
		docPath:      goodDoc,
		defaultsPath: emptyDefaults,
		enginesDir:   enginesDir,
	})
	if !strings.Contains(strings.Join(errs, "\n"), "empty default_engine") {
		t.Fatalf("empty default_engine: expected failure, got %v", errs)
	}

	emptyCommitDefaults := docLintWrite(t, dir, "defaults_empty_commit.json", `{"default_engine":"llamacpp-empty"}`)
	docLintWrite(t, enginesDir, "llamacpp-empty.json", `{"id":"llamacpp-empty","commit":""}`)
	errs = runDesignCommitParityLint(root, designCommitParityOptions{
		docPath:      goodDoc,
		defaultsPath: emptyCommitDefaults,
		enginesDir:   enginesDir,
	})
	if !strings.Contains(strings.Join(errs, "\n"), "empty commit") {
		t.Fatalf("empty commit: expected failure, got %v", errs)
	}
}
