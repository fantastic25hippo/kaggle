package tests

import (
	"bytes"
	"encoding/json"
	"go/ast"
	"go/parser"
	"go/token"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"
)

func TestRepoHygiene(t *testing.T) {
	t.Parallel()
	root := repoRoot(t)

	// Zero .py files (outside the engine verifier scripts) & per-file raw
	// line ceiling for every .go file, test files included.
	err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			if d.Name() == ".git" {
				return filepath.SkipDir
			}
			return nil
		}
		if strings.HasSuffix(path, ".py") {
			// Scoped exception: the t4x2 engine's fail-closed verifier and its
			// unit tests are Python by design (scripts/verify_e2e.py,
			// scripts/test_verify_e2e.py). Zero .py everywhere else.
			rel, _ := filepath.Rel(root, path)
			if strings.HasPrefix(rel, "t4x2-kaggle-engine/scripts/") {
				return nil
			}
			t.Fatalf("forbidden Python file: %s", path)
		}
		if strings.HasSuffix(path, ".go") {
			data, err := os.ReadFile(path)
			if err != nil {
				return err
			}
			// Raw newline count matching wc -l; no global budget.
			if lineCount := bytes.Count(data, []byte("\n")); lineCount > 500 {
				rel, _ := filepath.Rel(root, path)
				t.Fatalf("Go file %s has %d raw lines (max 500)", rel, lineCount)
			}
		}
		return nil
	})
	if err != nil {
		t.Fatalf("walk hygiene: %v", err)
	}

	// kaggle/*.sh <= 300 AND combined with supervisor.sh <= 285; zero awk JSON parsers.
	maxKaggleShLOC := 300
	shFiles, _ := filepath.Glob(filepath.Join(root, "kaggle", "*.sh"))
	awkJSONRe := regexp.MustCompile(`(?m)\bawk\b.*json|json.*\bawk\b`)
	totalShLOC := 0
	for _, p := range shFiles {
		data, err := os.ReadFile(p)
		if err != nil {
			t.Fatalf("read %s: %v", p, err)
		}
		src := string(data)
		totalShLOC += strings.Count(strings.TrimRight(src, "\n"), "\n") + 1
		if awkJSONRe.MatchString(src) {
			t.Fatalf("%s must not parse JSON with awk", p)
		}
	}
	if totalShLOC > maxKaggleShLOC {
		t.Fatalf("kaggle/*.sh LOC %d exceeds budget %d", totalShLOC, maxKaggleShLOC)
	}

	// Embedded supervisor script invariants: <= 285 lines, combined <= 285, zero awk JSON parsers, file-backed stderr.
	supPath := filepath.Join(root, "internal", "supervisor", "supervisor.sh")
	supData, err := os.ReadFile(supPath)
	if err != nil {
		t.Fatalf("read %s: %v", supPath, err)
	}
	supSrc := string(supData)
	supLines := strings.Count(strings.TrimRight(supSrc, "\n"), "\n") + 1
	if supLines > 285 {
		t.Fatalf("internal/supervisor/supervisor.sh has %d lines (max 285)", supLines)
	}
	if totalShLOC+supLines > 285 {
		t.Fatalf("combined kaggle/*.sh + supervisor.sh LOC %d exceeds budget 285", totalShLOC+supLines)
	}
	if awkJSONRe.MatchString(supSrc) {
		t.Fatalf("internal/supervisor/supervisor.sh must not parse JSON with awk")
	}
	if !strings.Contains(supSrc, `2>>"$ENGINE_ERR"`) && !strings.Contains(supSrc, `2>"$ENGINE_ERR"`) {
		t.Fatalf("internal/supervisor/supervisor.sh must redirect engine stderr to a file")
	}

	// Driver 580.178.04 negative assertion: forbid deprecated nvidia-smi fields in non-test supervisor/collect files.
	deprecatedSMI := []*regexp.Regexp{
		regexp.MustCompile(`clocks\.current\.mem\b`),
		regexp.MustCompile(`clocks\.max\.mem\b`),
		regexp.MustCompile(`clocks_throttle_reasons\.`),
	}
	for _, sub := range []string{"supervisor", "collect"} {
		subDir := filepath.Join(root, "internal", sub)
		_ = filepath.WalkDir(subDir, func(path string, d fs.DirEntry, err error) error {
			if err != nil || d.IsDir() || strings.HasSuffix(path, "_test.go") {
				return nil
			}
			data, rerr := os.ReadFile(path)
			if rerr != nil {
				return rerr
			}
			for _, re := range deprecatedSMI {
				if loc := re.Find(data); loc != nil {
					t.Errorf("deprecated nvidia-smi field %q in %s", string(loc), path)
				}
			}
			return nil
		})
	}

	// Inline Python probe literal cap: <= 25 lines per Python probe string literal in non-test *.go (PR-3 live gate: lean CUDA-only ctypes probe verified; cuda_probe.c skipped, see KAGGLE_DISCOVERY_LOG.md).
	const maxInlinePyLines = 25
	fset := token.NewFileSet()
	pyProbeMarker := regexp.MustCompile(`(?m)\b(import\s+(torch|os|sys|json|ctypes|resource|mmap|subprocess|time)|from\s+\w+\s+import|torch\.cuda|can_device_access_peer)\b`)
	err = filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			if d != nil && d.IsDir() && d.Name() == ".git" {
				return filepath.SkipDir
			}
			return err
		}
		if !strings.HasSuffix(path, ".go") || strings.HasSuffix(path, "_test.go") {
			return nil
		}
		fileAST, parseErr := parser.ParseFile(fset, path, nil, 0)
		if parseErr != nil {
			return parseErr
		}
		ast.Inspect(fileAST, func(n ast.Node) bool {
			lit, ok := n.(*ast.BasicLit)
			if !ok || lit.Kind != token.STRING {
				return true
			}
			val, unqErr := strconv.Unquote(lit.Value)
			if unqErr != nil {
				return true
			}
			if !pyProbeMarker.MatchString(val) {
				return true
			}
			lineCount := strings.Count(strings.TrimRight(val, "\n"), "\n") + 1
			if lineCount > maxInlinePyLines {
				pos := fset.Position(lit.Pos())
				t.Errorf("inline Python probe literal at %s:%d has %d lines (max %d)", path, pos.Line, lineCount, maxInlinePyLines)
			}
			return true
		})
		return nil
	})
	if err != nil {
		t.Fatalf("walk inline python check: %v", err)
	}

	// Zero external dependencies in go.mod
	goMod, err := os.ReadFile(filepath.Join(root, "go.mod"))
	if err != nil {
		t.Fatalf("read go.mod: %v", err)
	}
	if strings.Contains(string(goMod), "require") {
		t.Fatalf("go.mod must have zero external dependencies")
	}

	// AGENTS.md line count <= 15
	agents, err := os.ReadFile(filepath.Join(root, "AGENTS.md"))
	if err != nil {
		t.Fatalf("read AGENTS.md: %v", err)
	}
	lines := strings.Count(strings.TrimRight(string(agents), "\n"), "\n") + 1
	if lines > 15 {
		t.Fatalf("AGENTS.md has %d lines (max 15)", lines)
	}

	// Kept invariants: `kgrun status` command exists and the b13710 engine
	// config is present and self-identifying.
	mainGo, err := os.ReadFile(filepath.Join(root, "cmd", "kgrun", "main.go"))
	if err != nil {
		t.Fatalf("read cmd/kgrun/main.go: %v", err)
	}
	if !strings.Contains(string(mainGo), `case "status":`) {
		t.Fatalf("cmd/kgrun must keep the status command")
	}
	engineJSON, err := os.ReadFile(filepath.Join(root, "configs", "engines", "llamacpp-t4-b13710.json"))
	if err != nil {
		t.Fatalf("read configs/engines/llamacpp-t4-b13710.json: %v", err)
	}
	var engineCfg map[string]any
	if err := json.Unmarshal(engineJSON, &engineCfg); err != nil {
		t.Fatalf("parse configs/engines/llamacpp-t4-b13710.json: %v", err)
	}
	if engineCfg["id"] != "llamacpp-t4-b13710" {
		t.Fatalf("configs/engines/llamacpp-t4-b13710.json id=%v, want llamacpp-t4-b13710", engineCfg["id"])
	}

	// README.md <= 25 lines, 1:1 cmd/* & internal/* parity
	// (local-link resolution lives in TestReadmeLocalLinks).
	readmeBytes, err := os.ReadFile(filepath.Join(root, "README.md"))
	if err != nil {
		t.Fatalf("read README.md: %v", err)
	}
	readmeText := string(readmeBytes)
	readmeLines := strings.Count(strings.TrimRight(readmeText, "\n"), "\n") + 1
	if readmeLines > 25 {
		t.Fatalf("README.md has %d lines (max 25)", readmeLines)
	}

	diskDirs := map[string]bool{}
	for _, top := range []string{"cmd", "internal"} {
		entries, err := os.ReadDir(filepath.Join(root, top))
		if err != nil {
			t.Fatalf("read dir %s: %v", top, err)
		}
		for _, e := range entries {
			if e.IsDir() {
				diskDirs[top+"/"+e.Name()] = true
			}
		}
	}
	readmePkgRe := regexp.MustCompile(`\b(cmd|internal)/([a-zA-Z0-9._-]+)`)
	readmeDirs := map[string]bool{}
	for _, m := range readmePkgRe.FindAllStringSubmatch(readmeText, -1) {
		readmeDirs[m[1]+"/"+m[2]] = true
	}
	for d := range diskDirs {
		if !readmeDirs[d] {
			t.Errorf("README.md missing top-level package directory %s", d)
		}
	}
	for d := range readmeDirs {
		if !diskDirs[d] {
			t.Errorf("README.md lists non-existent package directory %s", d)
		}
	}
}

func TestReadmeLocalLinks(t *testing.T) {
	t.Parallel()
	root := repoRoot(t)
	readmeBytes, err := os.ReadFile(filepath.Join(root, "README.md"))
	if err != nil {
		t.Fatalf("read README.md: %v", err)
	}
	mdLinkRe := regexp.MustCompile(`\[[^\]]+\]\(([^)]+)\)`)
	for _, m := range mdLinkRe.FindAllStringSubmatch(string(readmeBytes), -1) {
		target := strings.TrimSpace(m[1])
		if target == "" || strings.HasPrefix(target, "http://") || strings.HasPrefix(target, "https://") ||
			strings.HasPrefix(target, "#") || strings.HasPrefix(target, "mailto:") {
			continue
		}
		if idx := strings.IndexByte(target, '#'); idx >= 0 {
			target = target[:idx]
		}
		if idx := strings.IndexByte(target, '?'); idx >= 0 {
			target = target[:idx]
		}
		if target == "" {
			continue
		}
		if _, err := os.Stat(filepath.Join(root, filepath.FromSlash(target))); err != nil {
			t.Errorf("README.md broken local link %q: %v", m[1], err)
		}
	}
}
