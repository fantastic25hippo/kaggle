package tests

import (
	"bytes"
	"encoding/json"
	"fmt"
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

	// Zero .py files repo-wide (zero carve-outs; PR-4b cutover after
	// live T4x2 A/B parity) & per-file raw line ceiling for every
	// .go file, test files included.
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

	// Zero supervisor.sh and zero cmd/kgrun/stop_scripts.go (kgrun-vm is the single on-VM control plane).
	for _, deleted := range []string{
		filepath.Join(root, "internal", "supervisor", "supervisor.sh"),
		filepath.Join(root, "cmd", "kgrun", "stop_scripts.go"),
	} {
		if _, err := os.Stat(deleted); !os.IsNotExist(err) {
			t.Fatalf("%s must not exist (replaced by kgrun-vm)", deleted)
		}
	}

	// File-backed stderr invariant in kgrun-vm supervise start (never attach engine stderr to a pipe).
	vmStartPath := filepath.Join(root, "cmd", "kgrun-vm", "supervise_start.go")
	vmStartBytes, err := os.ReadFile(vmStartPath)
	if err != nil {
		t.Fatalf("read %s: %v", vmStartPath, err)
	}
	vmStartSrc := string(vmStartBytes)
	if !strings.Contains(vmStartSrc, "engine.stderr.log") || !strings.Contains(vmStartSrc, "engCmd.Stderr = errFile") {
		t.Fatalf("cmd/kgrun-vm/supervise_start.go must redirect engine stderr to file-backed engine.stderr.log")
	}
	if strings.Contains(vmStartSrc, "StderrPipe") || strings.Contains(vmStartSrc, "StdoutPipe") {
		t.Fatalf("cmd/kgrun-vm/supervise_start.go must never attach engine stdout/stderr to a pipe")
	}

	// Driver 580.178.04 negative assertion: forbid deprecated nvidia-smi fields in non-test supervisor/collect/kgrun-vm files.
	deprecatedSMI := []*regexp.Regexp{
		regexp.MustCompile(`clocks\.current\.mem\b`),
		regexp.MustCompile(`clocks\.max\.mem\b`),
		regexp.MustCompile(`clocks_throttle_reasons\.`),
	}
	for _, subDir := range []string{
		filepath.Join(root, "internal", "supervisor"),
		filepath.Join(root, "internal", "collect"),
		filepath.Join(root, "cmd", "kgrun-vm"),
	} {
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
	cliGo, err := os.ReadFile(filepath.Join(root, "cmd", "kgrun", "cli.go"))
	if err != nil {
		t.Fatalf("read cmd/kgrun/cli.go: %v", err)
	}
	if !strings.Contains(string(cliGo), `"status"`) || !strings.Contains(string(cliGo), "runStatus") {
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
	// (local-link resolution and doc index live in TestAllMarkdownLocalLinksAndIndex).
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

var mdLocalLinkRe = regexp.MustCompile(`\[[^\]]+\]\(([^)]+)\)`)

func checkMarkdownLocalLinksAndIndex(root string, mdRelPaths []string) []string {
	var errs []string
	readmeLinked := map[string]bool{}

	for _, rel := range mdRelPaths {
		normRel := filepath.ToSlash(filepath.Clean(filepath.FromSlash(rel)))
		absFile := filepath.Join(root, filepath.FromSlash(normRel))
		data, err := os.ReadFile(absFile)
		if err != nil {
			errs = append(errs, fmt.Sprintf("read %s: %v", normRel, err))
			continue
		}
		fileDir := filepath.Dir(absFile)
		for _, m := range mdLocalLinkRe.FindAllStringSubmatch(string(data), -1) {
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
			resolved := filepath.Join(fileDir, filepath.FromSlash(target))
			if _, err := os.Stat(resolved); err != nil {
				errs = append(errs, fmt.Sprintf("%s broken local link %q: %v", normRel, m[1], err))
				continue
			}
			if normRel == "README.md" {
				if relTarget, err := filepath.Rel(root, resolved); err == nil {
					readmeLinked[filepath.ToSlash(filepath.Clean(relTarget))] = true
				}
			}
		}
	}

	for _, rel := range mdRelPaths {
		normRel := filepath.ToSlash(filepath.Clean(filepath.FromSlash(rel)))
		if normRel == "README.md" {
			continue
		}
		if !readmeLinked[normRel] {
			errs = append(errs, fmt.Sprintf("README.md missing index link for %s", normRel))
		}
	}
	return errs
}

func TestAllMarkdownLocalLinksAndIndex(t *testing.T) {
	t.Parallel()
	root := repoRoot(t)
	mdFiles := trackedMarkdownFiles(t, root)
	if errs := checkMarkdownLocalLinksAndIndex(root, mdFiles); len(errs) != 0 {
		t.Fatalf("markdown link/index check failed:\n%s", strings.Join(errs, "\n"))
	}

	// Negative fixture 1: broken relative link in a nested Markdown file.
	dir := t.TempDir()
	if err := os.MkdirAll(filepath.Join(dir, "docs"), 0o755); err != nil {
		t.Fatal(err)
	}
	docLintWrite(t, dir, "README.md", "[guide](docs/guide.md)\n")
	docLintWrite(t, filepath.Join(dir, "docs"), "guide.md", "[missing](../nope.md#sec)\n")
	errs := checkMarkdownLocalLinksAndIndex(dir, []string{"README.md", "docs/guide.md"})
	if !strings.Contains(strings.Join(errs, "\n"), "docs/guide.md broken local link \"../nope.md#sec\"") {
		t.Fatalf("broken nested link: expected failure, got %v", errs)
	}

	// Negative fixture 2: unindexed Markdown file.
	docLintWrite(t, filepath.Join(dir, "docs"), "guide.md", "[ext](https://example.com) [mail](mailto:a@b.c) [top](#top) [root](../README.md?v=1#top)\n")
	docLintWrite(t, filepath.Join(dir, "docs"), "orphan.md", "# Orphan\n")
	errs = checkMarkdownLocalLinksAndIndex(dir, []string{"README.md", "docs/guide.md", "docs/orphan.md"})
	if !strings.Contains(strings.Join(errs, "\n"), "README.md missing index link for docs/orphan.md") {
		t.Fatalf("unindexed doc: expected failure, got %v", errs)
	}

	// Positive control: all docs indexed and all links valid (including external/anchor/query/fragment).
	if errs := checkMarkdownLocalLinksAndIndex(dir, []string{"README.md", "docs/guide.md"}); len(errs) != 0 {
		t.Fatalf("valid fixture failed: %v", errs)
	}
}
