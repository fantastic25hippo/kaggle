package tests

import (
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"testing"
)

const (
	readmeMaxLines = 12
	readmeMaxBytes = 1400
)

var (
	readmeLongFlagRe  = regexp.MustCompile(`(?:^|[^A-Za-z0-9_-])--([a-z][a-z0-9-]*)`)
	readmeTableSepRe  = regexp.MustCompile(`(?m)^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$`)
	readmeTableRowRe  = regexp.MustCompile(`(?m)^\s*\|.*\|.*\|\s*$`)
	readmeBlockquoteR = regexp.MustCompile(`(?m)^\s*>`)
)

func checkReadmeIndexOnly(readmePath string) []string {
	data, err := os.ReadFile(readmePath)
	if err != nil {
		return []string{fmt.Sprintf("read %s: %v", readmePath, err)}
	}
	text := string(data)
	var errs []string

	trimmed := strings.TrimRight(text, "\n")
	lineCount := 0
	if trimmed != "" {
		lineCount = strings.Count(trimmed, "\n") + 1
	}
	if lineCount > readmeMaxLines {
		errs = append(errs, fmt.Sprintf("README.md has %d lines (max %d)", lineCount, readmeMaxLines))
	}
	if len(data) > readmeMaxBytes {
		errs = append(errs, fmt.Sprintf("README.md has %d bytes (max %d)", len(data), readmeMaxBytes))
	}
	if !strings.Contains(text, "kgrun --help") {
		errs = append(errs, "README.md must include a `kgrun --help` pointer")
	}

	seenFlags := map[string]bool{}
	for _, m := range readmeLongFlagRe.FindAllStringSubmatch(text, -1) {
		flagName := m[1]
		if flagName == "help" || seenFlags[flagName] {
			continue
		}
		seenFlags[flagName] = true
		errs = append(errs, fmt.Sprintf("README.md must not restate CLI flag --%s (use kgrun --help)", flagName))
	}
	if readmeTableSepRe.MatchString(text) || readmeTableRowRe.MatchString(text) {
		errs = append(errs, "README.md must not contain Markdown tables")
	}
	if readmeBlockquoteR.MatchString(text) {
		errs = append(errs, "README.md must not contain blockquoted rules")
	}
	lower := strings.ToLower(text)
	if strings.Contains(lower, "kgrun-kaggle-rule") {
		errs = append(errs, "README.md must not embed kgrun-kaggle-rule directives")
	}
	if strings.Contains(lower, "opencode/agents.md") {
		errs = append(errs, "README.md must not embed opencode/AGENTS.md directives")
	}
	return errs
}

func TestReadmeIndexOnly(t *testing.T) {
	t.Parallel()
	root := repoRoot(t)
	if errs := checkReadmeIndexOnly(filepath.Join(root, "README.md")); len(errs) != 0 {
		t.Fatalf("README.md index-only lint failed:\n%s", strings.Join(errs, "\n"))
	}

	baseValid := strings.Join([]string{
		"# kaggle",
		"",
		"Model-agnostic `T4 x2` inference control plane.",
		"",
		"Docs: [AGENTS.md](AGENTS.md) · [2026-12-24-discovery.md](2026-12-24-discovery.md) · [t4x2-kaggle-engine/DESIGN.md](t4x2-kaggle-engine/DESIGN.md)",
		"",
		"Packages: cmd/kgrun · cmd/kgrun-vm · internal/config",
		"",
		"CLI: see [Makefile](Makefile) and run `kgrun --help`.",
		"",
	}, "\n")

	t.Run("positive_control", func(t *testing.T) {
		dir := t.TempDir()
		docLintWrite(t, dir, "README.md", baseValid)
		if errs := checkReadmeIndexOnly(filepath.Join(dir, "README.md")); len(errs) != 0 {
			t.Fatalf("valid fixture failed unexpectedly: %v", errs)
		}
	})

	negatives := []struct {
		name    string
		content string
		want    string
	}{
		{
			name:    "too_many_lines",
			content: baseValid + "a\nb\nc\nd\n",
			want:    "max 12",
		},
		{
			name:    "too_many_bytes",
			content: baseValid + strings.Repeat("x", 1300) + "\n",
			want:    "max 1400",
		},
		{
			name:    "missing_help_pointer",
			content: strings.ReplaceAll(baseValid, "kgrun --help", "Makefile"),
			want:    "kgrun --help",
		},
		{
			name:    "banned_long_flag",
			content: baseValid + "Run `kgrun up --idle-timeout 10m`.\n",
			want:    "CLI flag --idle-timeout",
		},
		{
			name:    "flag_table",
			content: baseValid + "| Flag | Meaning |\n| --- | --- |\n",
			want:    "Markdown tables",
		},
		{
			name:    "blockquoted_rule",
			content: baseValid + "> Never hardcode model IDs.\n",
			want:    "blockquoted rules",
		},
		{
			name:    "kgrun_kaggle_rule_directive",
			content: baseValid + "Paste <!-- kgrun-kaggle-rule:start --> block.\n",
			want:    "kgrun-kaggle-rule",
		},
		{
			name:    "opencode_agents_directive",
			content: baseValid + "Edit ~/.config/opencode/AGENTS.md directly.\n",
			want:    "opencode/AGENTS.md",
		},
	}

	for _, tc := range negatives {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			docLintWrite(t, dir, "README.md", tc.content)
			errs := checkReadmeIndexOnly(filepath.Join(dir, "README.md"))
			joined := strings.Join(errs, "\n")
			if !strings.Contains(joined, tc.want) {
				t.Fatalf("fixture %s: expected error containing %q, got %v", tc.name, tc.want, errs)
			}
		})
	}
}

func parseKgrunDeclaredFlags(t *testing.T, dir string) map[string][]string {
	t.Helper()
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatalf("read %s: %v", dir, err)
	}

	fset := token.NewFileSet()
	cmdFlags := map[string]map[string]bool{}
	for _, entry := range entries {
		name := entry.Name()
		if entry.IsDir() || !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
			continue
		}
		path := filepath.Join(dir, name)
		fileAST, err := parser.ParseFile(fset, path, nil, 0)
		if err != nil {
			t.Fatalf("parse %s: %v", path, err)
		}
		for _, decl := range fileAST.Decls {
			fn, ok := decl.(*ast.FuncDecl)
			if !ok || fn.Body == nil {
				continue
			}
			var fsVar, cmdName string
			ast.Inspect(fn.Body, func(n ast.Node) bool {
				switch node := n.(type) {
				case *ast.AssignStmt:
					if len(node.Lhs) == 1 && len(node.Rhs) == 1 {
						if ident, ok := node.Lhs[0].(*ast.Ident); ok {
							if cName, ok := extractNewFlagSetName(node.Rhs[0]); ok {
								fsVar = ident.Name
								cmdName = cName
							}
						}
					}
				case *ast.ReturnStmt:
					for _, res := range node.Results {
						if cName, ok := extractNewFlagSetName(res); ok && cmdName == "" {
							cmdName = cName
						}
					}
				}
				return true
			})
			if cmdName == "" {
				continue
			}
			if _, ok := cmdFlags[cmdName]; !ok {
				cmdFlags[cmdName] = map[string]bool{}
			}
			if fsVar == "" {
				continue
			}
			ast.Inspect(fn.Body, func(n ast.Node) bool {
				call, ok := n.(*ast.CallExpr)
				if !ok {
					return true
				}
				sel, ok := call.Fun.(*ast.SelectorExpr)
				if !ok {
					return true
				}
				recv, ok := sel.X.(*ast.Ident)
				if !ok || recv.Name != fsVar {
					return true
				}
				if flagName, ok := extractRegisteredFlagName(sel.Sel.Name, call.Args); ok {
					cmdFlags[cmdName][flagName] = true
				}
				return true
			})
		}
	}

	out := make(map[string][]string, len(cmdFlags))
	for cmd, set := range cmdFlags {
		flags := make([]string, 0, len(set))
		for f := range set {
			flags = append(flags, f)
		}
		sort.Strings(flags)
		out[cmd] = flags
	}
	return out
}

func extractNewFlagSetName(expr ast.Expr) (string, bool) {
	call, ok := expr.(*ast.CallExpr)
	if !ok || len(call.Args) < 1 {
		return "", false
	}
	sel, ok := call.Fun.(*ast.SelectorExpr)
	if !ok || sel.Sel.Name != "NewFlagSet" {
		return "", false
	}
	pkg, ok := sel.X.(*ast.Ident)
	if !ok || pkg.Name != "flag" {
		return "", false
	}
	return stringLiteralValue(call.Args[0])
}

func extractRegisteredFlagName(method string, args []ast.Expr) (string, bool) {
	switch method {
	case "Bool", "Duration", "Float64", "Func", "Int", "Int64", "String", "Uint", "Uint64":
		if len(args) >= 1 {
			return stringLiteralValue(args[0])
		}
	case "BoolVar", "DurationVar", "Float64Var", "IntVar", "Int64Var", "StringVar", "TextVar", "UintVar", "Uint64Var", "Var":
		if len(args) >= 2 {
			return stringLiteralValue(args[1])
		}
	}
	return "", false
}

func stringLiteralValue(expr ast.Expr) (string, bool) {
	lit, ok := expr.(*ast.BasicLit)
	if !ok || lit.Kind != token.STRING {
		return "", false
	}
	s, err := strconv.Unquote(lit.Value)
	if err != nil {
		return "", false
	}
	return s, true
}

func TestReadmeKgrunHelpFlagCoverage(t *testing.T) {
	t.Parallel()
	root := repoRoot(t)
	cmdFlags := parseKgrunDeclaredFlags(t, filepath.Join(root, "cmd", "kgrun"))
	if len(cmdFlags) == 0 {
		t.Fatal("parsed zero FlagSet commands from cmd/kgrun")
	}

	// Ensure key flags declared in cmd/kgrun/cli.go were discovered by the AST parser.
	requiredParsed := map[string][]string{
		"serve": {"idle-timeout"},
		"up":    {"idle-timeout", "collect-gpu"},
	}
	for cmdName, wantFlags := range requiredParsed {
		got := cmdFlags[cmdName]
		gotSet := map[string]bool{}
		for _, f := range got {
			gotSet[f] = true
		}
		for _, wf := range wantFlags {
			if !gotSet[wf] {
				t.Fatalf("AST parser missed flag --%s on command %q (parsed: %v)", wf, cmdName, got)
			}
		}
	}

	bin := sharedKgrunBin(t)

	// Verify top-level kgrun --help works.
	topOut, err := exec.Command(bin, "--help").CombinedOutput()
	if err != nil {
		t.Fatalf("kgrun --help failed: %v\n%s", err, topOut)
	}
	if !strings.Contains(string(topOut), "Usage: kgrun") {
		t.Fatalf("kgrun --help missing Usage header:\n%s", topOut)
	}

	cmds := make([]string, 0, len(cmdFlags))
	for c := range cmdFlags {
		cmds = append(cmds, c)
	}
	sort.Strings(cmds)

	for _, cmdName := range cmds {
		args := append(strings.Fields(cmdName), "--help")
		outBytes, err := exec.Command(bin, args...).CombinedOutput()
		if err != nil {
			t.Fatalf("kgrun %s failed: %v\n%s", strings.Join(args, " "), err, outBytes)
		}
		helpOut := string(outBytes)
		for _, flagName := range cmdFlags[cmdName] {
			pat := regexp.MustCompile(`(?m)^\s*--?` + regexp.QuoteMeta(flagName) + `(?:\s|$)`)
			if !pat.MatchString(helpOut) {
				t.Errorf("kgrun %s output missing flag --%s:\n%s", strings.Join(args, " "), flagName, helpOut)
			}
		}
	}
}
