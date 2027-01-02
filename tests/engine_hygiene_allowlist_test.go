package tests

import (
	"fmt"
	"regexp"
	"strings"
)

// patchAllowEntry identifies a single vetted occurrence of a normally-banned
// token inside a unified diff patch file, scoped to exact patch filename,
// target file path (+++ b/<path>), enclosing symbol context, and trimmed line.
type patchAllowEntry struct {
	PatchBase    string
	TargetFile   string
	Symbol       string
	ExactTrimmed string
}

var (
	patchHunkCtxRe = regexp.MustCompile(`^@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@\s*(.*)$`)
	cppFuncNameRe  = regexp.MustCompile(`([A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_~][A-Za-z0-9_]*)?)\s*\(`)
)

// extractCppSymbol extracts the function/method name preceding '(' from a C++
// signature or diff hunk context string, ignoring control-flow keywords.
func extractCppSymbol(line string) string {
	m := cppFuncNameRe.FindStringSubmatch(line)
	if len(m) < 2 {
		return ""
	}
	switch m[1] {
	case "if", "for", "while", "switch", "catch", "sizeof", "alignof", "decltype", "return":
		return ""
	}
	return m[1]
}

// trackPatchContext updates the current target file and enclosing symbol while
// streaming a unified diff patch file.
func trackPatchContext(text string, curFile, curSymbol *string) {
	if strings.HasPrefix(text, "+++ b/") {
		*curFile = strings.TrimPrefix(text, "+++ b/")
		*curSymbol = ""
		return
	}
	if strings.HasPrefix(text, "+++ /dev/null") {
		*curFile = ""
		*curSymbol = ""
		return
	}
	if m := patchHunkCtxRe.FindStringSubmatch(text); len(m) == 2 {
		if sym := extractCppSymbol(m[1]); sym != "" {
			*curSymbol = sym
		}
		return
	}
	if strings.HasPrefix(text, "+") && !strings.HasPrefix(text, "+++ ") {
		added := text[1:]
		// Top-level C/C++ function definition starts at column 0 (no leading whitespace).
		if len(added) > 0 && added[0] != ' ' && added[0] != '\t' && !strings.HasPrefix(added, "//") && !strings.HasPrefix(added, "#") {
			if sym := extractCppSymbol(added); sym != "" {
				*curSymbol = sym
			}
		}
	}
}

func matchPatchAllowlist(allow []patchAllowEntry, hits []int, patchBase, curFile, curSymbol, trimmed string) bool {
	for i, a := range allow {
		if a.PatchBase == patchBase && a.TargetFile == curFile && a.Symbol == curSymbol && a.ExactTrimmed == trimmed {
			hits[i]++
			// Fail closed if the same allowlist entry is matched more than once.
			return hits[i] == 1
		}
	}
	return false
}

func staleAllowlistMatches(label string, allow []patchAllowEntry, hits []int) []string {
	var stale []string
	for i, a := range allow {
		if hits[i] == 0 {
			stale = append(stale, fmt.Sprintf("%s: stale allowlist entry (0 matches): %s:%s:%s:%s", label, a.PatchBase, a.TargetFile, a.Symbol, a.ExactTrimmed))
		}
	}
	return stale
}
