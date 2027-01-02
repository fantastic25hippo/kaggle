package tests

import (
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"
)

var hunkCountsRe = regexp.MustCompile(`^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@`)

// TestHotsetHeaderPatchSync verifies that ggml/include/t4x2-hotset.h inside
// t4x2_tp_moe_cache.patch stays byte-identical to runtime/hotset_permutation.hpp
// and that every hunk in t4x2_tp_moe_cache.patch has exact line counts.
func TestHotsetHeaderPatchSync(t *testing.T) {
	t.Parallel()
	root := repoRoot(t)
	hdrPath := filepath.Join(root, "t4x2-kaggle-engine", "runtime", "hotset_permutation.hpp")
	patchPath := filepath.Join(root, "t4x2-kaggle-engine", "patches", "t4x2_tp_moe_cache.patch")

	hdrBytes, err := os.ReadFile(hdrPath)
	if err != nil {
		t.Fatalf("read canonical header %s: %v", hdrPath, err)
	}
	patchBytes, err := os.ReadFile(patchPath)
	if err != nil {
		t.Fatalf("read patch %s: %v", patchPath, err)
	}

	lines := strings.Split(strings.TrimSuffix(string(patchBytes), "\n"), "\n")

	// 1. Extract ggml/include/t4x2-hotset.h from patch and compare byte-for-byte.
	var extracted []string
	inTarget := false
	inHunk := false
	for _, line := range lines {
		if strings.HasPrefix(line, "diff --git ") {
			inTarget = line == "diff --git a/ggml/include/t4x2-hotset.h b/ggml/include/t4x2-hotset.h"
			inHunk = false
			continue
		}
		if !inTarget {
			continue
		}
		if strings.HasPrefix(line, "@@ ") {
			inHunk = true
			continue
		}
		if inHunk && strings.HasPrefix(line, "+") {
			extracted = append(extracted, line[1:])
		}
	}
	if len(extracted) == 0 {
		t.Fatalf("ggml/include/t4x2-hotset.h section missing from %s", patchPath)
	}
	got := strings.Join(extracted, "\n") + "\n"
	want := string(hdrBytes)
	if got != want {
		t.Fatalf("ggml/include/t4x2-hotset.h in patch drifted from runtime/hotset_permutation.hpp (got %d bytes, want %d bytes)", len(got), len(want))
	}

	// 2. Verify every hunk header in t4x2_tp_moe_cache.patch has exact old/new line counts.
	var countErrs []string
	for i := 0; i < len(lines); i++ {
		m := hunkCountsRe.FindStringSubmatch(lines[i])
		if m == nil {
			continue
		}
		wantOld := 1
		if m[2] != "" {
			wantOld, _ = strconv.Atoi(m[2])
		}
		wantNew := 1
		if m[4] != "" {
			wantNew, _ = strconv.Atoi(m[4])
		}
		gotOld, gotNew := 0, 0
		j := i + 1
		for ; j < len(lines); j++ {
			l := lines[j]
			if strings.HasPrefix(l, "diff --git ") || strings.HasPrefix(l, "@@ ") {
				break
			}
			switch {
			case strings.HasPrefix(l, "+"):
				gotNew++
			case strings.HasPrefix(l, "-"):
				gotOld++
			case strings.HasPrefix(l, " "):
				gotOld++
				gotNew++
			case strings.HasPrefix(l, `\ No newline`):
				// metadata line, not counted
			default:
				break
			}
		}
		if gotOld != wantOld || gotNew != wantNew {
			countErrs = append(countErrs, fmt.Sprintf("line %d (%s): counted old=%d new=%d, header says old=%d new=%d",
				i+1, lines[i], gotOld, gotNew, wantOld, wantNew))
		}
		i = j - 1
	}
	if len(countErrs) > 0 {
		t.Fatalf("hunk line-count mismatch in %s:\n%s", patchPath, strings.Join(countErrs, "\n"))
	}
}
