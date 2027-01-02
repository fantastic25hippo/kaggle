package tests

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"
)

type diffHunk struct {
	oldStart int
	oldCount int
	newStart int
	newCount int
	lines    []string
}

type fileDiff struct {
	path  string
	hunks []diffHunk
}

var unifiedHunkRe = regexp.MustCompile(`^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@`)

func parseUnifiedPatch(content string) []fileDiff {
	var files []fileDiff
	var curFile *fileDiff
	var curHunk *diffHunk

	for _, line := range strings.Split(content, "\n") {
		if strings.HasPrefix(line, "diff --git ") {
			parts := strings.Fields(line)
			if len(parts) >= 4 {
				p := strings.TrimPrefix(parts[2], "a/")
				files = append(files, fileDiff{path: p})
				curFile = &files[len(files)-1]
				curHunk = nil
			}
			continue
		}
		if curFile == nil {
			continue
		}
		if m := unifiedHunkRe.FindStringSubmatch(line); m != nil {
			oldStart, _ := strconv.Atoi(m[1])
			oldCount := 1
			if m[2] != "" {
				oldCount, _ = strconv.Atoi(m[2])
			}
			newStart, _ := strconv.Atoi(m[3])
			newCount := 1
			if m[4] != "" {
				newCount, _ = strconv.Atoi(m[4])
			}
			curFile.hunks = append(curFile.hunks, diffHunk{
				oldStart: oldStart,
				oldCount: oldCount,
				newStart: newStart,
				newCount: newCount,
			})
			curHunk = &curFile.hunks[len(curFile.hunks)-1]
			continue
		}
		if curHunk != nil && (strings.HasPrefix(line, " ") || strings.HasPrefix(line, "+") || strings.HasPrefix(line, "-")) {
			curHunk.lines = append(curHunk.lines, line)
		}
	}
	return files
}

func extractFileSection(patchText, targetPath string) string {
	var out []string
	inTarget := false
	prefix := "diff --git a/" + targetPath + " b/" + targetPath
	for _, line := range strings.Split(patchText, "\n") {
		if strings.HasPrefix(line, "diff --git ") {
			inTarget = (line == prefix)
		}
		if inTarget {
			out = append(out, line)
		}
	}
	return strings.Join(out, "\n") + "\n"
}

// buildSyntheticBase constructs minimal upstream files whose lines satisfy
// every hunk of patch1, plus any non-overlapping upstream hunks of patch2
// for the shared files so `git apply` can be verified sequentially.
func buildSyntheticBase(t *testing.T, dir string, patch1Text, patch2Text string, sharedFiles []string) {
	t.Helper()
	p1Files := parseUnifiedPatch(patch1Text)
	p2Files := parseUnifiedPatch(patch2Text)

	p2ByPath := map[string]fileDiff{}
	for _, f := range p2Files {
		p2ByPath[f.path] = f
	}
	sharedSet := map[string]bool{}
	for _, sf := range sharedFiles {
		sharedSet[sf] = true
	}

	for _, f := range p1Files {
		maxLine := 0
		for _, h := range f.hunks {
			if end := h.oldStart + h.oldCount; end > maxLine {
				maxLine = end
			}
		}
		if sharedSet[f.path] {
			if f2, ok := p2ByPath[f.path]; ok {
				for _, h2 := range f2.hunks {
					if end := h2.oldStart + h2.oldCount + 300; end > maxLine {
						maxLine = end
					}
				}
			}
		}

		lines := make([]string, maxLine+50)
		for i := range lines {
			lines[i] = fmt.Sprintf("// synthetic-placeholder-line-%d", i+1)
		}
		written := make([]bool, len(lines))

		for _, h := range f.hunks {
			pos := h.oldStart - 1
			for _, l := range h.lines {
				if strings.HasPrefix(l, " ") || strings.HasPrefix(l, "-") {
					lines[pos] = l[1:]
					written[pos] = true
					pos++
				}
			}
		}

		if sharedSet[f.path] {
			if f2, ok := p2ByPath[f.path]; ok {
				postToPre := map[int]int{}
				preLine := 1
				postLine := 1
				hIdx := 0
				for preLine <= len(lines) {
					if hIdx < len(f.hunks) && preLine == f.hunks[hIdx].oldStart {
						for _, l := range f.hunks[hIdx].lines {
							switch {
							case strings.HasPrefix(l, " "):
								postToPre[postLine] = preLine
								preLine++
								postLine++
							case strings.HasPrefix(l, "-"):
								preLine++
							case strings.HasPrefix(l, "+"):
								postToPre[postLine] = 0
								postLine++
							}
						}
						hIdx++
						continue
					}
					postToPre[postLine] = preLine
					preLine++
					postLine++
				}

				for _, h2 := range f2.hunks {
					pLine := h2.oldStart
					for _, l := range h2.lines {
						if strings.HasPrefix(l, " ") || strings.HasPrefix(l, "-") {
							if orig, ok := postToPre[pLine]; ok && orig > 0 && orig <= len(lines) && !written[orig-1] {
								lines[orig-1] = l[1:]
								written[orig-1] = true
							}
							pLine++
						}
					}
				}
			}
		}

		fullPath := filepath.Join(dir, f.path)
		if err := os.MkdirAll(filepath.Dir(fullPath), 0o755); err != nil {
			t.Fatalf("mkdir %s: %v", fullPath, err)
		}
		if err := os.WriteFile(fullPath, []byte(strings.Join(lines, "\n")+"\n"), 0o644); err != nil {
			t.Fatalf("write %s: %v", fullPath, err)
		}
	}
}

func TestT4X2PatchApplyAndInvariants(t *testing.T) {
	t.Parallel()
	root := repoRoot(t)
	trapsPath := filepath.Join(root, "t4x2-kaggle-engine", "patches", "t4x2_traps_a1_c.patch")
	moePath := filepath.Join(root, "t4x2-kaggle-engine", "patches", "t4x2_tp_moe_cache.patch")

	trapsBytes, err := os.ReadFile(trapsPath)
	if err != nil {
		t.Fatalf("read %s: %v", trapsPath, err)
	}
	moeBytes, err := os.ReadFile(moePath)
	if err != nil {
		t.Fatalf("read %s: %v", moePath, err)
	}
	trapsText := string(trapsBytes)
	moeText := string(moeBytes)

	for _, want := range []string{
		"struct t4x2_req_key",
		"struct t4x2_req_key_hash",
		"t4x2_req_index;",
		"static int t4x2_host_call_mode()",
		"static ggml_cuda_internal_async::host_request * t4x2_find_or_create_request(",
		"static std::atomic<const char *> active{nullptr};",
	} {
		if !strings.Contains(trapsText, want) {
			t.Errorf("t4x2_traps_a1_c.patch missing expected symbol/guard %q", want)
		}
	}
	if cnt := strings.Count(trapsText, `getenv("T4X2_HOST_CALL_MODE")`); cnt != 1 {
		t.Errorf(`expected getenv("T4X2_HOST_CALL_MODE") to appear once (inside t4x2_host_call_mode), got %d`, cnt)
	}
	if strings.Contains(trapsText, "+    for (size_t i = 0; i < as.requests.size(); i++)") ||
		strings.Contains(trapsText, "+        for (size_t k = 0; k < as.requests.size(); k++)") {
		t.Errorf("t4x2_traps_a1_c.patch still contains a linear scan over as.requests")
	}

	workDir := t.TempDir()
	sharedFiles := []string{
		"ggml/src/ggml-backend-meta.cpp",
		"ggml/src/ggml-cuda/internal-ops.cu",
		"ggml/src/ggml-cuda/internal-ops.cuh",
	}
	buildSyntheticBase(t, workDir, trapsText, moeText, sharedFiles)

	runGit := func(args ...string) {
		cmd := exec.Command("git", args...)
		cmd.Dir = workDir
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("git %s failed: %v\n%s", strings.Join(args, " "), err, string(out))
		}
	}
	runGit("init", "-q")
	runGit("apply", "--check", trapsPath)
	runGit("apply", trapsPath)

	var moeShared strings.Builder
	for _, sf := range sharedFiles {
		moeShared.WriteString(extractFileSection(moeText, sf))
	}
	moeSharedPath := filepath.Join(workDir, "moe_shared.patch")
	if err := os.WriteFile(moeSharedPath, []byte(moeShared.String()), 0o644); err != nil {
		t.Fatalf("write moe_shared.patch: %v", err)
	}
	runGit("apply", "--check", moeSharedPath)
	runGit("apply", moeSharedPath)
}
