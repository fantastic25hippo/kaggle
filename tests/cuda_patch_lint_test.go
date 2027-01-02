package tests

import (
	"bufio"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"
)

var (
	// Matches bare CUDA qualifiers missing trailing "__" (including single-underscore
	// typos like "__forceinline_") while allowing valid "__forceinline__",
	// "__device__", etc. and identifiers such as "__device_builtin__".
	cudaQualifierTypoRe = regexp.MustCompile(`(?:^|[^0-9A-Za-z_])__(?:forceinline|global|device|host|shared|constant|noinline)_?\b`)

	diffGitHeaderRe  = regexp.MustCompile(`^diff --git a/\S+ b/\S+$`)
	hunkHeaderRe     = regexp.MustCompile(`^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(?: .*)?$`)
	conflictMarkerRe = regexp.MustCompile(`^\+?(?:<<<<<<<|>>>>>>>|=======(?:\s|$))`)
)

// lintCUDAPatchDir scans every *.patch file under dir using a fail-closed
// bufio.Reader loop. Returns "path:line:text" diagnostics and files checked.
func lintCUDAPatchDir(dir string) (findings []string, checked int) {
	info, err := os.Stat(dir)
	if err != nil {
		return []string{fmt.Sprintf("%s:0:missing or unreadable patch dir: %v", dir, err)}, 0
	}
	if !info.IsDir() {
		return []string{fmt.Sprintf("%s:0:patch target is not a directory", dir)}, 0
	}
	if walkErr := filepath.WalkDir(dir, func(path string, d os.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() || !strings.HasSuffix(d.Name(), ".patch") {
			return nil
		}
		checked++
		findings = append(findings, lintCUDAPatchFile(path)...)
		return nil
	}); walkErr != nil {
		findings = append(findings, fmt.Sprintf("%s:0:walk error: %v", dir, walkErr))
	}
	if checked == 0 && len(findings) == 0 {
		findings = append(findings, fmt.Sprintf("%s:0:no *.patch files found", dir))
	}
	return findings, checked
}

func lintCUDAPatchFile(path string) []string {
	f, err := os.Open(path)
	if err != nil {
		return []string{fmt.Sprintf("%s:0:unreadable: %v", path, err)}
	}
	defer f.Close()

	var findings []string
	// bufio.Reader (not Scanner): arbitrarily long lines must never truncate
	// the scan and hide a later typo or conflict marker (fail-closed).
	r := bufio.NewReaderSize(f, 64*1024)
	lineNo := 0
	diffCount := 0
	diffLine := 0
	diffHeaderText := ""
	diffHunks := 0
	hunkCount := 0
	inHunk := false
	hunkLine := 0
	hunkHeaderText := ""
	hunkBodyLines := 0

	closeHunk := func() {
		if inHunk && hunkBodyLines == 0 {
			findings = append(findings, fmt.Sprintf("%s:%d:empty hunk: %s", path, hunkLine, hunkHeaderText))
		}
		inHunk = false
		hunkBodyLines = 0
	}

	closeDiff := func() {
		closeHunk()
		if diffCount > 0 && diffHunks == 0 {
			findings = append(findings, fmt.Sprintf("%s:%d:diff section has no hunks: %s", path, diffLine, diffHeaderText))
		}
	}

	for {
		line, readErr := r.ReadString('\n')
		if len(line) > 0 {
			lineNo++
			text := strings.TrimRight(line, "\r\n")

			if len(text) >= 7 && (text[0] == '<' || text[0] == '>' || text[0] == '=' || (text[0] == '+' && (text[1] == '<' || text[1] == '>' || text[1] == '='))) {
				if conflictMarkerRe.MatchString(text) {
					findings = append(findings, fmt.Sprintf("%s:%d:%s", path, lineNo, text))
				}
			}

			switch {
			case strings.HasPrefix(text, "diff --git"):
				closeDiff()
				diffCount++
				diffLine = lineNo
				diffHeaderText = text
				diffHunks = 0
				if !diffGitHeaderRe.MatchString(text) {
					findings = append(findings, fmt.Sprintf("%s:%d:%s", path, lineNo, text))
				}
			case strings.HasPrefix(text, "@@"):
				closeHunk()
				if diffCount == 0 {
					findings = append(findings, fmt.Sprintf("%s:%d:hunk before diff --git header: %s", path, lineNo, text))
				}
				if !hunkHeaderRe.MatchString(text) {
					findings = append(findings, fmt.Sprintf("%s:%d:%s", path, lineNo, text))
				} else {
					inHunk = true
					hunkCount++
					diffHunks++
					hunkLine = lineNo
					hunkHeaderText = text
					hunkBodyLines = 0
				}
			case inHunk:
				if strings.HasPrefix(text, "+") || strings.HasPrefix(text, "-") ||
					strings.HasPrefix(text, " ") || strings.HasPrefix(text, `\ No newline`) {
					hunkBodyLines++
				}
			}

			if strings.HasPrefix(text, "+") && !strings.HasPrefix(text, "+++ ") && strings.Contains(text[1:], "__") {
				if cudaQualifierTypoRe.MatchString(text[1:]) {
					findings = append(findings, fmt.Sprintf("%s:%d:%s", path, lineNo, text))
				}
			}
		}
		if readErr != nil {
			if readErr != io.EOF {
				findings = append(findings, fmt.Sprintf("%s:%d:unreadable: %v", path, lineNo, readErr))
			}
			break
		}
	}

	closeDiff()
	if diffCount == 0 {
		findings = append(findings, fmt.Sprintf("%s:0:missing diff --git header", path))
	} else if hunkCount == 0 {
		findings = append(findings, fmt.Sprintf("%s:0:patch has no hunks", path))
	}
	return findings
}

func writePatchFixture(t *testing.T, dir, name, content string) string {
	t.Helper()
	p := filepath.Join(dir, name)
	if err := os.WriteFile(p, []byte(content), 0o644); err != nil {
		t.Fatalf("write fixture %s: %v", p, err)
	}
	return p
}

func TestCUDAPatchLint(t *testing.T) {
	t.Parallel()

	t.Run("real_patches", func(t *testing.T) {
		t.Parallel()
		patchesDir := filepath.Join(repoRoot(t), "t4x2-kaggle-engine", "patches")
		findings, checked := lintCUDAPatchDir(patchesDir)
		if checked < 3 {
			t.Fatalf("expected at least 3 patch files in %s, checked %d", patchesDir, checked)
		}
		if len(findings) > 0 {
			t.Fatalf("CUDA patch lint failed (%d findings):\n%s", len(findings), strings.Join(findings, "\n"))
		}
	})

	t.Run("clean_synthetic", func(t *testing.T) {
		t.Parallel()
		dir := t.TempDir()
		clean := strings.Join([]string{
			"diff --git a/ggml/src/ggml-cuda/kernel.cu b/ggml/src/ggml-cuda/kernel.cu",
			"index 1111111..2222222 100644",
			"--- a/ggml/src/ggml-cuda/kernel.cu",
			"+++ b/ggml/src/ggml-cuda/kernel.cu",
			"@@ -10,4 +10,12 @@ static __device__ void existing() {}",
			" // context with bare __forceinline in unchanged line is ignored",
			"-static __device void removed_typo() {}",
			"+static __device__ __forceinline__ int helper(int x) { return x + 1; }",
			"+static __global__ void run_kernel() {",
			"+    __shared__ int smem[32];",
			"+    __constant__ int cval = 1;",
			"+    __host__ __device__ __noinline__ void dual();",
			"+    int __device_builtin__ = smem[0] + cval;",
			"+}",
			"",
		}, "\n")
		writePatchFixture(t, dir, "clean.patch", clean)
		findings, checked := lintCUDAPatchDir(dir)
		if checked != 1 || len(findings) > 0 {
			t.Fatalf("clean synthetic patch failed: checked=%d findings=%v", checked, findings)
		}
	})

	t.Run("cuda_qualifier_typos", func(t *testing.T) {
		t.Parallel()
		cases := []struct {
			name string
			line string
		}{
			{"bare_forceinline", "+static __forceinline int f() { return 0; }"},
			{"single_underscore_forceinline", "+static __forceinline_ int f() { return 0; }"},
			{"bare_global", "+static __global void k() {}"},
			{"bare_device", "+static __device int d() { return 1; }"},
			{"bare_host", "+static __host void h() {}"},
			{"bare_shared", "+    __shared uint32_t buf[4];"},
			{"bare_constant", "+__constant int lut[4];"},
			{"bare_noinline", "+static __noinline void g() {}"},
		}
		for _, tc := range cases {
			tc := tc
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				dir := t.TempDir()
				patch := strings.Join([]string{
					"diff --git a/ggml/src/ggml-cuda/kernel.cu b/ggml/src/ggml-cuda/kernel.cu",
					"--- a/ggml/src/ggml-cuda/kernel.cu",
					"+++ b/ggml/src/ggml-cuda/kernel.cu",
					"@@ -1,2 +1,3 @@",
					" int a = 0;",
					tc.line,
					"",
				}, "\n")
				p := writePatchFixture(t, dir, tc.name+".patch", patch)
				findings, checked := lintCUDAPatchDir(dir)
				if checked != 1 {
					t.Fatalf("checked=%d, want 1", checked)
				}
				want := fmt.Sprintf("%s:6:%s", p, tc.line)
				if len(findings) != 1 || findings[0] != want {
					t.Fatalf("findings=%v, want [%s]", findings, want)
				}
			})
		}
	})

	t.Run("diff_structural_hygiene", func(t *testing.T) {
		t.Parallel()
		cases := []struct {
			name    string
			content string
			wantSub string
		}{
			{
				name:    "missing_diff_git_header",
				content: "--- a/foo.cu\n+++ b/foo.cu\n@@ -1,1 +1,2 @@\n+int x;\n",
				wantSub: "missing diff --git header",
			},
			{
				name:    "malformed_diff_git_header",
				content: "diff --git a/foo.cu\n@@ -1,1 +1,2 @@\n+int x;\n",
				wantSub: ":1:diff --git a/foo.cu",
			},
			{
				name:    "empty_hunk_at_eof",
				content: "diff --git a/foo.cu b/foo.cu\n--- a/foo.cu\n+++ b/foo.cu\n@@ -1,1 +1,2 @@\n",
				wantSub: ":4:empty hunk:",
			},
			{
				name:    "empty_hunk_before_next_hunk",
				content: "diff --git a/foo.cu b/foo.cu\n--- a/foo.cu\n+++ b/foo.cu\n@@ -1,1 +1,2 @@\n@@ -10,1 +10,2 @@\n+int x;\n",
				wantSub: ":4:empty hunk:",
			},
			{
				name:    "merge_conflict_raw",
				content: "diff --git a/foo.cu b/foo.cu\n--- a/foo.cu\n+++ b/foo.cu\n@@ -1,1 +1,2 @@\n<<<<<<< HEAD\n+int x;\n>>>>>>> branch\n",
				wantSub: ":5:<<<<<<< HEAD",
			},
			{
				name:    "merge_conflict_added_line",
				content: "diff --git a/foo.cu b/foo.cu\n--- a/foo.cu\n+++ b/foo.cu\n@@ -1,1 +1,4 @@\n+<<<<<<< HEAD\n+int x;\n+=======\n+>>>>>>> branch\n",
				wantSub: ":5:+<<<<<<< HEAD",
			},
		}
		for _, tc := range cases {
			tc := tc
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				dir := t.TempDir()
				writePatchFixture(t, dir, tc.name+".patch", tc.content)
				findings, _ := lintCUDAPatchDir(dir)
				joined := strings.Join(findings, "\n")
				if len(findings) == 0 || !strings.Contains(joined, tc.wantSub) {
					t.Fatalf("expected finding containing %q, got: %v", tc.wantSub, findings)
				}
			})
		}
	})

	t.Run("fail_closed", func(t *testing.T) {
		t.Parallel()
		dir := t.TempDir()

		// >1MiB line followed by a CUDA typo must not truncate scan.
		longDir := filepath.Join(dir, "long")
		if err := os.MkdirAll(longDir, 0o755); err != nil {
			t.Fatal(err)
		}
		longPatch := strings.Join([]string{
			"diff --git a/foo.cu b/foo.cu",
			"--- a/foo.cu",
			"+++ b/foo.cu",
			"@@ -1,2 +1,3 @@",
			"+" + strings.Repeat("a", 2<<20),
			"+static __forceinline void after_long() {}",
			"",
		}, "\n")
		longPath := writePatchFixture(t, longDir, "long.patch", longPatch)
		findings, _ := lintCUDAPatchDir(longDir)
		if !strings.Contains(strings.Join(findings, "\n"), longPath+":6:") {
			t.Fatalf("long-line scan missed typo after >1MiB line: %v", findings)
		}

		// Dangling *.patch symlink must fail closed as unreadable.
		brokenDir := filepath.Join(dir, "broken")
		if err := os.MkdirAll(brokenDir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink(filepath.Join(brokenDir, "missing"), filepath.Join(brokenDir, "dangling.patch")); err != nil {
			t.Skipf("symlink unsupported: %v", err)
		}
		findings, _ = lintCUDAPatchDir(brokenDir)
		if len(findings) == 0 || !strings.Contains(strings.Join(findings, "\n"), "unreadable") {
			t.Fatalf("dangling symlink did not fail closed: %v", findings)
		}

		// Missing patch directory must fail closed.
		findings, _ = lintCUDAPatchDir(filepath.Join(dir, "does-not-exist"))
		if len(findings) == 0 {
			t.Fatal("missing directory did not fail closed")
		}

		// Empty patch directory with zero *.patch files must fail closed.
		emptyDir := filepath.Join(dir, "empty")
		if err := os.MkdirAll(emptyDir, 0o755); err != nil {
			t.Fatal(err)
		}
		findings, _ = lintCUDAPatchDir(emptyDir)
		if len(findings) == 0 || !strings.Contains(strings.Join(findings, "\n"), "no *.patch files") {
			t.Fatalf("empty directory did not fail closed: %v", findings)
		}
	})
}

func TestV2MoECachePatchInvariants(t *testing.T) {
	t.Parallel()
	patchPath := filepath.Join(repoRoot(t), "t4x2-kaggle-engine", "patches", "t4x2_tp_moe_cache.patch")
	raw, err := os.ReadFile(patchPath)
	if err != nil {
		t.Fatalf("read patch: %v", err)
	}
	lines := strings.Split(strings.TrimRight(string(raw), "\n"), "\n")

	// 1. Verify every unified-diff hunk header's line counts match its body exactly.
	var (
		inHunk           bool
		hunkLine         int
		hunkHeader       string
		wantOld, wantNew int
		gotOld, gotNew   int
	)
	checkHunk := func() {
		if !inHunk {
			return
		}
		if gotOld != wantOld || gotNew != wantNew {
			t.Errorf("%s:%d: hunk count mismatch for %q: got (-%d, +%d), want (-%d, +%d)",
				patchPath, hunkLine, hunkHeader, gotOld, gotNew, wantOld, wantNew)
		}
		inHunk = false
	}
	for i, line := range lines {
		switch {
		case strings.HasPrefix(line, "diff --git "):
			checkHunk()
		case strings.HasPrefix(line, "@@ "):
			checkHunk()
			m := hunkHeaderRe.FindStringSubmatch(line)
			if m == nil {
				t.Fatalf("%s:%d: malformed hunk header: %s", patchPath, i+1, line)
			}
			wantOld = 1
			if m[2] != "" {
				wantOld, _ = strconv.Atoi(m[2])
			}
			wantNew = 1
			if m[4] != "" {
				wantNew, _ = strconv.Atoi(m[4])
			}
			gotOld, gotNew = 0, 0
			hunkLine = i + 1
			hunkHeader = line
			inHunk = true
		case inHunk:
			switch {
			case strings.HasPrefix(line, "-"):
				gotOld++
			case strings.HasPrefix(line, "+"):
				gotNew++
			case strings.HasPrefix(line, " "):
				gotOld++
				gotNew++
			}
		}
	}
	checkHunk()

	// 2. Verify zero static e < [bl.]n_hot or e - [bl.]n_hot assumptions and zero
	//    host-side cudaEventSynchronize in added code lines.
	staticHotRe := regexp.MustCompile(`\be\s*(?:<\s*(?:bl\.)?n_hot|-\s*(?:\(size_t\)\s*)?(?:bl\.)?n_hot)\b`)
	inBlock := false
	for i, line := range lines {
		if !strings.HasPrefix(line, "+") || strings.HasPrefix(line, "+++ ") {
			continue
		}
		var code string
		code, inBlock = stripCComments(line[1:], inBlock)
		if staticHotRe.MatchString(code) {
			t.Errorf("%s:%d: static [0, n_hot) assumption in added code: %s", patchPath, i+1, line)
		}
		if strings.Contains(code, "cudaEventSynchronize") {
			t.Errorf("%s:%d: forbidden host cudaEventSynchronize in added code: %s", patchPath, i+1, line)
		}
		if strings.Contains(code, "cudaLaunchHostFunc") {
			t.Errorf("%s:%d: forbidden cudaLaunchHostFunc in added code: %s", patchPath, i+1, line)
		}
	}

	// 3. Verify all 6 v2 optimizations are present in t4x2_tp_moe_cache.patch.
	text := string(raw)
	for _, needle := range []string{
		"is_t4x2_staging_op",
		"ggml_build_forward_expand(g.gf, out);",
		"build_layer_permutation",
		"load_gguf_layer_order",
		"L.cold_index[e]",
		"reseed_hot_banks_from_pp_hist",
		"buf_stride = half_ring / 2;",
		"T4X2_BUF_IDX_FLAG",
		"t4x2_fill_done[buf_idx]",
		"cache_join_fills_buf",
	} {
		if !strings.Contains(text, needle) {
			t.Errorf("%s: missing expected v2 implementation symbol %q", patchPath, needle)
		}
	}
}
