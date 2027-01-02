package tests

import (
	"bufio"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

var (
	// Matches bare CUDA qualifiers missing trailing "__" (including single-underscore
	// typos like "__forceinline_") while allowing valid "__forceinline__",
	// "__device__", etc. and identifiers such as "__device_builtin__".
	cudaQualifierTypoRe = regexp.MustCompile(`(?:^|[^0-9A-Za-z_])__(?:forceinline|global|device|host|shared|constant|noinline)_?\b`)

	diffGitHeaderRe  = regexp.MustCompile(`^diff --git a/\S+ b/\S+$`)
	hunkHeaderRe     = regexp.MustCompile(`^@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@(?: .*)?$`)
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

var orderedEnginePatches = []string{
	"ggml_t4x2_hooks.patch",
	"t4x2_traps_a1_c.patch",
	"t4x2_tp_moe_cache.patch",
}

// checkPatchesApply clones repoDir into an isolated temporary checkout and runs
// `git apply --check` followed by `git apply` for each patch in order so the
// caller's cached checkout is never mutated.
func checkPatchesApply(repoDir string, patchPaths []string) error {
	if _, err := os.Stat(filepath.Join(repoDir, ".git")); err != nil {
		return fmt.Errorf("not a git checkout: %s (%v)", repoDir, err)
	}
	tmpDir, err := os.MkdirTemp("", "t4x2-patch-apply-*")
	if err != nil {
		return fmt.Errorf("mktemp: %w", err)
	}
	defer os.RemoveAll(tmpDir)

	workDir := filepath.Join(tmpDir, "work")
	if out, err := exec.Command("git", "clone", "--shared", "--no-checkout", repoDir, workDir).CombinedOutput(); err != nil {
		return fmt.Errorf("git clone --shared %s: %v\n%s", repoDir, err, string(out))
	}
	headOut, err := exec.Command("git", "-C", repoDir, "rev-parse", "HEAD").CombinedOutput()
	if err != nil {
		return fmt.Errorf("git rev-parse HEAD in %s: %v\n%s", repoDir, err, string(headOut))
	}
	head := strings.TrimSpace(string(headOut))
	if out, err := exec.Command("git", "-C", workDir, "checkout", "--detach", head).CombinedOutput(); err != nil {
		return fmt.Errorf("git checkout %s: %v\n%s", head, err, string(out))
	}
	for _, patch := range patchPaths {
		if out, err := exec.Command("git", "-C", workDir, "apply", "--check", patch).CombinedOutput(); err != nil {
			return fmt.Errorf("git apply --check %s failed: %v\n%s", filepath.Base(patch), err, string(out))
		}
		if out, err := exec.Command("git", "-C", workDir, "apply", patch).CombinedOutput(); err != nil {
			return fmt.Errorf("git apply %s failed: %v\n%s", filepath.Base(patch), err, string(out))
		}
	}
	return nil
}

func TestCUDAPatchApplySynthetic(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	repo := filepath.Join(dir, "repo")
	if err := os.MkdirAll(repo, 0o755); err != nil {
		t.Fatal(err)
	}
	runGit := func(args ...string) {
		t.Helper()
		cmd := exec.Command("git", append([]string{"-C", repo}, args...)...)
		cmd.Env = append(os.Environ(),
			"GIT_AUTHOR_NAME=test",
			"GIT_AUTHOR_EMAIL=test@example.com",
			"GIT_COMMITTER_NAME=test",
			"GIT_COMMITTER_EMAIL=test@example.com",
		)
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("git %v: %v\n%s", args, err, string(out))
		}
	}
	runGit("init")
	if err := os.WriteFile(filepath.Join(repo, "kernel.cu"), []byte("int a = 1;\nint b = 2;\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	runGit("add", "kernel.cu")
	runGit("commit", "-m", "base")

	p1 := writePatchFixture(t, dir, "01.patch", strings.Join([]string{
		"diff --git a/kernel.cu b/kernel.cu",
		"--- a/kernel.cu",
		"+++ b/kernel.cu",
		"@@ -1,2 +1,3 @@",
		" int a = 1;",
		"+int mid = 10;",
		" int b = 2;",
		"",
	}, "\n"))
	p2 := writePatchFixture(t, dir, "02.patch", strings.Join([]string{
		"diff --git a/kernel.cu b/kernel.cu",
		"--- a/kernel.cu",
		"+++ b/kernel.cu",
		"@@ -1,3 +1,3 @@",
		" int a = 1;",
		"-int mid = 10;",
		"+int mid = 20;",
		" int b = 2;",
		"",
	}, "\n"))
	if err := checkPatchesApply(repo, []string{p1, p2}); err != nil {
		t.Fatalf("stacked synthetic patches failed: %v", err)
	}
	bad := writePatchFixture(t, dir, "bad.patch", strings.Join([]string{
		"diff --git a/kernel.cu b/kernel.cu",
		"--- a/kernel.cu",
		"+++ b/kernel.cu",
		"@@ -1,2 +1,2 @@",
		"-int nonexistent = 99;",
		"+int nonexistent = 100;",
		"",
	}, "\n"))
	if err := checkPatchesApply(repo, []string{bad}); err == nil {
		t.Fatal("expected corrupted patch to fail git apply --check")
	}
}

func TestCUDAPatchApplyWhenCheckoutPresent(t *testing.T) {
	t.Parallel()
	llamaDir := strings.TrimSpace(os.Getenv("T4X2_LLAMACPP_DIR"))
	if llamaDir == "" {
		t.Skip("T4X2_LLAMACPP_DIR not set; skipping git apply --check against llama.cpp")
	}
	if _, err := os.Stat(filepath.Join(llamaDir, ".git")); err != nil {
		t.Skipf("T4X2_LLAMACPP_DIR=%s is not a git checkout: %v", llamaDir, err)
	}
	patchesDir := filepath.Join(repoRoot(t), "t4x2-kaggle-engine", "patches")
	var patches []string
	for _, name := range orderedEnginePatches {
		patches = append(patches, filepath.Join(patchesDir, name))
	}
	if err := checkPatchesApply(llamaDir, patches); err != nil {
		t.Fatalf("engine patches failed git apply --check against %s: %v", llamaDir, err)
	}
}
