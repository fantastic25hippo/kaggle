package tests

import (
	"bufio"
	"fmt"
	"io"
	"os"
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
		syntaxFindings, checkedUnits := lintCUDAPatchSyntax(patchesDir)
		if checkedUnits < 10 {
			t.Fatalf("expected at least 10 CUDA/header syntax units checked in %s, got %d", patchesDir, checkedUnits)
		}
		if len(syntaxFindings) > 0 {
			t.Fatalf("CUDA patch clang++ -fsyntax-only failed (%d findings):\n%s", len(syntaxFindings), strings.Join(syntaxFindings, "\n"))
		}
		cmakeFindings, cmakeChecked := lintPatchedCMakeCUDAIncludes(patchesDir)
		if cmakeChecked < 3 {
			t.Fatalf("expected at least 3 patches checked for CMake CUDA includes, got %d", cmakeChecked)
		}
		if len(cmakeFindings) > 0 {
			t.Fatalf("CMake CUDA include path check failed (%d findings):\n%s", len(cmakeFindings), strings.Join(cmakeFindings, "\n"))
		}
	})

	t.Run("cuda_syntax_and_cmake_include_regressions", func(t *testing.T) {
		t.Parallel()

		// O4a regression: missing struct member st.n_hot on cache_state must fail clang++ -fsyntax-only.
		t.Run("missing_struct_member_st_n_hot", func(t *testing.T) {
			t.Parallel()
			dir := t.TempDir()
			badPatch := strings.Join([]string{
				"diff --git a/ggml/src/ggml-cuda/internal-ops.cu b/ggml/src/ggml-cuda/internal-ops.cu",
				"--- a/ggml/src/ggml-cuda/internal-ops.cu",
				"+++ b/ggml/src/ggml-cuda/internal-ops.cu",
				"@@ -429,2 +429,6 @@ static __global__ void cache_assign(",
				"     // existing context",
				"+    if (fx_addr != 0) {",
				"+        const int32_t slot = dst[0];",
				"+        if (slot < st.n_hot) { dst[0] = -1; }",
				"+    }",
				"",
			}, "\n")
			writePatchFixture(t, dir, "bad_member.patch", badPatch)
			findings, units := lintCUDAPatchSyntax(dir)
			joined := strings.Join(findings, "\n")
			if units == 0 || len(findings) == 0 || !strings.Contains(joined, "n_hot") {
				t.Fatalf("expected clang++ -fsyntax-only to reject st.n_hot on cache_state, got units=%d findings=%v", units, findings)
			}
		})

		// O4a regression: bare __forceinline typo fails clang++ -fsyntax-only in addition to regex lint.
		t.Run("bare_forceinline_clang_syntax", func(t *testing.T) {
			t.Parallel()
			dir := t.TempDir()
			badPatch := strings.Join([]string{
				"diff --git a/ggml/src/ggml-cuda/internal-ops.cu b/ggml/src/ggml-cuda/internal-ops.cu",
				"--- a/ggml/src/ggml-cuda/internal-ops.cu",
				"+++ b/ggml/src/ggml-cuda/internal-ops.cu",
				"@@ -157,2 +157,5 @@ static bool cache_state_supported(",
				"+static __device__ __forceinline int bad_helper(int x) {",
				"+    return x + 1;",
				"+}",
				"",
			}, "\n")
			writePatchFixture(t, dir, "bad_qual.patch", badPatch)
			findings, units := lintCUDAPatchSyntax(dir)
			if units == 0 || len(findings) == 0 {
				t.Fatalf("expected clang++ -fsyntax-only to reject bare __forceinline, got units=%d findings=%v", units, findings)
			}
		})

		// O4a regression: patched src/*.cpp including <cuda_runtime.h> without CUDAToolkit_INCLUDE_DIRS in src/CMakeLists.txt must fail closed.
		t.Run("missing_cmake_cuda_include_dir", func(t *testing.T) {
			t.Parallel()
			dir := t.TempDir()
			badCMakePatch := strings.Join([]string{
				"diff --git a/src/CMakeLists.txt b/src/CMakeLists.txt",
				"--- a/src/CMakeLists.txt",
				"+++ b/src/CMakeLists.txt",
				"@@ -29,2 +29,3 @@ set(LLAMA_CORE_SOURCES",
				"+    t4x2-cuda-caller.cpp",
				"diff --git a/src/t4x2-cuda-caller.cpp b/src/t4x2-cuda-caller.cpp",
				"new file mode 100644",
				"--- /dev/null",
				"+++ b/src/t4x2-cuda-caller.cpp",
				"@@ -0,0 +1,4 @@",
				"+#if defined(GGML_USE_CUDA)",
				"+#include <cuda_runtime.h>",
				"+#endif",
				"+void t4x2_noop() {}",
				"",
			}, "\n")
			writePatchFixture(t, dir, "missing_inc.patch", badCMakePatch)
			findings, checked := lintPatchedCMakeCUDAIncludes(dir)
			joined := strings.Join(findings, "\n")
			if checked != 1 || len(findings) == 0 || !strings.Contains(joined, "CUDAToolkit_INCLUDE_DIRS") {
				t.Fatalf("expected missing CUDAToolkit_INCLUDE_DIRS to fail closed, got checked=%d findings=%v", checked, findings)
			}
		})

		// Positive control: patched src/*.cpp including <cuda_runtime.h> WITH CUDAToolkit_INCLUDE_DIRS passes.
		t.Run("valid_cmake_cuda_include_dir", func(t *testing.T) {
			t.Parallel()
			dir := t.TempDir()
			goodCMakePatch := strings.Join([]string{
				"diff --git a/src/CMakeLists.txt b/src/CMakeLists.txt",
				"--- a/src/CMakeLists.txt",
				"+++ b/src/CMakeLists.txt",
				"@@ -29,2 +29,3 @@ set(LLAMA_CORE_SOURCES",
				"+    t4x2-cuda-caller.cpp",
				"@@ -72,2 +73,5 @@ target_link_libraries(llama PUBLIC ggml PRIVATE Threads::Threads)",
				"+if (GGML_CUDA)",
				"+    target_include_directories(llama PRIVATE ${CUDAToolkit_INCLUDE_DIRS})",
				"+endif()",
				"diff --git a/src/t4x2-cuda-caller.cpp b/src/t4x2-cuda-caller.cpp",
				"new file mode 100644",
				"--- /dev/null",
				"+++ b/src/t4x2-cuda-caller.cpp",
				"@@ -0,0 +1,4 @@",
				"+#if defined(GGML_USE_CUDA)",
				"+#include <cuda_runtime.h>",
				"+#endif",
				"+void t4x2_noop() {}",
				"",
			}, "\n")
			writePatchFixture(t, dir, "good_inc.patch", goodCMakePatch)
			findings, checked := lintPatchedCMakeCUDAIncludes(dir)
			if checked != 1 || len(findings) > 0 {
				t.Fatalf("expected valid CMake CUDA include patch to pass, got checked=%d findings=%v", checked, findings)
			}
		})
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
