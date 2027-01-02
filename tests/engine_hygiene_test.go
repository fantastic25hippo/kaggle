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

// Port of the former check_no_legacy_paging_hooks.sh (+ its shell fixtures).

var (
	legacyPagingHookRe       = regexp.MustCompile(`T4X2_DONTNEED|T4X2_POST_WARMUP_DONTNEED|T4X2_PINNED_STAGE|LLAMA_MOE_CACHE_DIRECT_IO|DIRECT_IO|-lm\s+mmap|"mmap"|'mmap'|posix_fadvise|POSIX_FADV_DONTNEED|-lm\s+none`)
	neverAllowedPagingHookRe = regexp.MustCompile(`T4X2_DONTNEED|T4X2_POST_WARMUP_DONTNEED|T4X2_PINNED_STAGE|LLAMA_MOE_CACHE_DIRECT_IO|DIRECT_IO|-lm\s+mmap|"mmap"|'mmap'|-lm\s+none`)
	curlCmdRe                = regexp.MustCompile(`\bcurl\b`)
	curlHealthTargetRe       = regexp.MustCompile(`(/health\b|\$\{?HEALTH_PATH\}?)`)
	curlFailFlagRe           = regexp.MustCompile(`(?:^|\s)(?:-[A-Za-z]*f|--fail(?:-with-body)?\b)`)
	shellCmdSplitRe          = regexp.MustCompile(`&&|\|\||[;|]`)
)

const (
	hygieneAllowBootColdPoolFadvise = "// t4x2-hygiene-allow: boot-cold-pool-fadvise"
	hygieneAllowHmode1HostFunc      = "// t4x2-hygiene-allow: hmode-1-fallback-hostfunc"
)

func isPatchAddedLine(text string) (string, bool) {
	if !strings.HasPrefix(text, "+") || strings.HasPrefix(text, "+++ ") || text == "+++" {
		return "", false
	}
	return text[1:], true
}

func hasExactAllowComment(line, allowToken string) bool {
	return strings.HasSuffix(strings.TrimRight(line, " \t"), allowToken)
}

func walkScanTargets(targets []string, label string, scanFile func(path string)) (errs []string) {
	for _, target := range targets {
		info, err := os.Stat(target)
		if err != nil {
			errs = append(errs, fmt.Sprintf("%s: missing target: %s", label, target))
			continue
		}
		if !info.IsDir() {
			scanFile(target)
			continue
		}
		// Fail closed: propagate walk errors as matches, never discard.
		if walkErr := filepath.WalkDir(target, func(path string, d os.DirEntry, err error) error {
			if err != nil {
				return err
			}
			if !d.IsDir() {
				scanFile(path)
			}
			return nil
		}); walkErr != nil {
			errs = append(errs, fmt.Sprintf("%s: walk error on %s: %v", label, target, walkErr))
		}
	}
	return errs
}

func scanLinesFailClosed(path string, onLine func(lineNo int, text string)) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	// bufio.Reader (not Scanner): arbitrarily long lines must never
	// truncate the scan and hide a later match (fail-closed).
	r := bufio.NewReaderSize(f, 64*1024)
	lineNo := 0
	for {
		line, err := r.ReadString('\n')
		if len(line) > 0 {
			lineNo++
			onLine(lineNo, strings.TrimRight(line, "\r\n"))
		}
		if err != nil {
			if err != io.EOF {
				return err
			}
			break
		}
	}
	return nil
}

// checkNoLegacyPagingHooks scans files/dirs (recursively) for legacy v0
// paging/staging hooks. For *.patch files, only added "+" lines (excluding
// "+++ ") are scanned, and only lines tagged with the exact narrow allowlist
// comment for boot-time cold-pool fadvise (never DIRECT_IO, T4X2_DONTNEED, or
// mmap) are permitted. Matches are grep-style "path:line:content".
func checkNoLegacyPagingHooks(targets []string) (matches []string, checked int) {
	scanFile := func(path string) {
		checked++
		isPatch := strings.HasSuffix(path, ".patch")
		if err := scanLinesFailClosed(path, func(lineNo int, text string) {
			src := text
			if isPatch {
				added, ok := isPatchAddedLine(text)
				if !ok {
					return
				}
				src = added
			}
			if !legacyPagingHookRe.MatchString(src) {
				return
			}
			if isPatch && hasExactAllowComment(src, hygieneAllowBootColdPoolFadvise) && !neverAllowedPagingHookRe.MatchString(src) {
				return
			}
			matches = append(matches, fmt.Sprintf("%s:%d:%s", path, lineNo, text))
		}); err != nil {
			matches = append(matches, fmt.Sprintf("%s: unreadable: %v", path, err))
		}
	}
	matches = append(matches, walkScanTargets(targets, "check_no_legacy_paging_hooks", scanFile)...)
	return matches, checked
}

func stripCComments(line string, inBlock bool) (string, bool) {
	var b strings.Builder
	for i := 0; i < len(line); {
		if inBlock {
			if end := strings.Index(line[i:], "*/"); end >= 0 {
				i += end + 2
				inBlock = false
				continue
			}
			return b.String(), true
		}
		if i+1 < len(line) && line[i] == '/' && line[i+1] == '/' {
			break
		}
		if i+1 < len(line) && line[i] == '/' && line[i+1] == '*' {
			inBlock = true
			i += 2
			continue
		}
		b.WriteByte(line[i])
		i++
	}
	return b.String(), inBlock
}

// checkNoCudaLaunchHostFunc rejects non-comment cudaLaunchHostFunc calls.
// For *.patch files, only added "+" lines (excluding "+++ ") are scanned, and
// only lines tagged with the exact narrow allowlist comment for the hmode == 1
// fallback are permitted.
func checkNoCudaLaunchHostFunc(targets []string) (matches []string, checked int) {
	scanFile := func(path string) {
		checked++
		isPatch := strings.HasSuffix(path, ".patch")
		inBlock := false
		if err := scanLinesFailClosed(path, func(lineNo int, text string) {
			src := text
			if isPatch {
				if strings.HasPrefix(text, "diff --git") || strings.HasPrefix(text, "@@") {
					inBlock = false
					return
				}
				added, ok := isPatchAddedLine(text)
				if !ok {
					return
				}
				src = added
			}
			var code string
			code, inBlock = stripCComments(src, inBlock)
			if strings.Contains(code, "cudaLaunchHostFunc") {
				if isPatch && hasExactAllowComment(src, hygieneAllowHmode1HostFunc) {
					return
				}
				matches = append(matches, fmt.Sprintf("%s:%d:%s", path, lineNo, text))
			}
		}); err != nil {
			matches = append(matches, fmt.Sprintf("%s: unreadable: %v", path, err))
		}
	}
	matches = append(matches, walkScanTargets(targets, "check_no_cuda_launch_host_func", scanFile)...)
	return matches, checked
}

// checkNoBareForceinline rejects bare/single-underscore CUDA qualifier
// typos via the shared cudaQualifierTypoRe (valid CUDA is __forceinline__).
func checkNoBareForceinline(targets []string) (matches []string, checked int) {
	scanFile := func(path string) {
		checked++
		if err := scanLinesFailClosed(path, func(lineNo int, text string) {
			if cudaQualifierTypoRe.MatchString(text) {
				matches = append(matches, fmt.Sprintf("%s:%d:%s", path, lineNo, text))
			}
		}); err != nil {
			matches = append(matches, fmt.Sprintf("%s: unreadable: %v", path, err))
		}
	}
	matches = append(matches, walkScanTargets(targets, "check_no_bare_forceinline", scanFile)...)
	return matches, checked
}

// checkCurlHealthFailFlag rejects shell curl /health probes missing -f or --fail.
func checkCurlHealthFailFlag(targets []string) (matches []string, checked int) {
	scanFile := func(path string) {
		checked++
		if err := scanLinesFailClosed(path, func(lineNo int, text string) {
			trimmed := strings.TrimSpace(text)
			if trimmed == "" || strings.HasPrefix(trimmed, "#") {
				return
			}
			for _, seg := range shellCmdSplitRe.Split(text, -1) {
				if !curlCmdRe.MatchString(seg) || !curlHealthTargetRe.MatchString(seg) {
					continue
				}
				if !curlFailFlagRe.MatchString(seg) {
					matches = append(matches, fmt.Sprintf("%s:%d:%s", path, lineNo, text))
					break
				}
			}
		}); err != nil {
			matches = append(matches, fmt.Sprintf("%s: unreadable: %v", path, err))
		}
	}
	matches = append(matches, walkScanTargets(targets, "check_curl_health_fail_flag", scanFile)...)
	return matches, checked
}

func TestNoLegacyPagingHooks(t *testing.T) {
	t.Parallel()
	root := repoRoot(t)
	eng := filepath.Join(root, "t4x2-kaggle-engine")
	dir := t.TempDir()

	cleanDir := filepath.Join(dir, "clean")
	dirtyDir := filepath.Join(dir, "dirty")
	for _, d := range []string{cleanDir, dirtyDir} {
		if err := os.MkdirAll(d, 0755); err != nil {
			t.Fatal(err)
		}
	}
	cleanEngine := docLintWrite(t, cleanDir, "engine.cpp", "// Clean target: only v1 anonymous cold pool and bounce ring.\nconstexpr int kRingMinMiB = 128;\nconstexpr int kPinnedHardCapMiB = 3072;\nbool gguf_fd_closed = true;\nlong long gguf_post_boot_read_bytes = 0;\n")
	cleanHooks := docLintWrite(t, cleanDir, "hooks.patch", "+  /* META per-subgraph CUDA graphs; cuStreamWaitValue32 doorbell pump */\n+  #define T4X2_SPLIT_AXIS_1_OUTPUT 1\n")

	if matches, checked := checkNoLegacyPagingHooks([]string{cleanDir}); len(matches) > 0 || checked != 2 {
		t.Fatalf("clean dir: expected PASS, got matches=%v checked=%d", matches, checked)
	}
	if matches, checked := checkNoLegacyPagingHooks([]string{cleanEngine, cleanHooks}); len(matches) > 0 || checked != 2 {
		t.Fatalf("clean files: expected PASS, got matches=%v checked=%d", matches, checked)
	}

	for _, token := range []string{
		"T4X2_DONTNEED",
		"T4X2_POST_WARMUP_DONTNEED",
		"T4X2_PINNED_STAGE",
		"LLAMA_MOE_CACHE_DIRECT_IO",
		"DIRECT_IO",
		"-lm mmap",
		`"mmap"`,
		"posix_fadvise",
		"POSIX_FADV_DONTNEED",
		"-lm none",
	} {
		docLintWrite(t, dirtyDir, "engine.cpp", "legacy line: "+token+"\n")
		matches, _ := checkNoLegacyPagingHooks([]string{dirtyDir})
		if len(matches) == 0 {
			t.Fatalf("accepted legacy token %q", token)
		}
		if !strings.Contains(strings.Join(matches, "\n"), "engine.cpp:1:") {
			t.Fatalf("no file:line reported for %q: %v", token, matches)
		}
	}

	// Non-comment cudaLaunchHostFunc calls must fail closed; comments alone pass.
	commentOnly := docLintWrite(t, cleanDir, "comment_hostfunc.cpp", "// replaced cudaLaunchHostFunc with doorbell pump\n/* cudaLaunchHostFunc(stream, fn, arg); */\n")
	if matches, checked := checkNoCudaLaunchHostFunc([]string{commentOnly}); len(matches) > 0 || checked != 1 {
		t.Fatalf("comment-only cudaLaunchHostFunc: expected PASS, got matches=%v checked=%d", matches, checked)
	}
	dirtyHostFunc := docLintWrite(t, dirtyDir, "hostfunc.patch", "+  CUDA_CHECK(cudaLaunchHostFunc(stream, cb, req));\n")
	if matches, _ := checkNoCudaLaunchHostFunc([]string{dirtyHostFunc}); len(matches) == 0 || !strings.Contains(strings.Join(matches, "\n"), "hostfunc.patch:1:") {
		t.Fatalf("expected non-comment cudaLaunchHostFunc to fail, got matches=%v", matches)
	}

	// Real targets: walk src/ and the entire patches/ directory with zero
	// whole-file exclusions. Only added "+" lines carrying exact narrow
	// allowlist comments are permitted in patches.
	defaults := []string{
		filepath.Join(eng, "src"),
		filepath.Join(eng, "patches"),
	}
	if matches, checked := checkNoLegacyPagingHooks(defaults); len(matches) > 0 || checked < 4 {
		t.Fatalf("real targets: expected PASS, got matches=%v checked=%d", matches, checked)
	}
	if matches, checked := checkNoCudaLaunchHostFunc(defaults); len(matches) > 0 || checked < 4 {
		t.Fatalf("real targets cudaLaunchHostFunc: expected PASS, got matches=%v checked=%d", matches, checked)
	}

	// Narrow allowlist guardrails: context/"-" lines in patches are ignored,
	// allowlisted posix_fadvise passes, but DIRECT_IO / T4X2_DONTNEED / mmap
	// must NEVER pass even when tagged with the allowlist comment.
	narrowPatch := docLintWrite(t, cleanDir, "narrow.patch", strings.Join([]string{
		"diff --git a/src/foo.cpp b/src/foo.cpp",
		"--- a/src/foo.cpp",
		"+++ b/src/foo.cpp",
		"@@ -1,3 +1,4 @@",
		" // context line with DIRECT_IO and cudaLaunchHostFunc(s, f, a);",
		"-    int old = LLAMA_MOE_CACHE_DIRECT_IO;",
		"+    (void) ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED); " + hygieneAllowBootColdPoolFadvise,
		"+    CUDA_CHECK(cudaLaunchHostFunc(side, host_call_direct, req)); " + hygieneAllowHmode1HostFunc,
		"",
	}, "\n"))
	if matches, checked := checkNoLegacyPagingHooks([]string{narrowPatch}); len(matches) > 0 || checked != 1 {
		t.Fatalf("narrow allowlist patch (paging): expected PASS, got matches=%v checked=%d", matches, checked)
	}
	if matches, checked := checkNoCudaLaunchHostFunc([]string{narrowPatch}); len(matches) > 0 || checked != 1 {
		t.Fatalf("narrow allowlist patch (hostfunc): expected PASS, got matches=%v checked=%d", matches, checked)
	}
	for _, forbidden := range []string{
		`+    int flags = LLAMA_MOE_CACHE_DIRECT_IO; ` + hygieneAllowBootColdPoolFadvise,
		`+    const char * mode = "DIRECT_IO"; ` + hygieneAllowBootColdPoolFadvise,
		`+    int x = T4X2_DONTNEED; ` + hygieneAllowBootColdPoolFadvise,
		`+    const char * lm = "mmap"; ` + hygieneAllowBootColdPoolFadvise,
		`+    (void) ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED); // t4x2-hygiene-allow: wrong-token`,
	} {
		bad := docLintWrite(t, dirtyDir, "bad_allow.patch", forbidden+"\n")
		if matches, _ := checkNoLegacyPagingHooks([]string{bad}); len(matches) == 0 || !strings.Contains(strings.Join(matches, "\n"), "bad_allow.patch:1:") {
			t.Fatalf("expected forbidden allowlisted line to fail: %q (matches=%v)", forbidden, matches)
		}
	}
}

func TestPatchHygieneSeededMutations(t *testing.T) {
	t.Parallel()
	root := repoRoot(t)
	patchesDir := filepath.Join(root, "t4x2-kaggle-engine", "patches")

	// Mutation B (banned paging hook): inject LLAMA_MOE_CACHE_DIRECT_IO and
	// DIRECT_IO into temporary copies of t4x2_tp_moe_cache.patch and
	// t4x2_traps_a1_c.patch and assert checkNoLegacyPagingHooks fails with
	// exact file:line diagnostics.
	t.Run("mutation_b_banned_paging_hook", func(t *testing.T) {
		t.Parallel()
		dir := t.TempDir()
		for _, tc := range []struct {
			name     string
			injected string
			offset   int
		}{
			{
				name:     "t4x2_tp_moe_cache.patch",
				injected: "+    // test\n+    int flags = LLAMA_MOE_CACHE_DIRECT_IO;\n",
				offset:   2,
			},
			{
				name:     "t4x2_traps_a1_c.patch",
				injected: "+    const char * mode = \"DIRECT_IO\";\n",
				offset:   1,
			},
		} {
			raw, err := os.ReadFile(filepath.Join(patchesDir, tc.name))
			if err != nil {
				t.Fatalf("read %s: %v", tc.name, err)
			}
			baseLines := strings.Count(string(raw), "\n")
			mutPath := docLintWrite(t, dir, tc.name, string(raw)+tc.injected)
			matches, checked := checkNoLegacyPagingHooks([]string{mutPath})
			wantLoc := fmt.Sprintf("%s:%d:", mutPath, baseLines+tc.offset)
			if checked != 1 || len(matches) == 0 || !strings.Contains(strings.Join(matches, "\n"), wantLoc) {
				t.Fatalf("Mutation B on %s: expected failure at %s, got checked=%d matches=%v", tc.name, wantLoc, checked, matches)
			}
		}
	})

	// Mutation C (unapproved cudaLaunchHostFunc): inject an untagged
	// cudaLaunchHostFunc line into a temporary copy of t4x2_traps_a1_c.patch
	// and assert checkNoCudaLaunchHostFunc fails closed with exact file:line.
	t.Run("mutation_c_unapproved_cuda_launch_host_func", func(t *testing.T) {
		t.Parallel()
		dir := t.TempDir()
		raw, err := os.ReadFile(filepath.Join(patchesDir, "t4x2_traps_a1_c.patch"))
		if err != nil {
			t.Fatalf("read t4x2_traps_a1_c.patch: %v", err)
		}
		baseLines := strings.Count(string(raw), "\n")
		mutPath := docLintWrite(t, dir, "t4x2_traps_a1_c.patch", string(raw)+"+    cudaLaunchHostFunc(side, cb, req);\n")
		matches, checked := checkNoCudaLaunchHostFunc([]string{mutPath})
		wantLoc := fmt.Sprintf("%s:%d:", mutPath, baseLines+1)
		if checked != 1 || len(matches) == 0 || !strings.Contains(strings.Join(matches, "\n"), wantLoc) {
			t.Fatalf("Mutation C: expected failure at %s, got checked=%d matches=%v", wantLoc, checked, matches)
		}
	})
}

func TestEngineCudaTypoAndHealthProbeHygiene(t *testing.T) {
	t.Parallel()
	root := repoRoot(t)
	eng := filepath.Join(root, "t4x2-kaggle-engine")
	dir := t.TempDir()

	// Bare __forceinline typo fails closed; valid __forceinline__ passes.
	cleanCUDA := docLintWrite(t, dir, "clean.cu", "static __device__ __forceinline__ int f(int x) { return x; }\n")
	if matches, checked := checkNoBareForceinline([]string{cleanCUDA}); len(matches) > 0 || checked != 1 {
		t.Fatalf("valid __forceinline__: expected PASS, got matches=%v checked=%d", matches, checked)
	}
	dirtyCUDA := docLintWrite(t, dir, "dirty.cu", "static __device__ __forceinline int f(int x) { return x; }\n")
	if matches, _ := checkNoBareForceinline([]string{dirtyCUDA}); len(matches) == 0 || !strings.Contains(strings.Join(matches, "\n"), "dirty.cu:1:") {
		t.Fatalf("bare __forceinline did not fail: %v", matches)
	}
	dirtyCUDA1 := docLintWrite(t, dir, "dirty1.cu", "static __device_ __forceinline_ int f(int x) { return x; }\n")
	if matches, _ := checkNoBareForceinline([]string{dirtyCUDA1}); len(matches) == 0 || !strings.Contains(strings.Join(matches, "\n"), "dirty1.cu:1:") {
		t.Fatalf("single-underscore __forceinline_/__device_ did not fail: %v", matches)
	}
	if matches, _ := checkNoBareForceinline([]string{filepath.Join(dir, "missing-dir")}); len(matches) == 0 {
		t.Fatal("missing target did not fail closed for __forceinline scan")
	}

	cudaTargets := []string{
		filepath.Join(eng, "src"),
		filepath.Join(eng, "patches"),
	}
	if matches, checked := checkNoBareForceinline(cudaTargets); len(matches) > 0 || checked < 2 {
		t.Fatalf("real CUDA targets __forceinline: expected PASS, got matches=%v checked=%d", matches, checked)
	}

	// Shell curl /health probes without -f / --fail must fail closed.
	cleanSh := docLintWrite(t, dir, "clean.sh", "#!/usr/bin/env bash\n# curl http://127.0.0.1:8080/health\ncurl -fsS --max-time 2 \"http://127.0.0.1:8080/health\"\ncurl --fail \"http://127.0.0.1:${PORT}${HEALTH_PATH}\"\n")
	if matches, checked := checkCurlHealthFailFlag([]string{cleanSh}); len(matches) > 0 || checked != 1 {
		t.Fatalf("clean shell health probes: expected PASS, got matches=%v checked=%d", matches, checked)
	}
	for _, bad := range []string{
		`curl -sS --max-time 2 "http://127.0.0.1:8080/health"`,
		`curl --max-time 2 "http://127.0.0.1:${ENGINE_PORT}${HEALTH_PATH}" >/dev/null 2>&1`,
	} {
		dirtySh := docLintWrite(t, dir, "dirty.sh", "#!/usr/bin/env bash\n"+bad+"\n")
		if matches, _ := checkCurlHealthFailFlag([]string{dirtySh}); len(matches) == 0 || !strings.Contains(strings.Join(matches, "\n"), "dirty.sh:2:") {
			t.Fatalf("curl health probe without -f accepted: %q (matches=%v)", bad, matches)
		}
	}
	if matches, _ := checkCurlHealthFailFlag([]string{filepath.Join(dir, "missing.sh")}); len(matches) == 0 {
		t.Fatal("missing target did not fail closed for curl health scan")
	}

	scriptGlob, err := filepath.Glob(filepath.Join(eng, "scripts", "*.sh"))
	if err != nil || len(scriptGlob) == 0 {
		t.Fatalf("expected t4x2-kaggle-engine/scripts/*.sh targets, got %v err=%v", scriptGlob, err)
	}
	shTargets := append([]string{filepath.Join(root, "internal", "supervisor", "supervisor.sh")}, scriptGlob...)
	if matches, checked := checkCurlHealthFailFlag(shTargets); len(matches) > 0 || checked != len(shTargets) {
		t.Fatalf("real shell scripts curl /health check: expected PASS, got matches=%v checked=%d", matches, checked)
	}
}

func TestNoLegacyPagingHooksFailClosed(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()

	// A legacy hook after an arbitrarily long (>1MiB) line must still be
	// found: the old bufio.Scanner silently truncated at its token cap.
	longLine := strings.Repeat("a", 2<<20)
	longFile := docLintWrite(t, dir, "long.cpp", longLine+"\nlegacy: T4X2_DONTNEED\n")
	matches, _ := checkNoLegacyPagingHooks([]string{longFile})
	if !strings.Contains(strings.Join(matches, "\n"), "long.cpp:2:") {
		t.Fatalf("long-line scan missed hook after >1MiB line: %v", matches)
	}
	// Token on the long line itself is also detected.
	longTok := docLintWrite(t, dir, "longtok.cpp", strings.Repeat("b", 2<<20)+" DIRECT_IO\n")
	matches, _ = checkNoLegacyPagingHooks([]string{longTok})
	if len(matches) == 0 {
		t.Fatal("long-line scan missed token on the >1MiB line itself")
	}

	// Unreadable entries fail closed: a dangling symlink inside a scanned
	// dir surfaces as an unreadable match instead of being skipped.
	brokenDir := filepath.Join(dir, "broken")
	if err := os.MkdirAll(brokenDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(filepath.Join(brokenDir, "no-such-target"), filepath.Join(brokenDir, "dangling")); err != nil {
		t.Skipf("symlink unsupported: %v", err)
	}
	matches, _ = checkNoLegacyPagingHooks([]string{brokenDir})
	if len(matches) == 0 || !strings.Contains(strings.Join(matches, "\n"), "unreadable") {
		t.Fatalf("dangling symlink did not fail closed: %v", matches)
	}

	// Missing targets fail closed too (existing behavior, pinned here).
	matches, _ = checkNoLegacyPagingHooks([]string{filepath.Join(dir, "does-not-exist")})
	if len(matches) == 0 {
		t.Fatal("missing target did not fail closed")
	}
}
