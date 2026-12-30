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

var legacyPagingHookRe = regexp.MustCompile(`T4X2_DONTNEED|T4X2_POST_WARMUP_DONTNEED|T4X2_PINNED_STAGE|LLAMA_MOE_CACHE_DIRECT_IO|DIRECT_IO|-lm\s+mmap|"mmap"|'mmap'`)

// checkNoLegacyPagingHooks scans files/dirs (recursively) for legacy v0
// paging/staging hooks. Matches are grep-style "path:line:content".
func checkNoLegacyPagingHooks(targets []string) (matches []string, checked int) {
	scanFile := func(path string) {
		checked++
		f, err := os.Open(path)
		if err != nil {
			matches = append(matches, fmt.Sprintf("%s: unreadable: %v", path, err))
			return
		}
		defer f.Close()
		// bufio.Reader (not Scanner): arbitrarily long lines must never
		// truncate the scan and hide a later legacy hook (fail-closed).
		r := bufio.NewReaderSize(f, 64*1024)
		lineNo := 0
		for {
			line, err := r.ReadString('\n')
			if len(line) > 0 {
				lineNo++
				text := strings.TrimRight(line, "\r\n")
				if legacyPagingHookRe.MatchString(text) {
					matches = append(matches, fmt.Sprintf("%s:%d:%s", path, lineNo, text))
				}
			}
			if err != nil {
				if err != io.EOF {
					matches = append(matches, fmt.Sprintf("%s: unreadable: %v", path, err))
				}
				break
			}
		}
	}
	for _, target := range targets {
		info, err := os.Stat(target)
		if err != nil {
			matches = append(matches, fmt.Sprintf("check_no_legacy_paging_hooks: missing target: %s", target))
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
			matches = append(matches, fmt.Sprintf("check_no_legacy_paging_hooks: walk error on %s: %v", target, walkErr))
		}
	}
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
	cleanHooks := docLintWrite(t, cleanDir, "hooks.patch", "+  /* META per-subgraph CUDA graphs; direct-exec cudaLaunchHostFunc */\n+  #define T4X2_SPLIT_AXIS_1_OUTPUT 1\n")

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

	// Real engine targets (the script's defaults) must be clean.
	defaults := []string{
		filepath.Join(eng, "src", "t4x2_engine_main.cpp"),
		filepath.Join(eng, "patches", "ggml_t4x2_hooks.patch"),
	}
	if matches, checked := checkNoLegacyPagingHooks(defaults); len(matches) > 0 || checked != 2 {
		t.Fatalf("real targets: expected PASS, got matches=%v checked=%d", matches, checked)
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
