package tests

import (
	"bufio"
	"fmt"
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
		sc := bufio.NewScanner(f)
		sc.Buffer(make([]byte, 0, 64*1024), 1024*1024)
		lineNo := 0
		for sc.Scan() {
			lineNo++
			if legacyPagingHookRe.MatchString(sc.Text()) {
				matches = append(matches, fmt.Sprintf("%s:%d:%s", path, lineNo, sc.Text()))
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
		_ = filepath.WalkDir(target, func(path string, d os.DirEntry, err error) error {
			if err == nil && !d.IsDir() {
				scanFile(path)
			}
			return nil
		})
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
