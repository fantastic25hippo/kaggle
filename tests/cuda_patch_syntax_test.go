package tests

import (
	"bufio"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
)

type parsedPatchHunk struct {
	header string
	lines  []string // raw diff lines (' ', '+', '-')
}

type parsedPatchSection struct {
	patchPath  string
	targetPath string
	isNewFile  bool
	hunks      []parsedPatchHunk
}

func parsePatchFileSections(path string) ([]parsedPatchSection, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	var sections []parsedPatchSection
	var cur *parsedPatchSection
	var curHunk *parsedPatchHunk

	r := bufio.NewReaderSize(f, 64*1024)
	for {
		line, readErr := r.ReadString('\n')
		if len(line) > 0 {
			text := strings.TrimRight(line, "\r\n")
			switch {
			case strings.HasPrefix(text, "diff --git "):
				sections = append(sections, parsedPatchSection{patchPath: path})
				cur = &sections[len(sections)-1]
				curHunk = nil
			case cur != nil && strings.HasPrefix(text, "--- /dev/null"):
				cur.isNewFile = true
			case cur != nil && strings.HasPrefix(text, "+++ b/"):
				cur.targetPath = strings.TrimPrefix(text, "+++ b/")
			case cur != nil && strings.HasPrefix(text, "@@ "):
				cur.hunks = append(cur.hunks, parsedPatchHunk{header: text})
				curHunk = &cur.hunks[len(cur.hunks)-1]
			case curHunk != nil && (strings.HasPrefix(text, "+") || strings.HasPrefix(text, "-") || strings.HasPrefix(text, " ")):
				curHunk.lines = append(curHunk.lines, text)
			}
		}
		if readErr != nil {
			if readErr != io.EOF {
				return nil, readErr
			}
			break
		}
	}
	return sections, nil
}

func countBraces(line string) int {
	code, _ := stripCComments(line, false)
	delta := 0
	inStr := false
	for i := 0; i < len(code); i++ {
		if code[i] == '"' && (i == 0 || code[i-1] != '\\') {
			inStr = !inStr
			continue
		}
		if inStr {
			continue
		}
		if code[i] == '{' {
			delta++
		} else if code[i] == '}' {
			delta--
		}
	}
	return delta
}

func isStandaloneCUDAFnStart(line string) bool {
	if len(line) == 0 || line[0] == ' ' || line[0] == '\t' {
		return false
	}
	return strings.HasPrefix(line, "static __device__") ||
		strings.HasPrefix(line, "static __global__") ||
		strings.HasPrefix(line, "static bool ggml_cuda_internal_t4x2_") ||
		strings.HasPrefix(line, "static void ggml_cuda_internal_t4x2_")
}

func buildCUDASyntaxTU(sec parsedPatchSection) (string, int) {
	var includes []string
	var topLevelFns []string
	var wrappedBlocks []string
	unitCount := 0

	for hIdx, h := range sec.hunks {
		hunkSym := ""
		if m := patchHunkCtxRe.FindStringSubmatch(h.header); len(m) == 2 {
			hunkSym = extractCppSymbol(m[1])
		}

		var bodyLines []string
		bodySym := hunkSym
		inStandalone := false
		braceDepth := 0
		sawOpenBrace := false
		var curFn strings.Builder

		for _, raw := range h.lines {
			if strings.HasPrefix(raw, " ") {
				ctx := raw[1:]
				if strings.Contains(ctx, "cache_move(") && strings.HasSuffix(strings.TrimSpace(ctx), "{") {
					bodySym = "cache_move"
				}
				continue
			}
			if !strings.HasPrefix(raw, "+") {
				continue
			}
			added := raw[1:]
			trimmed := strings.TrimSpace(added)

			if !inStandalone && strings.HasPrefix(trimmed, `#include "`) {
				includes = append(includes, trimmed)
				continue
			}

			if !inStandalone && isStandaloneCUDAFnStart(added) {
				inStandalone = true
				braceDepth = 0
				sawOpenBrace = false
				curFn.Reset()
			}

			if inStandalone {
				curFn.WriteString(added)
				curFn.WriteByte('\n')
				d := countBraces(added)
				if strings.Contains(added, "{") {
					sawOpenBrace = true
				}
				braceDepth += d
				if sawOpenBrace && braceDepth <= 0 {
					topLevelFns = append(topLevelFns, curFn.String())
					unitCount++
					inStandalone = false
				}
				continue
			}

			// Indented statement lines inside cache_assign or cache_move hunks.
			if (bodySym == "cache_assign" || bodySym == "cache_move") && (strings.HasPrefix(added, "    ") || strings.HasPrefix(added, "\t")) {
				// Skip parameter-list continuation lines in signature-only hunks
				// (which appear before any body statement and are not control flow).
				isControlFlow := strings.HasPrefix(trimmed, "if ") || strings.HasPrefix(trimmed, "if(") ||
					strings.HasPrefix(trimmed, "for ") || strings.HasPrefix(trimmed, "for(") ||
					strings.HasPrefix(trimmed, "while ") || strings.HasPrefix(trimmed, "while(") ||
					strings.HasPrefix(trimmed, "else") || strings.HasPrefix(trimmed, "switch ")
				if len(bodyLines) == 0 && !isControlFlow && strings.HasPrefix(added, "        ") &&
					(strings.HasSuffix(trimmed, "{") || strings.HasSuffix(trimmed, ",")) && !strings.Contains(trimmed, ";") {
					continue
				}
				bodyLines = append(bodyLines, added)
			}
		}

		if len(bodyLines) > 0 {
			unitCount++
			switch bodySym {
			case "cache_move":
				wrappedBlocks = append(wrappedBlocks, fmt.Sprintf(
					"static __device__ void __t4x2_check_cache_move_%d(const cache_state & st, const int32_t s, const int c) {\n%s\n}\n",
					hIdx, strings.Join(bodyLines, "\n"),
				))
			case "cache_assign":
				wrappedBlocks = append(wrappedBlocks, fmt.Sprintf(
					"static __global__ void __t4x2_check_cache_assign_%d(\n"+
						"        const int32_t * ids, int32_t * dst, int32_t * carry, const cache_state st,\n"+
						"        const int il, const int n_ids, const int n_tokens, const uint32_t share_q, const int n_zero,\n"+
						"        char * t4x2_host, uint32_t * t4x2_db, const uint32_t t4x2_req_id,\n"+
						"        const unsigned long long fx_addr, const int fx_bytes) {\n"+
						"    int32_t s_ids[CUDA_CACHE_BLOCK_SIZE] = {};\n"+
						"    (void) ids; (void) carry; (void) n_tokens; (void) share_q; (void) n_zero; (void) s_ids;\n"+
						"%s\n}\n",
					hIdx, strings.Join(bodyLines, "\n"),
				))
			}
		}
	}

	if unitCount == 0 {
		return "", 0
	}

	var tu strings.Builder
	tu.WriteString("#include \"t4x2_cuda_stubs.h\"\n")
	for _, inc := range includes {
		tu.WriteString(inc)
		tu.WriteByte('\n')
	}
	tu.WriteByte('\n')
	for _, fn := range topLevelFns {
		tu.WriteString(fn)
		tu.WriteByte('\n')
	}
	for _, blk := range wrappedBlocks {
		tu.WriteString(blk)
		tu.WriteByte('\n')
	}
	return tu.String(), unitCount
}

// lintCUDAPatchSyntax runs clang++ -fsyntax-only with minimal CUDA runtime and
// GGML stubs against patched headers and CUDA hunks across all *.patch files in
// dir. Fails closed if clang++ is unavailable or reports any syntax/type/member error.
func lintCUDAPatchSyntax(dir string) (findings []string, checkedUnits int) {
	clangPath, err := exec.LookPath("clang++")
	if err != nil {
		return []string{fmt.Sprintf("%s:0:clang++ not found in PATH: %v", dir, err)}, 0
	}

	entries, err := os.ReadDir(dir)
	if err != nil {
		return []string{fmt.Sprintf("%s:0:unreadable patch dir: %v", dir, err)}, 0
	}
	var patchPaths []string
	for _, e := range entries {
		if !e.IsDir() && strings.HasSuffix(e.Name(), ".patch") {
			patchPaths = append(patchPaths, filepath.Join(dir, e.Name()))
		}
	}
	sort.Strings(patchPaths)
	if len(patchPaths) == 0 {
		return []string{fmt.Sprintf("%s:0:no *.patch files found", dir)}, 0
	}

	tmpDir, err := os.MkdirTemp("", "t4x2-cuda-syntax-")
	if err != nil {
		return []string{fmt.Sprintf("%s:0:mkdirtemp: %v", dir, err)}, 0
	}
	defer os.RemoveAll(tmpDir)

	incDir := filepath.Join(tmpDir, "inc")
	if err := os.MkdirAll(incDir, 0o755); err != nil {
		return []string{fmt.Sprintf("%s:0:mkdir inc: %v", dir, err)}, 0
	}
	if err := os.WriteFile(filepath.Join(incDir, "t4x2_cuda_stubs.h"), []byte(cudaSyntaxStubHeader), 0o644); err != nil {
		return []string{fmt.Sprintf("%s:0:write stubs: %v", dir, err)}, 0
	}

	var allSections []parsedPatchSection
	for _, p := range patchPaths {
		secs, err := parsePatchFileSections(p)
		if err != nil {
			findings = append(findings, fmt.Sprintf("%s:0:parse error: %v", p, err))
			continue
		}
		allSections = append(allSections, secs...)
	}

	// Pass 1: materialize all newly added standalone headers (e.g. t4x2-fx-desc.h).
	var newHeaders []parsedPatchSection
	for _, sec := range allSections {
		if !sec.isNewFile || !strings.HasSuffix(sec.targetPath, ".h") {
			continue
		}
		var content strings.Builder
		for _, h := range sec.hunks {
			for _, raw := range h.lines {
				if strings.HasPrefix(raw, "+") {
					content.WriteString(raw[1:])
					content.WriteByte('\n')
				}
			}
		}
		basePath := filepath.Join(incDir, filepath.Base(sec.targetPath))
		if err := os.WriteFile(basePath, []byte(content.String()), 0o644); err != nil {
			findings = append(findings, fmt.Sprintf("%s:0:write header %s: %v", sec.patchPath, sec.targetPath, err))
			continue
		}
		newHeaders = append(newHeaders, sec)
	}

	runClang := func(label, tuName, tuSrc string) {
		tuPath := filepath.Join(tmpDir, tuName)
		if err := os.WriteFile(tuPath, []byte(tuSrc), 0o644); err != nil {
			findings = append(findings, fmt.Sprintf("%s:0:write TU: %v", label, err))
			return
		}
		cmd := exec.Command(
			clangPath,
			"-x", "c++",
			"-std=c++17",
			"-fsyntax-only",
			"-Wno-unused-function",
			"-Wno-unused-parameter",
			"-Wno-unused-variable",
			"-I"+incDir,
			tuPath,
		)
		out, err := cmd.CombinedOutput()
		if err != nil {
			findings = append(findings, fmt.Sprintf("%s:clang++ -fsyntax-only failed: %v\n%s", label, err, strings.TrimSpace(string(out))))
		}
	}

	// Check self-contained new headers that do not depend on upstream llama.cpp headers.
	for i, sec := range newHeaders {
		if filepath.Base(sec.targetPath) == "t4x2-fx-desc.h" {
			checkedUnits++
			runClang(sec.patchPath+":"+sec.targetPath, fmt.Sprintf("hdr_%d.cpp", i), fmt.Sprintf("#include %q\n", filepath.Base(sec.targetPath)))
		}
	}

	// Pass 2: syntax-check extracted CUDA hunks in every patched .cu file.
	for i, sec := range allSections {
		if !strings.HasSuffix(sec.targetPath, ".cu") {
			continue
		}
		tuSrc, n := buildCUDASyntaxTU(sec)
		if n == 0 {
			continue
		}
		checkedUnits += n
		runClang(sec.patchPath+":"+sec.targetPath, fmt.Sprintf("cuda_%d.cpp", i), tuSrc)
	}

	if checkedUnits == 0 && len(findings) == 0 {
		findings = append(findings, fmt.Sprintf("%s:0:no CUDA/header syntax units extracted for clang++ check", dir))
	}
	return findings, checkedUnits
}

var (
	cudaHeaderIncludeRe     = regexp.MustCompile(`^\s*#\s*include\s*[<"](?:cuda_runtime\.h|cuda\.h)[>"]`)
	cmakeLlamaCUDAIncludeRe = regexp.MustCompile(`target_include_directories\s*\(\s*llama\b[^)]*(?:CUDAToolkit_INCLUDE_DIRS|CUDA_INCLUDE_DIRS)`)
	cmakeLlamaCUDALinkRe    = regexp.MustCompile(`target_link_libraries\s*\(\s*llama\b[^)]*CUDA::cudart`)
)

// lintPatchedCMakeCUDAIncludes verifies that whenever a patch adds a src/*.cpp
// file that includes <cuda_runtime.h> or <cuda.h>, the patch set also updates
// src/CMakeLists.txt to list that source and include CUDA toolkit headers on
// the llama target (preventing O4a shadow-toolkit include failures).
func lintPatchedCMakeCUDAIncludes(dir string) (findings []string, checked int) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return []string{fmt.Sprintf("%s:0:unreadable patch dir: %v", dir, err)}, 0
	}
	var patchPaths []string
	for _, e := range entries {
		if !e.IsDir() && strings.HasSuffix(e.Name(), ".patch") {
			patchPaths = append(patchPaths, filepath.Join(dir, e.Name()))
		}
	}
	sort.Strings(patchPaths)
	if len(patchPaths) == 0 {
		return []string{fmt.Sprintf("%s:0:no *.patch files found", dir)}, 0
	}

	var cudaCppSources []string
	var cmakeAddedLines []string

	for _, p := range patchPaths {
		secs, err := parsePatchFileSections(p)
		if err != nil {
			findings = append(findings, fmt.Sprintf("%s:0:parse error: %v", p, err))
			continue
		}
		checked++
		for _, sec := range secs {
			if strings.HasPrefix(sec.targetPath, "src/") && strings.HasSuffix(sec.targetPath, ".cpp") {
				includesCUDA := false
				for _, h := range sec.hunks {
					for _, raw := range h.lines {
						if strings.HasPrefix(raw, "+") && cudaHeaderIncludeRe.MatchString(raw[1:]) {
							includesCUDA = true
							break
						}
					}
					if includesCUDA {
						break
					}
				}
				if includesCUDA {
					cudaCppSources = append(cudaCppSources, sec.targetPath)
				}
			}
			if sec.targetPath == "src/CMakeLists.txt" {
				for _, h := range sec.hunks {
					for _, raw := range h.lines {
						if strings.HasPrefix(raw, "+") {
							cmakeAddedLines = append(cmakeAddedLines, raw[1:])
						}
					}
				}
			}
		}
	}

	if len(cudaCppSources) == 0 {
		return findings, checked
	}

	cmakeJoined := strings.Join(cmakeAddedLines, "\n")
	for _, src := range cudaCppSources {
		base := filepath.Base(src)
		if !strings.Contains(cmakeJoined, base) {
			findings = append(findings, fmt.Sprintf("%s:0:patched CUDA-including source %s is not added to src/CMakeLists.txt", dir, src))
		}
	}
	if !cmakeLlamaCUDAIncludeRe.MatchString(cmakeJoined) && !cmakeLlamaCUDALinkRe.MatchString(cmakeJoined) {
		findings = append(findings, fmt.Sprintf("%s:0:patched src/*.cpp includes CUDA headers (%s) but src/CMakeLists.txt omits target_include_directories(llama ... CUDAToolkit_INCLUDE_DIRS)", dir, strings.Join(cudaCppSources, ", ")))
	}
	return findings, checked
}
