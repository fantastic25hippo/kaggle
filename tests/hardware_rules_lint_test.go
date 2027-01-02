package tests

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

type fullHardwareConfig struct {
	VramPerGPU         int     `json:"vram_per_gpu_mib"`
	Headroom           int     `json:"vram_safety_headroom_mib"`
	TDPW               int     `json:"tdp_w"`
	IdleVRAMTolerance  int     `json:"idle_vram_tolerance_mib"`
	HostRAMCeiling     int     `json:"host_ram_ceiling_mib"`
	HostRAMHeadroom    int     `json:"host_ram_headroom_mib"`
	PureReadBWPerGPU   float64 `json:"pure_read_bw_gb_s_per_gpu"`
	PureReadBWDual     float64 `json:"pure_read_bw_gb_s_dual"`
	FP16C16FTFLOPSDual float64 `json:"fp16_c16f_tflops_dual"`
	FP16C32FTFLOPSDual float64 `json:"fp16_c32f_tflops_dual"`
}

func docLintHasDecimal(text, needle string) bool {
	if needle == "" {
		return false
	}
	for start := 0; ; {
		idx := strings.Index(text[start:], needle)
		if idx < 0 {
			break
		}
		pos := start + idx
		beforeOK := pos == 0 || (!isDigit(text[pos-1]) && text[pos-1] != '.')
		end := pos + len(needle)
		afterOK := end == len(text) || !isDigit(text[end])
		if beforeOK && afterOK {
			return true
		}
		start = pos + 1
	}
	return false
}

func checkHardwareConfigFullParity(docPath, hwConfigPath, suiteConfigPath string) []string {
	var errs []string
	docBytes, err := os.ReadFile(docPath)
	if err != nil {
		return []string{fmt.Sprintf("read %s: %v", docPath, err)}
	}
	hwBytes, err := os.ReadFile(hwConfigPath)
	if err != nil {
		return []string{fmt.Sprintf("read %s: %v", hwConfigPath, err)}
	}
	suiteBytes, err := os.ReadFile(suiteConfigPath)
	if err != nil {
		return []string{fmt.Sprintf("read %s: %v", suiteConfigPath, err)}
	}
	var hw fullHardwareConfig
	if err := json.Unmarshal(hwBytes, &hw); err != nil {
		return []string{fmt.Sprintf("parse %s: %v", hwConfigPath, err)}
	}
	var suite suiteDocConfig
	if err := json.Unmarshal(suiteBytes, &suite); err != nil {
		return []string{fmt.Sprintf("parse %s: %v", suiteConfigPath, err)}
	}

	text := string(docBytes)

	lockedInts := []struct {
		name string
		got  int
		want int
	}{
		{"vram_per_gpu_mib", hw.VramPerGPU, 14911},
		{"total_vram_dual_mib", 2 * hw.VramPerGPU, 29822},
		{"vram_safety_headroom_mib", hw.Headroom, 1024},
		{"tdp_w", hw.TDPW, 70},
		{"idle_vram_tolerance_mib", hw.IdleVRAMTolerance, 256},
		{"host_ram_ceiling_mib", hw.HostRAMCeiling, 30720},
		{"host_ram_headroom_mib", hw.HostRAMHeadroom, 5120},
		{"experimental_vram_bar_mib", suite.ExperimentalVRAMBar, 13887},
	}
	for _, c := range lockedInts {
		if c.got != c.want {
			errs = append(errs, fmt.Sprintf("%s=%d != locked %d", c.name, c.got, c.want))
		}
		if !docLintHasNumber(text, c.got) {
			errs = append(errs, fmt.Sprintf("%s missing %s=%d", docPath, c.name, c.got))
		}
	}

	lockedFloats := []struct {
		name string
		got  float64
		want float64
	}{
		{"pure_read_bw_gb_s_per_gpu", hw.PureReadBWPerGPU, 277.4},
		{"pure_read_bw_gb_s_dual", hw.PureReadBWDual, 554.93},
		{"fp16_c16f_tflops_dual", hw.FP16C16FTFLOPSDual, 78.07},
		{"fp16_c32f_tflops_dual", hw.FP16C32FTFLOPSDual, 65.39},
	}
	for _, c := range lockedFloats {
		if c.got != c.want {
			errs = append(errs, fmt.Sprintf("%s=%g != locked %g", c.name, c.got, c.want))
		}
		formatted := strconv.FormatFloat(c.got, 'f', -1, 64)
		if !docLintHasDecimal(text, formatted) {
			errs = append(errs, fmt.Sprintf("%s missing %s=%s", docPath, c.name, formatted))
		}
	}

	return errs
}

var bannedCUDAPatterns = []string{
	"is_bf16_supported",
	"/usr/local/cuda/lib64/stubs/libcuda.so",
}

func isBannedCUDAPatternTarget(rel string) bool {
	slash := filepath.ToSlash(rel)
	base := filepath.Base(slash)
	if strings.HasPrefix(slash, ".git/") || strings.HasSuffix(base, "_test.go") {
		return false
	}
	if base == "CMakeLists.txt" || base == "Makefile" {
		return true
	}
	switch filepath.Ext(base) {
	case ".sh", ".go", ".cpp", ".hpp", ".c", ".h", ".cu", ".cmake":
		return true
	default:
		return false
	}
}

func checkBannedCUDAPatterns(root string, relPaths []string) ([]string, int) {
	var errs []string
	scanned := 0
	for _, rel := range relPaths {
		if !isBannedCUDAPatternTarget(rel) {
			continue
		}
		data, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(rel)))
		if err != nil {
			errs = append(errs, fmt.Sprintf("read %s: %v", rel, err))
			continue
		}
		scanned++
		lines := strings.Split(string(data), "\n")
		for idx, line := range lines {
			for _, pat := range bannedCUDAPatterns {
				if strings.Contains(line, pat) {
					errs = append(errs, fmt.Sprintf("%s:%d contains banned CUDA pattern %q", rel, idx+1, pat))
				}
			}
		}
	}
	return errs, scanned
}

func checkGGMLNativeOff(compileGoPath, cmakePath string) []string {
	var errs []string
	compileBytes, err := os.ReadFile(compileGoPath)
	if err != nil {
		errs = append(errs, fmt.Sprintf("read %s: %v", compileGoPath, err))
	} else if !strings.Contains(string(compileBytes), "-DGGML_NATIVE=OFF") {
		errs = append(errs, fmt.Sprintf("%s missing -DGGML_NATIVE=OFF", compileGoPath))
	}

	cmakeBytes, err := os.ReadFile(cmakePath)
	if err != nil {
		errs = append(errs, fmt.Sprintf("read %s: %v", cmakePath, err))
	} else {
		cmakeText := string(cmakeBytes)
		if !strings.Contains(cmakeText, "set(GGML_NATIVE OFF") {
			errs = append(errs, fmt.Sprintf("%s missing set(GGML_NATIVE OFF", cmakePath))
		}
		if !strings.Contains(cmakeText, "add_compile_definitions(GGML_NATIVE=OFF)") {
			errs = append(errs, fmt.Sprintf("%s missing add_compile_definitions(GGML_NATIVE=OFF)", cmakePath))
		}
	}
	return errs
}

func TestHardwareConfigFullParity(t *testing.T) {
	t.Parallel()
	root := repoRoot(t)
	docPath := filepath.Join(root, "docs", "t4x2-hardware.md")
	hwPath := filepath.Join(root, "configs", "hardware", "t4x2.json")
	suitePath := filepath.Join(root, "configs", "suites", "interactive-coding.json")

	if errs := checkHardwareConfigFullParity(docPath, hwPath, suitePath); len(errs) != 0 {
		t.Fatalf("full hardware config parity failed:\n%s", strings.Join(errs, "\n"))
	}

	// Decimal boundary checks: substrings of longer floats must not false-pass.
	if !docLintHasDecimal("`277.4 GB/s`", "277.4") {
		t.Fatal("expected exact decimal match for 277.4")
	}
	for _, sample := range []string{"1277.4 GB/s", "277.45 GB/s", "0.277.4 GB/s"} {
		if docLintHasDecimal(sample, "277.4") {
			t.Fatalf("expected non-digit boundary to reject %q for 277.4", sample)
		}
	}

	dir := t.TempDir()
	realDoc, err := os.ReadFile(docPath)
	if err != nil {
		t.Fatal(err)
	}
	realHW, err := os.ReadFile(hwPath)
	if err != nil {
		t.Fatal(err)
	}

	// Negative: drifted integer field in t4x2.json.
	badIntHW := docLintWrite(t, dir, "bad_int.json", strings.Replace(string(realHW), `"tdp_w": 70`, `"tdp_w": 75`, 1))
	errs := checkHardwareConfigFullParity(docPath, badIntHW, suitePath)
	if !strings.Contains(strings.Join(errs, "\n"), "tdp_w=75 != locked 70") {
		t.Fatalf("drifted integer in t4x2.json: expected failure, got %v", errs)
	}

	// Negative: drifted float field in t4x2.json.
	badFloatHW := docLintWrite(t, dir, "bad_float.json", strings.Replace(string(realHW), `"fp16_c16f_tflops_dual": 78.07`, `"fp16_c16f_tflops_dual": 79.07`, 1))
	errs = checkHardwareConfigFullParity(docPath, badFloatHW, suitePath)
	if !strings.Contains(strings.Join(errs, "\n"), "fp16_c16f_tflops_dual=79.07 != locked 78.07") {
		t.Fatalf("drifted float in t4x2.json: expected failure, got %v", errs)
	}

	// Negative: missing integer in docs/t4x2-hardware.md.
	missingIntDoc := docLintWrite(t, dir, "missing_int.md", strings.ReplaceAll(string(realDoc), "5,120", "4,096"))
	errs = checkHardwareConfigFullParity(missingIntDoc, hwPath, suitePath)
	if !strings.Contains(strings.Join(errs, "\n"), "missing host_ram_headroom_mib=5120") {
		t.Fatalf("missing integer in doc: expected failure, got %v", errs)
	}

	// Negative: missing float in docs/t4x2-hardware.md (replaced with longer float to verify boundary guard).
	missingFloatDoc := docLintWrite(t, dir, "missing_float.md", strings.ReplaceAll(string(realDoc), "554.93", "554.931"))
	errs = checkHardwareConfigFullParity(missingFloatDoc, hwPath, suitePath)
	if !strings.Contains(strings.Join(errs, "\n"), "missing pure_read_bw_gb_s_dual=554.93") {
		t.Fatalf("missing float in doc: expected failure, got %v", errs)
	}
}

func TestBannedCUDAPatterns(t *testing.T) {
	t.Parallel()
	root := repoRoot(t)
	files := trackedFiles(t, root)
	errs, scanned := checkBannedCUDAPatterns(root, files)
	if len(errs) != 0 {
		t.Fatalf("banned CUDA patterns found in tracked files:\n%s", strings.Join(errs, "\n"))
	}
	if scanned == 0 {
		t.Fatal("expected to scan at least one tracked build/code file")
	}

	// Target filter positive & negative checks.
	for _, want := range []string{"Makefile", "t4x2-kaggle-engine/CMakeLists.txt", "cmake/t4.cmake", "internal/build/compile.go", "internal/supervisor/supervisor.sh", "engine/k.cu", "engine/k.cpp"} {
		if !isBannedCUDAPatternTarget(want) {
			t.Fatalf("expected %s to be a banned-CUDA scan target", want)
		}
	}
	for _, skip := range []string{"tests/hardware_rules_lint_test.go", "KAGGLE_DISCOVERY_LOG.md", "docs/t4x2-hardware.md", ".git/config"} {
		if isBannedCUDAPatternTarget(skip) {
			t.Fatalf("expected %s to be excluded from banned-CUDA scan", skip)
		}
	}

	// Negative fixtures: synthetic is_bf16_supported and stubs/libcuda.so hits.
	dir := t.TempDir()
	docLintWrite(t, dir, "probe.sh", "if torch.cuda.is_bf16_supported(): pass\n")
	docLintWrite(t, dir, "CMakeLists.txt", "target_link_libraries(app /usr/local/cuda/lib64/stubs/libcuda.so)\n")
	docLintWrite(t, dir, "clean.go", "package clean\nconst arch = \"sm_75\"\n")
	docLintWrite(t, dir, "ignored_test.go", "package clean\nconst s = \"is_bf16_supported\"\n")
	docLintWrite(t, dir, "notes.md", "Historical note: is_bf16_supported and /usr/local/cuda/lib64/stubs/libcuda.so\n")

	fixtureErrs, fixtureScanned := checkBannedCUDAPatterns(dir, []string{"probe.sh", "CMakeLists.txt", "clean.go", "ignored_test.go", "notes.md"})
	if fixtureScanned != 3 {
		t.Fatalf("expected 3 scanned fixture files, got %d", fixtureScanned)
	}
	joined := strings.Join(fixtureErrs, "\n")
	for _, want := range []string{
		`probe.sh:1 contains banned CUDA pattern "is_bf16_supported"`,
		`CMakeLists.txt:1 contains banned CUDA pattern "/usr/local/cuda/lib64/stubs/libcuda.so"`,
	} {
		if !strings.Contains(joined, want) {
			t.Fatalf("expected banned CUDA fixture error %q, got:\n%s", want, joined)
		}
	}
	if len(fixtureErrs) != 2 {
		t.Fatalf("expected exactly 2 fixture errors, got %d:\n%s", len(fixtureErrs), joined)
	}
}

func TestGGMLNativeOffEnforced(t *testing.T) {
	t.Parallel()
	root := repoRoot(t)
	compilePath := filepath.Join(root, "internal", "build", "compile.go")
	cmakePath := filepath.Join(root, "t4x2-kaggle-engine", "CMakeLists.txt")

	if errs := checkGGMLNativeOff(compilePath, cmakePath); len(errs) != 0 {
		t.Fatalf("GGML_NATIVE=OFF enforcement failed:\n%s", strings.Join(errs, "\n"))
	}

	dir := t.TempDir()
	realCompile, err := os.ReadFile(compilePath)
	if err != nil {
		t.Fatal(err)
	}
	realCMake, err := os.ReadFile(cmakePath)
	if err != nil {
		t.Fatal(err)
	}

	// Negative: compile.go missing -DGGML_NATIVE=OFF.
	badCompile := docLintWrite(t, dir, "compile.go", strings.ReplaceAll(string(realCompile), "-DGGML_NATIVE=OFF", ""))
	errs := checkGGMLNativeOff(badCompile, cmakePath)
	if !strings.Contains(strings.Join(errs, "\n"), "missing -DGGML_NATIVE=OFF") {
		t.Fatalf("missing -DGGML_NATIVE=OFF: expected failure, got %v", errs)
	}

	// Negative: CMakeLists.txt missing set(GGML_NATIVE OFF.
	badCMakeSet := docLintWrite(t, dir, "CMakeLists_noset.txt", strings.ReplaceAll(string(realCMake), "set(GGML_NATIVE OFF", "set(GGML_NATIVE ON"))
	errs = checkGGMLNativeOff(compilePath, badCMakeSet)
	if !strings.Contains(strings.Join(errs, "\n"), "missing set(GGML_NATIVE OFF") {
		t.Fatalf("missing set(GGML_NATIVE OFF: expected failure, got %v", errs)
	}

	// Negative: CMakeLists.txt missing add_compile_definitions(GGML_NATIVE=OFF).
	badCMakeDef := docLintWrite(t, dir, "CMakeLists_nodef.txt", strings.ReplaceAll(string(realCMake), "add_compile_definitions(GGML_NATIVE=OFF)", ""))
	errs = checkGGMLNativeOff(compilePath, badCMakeDef)
	if !strings.Contains(strings.Join(errs, "\n"), "missing add_compile_definitions(GGML_NATIVE=OFF)") {
		t.Fatalf("missing add_compile_definitions: expected failure, got %v", errs)
	}
}
