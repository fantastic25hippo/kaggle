package qualify

import (
	"context"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"
)

func TestParsePeakVRAMPerGPU(t *testing.T) {
	peaks, err := ParsePeakVRAMPerGPU("11000,11500\n\n12500,12400\n12300,12600\nbad,1\n1,2,3\n")
	if err != nil {
		t.Fatalf("ParsePeakVRAMPerGPU: %v", err)
	}
	if !reflect.DeepEqual(peaks, []int{12500, 12600}) {
		t.Fatalf("peaks=%v, want [12500 12600]", peaks)
	}
	if _, err := ParsePeakVRAMPerGPU("\n  \nnot-a-number\n"); err == nil {
		t.Fatalf("expected error when no valid VRAM samples")
	}
}

func TestRunLiveFailsClosedWithoutOnVMVRAMPeaks(t *testing.T) {
	client, kid := newVerifyTestJWS(t, func(code string) (string, string, time.Duration) {
		script, marker := verifyDecodeShell(code)
		switch {
		case strings.Contains(script, "__KGRUN_GPU_"):
			gi := strings.Index(script, "__KGRUN_GPU_")
			pfx := script[gi : gi+strings.Index(script[gi:], "SMI")]
			out := pfx + "SMI\n" +
				"0, Tesla T4, 580.178.04, 00000000:00:04.0, 3, 16, Disabled, 70.00, 1590, 5001, 1590, 5001, 45, 0x0, Not Active, Not Active\n" +
				pfx + "CUDA\n" + `{"p2p_matrix":[[true,true],[true,true]],"rlimit_memlock_bytes":67108864}` + "\n" +
				pfx + "DMON\n\n" +
				pfx + "END\n"
			return out + marker + "0\n", "", 0
		case strings.Contains(script, "__KGRUN_BOOTLOG_"):
			bi := strings.Index(script, "__KGRUN_BOOTLOG_")
			pfx := script[bi : bi+strings.Index(script[bi:], "BOOT_BEGIN")]
			return pfx + "BOOT_BEGIN\n" + `{"state":"READY","engine_source":"kaggle_input","model_source":"kaggle_input","stderr_sink":"file"}` + "\n" + pfx + "BOOT_END\n" + pfx + "LOG_BEGIN\n\n" + pfx + "LOG_END\n" + marker + "0\n", "", 0
		case strings.Contains(script, "bench-suite"):
			return benchSuiteUsedMarker + "\n" + `{"cold":{"ms":1,"timings":{"prompt_per_second":1000,"predicted_per_second":60}},"warm":{"ms":1,"timings":{"predicted_per_second":60}},"tools":[],"soak_ok":105}` + "\n" + marker + "0\n", "", 0
		default:
			return marker + "0\n", "", 0
		}
	})
	_, err := Run(context.Background(), RunDeps{JWS: client, KernelID: kid}, RunOptions{
		ConfigsDir: filepath.Join("..", "..", "configs"),
		NsysMode:   "off",
	})
	if err == nil || !strings.Contains(err.Error(), "no valid per-GPU VRAM samples") {
		t.Fatalf("expected fail-closed VRAM error, got %v", err)
	}
}
