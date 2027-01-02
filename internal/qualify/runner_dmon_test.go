package qualify

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/collect"
)

func TestRefreshDmonAfterBenchBoundedMultiHourLog(t *testing.T) {
	logPath := filepath.Join(t.TempDir(), "dmon.log")
	var sb strings.Builder
	sb.WriteString("# gpu   pwr gtemp mtemp    sm   mem   enc   dec   jpg   ofa  mclk  pclk rxpci txpci\n")
	sb.WriteString("# Idx     W     C     C     %     %     %     %     %     %   MHz   MHz  MB/s  MB/s\n")
	const idleRow0 = "    0    20    40     -     0     0     0     0     0     0  5000  1470    10    20\n"
	const idleRow1 = "    1    22    41     -     0     0     0     0     0     0  5000  1500    10    20\n"
	for i := 0; i < 27500; i++ {
		sb.WriteString(idleRow0)
		sb.WriteString(idleRow1)
	}
	sb.WriteString("    0    62    60     -    90    55     0     0     0     0  5000  1470   120   140\n")
	sb.WriteString("    1    68    66     -    80    59     0     0     0     0  5000  1500   100   160\n")
	if err := os.WriteFile(logPath, []byte(sb.String()), 0644); err != nil {
		t.Fatalf("write synthetic dmon.log: %v", err)
	}
	fi, err := os.Stat(logPath)
	if err != nil {
		t.Fatalf("stat synthetic dmon.log: %v", err)
	}
	if fi.Size() <= 4<<20 {
		t.Fatalf("synthetic dmon.log must exceed 4 MiB, got %d bytes", fi.Size())
	}

	var mu sync.Mutex
	var payloadBytes int
	client, kid := newVerifyTestJWS(t, func(code string) (string, string, time.Duration) {
		script, marker := verifyDecodeShell(code)
		out, err := exec.Command("sh", "-c", script).Output()
		if err != nil {
			return marker + "1\n", err.Error(), 0
		}
		mu.Lock()
		payloadBytes = len(out)
		mu.Unlock()
		return string(out) + marker + "0\n", "", 0
	})

	gpu := &collect.GPUArtifact{}
	refreshDmonAfterBench(context.Background(), client, kid, gpu, logPath)

	mu.Lock()
	gotBytes := payloadBytes
	mu.Unlock()
	if gotBytes == 0 || gotBytes >= 1<<20 {
		t.Fatalf("expected bounded dmon transfer well below 4 MiB, got %d bytes", gotBytes)
	}
	if gpu.DmonOverall.Samples != collect.MaxDmonTailLines {
		t.Fatalf("expected %d tail samples, got %d", collect.MaxDmonTailLines, gpu.DmonOverall.Samples)
	}
	if gpu.DmonActive.Samples != 2 || gpu.DmonActive.SM.Peak != 90 || gpu.DmonActive.Pwr.Peak != 68 {
		t.Fatalf("unexpected active tail summary: %+v", gpu.DmonActive)
	}
}
