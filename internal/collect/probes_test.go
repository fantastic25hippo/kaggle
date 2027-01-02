package collect_test

import (
	"context"
	"crypto/sha1"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/collect"
	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
	"github.com/fantastic25hippo/kaggle/internal/shellquote"
)

// CollectGPU merges `kgrun-vm probe-sys` (rlimit + input disk bench) with
// the lean inline CUDA ctypes probe (P2P + pinned) in 1 WS dial, fail-open.
func TestCollectGPUMergesProbeSysAndInlineCUDA(t *testing.T) {
	const (
		sysJSON  = `{"rlimit_memlock_bytes":33554432,"input_seq_read_mib_s":111.11,"input_rand_4k_mib_s":22.22,"input_rand_256k_mib_s":33.33}` + "\n"
		cudaJSON = `{"p2p_matrix":[[true,true],[true,true]],"cuda_pinned_max_mib":512}` + "\n"
		smiCSV   = "0, Tesla T4, 580.178.04, 00000000:00:04.0, 3, 16, Disabled, 70, 1590, 5001, 1470, 5000, 62, 0x0, Not Active, Not Active\n"
		dmonRaw  = "# gpu pwr gtemp mtemp sm mem enc dec jpg ofa mclk pclk rxpci txpci\n# Idx W C C % % % % % % MHz MHz MB/s MB/s\n 0 60 55 - 85 50 0 0 0 0 5000 1470 100 120\n"
	)
	var seenInner string
	var dials int
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !strings.HasPrefix(r.URL.Path, testPath+"/api/kernels/kid-1/channels") {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		dials++
		hj := w.(http.Hijacker)
		conn, rw, err := hj.Hijack()
		if err != nil {
			return
		}
		defer conn.Close()
		sum := sha1.Sum([]byte(r.Header.Get("Sec-WebSocket-Key") + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"))
		_, _ = rw.WriteString("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: " + base64.StdEncoding.EncodeToString(sum[:]) + "\r\n\r\n")
		_ = rw.Flush()
		rawReq, err := readClientFrame(rw.Reader)
		if err != nil {
			return
		}
		var req struct {
			Header struct {
				MsgID string `json:"msg_id"`
			} `json:"header"`
			Content struct {
				Code string `json:"code"`
			} `json:"content"`
		}
		_ = json.Unmarshal(rawReq, &req)
		inner, marker, pfx := decodeExecShellInner(req.Content.Code)
		seenInner = inner
		out := pfx + "SMI\n" + smiCSV +
			pfx + "HOST\n[cpu_cores]\n4\n" +
			pfx + "TOPO\nGPU0\tX\tPHB\nGPU1\tPHB\tX\n" +
			pfx + "PROBESYS\n" + sysJSON +
			pfx + "CUDA\n" + cudaJSON +
			pfx + "DMON\n" + dmonRaw +
			pfx + "END\n" + marker + "0\n"
		_ = writeServerTextFrame(conn, map[string]any{
			"channel":       "iopub",
			"header":        map[string]any{"msg_type": "stream"},
			"parent_header": map[string]any{"msg_id": req.Header.MsgID},
			"content":       map[string]any{"name": "stdout", "text": out},
		})
		_ = writeServerTextFrame(conn, map[string]any{
			"channel":       "shell",
			"header":        map[string]any{"msg_type": "execute_reply"},
			"parent_header": map[string]any{"msg_id": req.Header.MsgID},
			"content":       map[string]any{"status": "ok"},
		})
	}))
	defer srv.Close()

	sec, _ := secreturl.Parse(srv.URL + testPath)
	jc := jws.New(sec, sec.HTTPClient(nil, 2*time.Second))
	art, err := collect.CollectGPU(context.Background(), jc, "kid-1", collect.GPUCollectOptions{
		RunID: "r-sys", PlanSHA256: "def", VMBinPath: "/tmp/kgrun/bin/kgrun-vm-fake", DmonLogPath: "/tmp/kgrun/state/dmon.log",
	})
	if err != nil {
		t.Fatalf("CollectGPU: %v", err)
	}
	if dials != 1 {
		t.Fatalf("expected exactly 1 WS dial for CollectGPU, got %d", dials)
	}
	if !strings.Contains(seenInner, "/tmp/kgrun/bin/kgrun-vm-fake") || !strings.Contains(seenInner, "probe-sys") {
		t.Fatalf("probe-sys script not dispatched as expected: %q", seenInner)
	}
	if !strings.Contains(seenInner, fmt.Sprintf("tail -n %d", collect.MaxDmonTailLines)) || !strings.Contains(seenInner, "grep -m1") {
		t.Fatalf("dmon section should use bounded read command: %q", seenInner)
	}
	if art.Host.CPUCores != 4 || len(art.Topology.TopoLinks) == 0 || art.DmonActive.Samples != 1 {
		t.Fatalf("host/topo/dmon sections not parsed: cores=%d links=%v dmon=%+v", art.Host.CPUCores, art.Topology.TopoLinks, art.DmonActive)
	}
	if art.Host.RLimitMemlockBytes != 33554432 || art.Host.InputSeqReadMiBS != 111.11 ||
		art.Host.InputRand4KMiBS != 22.22 || art.Host.InputRand256KMiBS != 33.33 {
		t.Fatalf("probe-sys fields not merged: %+v", art.Host)
	}
	if !art.LiveP2P() || art.Host.CUDAPinnedMaxMiB != 512 {
		t.Fatalf("inline CUDA fields not merged: liveP2P=%v pinned=%d", art.LiveP2P(), art.Host.CUDAPinnedMaxMiB)
	}
	// Extract the embedded inline Python heredoc and verify it stays CUDA-only.
	pyStart := strings.Index(seenInner, "python3 - <<'")
	if pyStart < 0 {
		t.Fatalf("missing inline python3 heredoc in batched script: %s", seenInner)
	}
	seenPython := seenInner[pyStart:]
	for _, banned := range []string{"rlimit_memlock", "RLIMIT_MEMLOCK", "input_seq_read", "/kaggle/input"} {
		if strings.Contains(seenPython, banned) {
			t.Fatalf("inline probe still contains %q (moved to probe-sys): %s", banned, seenPython)
		}
	}
	for _, want := range []string{`find_library("cudart")`, "libcudart.so.13", "libcudart.so.12", "cudaDeviceCanAccessPeer", "cudaHostAlloc"} {
		if !strings.Contains(seenPython, want) {
			t.Fatalf("inline probe missing %q: %s", want, seenPython)
		}
	}
}

func writeSyntheticDmonLog(tb testing.TB, path string, idlePairs int, activeTail bool) int64 {
	tb.Helper()
	var sb strings.Builder
	sb.Grow((idlePairs*2 + 4) * 86)
	sb.WriteString("# gpu   pwr gtemp mtemp    sm   mem   enc   dec   jpg   ofa  mclk  pclk rxpci txpci\n")
	sb.WriteString("# Idx     W     C     C     %     %     %     %     %     %   MHz   MHz  MB/s  MB/s\n")
	const idleRow0 = "    0    20    40     -     0     0     0     0     0     0  5000  1470    10    20\n"
	const idleRow1 = "    1    22    41     -     0     0     0     0     0     0  5000  1500    10    20\n"
	for i := 0; i < idlePairs; i++ {
		sb.WriteString(idleRow0)
		sb.WriteString(idleRow1)
	}
	if activeTail {
		sb.WriteString("    0    62    60     -    90    55     0     0     0     0  5000  1470   120   140\n")
		sb.WriteString("    1    68    66     -    80    59     0     0     0     0  5000  1500   100   160\n")
	}
	if err := os.WriteFile(path, []byte(sb.String()), 0644); err != nil {
		tb.Fatalf("write synthetic dmon.log: %v", err)
	}
	fi, err := os.Stat(path)
	if err != nil {
		tb.Fatalf("stat synthetic dmon.log: %v", err)
	}
	return fi.Size()
}

func TestBuildDmonReadCommandMultiHourAndEdgeCases(t *testing.T) {
	t.Run("multi_hour_over_4mib", func(t *testing.T) {
		logPath := filepath.Join(t.TempDir(), "dmon.log")
		size := writeSyntheticDmonLog(t, logPath, 27500, true)
		if size <= 4<<20 {
			t.Fatalf("expected synthetic log > 4 MiB, got %d bytes", size)
		}
		out, err := exec.Command("sh", "-c", collect.BuildDmonReadCommand(logPath)).Output()
		if err != nil {
			t.Fatalf("BuildDmonReadCommand failed: %v", err)
		}
		if len(out) >= 1<<20 {
			t.Fatalf("bounded dmon output too large: %d bytes (want << 4 MiB)", len(out))
		}
		act, ov, err := collect.ParseDmon(string(out), 10)
		if err != nil {
			t.Fatalf("ParseDmon on bounded tail: %v", err)
		}
		if ov.Samples != collect.MaxDmonTailLines {
			t.Fatalf("overall samples=%d, want %d", ov.Samples, collect.MaxDmonTailLines)
		}
		if act.Samples != 2 || act.SM.Peak != 90 || act.Pwr.Peak != 68 {
			t.Fatalf("unexpected active tail metrics: %+v", act)
		}
	})

	t.Run("short_log_duplicate_header", func(t *testing.T) {
		logPath := filepath.Join(t.TempDir(), "dmon.log")
		writeSyntheticDmonLog(t, logPath, 1, true)
		out, err := exec.Command("sh", "-c", collect.BuildDmonReadCommand(logPath)).Output()
		if err != nil {
			t.Fatalf("BuildDmonReadCommand short log: %v", err)
		}
		act, ov, err := collect.ParseDmon(string(out), 10)
		if err != nil {
			t.Fatalf("ParseDmon short log: %v", err)
		}
		if ov.Samples != 4 || act.Samples != 2 {
			t.Fatalf("unexpected short log counts (duplicate header must not duplicate samples): overall=%d active=%d", ov.Samples, act.Samples)
		}
	})

	t.Run("missing_and_empty_fail_open", func(t *testing.T) {
		missing := filepath.Join(t.TempDir(), "missing.log")
		out, err := exec.Command("sh", "-c", collect.BuildDmonReadCommand(missing)).Output()
		if err != nil || len(out) != 0 {
			t.Fatalf("missing log: err=%v out=%q, want nil/empty", err, string(out))
		}
		empty := filepath.Join(t.TempDir(), "empty.log")
		if err := os.WriteFile(empty, nil, 0644); err != nil {
			t.Fatalf("write empty log: %v", err)
		}
		out, err = exec.Command("sh", "-c", collect.BuildDmonReadCommand(empty)).Output()
		if err != nil || len(out) != 0 {
			t.Fatalf("empty log: err=%v out=%q, want nil/empty", err, string(out))
		}
	})
}

func BenchmarkDmonReadAndParse50k(b *testing.B) {
	logPath := filepath.Join(b.TempDir(), "dmon.log")
	// 24,998 idle pairs + 2 header lines + 2 active rows = 50,000 lines (~4.2 MiB).
	writeSyntheticDmonLog(b, logPath, 24998, true)

	unboundedCmd := "cat " + shellquote.Quote(logPath) + " 2>/dev/null || true"
	boundedCmd := collect.BuildDmonReadCommand(logPath)

	fullRaw, err := exec.Command("sh", "-c", unboundedCmd).Output()
	if err != nil {
		b.Fatalf("unbounded read: %v", err)
	}
	boundedRaw, err := exec.Command("sh", "-c", boundedCmd).Output()
	if err != nil {
		b.Fatalf("bounded read: %v", err)
	}

	b.Run("Before_UnboundedTwoReads_EndToEnd", func(b *testing.B) {
		var totalBytes int64
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			for r := 0; r < 2; r++ {
				out, err := exec.Command("sh", "-c", unboundedCmd).Output()
				if err != nil {
					b.Fatalf("cat failed: %v", err)
				}
				totalBytes += int64(len(out))
				if _, _, err := collect.ParseDmon(string(out), 10); err != nil {
					b.Fatalf("ParseDmon failed: %v", err)
				}
			}
		}
		b.ReportMetric(float64(totalBytes)/float64(b.N), "payload-bytes/op")
		b.ReportMetric(2, "reads/op")
	})

	b.Run("After_BoundedSingleRead_EndToEnd", func(b *testing.B) {
		var totalBytes int64
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			out, err := exec.Command("sh", "-c", boundedCmd).Output()
			if err != nil {
				b.Fatalf("bounded read failed: %v", err)
			}
			totalBytes += int64(len(out))
			if _, _, err := collect.ParseDmon(string(out), 10); err != nil {
				b.Fatalf("ParseDmon failed: %v", err)
			}
		}
		b.ReportMetric(float64(totalBytes)/float64(b.N), "payload-bytes/op")
		b.ReportMetric(1, "reads/op")
	})

	b.Run("Before_ParseDmon_Full50k_Twice", func(b *testing.B) {
		raw := string(fullRaw)
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			for r := 0; r < 2; r++ {
				if _, _, err := collect.ParseDmon(raw, 10); err != nil {
					b.Fatalf("ParseDmon failed: %v", err)
				}
			}
		}
		b.ReportMetric(float64(len(raw)*2), "payload-bytes/op")
		b.ReportMetric(2, "reads/op")
	})

	b.Run("After_ParseDmon_BoundedTail_Once", func(b *testing.B) {
		raw := string(boundedRaw)
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			if _, _, err := collect.ParseDmon(raw, 10); err != nil {
				b.Fatalf("ParseDmon failed: %v", err)
			}
		}
		b.ReportMetric(float64(len(raw)), "payload-bytes/op")
		b.ReportMetric(1, "reads/op")
	})
}
