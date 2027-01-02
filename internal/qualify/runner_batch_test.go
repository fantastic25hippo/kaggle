package qualify

import (
	"bufio"
	"bytes"
	"compress/gzip"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

func gzipURLBase64(tb testing.TB, raw string) string {
	tb.Helper()
	var buf bytes.Buffer
	zw := gzip.NewWriter(&buf)
	if _, err := zw.Write([]byte(raw)); err != nil {
		tb.Fatalf("gzip write: %v", err)
	}
	if err := zw.Close(); err != nil {
		tb.Fatalf("gzip close: %v", err)
	}
	return base64.URLEncoding.EncodeToString(buf.Bytes())
}

// newCountingVerifyTestJWS spins up a loopback JWS WebSocket server that counts
// every WebSocket upgrade dial (1 per ExecShell call) and optionally injects
// per-dial handshake latency to benchmark orchestration overhead.
func newCountingVerifyTestJWS(tb testing.TB, dialLatency time.Duration, fn func(code string) (string, string, time.Duration)) (*jws.Client, string, *atomic.Int64, *atomic.Int64) {
	tb.Helper()
	const (
		jwe = "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..TEST_IV_0001.TEST_CT_0002.TEST_TAG_0003"
		kid = "kern-verify-bench"
	)
	var dials atomic.Int64
	var maxFrameBytes atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !strings.HasSuffix(r.URL.Path, "/api/kernels/"+kid+"/channels") {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		dials.Add(1)
		if dialLatency > 0 {
			time.Sleep(dialLatency)
		}
		hj, ok := w.(http.Hijacker)
		if !ok {
			http.Error(w, "no hijack", http.StatusInternalServerError)
			return
		}
		conn, rw, err := hj.Hijack()
		if err != nil {
			return
		}
		defer conn.Close()
		_, _ = rw.WriteString("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: " + verifyTestWSAccept(r.Header.Get("Sec-WebSocket-Key")) + "\r\n\r\n")
		_ = rw.Flush()
		br := bufio.NewReader(rw.Reader)
		for {
			raw, err := readVerifyTestClientFrame(br)
			if err != nil {
				return
			}
			var req struct {
				Header struct {
					MsgID   string `json:"msg_id"`
					MsgType string `json:"msg_type"`
				} `json:"header"`
				Content struct {
					Code string `json:"code"`
				} `json:"content"`
			}
			if json.Unmarshal(raw, &req) != nil || req.Header.MsgType != "execute_request" {
				continue
			}
			stdout, stderr, delay := fn(req.Content.Code)
			if delay > 0 {
				time.Sleep(delay)
			}
			if stdout != "" {
				msg := map[string]any{
					"channel":       "iopub",
					"header":        map[string]any{"msg_type": "stream"},
					"parent_header": map[string]any{"msg_id": req.Header.MsgID},
					"content":       map[string]any{"name": "stdout", "text": stdout},
				}
				if b, merr := json.Marshal(msg); merr == nil {
					for {
						cur := maxFrameBytes.Load()
						if int64(len(b)) <= cur || maxFrameBytes.CompareAndSwap(cur, int64(len(b))) {
							break
						}
					}
				}
				writeVerifyTestServerFrame(conn, msg)
			}
			if stderr != "" {
				writeVerifyTestServerFrame(conn, map[string]any{
					"channel":       "iopub",
					"header":        map[string]any{"msg_type": "stream"},
					"parent_header": map[string]any{"msg_id": req.Header.MsgID},
					"content":       map[string]any{"name": "stderr", "text": stderr},
				})
			}
			writeVerifyTestServerFrame(conn, map[string]any{
				"channel":       "shell",
				"header":        map[string]any{"msg_type": "execute_reply"},
				"parent_header": map[string]any{"msg_id": req.Header.MsgID},
				"content":       map[string]any{"status": "ok"},
			})
			writeVerifyTestServerFrame(conn, map[string]any{
				"channel":       "iopub",
				"header":        map[string]any{"msg_type": "status"},
				"parent_header": map[string]any{"msg_id": req.Header.MsgID},
				"content":       map[string]any{"execution_state": "idle"},
			})
		}
	}))
	tb.Cleanup(srv.Close)
	sec, err := secreturl.Parse(srv.URL + "/k/12345678/" + jwe + "/proxy")
	if err != nil {
		tb.Fatalf("parse fake secret URL: %v", err)
	}
	return jws.New(sec, sec.HTTPClient(nil, 10*time.Second)), kid, &dials, &maxFrameBytes
}

// simulatedRemoteVM handles both legacy unbatched scripts and batched scripts
// so the same loopback harness can benchmark before and after batching.
type simulatedRemoteVM struct {
	mu         sync.Mutex
	nsysFiles  map[string]string // remotePath -> raw CSV
	tmpFiles   map[string]string // tmpPath -> url-safe base64
	idleDmon   string
	activeDmon string
	vramLog    string
	benchJSON  string
	stopCalls  int
	chunkCalls int
	cleanupCnt int
}

func newSimulatedRemoteVM(nsysFiles map[string]string) *simulatedRemoteVM {
	return &simulatedRemoteVM{
		nsysFiles: nsysFiles,
		tmpFiles:  map[string]string{},
		idleDmon: strings.Join([]string{
			"# gpu   pwr gtemp mtemp    sm   mem   enc   dec   jpg   ofa  mclk  pclk rxpci txpci",
			"# Idx     W     C     C     %     %     %     %     %     %   MHz   MHz  MB/s  MB/s",
			"    0    20    40     -     0     0     0     0     0     0  5000  1470    10    20",
			"    1    22    41     -     0     0     0     0     0     0  5000  1500    10    20",
		}, "\n"),
		activeDmon: strings.Join([]string{
			"    0    62    60     -    90    55     0     0     0     0  5000  1470   120   140",
			"    1    68    66     -    80    59     0     0     0     0  5000  1500   100   160",
		}, "\n"),
		vramLog:   "11000,11500\n12200,12400\n",
		benchJSON: `{"cold":{"ms":1,"timings":{"prompt_per_second":1656.8,"predicted_per_second":65.69}},"warm":{"ms":1,"timings":{"predicted_per_second":65.69}},"prefill_smi":"1020, 5000, 69.5, Active\n990, 5000, 70.5, Not Active","decode_smi":"1450, 5000, 52.0, Not Active","tools":[],"soak_ok":0,"soak_http_err":0,"soak_timeout":0}`,
	}
}

func (vm *simulatedRemoteVM) handle(tb testing.TB) func(code string) (string, string, time.Duration) {
	return func(code string) (string, string, time.Duration) {
		script, marker := verifyDecodeShell(code)
		vm.mu.Lock()
		defer vm.mu.Unlock()

		switch {
		case strings.Contains(script, "__KGRUN_GPU_"):
			gi := strings.Index(script, "__KGRUN_GPU_")
			pfx := script[gi : gi+strings.Index(script[gi:], "SMI")]
			out := pfx + "SMI\n" +
				"0, Tesla T4, 580.178.04, 00000000:00:04.0, 3, 16, Disabled, 70.00, 1590, 5001, 1590, 5001, 45, 0x0, Not Active, Not Active\n" +
				pfx + "CUDA\n" + `{"p2p_matrix":[[true,true],[true,true]],"rlimit_memlock_bytes":67108864}` + "\n" +
				pfx + "DMON\n" + vm.idleDmon + "\n" +
				pfx + "END\n"
			return out + marker + "0\n", "", 0

		case strings.Contains(script, "__KGRUN_BOOTLOG_"):
			bi := strings.Index(script, "__KGRUN_BOOTLOG_")
			pfx := script[bi : bi+strings.Index(script[bi:], "BOOT_BEGIN")]
			return pfx + "BOOT_BEGIN\n" +
				`{"state":"READY","engine_source":"kaggle_input","model_source":"kaggle_input","stderr_sink":"file"}` +
				"\n" + pfx + "BOOT_END\n" + pfx + "LOG_BEGIN\nengine log line\n" + pfx + "LOG_END\n" + marker + "0\n", "", 0

		case strings.Contains(script, "__KGRUN_POSTBENCH_"):
			vm.stopCalls++
			pi := strings.Index(script, "__KGRUN_POSTBENCH_")
			pfx := script[pi : pi+strings.Index(script[pi:], "VRAM")]
			out := pfx + "VRAM\n" + vm.vramLog + "\n" +
				pfx + "DMON\n" + vm.idleDmon + "\n" + vm.activeDmon + "\n" +
				pfx + "END\n"
			return out + marker + "0\n", "", 0

		case strings.Contains(script, "__KGRUN_NSYS_"):
			ni := strings.Index(script, "__KGRUN_NSYS_")
			pfx := script[ni : ni+strings.Index(script[ni:], "TRACE")]
			rem := 1 << 20
			if ri := strings.Index(script, "rem="); ri >= 0 {
				var parsed int
				if _, err := fmt.Sscanf(script[ri+len("rem="):], "%d", &parsed); err == nil && parsed > 0 {
					rem = parsed
				}
			}
			targets := []struct {
				key        string
				remotePath string
				tmpPath    string
			}{
				{"TRACE", testNsysTracePath, "/tmp/kgrun/state/.nsys_trace.b64"},
				{"API", testNsysAPIPath, "/tmp/kgrun/state/.nsys_api.b64"},
				{"MEM", testNsysMemPath, "/tmp/kgrun/state/.nsys_mem.b64"},
			}
			var out strings.Builder
			for _, tgt := range targets {
				delete(vm.tmpFiles, tgt.tmpPath)
				out.WriteString(pfx + tgt.key + "\n")
				content := vm.nsysFiles[tgt.remotePath]
				if content == "" {
					out.WriteString(nsysEmptyMarker + "\n")
					continue
				}
				b64 := gzipURLBase64(tb, content)
				if len(b64) <= rem {
					rem -= len(b64)
					out.WriteString("NSYS_GZ_B64_INLINE:" + b64 + "\n")
				} else {
					vm.tmpFiles[tgt.tmpPath] = b64
					fmt.Fprintf(&out, "%s%d\n", nsysSizeMarker, len(b64))
				}
			}
			out.WriteString(pfx + "END\n")
			return out.String() + marker + "0\n", "", 0

		case strings.Contains(script, "bench-suite"):
			return benchSuiteUsedMarker + "\n" + vm.benchJSON + "\n" + marker + "0\n", "", 0

		case strings.Contains(script, "vram_peak.pid") && strings.Contains(script, "kill"):
			vm.stopCalls++
			return marker + "0\n", "", 0

		case strings.Contains(script, "cat /tmp/kgrun/state/vram_peak.log"):
			return vm.vramLog + marker + "0\n", "", 0

		case strings.Contains(script, "/tmp/kgrun/state/dmon.log"):
			return vm.idleDmon + "\n" + vm.activeDmon + "\n" + marker + "0\n", "", 0

		case strings.Contains(script, nsysSizeMarker):
			for p, content := range vm.nsysFiles {
				if !strings.Contains(script, p) {
					continue
				}
				if content == "" {
					delete(vm.tmpFiles, nsysTmpB64Path)
					return nsysEmptyMarker + "\n" + marker + "0\n", "", 0
				}
				b64 := gzipURLBase64(tb, content)
				vm.tmpFiles[nsysTmpB64Path] = b64
				return fmt.Sprintf("%s%d\n", nsysSizeMarker, len(b64)) + marker + "0\n", "", 0
			}
			return nsysEmptyMarker + "\n" + marker + "0\n", "", 0

		case strings.HasPrefix(strings.TrimSpace(script), "tail -c +"):
			trimmed := strings.TrimSpace(script)
			hasCleanup := false
			tailPart := trimmed
			if idx := strings.Index(trimmed, "; rm -f "); idx >= 0 {
				tailPart = strings.TrimSpace(trimmed[:idx])
				hasCleanup = true
			}
			var start, count int
			var tmpPath string
			parts := strings.Split(tailPart, "|")
			if len(parts) == 2 {
				fields := strings.Fields(parts[0])
				if len(fields) >= 4 {
					_, _ = fmt.Sscanf(strings.TrimPrefix(fields[2], "+"), "%d", &start)
					tmpPath = strings.Trim(fields[3], "'")
				}
				hfields := strings.Fields(parts[1])
				if len(hfields) >= 3 {
					_, _ = fmt.Sscanf(hfields[2], "%d", &count)
				}
			}
			b64 := vm.tmpFiles[tmpPath]
			off := start - 1
			end := min(off+count, len(b64))
			chunk := ""
			if off >= 0 && off <= len(b64) {
				chunk = b64[off:end]
			}
			vm.chunkCalls++
			if hasCleanup {
				delete(vm.tmpFiles, tmpPath)
				vm.cleanupCnt++
			}
			return chunk + "\n" + marker + "0\n", "", 0

		case strings.Contains(script, "rm -f"):
			for k := range vm.tmpFiles {
				if strings.Contains(script, k) {
					delete(vm.tmpFiles, k)
				}
			}
			vm.cleanupCnt++
			return marker + "0\n", "", 0

		default:
			return marker + "0\n", "", 0
		}
	}
}

func BenchmarkRunLiveOrchestrationLatency(b *testing.B) {
	const simulatedDialLatency = 5 * time.Millisecond
	vm := newSimulatedRemoteVM(map[string]string{
		testNsysTracePath: testNsysTraceCSVWithPreamble(),
		testNsysAPIPath:   testNsysAPICSVWithPreamble(),
		testNsysMemPath:   testNsysMemCSVWithPreamble(),
	})
	client, kid, dials, _ := newCountingVerifyTestJWS(b, simulatedDialLatency, vm.handle(b))
	opts := RunOptions{
		ConfigsDir: filepath.Join("..", "..", "configs"),
		NsysMode:   "on",
	}

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		res, err := Run(context.Background(), RunDeps{JWS: client, KernelID: kid}, opts)
		if err != nil {
			b.Fatalf("Run: %v", err)
		}
		if res.Workload == nil || res.Workload.Nsys == nil || !res.Workload.Nsys.Available {
			b.Fatalf("expected populated nsys summary, got %+v", res.Workload)
		}
	}
	b.StopTimer()
	b.ReportMetric(float64(dials.Load())/float64(b.N), "dials/op")
}

func TestRunLiveSmallNsysAtMostFiveExecShellCalls(t *testing.T) {
	vm := newSimulatedRemoteVM(map[string]string{
		testNsysTracePath: testNsysTraceCSVWithPreamble(),
		testNsysAPIPath:   testNsysAPICSVWithPreamble(),
		testNsysMemPath:   testNsysMemCSVWithPreamble(),
	})
	client, kid, dials, maxFrame := newCountingVerifyTestJWS(t, 0, vm.handle(t))
	res, err := Run(context.Background(), RunDeps{JWS: client, KernelID: kid}, RunOptions{
		ConfigsDir: filepath.Join("..", "..", "configs"),
		NsysMode:   "on",
	})
	if err != nil {
		t.Fatalf("Run live: %v", err)
	}
	if got := dials.Load(); got > 5 {
		t.Fatalf("qualify.Run made %d WebSocket ExecShell dials, want <= 5", got)
	}
	if got := dials.Load(); got != 5 {
		t.Fatalf("qualify.Run made %d WebSocket ExecShell dials, want 5", got)
	}
	if got := maxFrame.Load(); got >= 4<<20 {
		t.Fatalf("max WS frame bytes=%d, must stay strictly below 4 MiB", got)
	}
	if res.Boot == nil || res.Boot.State != "READY" {
		t.Fatalf("unexpected boot artifact: %+v", res.Boot)
	}
	if res.GPU == nil || res.GPU.DmonActive.Samples != 2 || res.GPU.DmonActive.SM.Peak != 90 {
		t.Fatalf("expected post-bench dmon refresh: %+v", res.GPU)
	}
	if !reflect.DeepEqual(res.Workload.Metrics.PeakVRAMPerGPUMiB, []int{12200, 12400}) {
		t.Fatalf("PeakVRAMPerGPUMiB=%v, want [12200 12400]", res.Workload.Metrics.PeakVRAMPerGPUMiB)
	}
	ns := res.Workload.Nsys
	if ns == nil || !ns.Available {
		t.Fatalf("expected populated Nsys summary, got %+v", ns)
	}
	if ns.ComputeOverlapPct != 25 || ns.IdleBubblePct != 20 || ns.AllreducePct != 40 {
		t.Fatalf("unexpected nsys trace metrics: %+v", ns)
	}
	if ns.EventSyncCalls != 40 || ns.GraphLaunchCalls != 80 {
		t.Fatalf("unexpected nsys api metrics: %+v", ns)
	}
	if ns.MemSizeBytes["[CUDA memcpy HtoD]"] != 10*1024*1024 || ns.MemSizeBytes["[CUDA memcpy DtoD]"] != 2*1024*1024 {
		t.Fatalf("unexpected nsys mem metrics: %+v", ns.MemSizeBytes)
	}
	vm.mu.Lock()
	defer vm.mu.Unlock()
	if vm.chunkCalls != 0 || vm.cleanupCnt != 0 || len(vm.tmpFiles) != 0 {
		t.Fatalf("expected inline fast path with 0 chunks/cleanups/temp files, got chunks=%d cleanups=%d temps=%d",
			vm.chunkCalls, vm.cleanupCnt, len(vm.tmpFiles))
	}
}

func TestRunLiveBenchFailureAndCancelStopsVRAMSampler(t *testing.T) {
	t.Run("bench_nonzero_exit", func(t *testing.T) {
		vm := newSimulatedRemoteVM(nil)
		baseHandle := vm.handle(t)
		client, kid, _, _ := newCountingVerifyTestJWS(t, 0, func(code string) (string, string, time.Duration) {
			script, marker := verifyDecodeShell(code)
			if strings.Contains(script, "bench-suite") {
				return benchSuiteUsedMarker + "\n" + marker + "1\n", "bench crashed", 0
			}
			return baseHandle(code)
		})
		_, err := Run(context.Background(), RunDeps{JWS: client, KernelID: kid}, RunOptions{
			ConfigsDir: filepath.Join("..", "..", "configs"),
			NsysMode:   "off",
		})
		if err == nil || !strings.Contains(err.Error(), "bench-suite") {
			t.Fatalf("expected bench-suite error, got %v", err)
		}
		vm.mu.Lock()
		stops := vm.stopCalls
		vm.mu.Unlock()
		if stops != 1 {
			t.Fatalf("expected defer stopSampler to stop vram_peak.pid once, got %d stop calls", stops)
		}
	})

	t.Run("context_canceled_mid_bench", func(t *testing.T) {
		vm := newSimulatedRemoteVM(nil)
		baseHandle := vm.handle(t)
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		client, kid, _, _ := newCountingVerifyTestJWS(t, 0, func(code string) (string, string, time.Duration) {
			script, marker := verifyDecodeShell(code)
			if strings.Contains(script, "bench-suite") {
				cancel()
				return benchSuiteUsedMarker + "\n" + marker + "0\n", "", 200 * time.Millisecond
			}
			return baseHandle(code)
		})
		_, err := Run(ctx, RunDeps{JWS: client, KernelID: kid}, RunOptions{
			ConfigsDir: filepath.Join("..", "..", "configs"),
			NsysMode:   "off",
		})
		if err == nil {
			t.Fatalf("expected error on canceled bench-suite")
		}
		vm.mu.Lock()
		stops := vm.stopCalls
		vm.mu.Unlock()
		if stops != 1 {
			t.Fatalf("expected defer stopSampler (WithoutCancel) to stop vram_peak.pid once, got %d stop calls", stops)
		}
	})

	t.Run("missing_binary_no_orphan", func(t *testing.T) {
		vm := newSimulatedRemoteVM(nil)
		baseHandle := vm.handle(t)
		client, kid, _, _ := newCountingVerifyTestJWS(t, 0, func(code string) (string, string, time.Duration) {
			script, marker := verifyDecodeShell(code)
			if strings.Contains(script, "bench-suite") {
				return benchSuiteUnavailableMarker + "\n" + marker + "0\n", "", 0
			}
			return baseHandle(code)
		})
		_, err := Run(context.Background(), RunDeps{JWS: client, KernelID: kid}, RunOptions{
			ConfigsDir: filepath.Join("..", "..", "configs"),
			NsysMode:   "off",
		})
		if err == nil || !strings.Contains(err.Error(), "not staged") {
			t.Fatalf("expected missing binary error, got %v", err)
		}
		vm.mu.Lock()
		stops := vm.stopCalls
		vm.mu.Unlock()
		if stops != 0 {
			t.Fatalf("expected 0 stopSampler calls when binary was missing before sampler started, got %d", stops)
		}
	})
}
