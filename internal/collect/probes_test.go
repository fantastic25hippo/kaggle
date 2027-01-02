package collect_test

import (
	"bufio"
	"context"
	"crypto/sha1"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/collect"
	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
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

func decodeExecShellInner(code string) (inner, marker, gpuPrefix string) {
	if i := strings.Index(code, "b64decode('"); i >= 0 {
		rest := code[i+len("b64decode('"):]
		if j := strings.IndexByte(rest, '\''); j >= 0 {
			if raw, err := base64.StdEncoding.DecodeString(rest[:j]); err == nil {
				inner = string(raw)
			}
		}
	}
	if mi := strings.Index(code, "__KGRUN_EXIT_"); mi >= 0 {
		if me := strings.Index(code[mi:], ":"); me >= 0 {
			marker = code[mi : mi+me+1]
		}
	}
	if gi := strings.Index(inner, "__KGRUN_GPU_"); gi >= 0 {
		rest := inner[gi:]
		if ge := strings.Index(rest, "SMI"); ge >= 0 {
			gpuPrefix = rest[:ge]
		}
	}
	return inner, marker, gpuPrefix
}

func newCollectGPUTestClient(t *testing.T, reply func(inner, marker, pfx string) (stdout, stderr string, delay time.Duration)) (*jws.Client, *int) {
	t.Helper()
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
		stdout, stderr, delay := reply(inner, marker, pfx)
		if delay > 0 {
			time.Sleep(delay)
		}
		if stdout != "" {
			_ = writeServerTextFrame(conn, map[string]any{
				"channel":       "iopub",
				"header":        map[string]any{"msg_type": "stream"},
				"parent_header": map[string]any{"msg_id": req.Header.MsgID},
				"content":       map[string]any{"name": "stdout", "text": stdout},
			})
		}
		if stderr != "" {
			_ = writeServerTextFrame(conn, map[string]any{
				"channel":       "iopub",
				"header":        map[string]any{"msg_type": "stream"},
				"parent_header": map[string]any{"msg_id": req.Header.MsgID},
				"content":       map[string]any{"name": "stderr", "text": stderr},
			})
		}
		_ = writeServerTextFrame(conn, map[string]any{
			"channel":       "shell",
			"header":        map[string]any{"msg_type": "execute_reply"},
			"parent_header": map[string]any{"msg_id": req.Header.MsgID},
			"content":       map[string]any{"status": "ok"},
		})
	}))
	t.Cleanup(srv.Close)
	sec, err := secreturl.Parse(srv.URL + testPath)
	if err != nil {
		t.Fatalf("secreturl.Parse: %v", err)
	}
	return jws.New(sec, sec.HTTPClient(nil, 2*time.Second)), &dials
}

func readClientFrame(br *bufio.Reader) ([]byte, error) {
	var h [14]byte
	if _, err := io.ReadFull(br, h[:2]); err != nil {
		return nil, err
	}
	masked := h[1]&0x80 != 0
	ln := uint64(h[1] & 0x7f)
	if ln == 126 {
		_, _ = io.ReadFull(br, h[2:4])
		ln = uint64(binary.BigEndian.Uint16(h[2:4]))
	} else if ln == 127 {
		_, _ = io.ReadFull(br, h[2:10])
		ln = binary.BigEndian.Uint64(h[2:10])
	}
	if masked {
		_, _ = io.ReadFull(br, h[10:14])
	}
	d := make([]byte, ln)
	if _, err := io.ReadFull(br, d); err != nil {
		return nil, err
	}
	if masked {
		for i := range d {
			d[i] ^= h[10+i%4]
		}
	}
	return d, nil
}

func writeServerTextFrame(w io.Writer, msg any) error {
	p, _ := json.Marshal(msg)
	var h [10]byte
	h[0] = 0x81
	hl := 2
	switch {
	case len(p) < 126:
		h[1] = byte(len(p))
	case len(p) <= 0xffff:
		h[1] = 126
		binary.BigEndian.PutUint16(h[2:4], uint16(len(p)))
		hl = 4
	default:
		h[1] = 127
		binary.BigEndian.PutUint64(h[2:10], uint64(len(p)))
		hl = 10
	}
	_, _ = w.Write(h[:hl])
	_, err := w.Write(p)
	return err
}
