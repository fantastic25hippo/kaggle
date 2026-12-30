package collect_test

import (
	"context"
	"crypto/sha1"
	"encoding/base64"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"regexp"
	"strings"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/collect"
	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

// CollectGPU merges `kgrun-vm probe-sys` (rlimit + input disk bench) with
// the lean inline CUDA ctypes probe (P2P + pinned), fail-open.
func TestCollectGPUMergesProbeSysAndInlineCUDA(t *testing.T) {
	const (
		sysJSON  = `{"rlimit_memlock_bytes":33554432,"input_seq_read_mib_s":111.11,"input_rand_4k_mib_s":22.22,"input_rand_256k_mib_s":33.33}` + "\n"
		cudaJSON = `{"p2p_matrix":[[true,true],[true,true]],"cuda_pinned_max_mib":512}` + "\n"
		smiCSV   = "0, Tesla T4, 580.178.04, 00000000:00:04.0, 3, 16, Disabled, 70, 1590, 5001, 1470, 5000, 62, 0x0, Not Active, Not Active\n"
	)
	var seenPython, sysInner string
	b64Re := regexp.MustCompile(`b64decode\('([^']+)'\)`)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !strings.HasPrefix(r.URL.Path, testPath+"/api/kernels/kid-1/channels") {
			w.WriteHeader(http.StatusNotFound)
			return
		}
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
		code := req.Content.Code
		out := ""
		if strings.Contains(code, "__KGRUN_EXIT_") {
			// ExecShell: decode the base64-wrapped bash script and dispatch.
			inner := code
			if m := b64Re.FindStringSubmatch(code); len(m) == 2 {
				if dec, derr := base64.StdEncoding.DecodeString(m[1]); derr == nil {
					inner = string(dec)
				}
			}
			mi := strings.Index(code, "__KGRUN_EXIT_")
			me := strings.Index(code[mi:], ":")
			marker := code[mi : mi+me+1]
			switch {
			case strings.Contains(inner, "probe-sys"):
				sysInner = inner
				out = sysJSON + marker + "0\n"
			case strings.Contains(inner, "query-gpu"):
				out = smiCSV + marker + "0\n"
			default:
				out = marker + "0\n"
			}
		} else {
			seenPython = code
			out = cudaJSON
		}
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
		RunID: "r-sys", PlanSHA256: "def", VMBinPath: "/tmp/kgrun/bin/kgrun-vm-fake",
	})
	if err != nil {
		t.Fatalf("CollectGPU: %v", err)
	}
	if !strings.Contains(sysInner, "/tmp/kgrun/bin/kgrun-vm-fake") || !strings.Contains(sysInner, "probe-sys") {
		t.Fatalf("probe-sys script not dispatched as expected: %q", sysInner)
	}
	if art.Host.RLimitMemlockBytes != 33554432 || art.Host.InputSeqReadMiBS != 111.11 ||
		art.Host.InputRand4KMiBS != 22.22 || art.Host.InputRand256KMiBS != 33.33 {
		t.Fatalf("probe-sys fields not merged: %+v", art.Host)
	}
	if !art.LiveP2P() || art.Host.CUDAPinnedMaxMiB != 512 {
		t.Fatalf("inline CUDA fields not merged: liveP2P=%v pinned=%d", art.LiveP2P(), art.Host.CUDAPinnedMaxMiB)
	}
	// Lean inline probe: CUDA-only, no rlimit/disk bench left in Python.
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
