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
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/collect"
	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/plan"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

const testPath = "/k/12345678/eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..IV01.CT02.TAG03/proxy"

func TestNvidiaSMIQueryFieldsAndParse(t *testing.T) {
	// Reject deprecated driver 580.178.04 field names.
	for _, banned := range []string{"clocks.current.mem,", "clocks.max.mem,", "clocks_throttle_reasons."} {
		if strings.Contains(collect.NvidiaSMIQueryFields, banned) {
			t.Fatalf("NvidiaSMIQueryFields contains deprecated field %q", banned)
		}
	}
	if !strings.Contains(collect.NvidiaSMIQueryFields, "clocks.current.memory") ||
		!strings.Contains(collect.NvidiaSMIQueryFields, "clocks_event_reasons.") ||
		!strings.Contains(collect.NvidiaSMIQueryFields, "ecc.mode.current") {
		t.Fatalf("missing required driver 580.178.04 fields: %s", collect.NvidiaSMIQueryFields)
	}

	sample := `0, Tesla T4, 580.178.04, 00000000:00:04.0, 3, 16, Disabled, 70.00, 1590, 5001, 1470, 5000, 62, 0x0000000000000004, Active, Not Active
1, Tesla T4, 580.178.04, 00000000:00:05.0, 3, 16, Disabled, 70.00, 1590, 5001, 1500, 5000, 65, 0x0000000000000000, Not Active, Not Active`
	gpus, err := collect.ParseNvidiaSMIQuery(sample)
	if err != nil {
		t.Fatalf("ParseNvidiaSMIQuery: %v", err)
	}
	if len(gpus) != 2 || gpus[0].ClocksCurrentMemMHz != 5000 || gpus[0].ECCModeCurrent != "Disabled" || gpus[0].ThrottleSWPowerCap != "Active" {
		t.Fatalf("unexpected parsed GPUs: %+v", gpus)
	}
}

func TestNvidiaSMIWindowFieldsAndParse(t *testing.T) {
	for _, banned := range []string{"clocks.current.mem,", "clocks.max.mem", "clocks_throttle_reasons."} {
		if strings.Contains(collect.NvidiaSMIWindowFields, banned) {
			t.Fatalf("NvidiaSMIWindowFields contains deprecated field %q", banned)
		}
	}
	for _, want := range []string{"clocks.current.sm", "clocks.current.memory", "power.draw", "clocks_event_reasons.sw_power_cap"} {
		if !strings.Contains(collect.NvidiaSMIWindowFields, want) {
			t.Fatalf("NvidiaSMIWindowFields missing %q: %s", want, collect.NvidiaSMIWindowFields)
		}
	}

	if got := collect.ParseSMIWindow(" \n\nbad,row\nnotnum,5000,60,Active\n"); got != nil {
		t.Fatalf("expected nil for empty/malformed SMI window, got %+v", got)
	}
	prefill := collect.ParseSMIWindow("1020, 5000, 69.5, Active\n\n990, 5000, 70.5, active\nmalformed\n1050, 5000, 68.0, Not Active\n")
	if prefill == nil || prefill.Samples != 3 || prefill.SMClockAvgMHz != 1020 || prefill.MemClockAvgMHz != 5000 || prefill.PowerAvgW != 69.33 || prefill.SWPowerCapPct != 66.67 {
		t.Fatalf("unexpected prefill SMI summary: %+v", prefill)
	}
	decode := collect.ParseSMIWindow("1450, 5000, 52.0, Not Active\n1470, 5000, 54.0, Not Active\n")
	if decode == nil || decode.Samples != 2 || decode.SMClockAvgMHz != 1460 || decode.PowerAvgW != 53 || decode.SWPowerCapPct != 0 {
		t.Fatalf("unexpected decode SMI summary: %+v", decode)
	}
}

func TestParseDmonWithCUDA13ExtraColumnsAndAsymmetry(t *testing.T) {
	// Includes CUDA 13 extra jpg/ofa columns plus rxpci/txpci.
	raw := `# gpu   pwr gtemp mtemp    sm   mem   enc   dec   jpg   ofa  mclk  pclk rxpci txpci
# Idx     W     C     C     %     %     %     %     %     %   MHz   MHz  MB/s  MB/s
    0    62    60     -    90    55     0     0     0     0  5000  1470   120   140
    1    68    66     -    80    59     0     0     0     0  5000  1500   100   160
    0    10    50     -     0     0     0     0     0     0  405    300     0     0`

	active, overall, err := collect.ParseDmon(raw, 10)
	if err != nil {
		t.Fatalf("ParseDmon: %v", err)
	}
	if overall.Samples != 3 || active.Samples != 2 {
		t.Fatalf("unexpected sample counts: overall=%d active=%d", overall.Samples, active.Samples)
	}
	if active.RxPCI.Avg != 110 || active.TxPCI.Peak != 160 {
		t.Fatalf("unexpected PCIe metrics: rx=%+v tx=%+v", active.RxPCI, active.TxPCI)
	}
	if active.Asymmetry.PowerDeltaW != 6 || active.Asymmetry.TempDeltaC != 6 || active.Asymmetry.SMDeltaPct != 10 {
		t.Fatalf("unexpected asymmetry: %+v", active.Asymmetry)
	}
	if active.MClk.Peak != 5000 || active.PClk.Avg != 1485 {
		t.Fatalf("column shift detected: mclk=%+v pclk=%+v", active.MClk, active.PClk)
	}
}

func TestParseCgroupV2AndV1AndProbeOutput(t *testing.T) {
	var h2 collect.HostInfo
	v2 := `[cpu_cores]
4
[cpu_model]
Intel Xeon
[meminfo]
MemTotal: 32868352 kB
MemAvailable: 28000000 kB
[vmstat]
pgfault 1234
pgmajfault 56
[proc_stat]
cpu  100 0 50 800 20 0 0 30 0 0
[cgroup_max]
26214400000
[cgroup_current]
1048576000
[cgroup_stat]
file 500000
anon 200000
shmem 100000
[cgroup_events]
oom 0
oom_kill 0
[df]
/dev/shm 14336
/tmp 58982
/kaggle/working 19970`
	collect.ParseCgroupMemory(v2, &h2)
	if h2.CPUCores != 4 || h2.CgroupMemoryMaxMiB == nil || *h2.CgroupMemoryMaxMiB != 25000 {
		t.Fatalf("unexpected v2 host: %+v", h2)
	}
	if h2.CgroupMemoryStat.Shmem != 100000 || h2.PgMajFault != 56 || h2.CPUPct.Steal != 3 {
		t.Fatalf("unexpected v2 stats: %+v", h2)
	}

	var h1 collect.HostInfo
	v1 := "[cgroup_max]\nmax\n[cgroup_current]\n2097152\n"
	collect.ParseCgroupMemory(v1, &h1)
	if h1.CgroupMemoryMaxMiB != nil || h1.CgroupMemoryCurrentMiB != 2 {
		t.Fatalf("unexpected v1 host: %+v", h1)
	}

	po, err := collect.ParseProbeOutput("noise\n" + `{"p2p_matrix":[[true,false],[false,true]],"rlimit_memlock_bytes":67108864,"cuda_pinned_max_mib":128,"input_rand_4k_mib_s":12.5,"input_rand_256k_mib_s":98.4}` + "\n")
	if err != nil {
		t.Fatalf("ParseProbeOutput: %v", err)
	}
	if po.RLimitMemlockBytes != 67108864 || po.InputRand4KMiBS != 12.5 || po.InputRand256KMiBS != 98.4 {
		t.Fatalf("unexpected probe output: %+v", po)
	}
}

func TestComputeEffectiveLoadGiBS(t *testing.T) {
	if got := collect.ComputeEffectiveLoadGiBS(0, 1000); got != 0 {
		t.Fatalf("expected 0 for zero size, got %v", got)
	}
	if got := collect.ComputeEffectiveLoadGiBS(-1, 1000); got != 0 {
		t.Fatalf("expected 0 for negative size, got %v", got)
	}
	if got := collect.ComputeEffectiveLoadGiBS(1024, 0); got != 0 {
		t.Fatalf("expected 0 for zero duration, got %v", got)
	}
	if got := collect.ComputeEffectiveLoadGiBS(1024, -5); got != 0 {
		t.Fatalf("expected 0 for negative duration, got %v", got)
	}
	const twentyGiB = int64(20) * 1024 * 1024 * 1024
	if got := collect.ComputeEffectiveLoadGiBS(twentyGiB, 10000); got != 2.0 {
		t.Fatalf("expected 2.0 GiB/s, got %v", got)
	}
}

func TestAssembleBoot(t *testing.T) {
	p := &plan.RunPlan{
		HardwareID:    "t4x2",
		EngineID:      "eng-a",
		EngineVersion: "v1",
		ModelID:       "model-a",
		PlanSHA256:    strings.Repeat("a", 64),
		StderrSink:    "file",
		Argv:          []string{"--metrics", "-ub", "512"},
		Env:           map[string]string{"CUDA_VISIBLE_DEVICES": "0,1", "SECRET_KEY_NOT_LOGGED": "hidden"},
		Params:        map[string]any{"split_mode": "layer", "kv_type": "f16", "flash_attn": "on"},
	}
	const twentyGiB = int64(20) * 1024 * 1024 * 1024
	leakedPath := "/k/" + "99887766/" + "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..IV01.CT02.TAG03"
	remote := []byte(`{"state":"READY","engine_source":"kaggle_input","model_source":"kaggle_input","verify_mode":"fast_size_magic","model_size_bytes":21474836480,"stderr_sink":"file","stderr_tail":"cuda graph enabled\nurl=` + leakedPath + `/proxy","vram_pre_mib":[0,0],"vram_post_mib":[12000,12000],"timings_ms":{"launch_to_ready":10000,"total":14200}}`)
	art, err := collect.AssembleBoot(p, remote, "", "run-1")
	if err != nil {
		t.Fatalf("AssembleBoot: %v", err)
	}
	b, _ := json.Marshal(art)
	if strings.Contains(string(b), "hidden") {
		t.Fatalf("env value leaked into boot.json: %s", b)
	}
	if strings.Contains(art.StderrTail, "TAG03") || !strings.Contains(art.StderrTail, "[REDACTED]") {
		t.Fatalf("expected scrubbed stderr_tail, got %q", art.StderrTail)
	}
	if art.SchemaVersion != 2 || art.State != "READY" || art.StderrSink != "file" || art.LogHints["cuda_graphs"] != true {
		t.Fatalf("unexpected boot artifact: %+v", art)
	}
	if art.ModelSizeBytes != twentyGiB || art.EffectiveLoadGiBS != 2.0 {
		t.Fatalf("unexpected load metrics: size=%d gib_s=%v", art.ModelSizeBytes, art.EffectiveLoadGiBS)
	}

	omittedArt, err := collect.AssembleBoot(p, []byte(`{"state":"READY"}`), "", "run-2")
	if err != nil {
		t.Fatalf("AssembleBoot omitted stderr_sink: %v", err)
	}
	if omittedArt.StderrSink != "" {
		t.Fatalf("omitted stderr_sink must remain empty (no silent fallback to file), got %q", omittedArt.StderrSink)
	}

	pipeArt, err := collect.AssembleBoot(p, []byte(`{"state":"READY","stderr_sink":"pipe"}`), "", "run-3")
	if err != nil {
		t.Fatalf("AssembleBoot pipe stderr_sink: %v", err)
	}
	if pipeArt.StderrSink != "pipe" {
		t.Fatalf("non-file stderr_sink must be preserved, got %q", pipeArt.StderrSink)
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

func TestCollectGPUAndLiveP2P(t *testing.T) {
	var dials int
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasPrefix(r.URL.Path, testPath+"/api/kernels/kid-1/channels") {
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
			for {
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
				_, marker, pfx := decodeExecShellInner(req.Content.Code)
				out := pfx + "SMI\n" +
					"0, Tesla T4, 580.178.04, 00000000:00:04.0, 3, 16, Disabled, 70, 1590, 5001, 1470, 5000, 62, 0x0, Not Active, Not Active\n" +
					pfx + "CUDA\n" +
					`{"p2p_matrix":[[true,true],[true,true]],"rlimit_memlock_bytes":67108864}` + "\n" +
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
				return
			}
		}
		w.WriteHeader(http.StatusNotFound)
	}))
	defer srv.Close()

	sec, _ := secreturl.Parse(srv.URL + testPath)
	jc := jws.New(sec, sec.HTTPClient(nil, 2*time.Second))
	art, err := collect.CollectGPU(context.Background(), jc, "kid-1", collect.GPUCollectOptions{RunID: "r1", PlanSHA256: "abc"})
	if err != nil {
		t.Fatalf("CollectGPU: %v", err)
	}
	if dials != 1 {
		t.Fatalf("expected exactly 1 WS dial for CollectGPU, got %d", dials)
	}
	if art.SchemaVersion != 2 || len(art.GPUs) != 1 || !art.LiveP2P() || !reflect.DeepEqual(art.StartTempC, []int{62}) {
		t.Fatalf("unexpected GPUArtifact: gpus=%d liveP2P=%v startTempC=%v", len(art.GPUs), art.LiveP2P(), art.StartTempC)
	}
}

func TestCollectGPUUsesCtypesCUDARTProbe(t *testing.T) {
	var seenProbe string
	var dials int
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasPrefix(r.URL.Path, testPath+"/api/kernels/kid-1/channels") {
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
			seenProbe = inner
			out := pfx + "CUDA\n" +
				`{"p2p_matrix":[[true,true],[true,true]],"rlimit_memlock_bytes":67108864,"cuda_pinned_max_mib":512}` + "\n" +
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
			return
		}
		w.WriteHeader(http.StatusNotFound)
	}))
	defer srv.Close()

	sec, _ := secreturl.Parse(srv.URL + testPath)
	jc := jws.New(sec, sec.HTTPClient(nil, 2*time.Second))
	art, err := collect.CollectGPU(context.Background(), jc, "kid-1", collect.GPUCollectOptions{RunID: "r2", PlanSHA256: "def"})
	if err != nil {
		t.Fatalf("CollectGPU: %v", err)
	}
	if dials != 1 {
		t.Fatalf("expected exactly 1 WS dial for CollectGPU, got %d", dials)
	}
	if strings.Contains(seenProbe, "import torch") {
		t.Fatalf("inline probe must not import torch: %s", seenProbe)
	}
	for _, want := range []string{`find_library("cudart")`, "libcudart.so.12", "cudaGetDeviceCount", "cudaDeviceCanAccessPeer", "cudaHostAlloc"} {
		if !strings.Contains(seenProbe, want) {
			t.Fatalf("inline probe missing %q: %s", want, seenProbe)
		}
	}
	if strings.Count(seenProbe, "ctypes.CDLL(") != 1 {
		t.Fatalf("expected single ctypes.CDLL( handle in probe: %s", seenProbe)
	}
	if !art.LiveP2P() || art.Host.CUDAPinnedMaxMiB != 512 {
		t.Fatalf("unexpected GPUArtifact: liveP2P=%v pinned=%d", art.LiveP2P(), art.Host.CUDAPinnedMaxMiB)
	}
}

func TestParseProbeOutputPinnedAndSeqRead(t *testing.T) {
	raw := "noise line\n" + `{"p2p_matrix":[[true,false],[false,true]],"rlimit_memlock_bytes":2147483648,"cuda_pinned_max_mib":2048,"input_seq_read_mib_s":172.45,"input_rand_4k_mib_s":31.2,"input_rand_256k_mib_s":148.9}` + "\n"
	out, err := collect.ParseProbeOutput(raw)
	if err != nil {
		t.Fatalf("ParseProbeOutput: %v", err)
	}
	if out.CUDAPinnedMaxMiB != 2048 || out.InputSeqReadMiBS != 172.45 || out.InputRand4KMiBS != 31.2 || out.InputRand256KMiBS != 148.9 {
		t.Fatalf("unexpected probe output: %+v", out)
	}
	if out.RLimitMemlockBytes != 2147483648 {
		t.Fatalf("unexpected rlimit_memlock_bytes: %d", out.RLimitMemlockBytes)
	}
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
