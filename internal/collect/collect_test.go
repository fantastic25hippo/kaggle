package collect_test

import (
	"context"
	"encoding/json"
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
	remote := []byte(`{"state":"READY","engine_source":"kaggle_input","model_source":"kaggle_input","verify_mode":"fast_size_magic","model_size_bytes":21474836480,"stderr_tail":"cuda graph enabled\nurl=` + leakedPath + `/proxy","vram_pre_mib":[0,0],"vram_post_mib":[12000,12000],"timings_ms":{"launch_to_ready":10000,"total":14200}}`)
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
}

func TestCollectGPUAndLiveP2P(t *testing.T) {
	jc, dials := newCollectGPUTestClient(t, func(inner, marker, pfx string) (string, string, time.Duration) {
		out := pfx + "SMI\n" +
			"0, Tesla T4, 580.178.04, 00000000:00:04.0, 3, 16, Disabled, 70, 1590, 5001, 1470, 5000, 62, 0x0, Not Active, Not Active\n" +
			pfx + "CUDA\n" +
			`{"p2p_matrix":[[true,true],[true,true]],"rlimit_memlock_bytes":67108864}` + "\n" +
			pfx + "END\n" + marker + "0\n"
		return out, "", 0
	})
	art, err := collect.CollectGPU(context.Background(), jc, "kid-1", collect.GPUCollectOptions{RunID: "r1", PlanSHA256: "abc"})
	if err != nil {
		t.Fatalf("CollectGPU: %v", err)
	}
	if *dials != 1 {
		t.Fatalf("expected exactly 1 WS dial for CollectGPU, got %d", *dials)
	}
	if art.SchemaVersion != 2 || len(art.GPUs) != 1 || !art.LiveP2P() || !reflect.DeepEqual(art.StartTempC, []int{62}) {
		t.Fatalf("unexpected GPUArtifact: gpus=%d liveP2P=%v startTempC=%v", len(art.GPUs), art.LiveP2P(), art.StartTempC)
	}
}

func TestCollectGPUUsesCtypesCUDARTProbe(t *testing.T) {
	var seenProbe string
	jc, dials := newCollectGPUTestClient(t, func(inner, marker, pfx string) (string, string, time.Duration) {
		seenProbe = inner
		out := pfx + "CUDA\n" +
			`{"p2p_matrix":[[true,true],[true,true]],"rlimit_memlock_bytes":67108864,"cuda_pinned_max_mib":512}` + "\n" +
			pfx + "END\n" + marker + "0\n"
		return out, "", 0
	})
	art, err := collect.CollectGPU(context.Background(), jc, "kid-1", collect.GPUCollectOptions{RunID: "r2", PlanSHA256: "def"})
	if err != nil {
		t.Fatalf("CollectGPU: %v", err)
	}
	if *dials != 1 {
		t.Fatalf("expected exactly 1 WS dial for CollectGPU, got %d", *dials)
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

func TestCollectGPUTransportAndTimeoutErrors(t *testing.T) {
	t.Run("transport_failure", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			http.Error(w, "upstream unavailable", http.StatusServiceUnavailable)
		}))
		defer srv.Close()
		sec, err := secreturl.Parse(srv.URL + testPath)
		if err != nil {
			t.Fatalf("secreturl.Parse: %v", err)
		}
		jc := jws.New(sec, sec.HTTPClient(nil, 2*time.Second))
		art, err := collect.CollectGPU(context.Background(), jc, "kid-1", collect.GPUCollectOptions{RunID: "r-err"})
		if err == nil {
			t.Fatalf("expected transport error, got nil (art=%+v)", art)
		}
		if art != nil {
			t.Fatalf("expected nil artifact on transport error, got %+v", art)
		}
	})

	t.Run("timeout", func(t *testing.T) {
		jc, _ := newCollectGPUTestClient(t, func(inner, marker, pfx string) (string, string, time.Duration) {
			return "", "", 500 * time.Millisecond
		})
		art, err := collect.CollectGPU(context.Background(), jc, "kid-1", collect.GPUCollectOptions{
			RunID:   "r-to",
			Timeout: 50 * time.Millisecond,
		})
		if err == nil {
			t.Fatalf("expected timeout error, got nil (art=%+v)", art)
		}
		if art != nil {
			t.Fatalf("expected nil artifact on timeout, got %+v", art)
		}
	})

	t.Run("nonzero_exit_code", func(t *testing.T) {
		jc, _ := newCollectGPUTestClient(t, func(inner, marker, pfx string) (string, string, time.Duration) {
			return pfx + "SMI\n" + pfx + "END\n" + marker + "2\n", "bash: syntax error\n", 0
		})
		art, err := collect.CollectGPU(context.Background(), jc, "kid-1", collect.GPUCollectOptions{RunID: "r-ec"})
		if err == nil || !strings.Contains(err.Error(), "exit code 2") || !strings.Contains(err.Error(), "bash: syntax error") {
			t.Fatalf("expected exit code 2 error with stderr, got %v", err)
		}
		if art != nil {
			t.Fatalf("expected nil artifact on non-zero exit code, got %+v", art)
		}
	})
}

func TestCollectGPUParseErrorsAndOptionalSections(t *testing.T) {
	validSMI := "0, Tesla T4, 580.178.04, 00000000:00:04.0, 3, 16, Disabled, 70, 1590, 5001, 1470, 5000, 62, 0x0, Not Active, Not Active\n"
	validCUDA := `{"p2p_matrix":[[true,true],[true,true]],"cuda_pinned_max_mib":512}` + "\n"

	cases := []struct {
		name      string
		opts      collect.GPUCollectOptions
		buildOut  func(pfx string) string
		wantErr   []string
		wantValid bool
	}{
		{
			name: "missing_nonce_markers",
			opts: collect.GPUCollectOptions{RunID: "r-nomarker"},
			buildOut: func(pfx string) string {
				return validSMI
			},
			wantErr: []string{"section markers"},
		},
		{
			name: "empty_stdout",
			opts: collect.GPUCollectOptions{RunID: "r-empty"},
			buildOut: func(pfx string) string {
				return ""
			},
			wantErr: []string{"section markers"},
		},
		{
			name: "malformed_smi",
			opts: collect.GPUCollectOptions{RunID: "r-badsmi"},
			buildOut: func(pfx string) string {
				return pfx + "SMI\nnot,enough,columns\n" + pfx + "CUDA\n" + validCUDA + pfx + "END\n"
			},
			wantErr: []string{"SMI section"},
		},
		{
			name: "malformed_probesys_json",
			opts: collect.GPUCollectOptions{RunID: "r-badsys"},
			buildOut: func(pfx string) string {
				return pfx + "SMI\n" + validSMI + pfx + "PROBESYS\n{not-json}\n" + pfx + "CUDA\n" + validCUDA + pfx + "END\n"
			},
			wantErr: []string{"PROBESYS section"},
		},
		{
			name: "malformed_probesys_non_json",
			opts: collect.GPUCollectOptions{RunID: "r-badsys-txt"},
			buildOut: func(pfx string) string {
				return pfx + "SMI\n" + validSMI + pfx + "PROBESYS\nerror: failed to open /kaggle/input\n" + pfx + "CUDA\n" + validCUDA + pfx + "END\n"
			},
			wantErr: []string{"PROBESYS section"},
		},
		{
			name: "malformed_cuda_json",
			opts: collect.GPUCollectOptions{RunID: "r-badcuda"},
			buildOut: func(pfx string) string {
				return pfx + "SMI\n" + validSMI + pfx + "CUDA\n{broken\n" + pfx + "END\n"
			},
			wantErr: []string{"CUDA section"},
		},
		{
			name: "malformed_dmon",
			opts: collect.GPUCollectOptions{RunID: "r-baddmon", DmonLogPath: "/tmp/kgrun/state/dmon.log"},
			buildOut: func(pfx string) string {
				return pfx + "SMI\n" + validSMI + pfx + "CUDA\n" + validCUDA + pfx + "DMON\ngarbage without header\n" + pfx + "END\n"
			},
			wantErr: []string{"DMON section"},
		},
		{
			name: "multiple_malformed_sections_joined",
			opts: collect.GPUCollectOptions{RunID: "r-multi", DmonLogPath: "/tmp/kgrun/state/dmon.log"},
			buildOut: func(pfx string) string {
				return pfx + "SMI\nbad,row\n" + pfx + "PROBESYS\n{bad}\n" + pfx + "CUDA\nnot-json\n" + pfx + "DMON\nno header\n" + pfx + "END\n"
			},
			wantErr: []string{"SMI section", "PROBESYS section", "CUDA section", "DMON section"},
		},
		{
			name: "empty_optional_sections_succeed",
			opts: collect.GPUCollectOptions{RunID: "r-opt", DmonLogPath: "/tmp/kgrun/state/dmon.log"},
			buildOut: func(pfx string) string {
				return pfx + "SMI\n" + validSMI +
					pfx + "TOPO\n\n" +
					pfx + "PROBESYS\n   \n" +
					pfx + "CUDA\n" + validCUDA +
					pfx + "DMON\n\n" +
					pfx + "END\n"
			},
			wantValid: true,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			jc, dials := newCollectGPUTestClient(t, func(inner, marker, pfx string) (string, string, time.Duration) {
				return tc.buildOut(pfx) + marker + "0\n", "", 0
			})
			art, err := collect.CollectGPU(context.Background(), jc, "kid-1", tc.opts)
			if *dials != 1 {
				t.Fatalf("expected 1 WS dial, got %d", *dials)
			}
			if tc.wantValid {
				if err != nil {
					t.Fatalf("expected success, got error: %v", err)
				}
				if art == nil || len(art.GPUs) != 1 || !art.LiveP2P() {
					t.Fatalf("unexpected artifact: %+v", art)
				}
				return
			}
			if err == nil {
				t.Fatalf("expected error containing %v, got nil (art=%+v)", tc.wantErr, art)
			}
			if art != nil {
				t.Fatalf("expected nil artifact on parse error, got %+v", art)
			}
			for _, sub := range tc.wantErr {
				if !strings.Contains(err.Error(), sub) {
					t.Fatalf("error %q missing expected substring %q", err.Error(), sub)
				}
			}
		})
	}
}
