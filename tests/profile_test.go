package tests

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"
)

type profileReport struct {
	TimestampUTC       string                 `json:"timestamp_utc"`
	ModelID            string                 `json:"model_id"`
	ModelName          string                 `json:"model_name"`
	SplitMode          string                 `json:"split_mode"`
	KVType             string                 `json:"kv_type"`
	NCtx               int                    `json:"n_ctx"`
	CUDAVisibleDevices string                 `json:"cuda_visible_devices"`
	StartupVRAM        []profileVRAMEntry     `json:"startup_vram"`
	LogHints           profileLogHints        `json:"log_hints"`
	Benchmarks         []profileBenchmark     `json:"benchmarks"`
	Nsys               profileNsys            `json:"nsys"`
	Dmon               []profileDmonEntry     `json:"dmon"`
	DmonActive         []profileDmonEntry     `json:"dmon_active"`
	DmonOverall        []profileDmonEntry     `json:"dmon_overall"`
	HardwareProfile    profileHardwareProfile `json:"hardware_profile"`
}

type profileVRAMEntry struct {
	GPU            int    `json:"gpu"`
	Name           string `json:"name"`
	MemoryUsedMiB  int    `json:"memory_used_mib"`
	MemoryFreeMiB  int    `json:"memory_free_mib"`
	MemoryTotalMiB int    `json:"memory_total_mib"`
}

type profileLogHints struct {
	FlashAttn       bool   `json:"flash_attn"`
	KVCache         string `json:"kv_cache"`
	LayerSplit      string `json:"layer_split"`
	SpeculativeInit string `json:"speculative_init"`
	CUDAGraphs      string `json:"cuda_graphs"`
}

type profileBenchmark struct {
	ContextTokens       int     `json:"context_tokens"`
	Ubatch              *int    `json:"ubatch"`
	PPTokS              float64 `json:"pp_tok_s"`
	TGTokS              float64 `json:"tg_tok_s"`
	WallMS              int64   `json:"wall_ms"`
	DraftTokens         int     `json:"draft_tokens"`
	DraftTokensAccepted int     `json:"draft_tokens_accepted"`
	PeakFreeVRAMMiB     []int   `json:"peak_free_vram_mib"`
}

type profileNsysPhase struct {
	Enabled           bool                 `json:"enabled"`
	Reason            string               `json:"reason"`
	ReportPath        string               `json:"report_path"`
	CaptureWallMS     int64                `json:"capture_wall_ms"`
	GPUKernelSumNS    int64                `json:"gpu_kernel_sum_ns"`
	KernelToWallRatio float64              `json:"kernel_to_wall_ratio"`
	PromptN           int                  `json:"prompt_n"`
	CacheN            int                  `json:"cache_n"`
	TopKernels        []profileKernel      `json:"top_kernels"`
	MemoryTransfers   profileMemTransfers  `json:"memory_transfers"`
	CUDAGraphs        profileCUDAGraphInfo `json:"cuda_graphs"`
}

type profileNsys struct {
	Enabled           bool                 `json:"enabled"`
	CaptureMode       string               `json:"capture_mode"`
	Reason            string               `json:"reason"`
	ReportPath        string               `json:"report_path"`
	CaptureWallMS     int64                `json:"capture_wall_ms"`
	GPUKernelSumNS    int64                `json:"gpu_kernel_sum_ns"`
	KernelToWallRatio float64              `json:"kernel_to_wall_ratio"`
	PromptN           int                  `json:"prompt_n"`
	CacheN            int                  `json:"cache_n"`
	TopKernels        []profileKernel      `json:"top_kernels"`
	MemoryTransfers   profileMemTransfers  `json:"memory_transfers"`
	CUDAGraphs        profileCUDAGraphInfo `json:"cuda_graphs"`
	Prefill           profileNsysPhase     `json:"prefill"`
	Decode            profileNsysPhase     `json:"decode"`
}

type profileKernel struct {
	Name      string  `json:"name"`
	TotalNS   int64   `json:"total_ns"`
	PctTime   float64 `json:"pct_time"`
	Instances int     `json:"instances"`
}

type profileMemTransfers struct {
	HtoDNS int64 `json:"htod_ns"`
	DtoHNS int64 `json:"dtoh_ns"`
	DtoDNS int64 `json:"dtod_ns"`
}

type profileCUDAGraphInfo struct {
	CUDAGraphLaunchCalls  int     `json:"cuda_graph_launch_calls"`
	CUDALaunchKernelCalls int     `json:"cuda_launch_kernel_calls"`
	GraphToKernelRatio    float64 `json:"graph_to_kernel_ratio"`
	EagerFallback         bool    `json:"eager_fallback"`
}

type profileDmonEntry struct {
	GPU            int     `json:"gpu"`
	SMAvgPct       float64 `json:"sm_avg_pct"`
	SMPeakPct      float64 `json:"sm_peak_pct"`
	MemAvgPct      float64 `json:"mem_avg_pct"`
	MemPeakPct     float64 `json:"mem_peak_pct"`
	PowerAvgW      float64 `json:"power_avg_w"`
	PowerPeakW     float64 `json:"power_peak_w"`
	SMClockAvgMHz  float64 `json:"sm_clock_avg_mhz"`
	SMClockPeakMHz float64 `json:"sm_clock_peak_mhz"`
	GTempAvgC      float64 `json:"gtemp_avg_c"`
	GTempPeakC     float64 `json:"gtemp_peak_c"`
	MClkAvgMHz     float64 `json:"mclk_avg_mhz"`
	MClkPeakMHz    float64 `json:"mclk_peak_mhz"`
	ActiveSamples  int     `json:"active_samples"`
	ActiveDutyPct  float64 `json:"active_duty_pct"`
	Samples        int     `json:"samples"`
}

type profileTopoLink struct {
	GPUA int    `json:"gpu_a"`
	GPUB int    `json:"gpu_b"`
	Link string `json:"link"`
}

type profileHostInfo struct {
	CPUModel        string `json:"cpu_model"`
	CPUCores        int    `json:"cpu_cores"`
	RAMTotalMiB     int    `json:"ram_total_mib"`
	RAMAvailableMiB int    `json:"ram_available_mib"`
}

type profileHWGPU struct {
	Index                 int     `json:"index"`
	Name                  string  `json:"name"`
	PCIBusID              string  `json:"pci_bus_id"`
	PCIeGenCurrent        int     `json:"pcie_gen_current"`
	PCIeGenMax            int     `json:"pcie_gen_max"`
	PCIeWidthCurrent      int     `json:"pcie_width_current"`
	PCIeWidthMax          int     `json:"pcie_width_max"`
	PowerLimitW           float64 `json:"power_limit_w"`
	PowerDefaultLimitW    float64 `json:"power_default_limit_w"`
	ClocksMaxSMMHz        int     `json:"clocks_max_sm_mhz"`
	ClocksMaxMemMHz       int     `json:"clocks_max_mem_mhz"`
	ClocksCurrentSMMHz    int     `json:"clocks_current_sm_mhz"`
	ClocksCurrentMemMHz   int     `json:"clocks_current_mem_mhz"`
	TempGPUC              int     `json:"temp_gpu_c"`
	ThrottleReasonsActive string  `json:"throttle_reasons_active"`
	ThrottleSWPowerCap    bool    `json:"throttle_sw_power_cap"`
	ThrottleHWThermal     bool    `json:"throttle_hw_thermal"`
	ThrottleHWPowerBrake  bool    `json:"throttle_hw_power_brake"`
}

type profileHardwareProfile struct {
	NvidiaSmiAvailable bool              `json:"nvidia_smi_available"`
	TopoMatrix         string            `json:"topo_matrix"`
	TopoLinks          []profileTopoLink `json:"topo_links"`
	GPUs               []profileHWGPU    `json:"gpus"`
	Host               profileHostInfo   `json:"host"`
	PreBench           []profileHWGPU    `json:"pre_bench"`
	PostBench          []profileHWGPU    `json:"post_bench"`
}

func profileScriptPath(t *testing.T) string {
	t.Helper()
	return filepath.Join(repoRoot(t), "kaggle", "profile.sh")
}

func writeExec(t *testing.T, path, content string) {
	t.Helper()
	if err := os.WriteFile(path, []byte(content), 0o755); err != nil {
		t.Fatalf("write %s: %v", path, err)
	}
}

func writeTestManifest(t *testing.T, dir string) string {
	t.Helper()
	manifest := `{
  "schema_version": 1,
  "default_model": "test-model-a",
  "engine": {
    "url": "https://example.invalid/engine.tar.gz",
    "sha256": "0000000000000000000000000000000000000000000000000000000000000000",
    "kaggle_binary_path": "engine/llama-server"
  },
  "models": [
    {
      "id": "test-model-a",
      "name": "Test Model A",
      "gguf_url": "https://example.invalid/test-model-a.gguf",
      "gguf_sha256": "1111111111111111111111111111111111111111111111111111111111111111",
      "kaggle_input_path": "models/test-model-a.gguf",
      "cuda_visible_devices": "0,1",
      "split_mode": "layer",
      "n_ctx": 32768,
      "max_tokens": 4096,
      "kv_type": "f16",
      "extra_args": ["--jinja", "-np", "1"]
    },
    {
      "id": "test-model-b",
      "name": "Test Model B",
      "gguf_url": "https://example.invalid/test-model-b.gguf",
      "gguf_sha256": "2222222222222222222222222222222222222222222222222222222222222222",
      "kaggle_input_path": "models/test-model-b.gguf",
      "cuda_visible_devices": "0",
      "split_mode": "none",
      "n_ctx": 8192,
      "max_tokens": 2048,
      "kv_type": "f16",
      "extra_args": ["--metrics"]
    }
  ]
}
`
	p := filepath.Join(dir, "models.json")
	if err := os.WriteFile(p, []byte(manifest), 0o644); err != nil {
		t.Fatalf("write manifest: %v", err)
	}
	return p
}

func assertNoAlivePIDs(t *testing.T, pidFile string) {
	t.Helper()
	data, err := os.ReadFile(pidFile)
	if err != nil {
		if os.IsNotExist(err) {
			return
		}
		t.Fatalf("read pid file %s: %v", pidFile, err)
	}
	for _, line := range strings.Split(strings.TrimSpace(string(data)), "\n") {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		pid, err := strconv.Atoi(line)
		if err != nil {
			t.Fatalf("invalid pid %q in %s", line, pidFile)
		}
		proc, err := os.FindProcess(pid)
		if err != nil {
			continue
		}
		if err := proc.Signal(syscall.Signal(0)); err == nil {
			t.Fatalf("orphan process still alive: pid=%d (from %s)", pid, pidFile)
		}
	}
}

func TestProfileStatic(t *testing.T) {
	script := profileScriptPath(t)
	fi, err := os.Stat(script)
	if err != nil {
		t.Fatalf("stat %s: %v", script, err)
	}
	if fi.Mode()&0o111 == 0 {
		t.Fatalf("expected %s to be executable, got mode %o", script, fi.Mode())
	}

	cmd := exec.Command("bash", "-n", script)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("bash -n failed: %v\n%s", err, out)
	}

	raw, err := os.ReadFile(script)
	if err != nil {
		t.Fatalf("read %s: %v", script, err)
	}
	// Strip the legitimate nsys flag --cuda-graph-trace=node before checking for \bnode\b.
	sanitized := strings.ReplaceAll(string(raw), "--cuda-graph-trace=node", "")

	forbidden := []*regexp.Regexp{
		regexp.MustCompile(`\bpython\b`),
		regexp.MustCompile(`\bpython3\b`),
		regexp.MustCompile(`\bjq\b`),
		regexp.MustCompile(`\bnode\b`),
		regexp.MustCompile(`(?i)(zainzulu|qwen|mellum)`),
	}
	for _, re := range forbidden {
		if loc := re.FindString(sanitized); loc != "" {
			t.Fatalf("forbidden pattern %s matched %q in %s", re.String(), loc, script)
		}
	}
}

func TestProfileDryRun(t *testing.T) {
	script := profileScriptPath(t)
	tmp := t.TempDir()
	manifest := writeTestManifest(t, tmp)
	kgrunDir := filepath.Join(tmp, "kgrun")
	launchSentinel := filepath.Join(tmp, "server.launched")
	binDir := filepath.Join(kgrunDir, "bin")
	if err := os.MkdirAll(binDir, 0o755); err != nil {
		t.Fatal(err)
	}
	writeExec(t, filepath.Join(binDir, "llama-server"), fmt.Sprintf("#!/usr/bin/env bash\ntouch %q\nexit 1\n", launchSentinel))

	cmd := exec.Command("bash", script,
		"--manifest", manifest,
		"--model", "test-model-b",
		"--contexts", "512,2048",
		"--ubatch-sweep", "512,1024",
		"--nsys", "off",
		"--dry-run",
	)
	cmd.Env = append(os.Environ(), "KGRUN_DIR="+kgrunDir)
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("dry-run failed: %v\n%s", err, out)
	}
	text := string(out)
	for _, want := range []string{
		"dry_run: true",
		"model_id: test-model-b",
		"split_mode: none",
		"kv_type: f16",
		"contexts: 512,2048",
		"ubatch_sweep: 512,1024",
		"nsys: off",
	} {
		if !strings.Contains(text, want) {
			t.Fatalf("dry-run output missing %q:\n%s", want, text)
		}
	}
	if _, err := os.Stat(launchSentinel); !os.IsNotExist(err) {
		t.Fatalf("llama-server was unexpectedly launched during --dry-run")
	}

	// Negative flag/manifest checks
	badCases := [][]string{
		{"--manifest", manifest, "--unknown-flag"},
		{"--manifest", manifest, "--model", "does-not-exist", "--dry-run"},
		{"--manifest", manifest, "--contexts", "0,512", "--dry-run"},
		{"--manifest", manifest, "--ubatch-sweep", "abc", "--dry-run"},
		{"--manifest", manifest, "--nsys", "maybe", "--dry-run"},
	}
	for _, args := range badCases {
		c := exec.Command("bash", append([]string{script}, args...)...)
		c.Env = append(os.Environ(), "KGRUN_DIR="+kgrunDir)
		if b, err := c.CombinedOutput(); err == nil {
			t.Fatalf("expected non-zero exit for args %v, got stdout:\n%s", args, b)
		}
	}
}

func fakeLlamaServerScript(pidFile, readyFile string) string {
	return fmt.Sprintf(`#!/usr/bin/env bash
echo "$$" >> %q
echo "llm_load_print_meta: flash_attn = 1"
echo "llama_kv_cache_init: kv buffer size = 512.00 MiB (f16)"
echo "llama_model_load: split-mode layer across 2 GPUs"
echo "speculative: disabled (no draft model)"
touch %q
trap 'rm -f %q; exit 0' TERM INT
while true; do sleep 0.2; done
`, pidFile, readyFile, readyFile)
}

func writeTestTarGz(t *testing.T, archivePath, entryName string, content []byte, mode int64) {
	t.Helper()
	f, err := os.Create(archivePath)
	if err != nil {
		t.Fatalf("create archive %s: %v", archivePath, err)
	}
	gw := gzip.NewWriter(f)
	tw := tar.NewWriter(gw)
	hdr := &tar.Header{
		Name:     entryName,
		Mode:     mode,
		Size:     int64(len(content)),
		Typeflag: tar.TypeReg,
	}
	if err := tw.WriteHeader(hdr); err != nil {
		t.Fatalf("write tar header: %v", err)
	}
	if _, err := tw.Write(content); err != nil {
		t.Fatalf("write tar content: %v", err)
	}
	if err := tw.Close(); err != nil {
		t.Fatalf("close tar writer: %v", err)
	}
	if err := gw.Close(); err != nil {
		t.Fatalf("close gzip writer: %v", err)
	}
	if err := f.Close(); err != nil {
		t.Fatalf("close archive file: %v", err)
	}
}

func setupMockEnv(t *testing.T, eagerFallback bool) (kgrunDir, manifest, stubDir, pidFile string) {
	t.Helper()
	tmp := t.TempDir()
	kgrunDir = filepath.Join(tmp, "kgrun")
	stubDir = filepath.Join(tmp, "stubs")
	modelDir := filepath.Join(kgrunDir, "models", "test-model-a")
	binDir := filepath.Join(kgrunDir, "bin")
	for _, d := range []string{stubDir, modelDir, binDir} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	manifest = writeTestManifest(t, tmp)
	if err := os.WriteFile(filepath.Join(modelDir, "model.gguf"), []byte("GGUF"), 0o644); err != nil {
		t.Fatal(err)
	}
	pidFile = filepath.Join(tmp, "spawned.pids")
	stateDir := filepath.Join(tmp, "state")
	if err := os.MkdirAll(stateDir, 0o755); err != nil {
		t.Fatal(err)
	}

	readyFile := filepath.Join(stateDir, "server.ready")

	// Fake llama-server
	writeExec(t, filepath.Join(binDir, "llama-server"), fakeLlamaServerScript(pidFile, readyFile))

	// Fake curl handling /health, /metrics, and /v1/chat/completions
	writeExec(t, filepath.Join(stubDir, "curl"), fmt.Sprintf(`#!/usr/bin/env bash
url=""
for a in "$@"; do
  case "$a" in
    http://*|https://*) url="$a" ;;
  esac
done
case "$url" in
  */health)
    if [[ ! -f %q ]]; then
      exit 22
    fi
    printf '{"status":"ok"}\n'
    ;;
  */metrics)
    count_file=%q
    c=0
    if [[ -f "$count_file" ]]; then c="$(cat "$count_file")"; fi
    c=$((c + 1))
    echo "$c" > "$count_file"
    case "$c" in
      1) draft=10; acc=6 ;;
      2) draft=20; acc=13 ;;
      3) draft=20; acc=13 ;;
      *) draft=35; acc=22 ;;
    esac
    printf '# HELP llamacpp:draft_tokens_total Draft tokens\n'
    printf 'llamacpp:draft_tokens_total %%d\n' "$draft"
    printf 'llamacpp:draft_tokens_accepted_total %%d\n' "$acc"
    ;;
  */v1/chat/completions)
    req_file=%q
    rc=0
    if [[ -f "$req_file" ]]; then rc="$(cat "$req_file")"; fi
    rc=$((rc + 1))
    echo "$rc" > "$req_file"
    case "$rc" in
      1)
        printf '{"choices":[{"message":{"content":"ok"}}],"timings":{"prompt_per_second":512.5,"predicted_per_second":64.25,"prompt_n":512,"cache_n":0}}\n'
        ;;
      2)
        printf '{"choices":[{"message":{"content":"ok"}}],"timings":{"prompt_per_second":1024.75,"predicted_per_second":58.5,"prompt_n":128,"cache_n":0}}\n'
        ;;
      3)
        printf '{"choices":[{"message":{"content":"ok"}}],"timings":{"prompt_per_second":1024.75,"predicted_per_second":58.5,"prompt_n":512,"cache_n":0}}\n'
        ;;
      *)
        printf '{"choices":[{"message":{"content":"ok"}}],"timings":{"prompt_per_second":1024.75,"predicted_per_second":58.5,"prompt_n":1,"cache_n":511}}\n'
        ;;
    esac
    ;;
  *)
    exit 1
    ;;
esac
`, readyFile, filepath.Join(stateDir, "metrics_count"), filepath.Join(stateDir, "chat_count")))

	// Fake nvidia-smi supporting topo -m, 18-column hardware query (pre/post throttle), VRAM query, and dmon.
	writeExec(t, filepath.Join(stubDir, "nvidia-smi"), fmt.Sprintf(`#!/usr/bin/env bash
if [[ "${1:-}" == "dmon" ]]; then
  echo "$$" >> %q
  cat <<'DMON'
# gpu   pwr  gtemp  mtemp     sm    mem    enc    dec    jpg    ofa   mclk   pclk     fb   bar1
# Idx     W      C      C      %%      %%      %%      %%      %%      %%    MHz    MHz     MB     MB
    0    60     55      -     50     30      0      0      0      0   5001   1200  12000     10
    0    80     58      -     70     50      0      0      0      0   5001   1400  12500     10
    1    50     52      -     40     20      0      0      0      0   5001   1100  11000     10
    1    70     54      -     60     40      0      0      0      0   5001   1300  11500     10
DMON
  exec sleep 300
fi
if [[ "${1:-}" == "topo" && "${2:-}" == "-m" ]]; then
  printf '\tGPU0\tGPU1\tCPU Affinity\n'
  printf 'GPU0\t X \tPHB\t0-3\n'
  printf 'GPU1\tPHB\t X \t0-3\n'
  exit 0
fi
for a in "$@"; do
  case "$a" in
    --query-gpu=index,name,memory.used,memory.free,memory.total)
      printf '0, Tesla T4, 12000, 3360, 15360\n'
      printf '1, Tesla T4, 11500, 3860, 15360\n'
      exit 0
      ;;
    --query-gpu=index,memory.free)
      printf '0, 3200\n'
      printf '1, 3600\n'
      exit 0
      ;;
    --query-gpu=index,name,pci.bus_id,*)
      hw_cnt_file=%q
      hc=0
      if [[ -f "$hw_cnt_file" ]]; then hc="$(cat "$hw_cnt_file")"; fi
      hc=$((hc + 1))
      echo "$hc" > "$hw_cnt_file"
      if [[ "$hc" -eq 1 ]]; then
        printf '0, Tesla T4, 0000:00:04.0, 3, 3, 16, 16, 70.00, 70.00, 1590, 5001, 1200, 5001, 52, 0x0000000000000000, Not Active, Not Active, Not Active\n'
        printf '1, Tesla T4, 0000:00:05.0, 3, 3, 16, 16, 70.00, 70.00, 1590, 5001, 1200, 5001, 50, 0x0000000000000000, Not Active, Not Active, Not Active\n'
      else
        printf '0, Tesla T4, 0000:00:04.0, 3, 3, 16, 16, 70.00, 70.00, 1590, 5001, 1450, 5001, 68, 0x0000000000000004, Active, Not Active, Not Active\n'
        printf '1, Tesla T4, 0000:00:05.0, 3, 3, 16, 16, 70.00, 70.00, 1590, 5001, 1420, 5001, 65, 0x0000000000000004, Active, Not Active, Not Active\n'
      fi
      exit 0
      ;;
  esac
done
exit 0
`, pidFile, filepath.Join(stateDir, "hw_count")))

	graphCalls := 250
	launchCalls := 50
	if eagerFallback {
		graphCalls = 0
		launchCalls = 420
	}

	// Fake nsys supporting interactive launch/start/stop/shutdown and phase-distinct stats CSV.
	writeExec(t, filepath.Join(stubDir, "nsys"), fmt.Sprintf(`#!/usr/bin/env bash
sub="${1:-}"
shift || true
nsys_log=%q
state_dir=%q
if [[ "$sub" == "launch" ]]; then
  sess=""
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --session-new=*) sess="${1#*=}"; shift ;;
      --session-new) sess="$2"; shift 2 ;;
      --*) shift ;;
      *) break ;;
    esac
  done
  echo "launch" >> "$nsys_log"
  "$@" &
  child=$!
  echo "$child" > "${state_dir}/nsys_child_${sess}.pid"
  trap 'kill -TERM "$child" 2>/dev/null || true; wait "$child" 2>/dev/null || true; exit 0' TERM INT
  wait "$child" 2>/dev/null || true
  exit 0
fi
if [[ "$sub" == "start" ]]; then
  out_base=""
  while [[ $# -gt 0 ]]; do
    case "$1" in
      -o) out_base="$2"; shift 2 ;;
      --*) shift ;;
      *) shift ;;
    esac
  done
  echo "start:${out_base##*/}" >> "$nsys_log"
  if [[ -n "$out_base" ]]; then touch "${out_base}.nsys-rep"; fi
  exit 0
fi
if [[ "$sub" == "stop" ]]; then
  echo "stop" >> "$nsys_log"
  exit 0
fi
if [[ "$sub" == "shutdown" ]]; then
  sess=""
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --session=*) sess="${1#*=}"; shift ;;
      --session) sess="$2"; shift 2 ;;
      *) shift ;;
    esac
  done
  echo "shutdown" >> "$nsys_log"
  cpid_file="${state_dir}/nsys_child_${sess}.pid"
  if [[ -f "$cpid_file" ]]; then
    cpid="$(cat "$cpid_file")"
    kill -TERM "$cpid" 2>/dev/null || true
    rm -f "$cpid_file"
  fi
  exit 0
fi
if [[ "$sub" == "stats" ]]; then
  rep=""
  for a in "$@"; do rep="$a"; done
  if [[ "$rep" == *prefill* ]]; then
    cat <<'CSV'
Generating SQLite file profile_prefill.sqlite from profile_prefill.nsys-rep
** CUDA GPU Kernel Summary (cuda_gpu_kern_sum):
Time (%%),Total Time (ns),Instances,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name
80.0,80000000,40,2000000,1900000,1500000,2500000,100000,"void prefill_gemm_kernel(int)"
20.0,20000000,20,1000000,980000,900000,1100000,50000,flash_attn_prefill

** CUDA GPU Memory Time Summary (cuda_gpu_mem_time_sum):
Time (%%),Total Time (ns),Count,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Operation
70.0,12000000,30,400000,390000,300000,500000,20000,[CUDA memcpy Host-to-Device]
20.0,2000000,10,200000,200000,150000,250000,10000,[CUDA memcpy Device-to-Host]
10.0,1000000,5,200000,200000,180000,220000,5000,[CUDA memcpy Device-to-Device]

** CUDA API Summary (cuda_api_sum):
Time (%%),Total Time (ns),Num Calls,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name
10.0,10000000,10,1000000,950000,900000,1100000,50000,cudaGraphLaunch
90.0,90000000,200,450000,440000,400000,500000,20000,cudaLaunchKernel
CSV
  else
    cat <<'CSV'
Generating SQLite file profile_decode.sqlite from profile_decode.nsys-rep
** CUDA GPU Kernel Summary (cuda_gpu_kern_sum):
Time (%%),Total Time (ns),Instances,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name
55.5,55500000,100,555000,550000,500000,600000,10000,"void mmq_kernel<float>(int, int)"
25.0,25000000,50,500000,500000,480000,520000,5000,rms_norm_f32

** CUDA GPU Memory Time Summary (cuda_gpu_mem_time_sum):
Time (%%),Total Time (ns),Count,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Operation
40.0,4000000,20,200000,200000,150000,250000,10000,[CUDA memcpy Host-to-Device]
35.0,3500000,15,233333,230000,200000,270000,10000,[CUDA memcpy Device-to-Host]
25.0,2500000,10,250000,250000,210000,290000,10000,[CUDA memcpy Device-to-Device]

** CUDA API Summary (cuda_api_sum):
Time (%%),Total Time (ns),Num Calls,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name
60.0,60000000,%d,240000,235000,200000,300000,10000,cudaGraphLaunch
40.0,40000000,%d,800000,790000,700000,900000,10000,cudaLaunchKernel
CSV
  fi
  exit 0
fi
exit 1
`, filepath.Join(stateDir, "nsys.log"), stateDir, graphCalls, launchCalls))

	return kgrunDir, manifest, stubDir, pidFile
}

func TestProfileFullMockWithNsys(t *testing.T) {
	script := profileScriptPath(t)

	for _, tc := range []struct {
		name           string
		eagerFallback  bool
		wantGraphCalls int
		wantLaunch     int
		wantRatio      float64
	}{
		{name: "graph_active", eagerFallback: false, wantGraphCalls: 250, wantLaunch: 50, wantRatio: 5.0},
		{name: "eager_fallback", eagerFallback: true, wantGraphCalls: 0, wantLaunch: 420, wantRatio: 0.0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			kgrunDir, manifest, stubDir, pidFile := setupMockEnv(t, tc.eagerFallback)
			outPath := filepath.Join(kgrunDir, "out.json")

			cmd := exec.Command("bash", script,
				"--manifest", manifest,
				"--contexts", "512,2048",
				"--nsys", "on",
				"--out", outPath,
			)
			cmd.Env = append(os.Environ(),
				"KGRUN_DIR="+kgrunDir,
				"KGRUN_HEALTH_WAIT_SECS=10",
				"PATH="+stubDir+":"+os.Getenv("PATH"),
			)
			var stdout, stderr bytes.Buffer
			cmd.Stdout = &stdout
			cmd.Stderr = &stderr
			if err := cmd.Run(); err != nil {
				t.Fatalf("profile.sh failed: %v\nstdout:\n%s\nstderr:\n%s", err, stdout.String(), stderr.String())
			}

			raw, err := os.ReadFile(outPath)
			if err != nil {
				t.Fatalf("read output JSON: %v", err)
			}
			var rep profileReport
			if err := json.Unmarshal(raw, &rep); err != nil {
				t.Fatalf("unmarshal output JSON: %v\nraw:\n%s", err, raw)
			}

			if rep.ModelID != "test-model-a" {
				t.Fatalf("model_id=%q, want test-model-a", rep.ModelID)
			}
			if len(rep.StartupVRAM) != 2 || rep.StartupVRAM[0].MemoryUsedMiB != 12000 || rep.StartupVRAM[1].MemoryFreeMiB != 3860 {
				t.Fatalf("unexpected startup_vram: %+v", rep.StartupVRAM)
			}
			if !rep.LogHints.FlashAttn || !strings.Contains(rep.LogHints.KVCache, "kv buffer") || !strings.Contains(rep.LogHints.LayerSplit, "split-mode layer") {
				t.Fatalf("unexpected log_hints: %+v", rep.LogHints)
			}

			if len(rep.Benchmarks) != 2 {
				t.Fatalf("len(benchmarks)=%d, want 2", len(rep.Benchmarks))
			}
			b0, b1 := rep.Benchmarks[0], rep.Benchmarks[1]
			if b0.ContextTokens != 512 || b0.PPTokS != 512.5 || b0.TGTokS != 64.25 || b0.DraftTokens != 10 || b0.DraftTokensAccepted != 7 {
				t.Fatalf("unexpected benchmark[0]: %+v", b0)
			}
			if b1.ContextTokens != 2048 || b1.PPTokS != 1024.75 || b1.TGTokS != 58.5 || b1.DraftTokens != 15 || b1.DraftTokensAccepted != 9 {
				t.Fatalf("unexpected benchmark[1]: %+v", b1)
			}
			if len(b0.PeakFreeVRAMMiB) != 2 || b0.PeakFreeVRAMMiB[0] != 3200 || b0.PeakFreeVRAMMiB[1] != 3600 {
				t.Fatalf("unexpected peak_free_vram_mib: %+v", b0.PeakFreeVRAMMiB)
			}

			if !rep.Nsys.Enabled || rep.Nsys.CaptureMode != "interactive_isolated" {
				t.Fatalf("expected nsys.enabled=true interactive_isolated, got %+v", rep.Nsys)
			}
			if len(rep.Nsys.TopKernels) != 2 {
				t.Fatalf("expected 2 top_kernels, got %+v", rep.Nsys.TopKernels)
			}
			k0 := rep.Nsys.TopKernels[0]
			if k0.Name != "void mmq_kernel<float>(int, int)" || k0.TotalNS != 55500000 || k0.PctTime != 55.5 || k0.Instances != 100 {
				t.Fatalf("unexpected top_kernels[0]: %+v", k0)
			}
			if rep.Nsys.MemoryTransfers.HtoDNS != 4000000 || rep.Nsys.MemoryTransfers.DtoHNS != 3500000 || rep.Nsys.MemoryTransfers.DtoDNS != 2500000 {
				t.Fatalf("unexpected memory_transfers: %+v", rep.Nsys.MemoryTransfers)
			}
			cg := rep.Nsys.CUDAGraphs
			if cg.CUDAGraphLaunchCalls != tc.wantGraphCalls || cg.CUDALaunchKernelCalls != tc.wantLaunch || cg.EagerFallback != tc.eagerFallback {
				t.Fatalf("unexpected cuda_graphs: %+v", cg)
			}
			if math.Abs(cg.GraphToKernelRatio-tc.wantRatio) > 0.001 {
				t.Fatalf("graph_to_kernel_ratio=%v, want %v", cg.GraphToKernelRatio, tc.wantRatio)
			}

			if len(rep.Dmon) != 2 {
				t.Fatalf("len(dmon)=%d, want 2: %+v", len(rep.Dmon), rep.Dmon)
			}
			d0 := rep.Dmon[0]
			if d0.GPU != 0 || d0.SMAvgPct != 60 || d0.SMPeakPct != 70 || d0.MemAvgPct != 40 || d0.MemPeakPct != 50 ||
				d0.PowerAvgW != 70 || d0.PowerPeakW != 80 || d0.SMClockAvgMHz != 1300 || d0.SMClockPeakMHz != 1400 || d0.Samples != 2 {
				t.Fatalf("unexpected dmon[0]: %+v", d0)
			}
			d1 := rep.Dmon[1]
			if d1.GPU != 1 || d1.SMAvgPct != 50 || d1.SMPeakPct != 60 || d1.MemAvgPct != 30 || d1.MemPeakPct != 40 ||
				d1.PowerAvgW != 60 || d1.PowerPeakW != 70 || d1.SMClockAvgMHz != 1200 || d1.SMClockPeakMHz != 1300 || d1.Samples != 2 {
				t.Fatalf("unexpected dmon[1]: %+v", d1)
			}

			// Verify zero orphan stub processes remain alive.
			time.Sleep(100 * time.Millisecond)
			assertNoAlivePIDs(t, pidFile)
		})
	}
}

func TestProfileMissingNsysAuto(t *testing.T) {
	script := profileScriptPath(t)
	kgrunDir, manifest, stubDir, pidFile := setupMockEnv(t, false)

	// Build a restricted PATH directory containing curl and nvidia-smi stubs, but NOT nsys.
	noNsysDir := filepath.Join(t.TempDir(), "bin_no_nsys")
	if err := os.MkdirAll(noNsysDir, 0o755); err != nil {
		t.Fatal(err)
	}
	for _, tool := range []string{"curl", "nvidia-smi"} {
		if err := os.Symlink(filepath.Join(stubDir, tool), filepath.Join(noNsysDir, tool)); err != nil {
			t.Fatal(err)
		}
	}
	// Filter system PATH entries to exclude any directory that happens to contain nsys.
	var pathParts []string
	pathParts = append(pathParts, noNsysDir)
	for _, dir := range filepath.SplitList(os.Getenv("PATH")) {
		if dir == "" {
			continue
		}
		if _, err := os.Stat(filepath.Join(dir, "nsys")); err == nil {
			continue
		}
		pathParts = append(pathParts, dir)
	}

	outPath := filepath.Join(kgrunDir, "auto_no_nsys.json")
	cmd := exec.Command("bash", script,
		"--manifest", manifest,
		"--contexts", "512",
		"--nsys", "auto",
		"--out", outPath,
	)
	cmd.Env = append(os.Environ(),
		"KGRUN_DIR="+kgrunDir,
		"KGRUN_HEALTH_WAIT_SECS=10",
		"PATH="+strings.Join(pathParts, string(os.PathListSeparator)),
	)
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("auto mode without nsys failed: %v\n%s", err, out)
	}

	raw, err := os.ReadFile(outPath)
	if err != nil {
		t.Fatalf("read output JSON: %v", err)
	}
	var rep profileReport
	if err := json.Unmarshal(raw, &rep); err != nil {
		t.Fatalf("unmarshal output JSON: %v\nraw:\n%s", err, raw)
	}
	if rep.Nsys.Enabled {
		t.Fatalf("expected nsys.enabled=false when nsys missing, got %+v", rep.Nsys)
	}
	if rep.Nsys.Reason == "" {
		t.Fatalf("expected non-empty nsys.reason when skipped")
	}
	if len(rep.Benchmarks) != 1 {
		t.Fatalf("expected 1 benchmark entry, got %d", len(rep.Benchmarks))
	}

	time.Sleep(100 * time.Millisecond)
	assertNoAlivePIDs(t, pidFile)
}

func TestProfileStagesReadOnlyInputBinary(t *testing.T) {
	script := profileScriptPath(t)
	kgrunDir, manifest, stubDir, pidFile := setupMockEnv(t, false)
	tmp := t.TempDir()

	// Remove pre-populated binary so profile.sh must stage from KAGGLE_INPUT_DIR.
	if err := os.Remove(filepath.Join(kgrunDir, "bin", "llama-server")); err != nil {
		t.Fatalf("remove pre-populated llama-server: %v", err)
	}

	inputDir := filepath.Join(tmp, "kaggle_input")
	engineDir := filepath.Join(inputDir, "engine")
	if err := os.MkdirAll(engineDir, 0o755); err != nil {
		t.Fatal(err)
	}
	stateDir := filepath.Join(filepath.Dir(pidFile), "state")
	readyFile := filepath.Join(stateDir, "server.ready")

	binSrc := filepath.Join(engineDir, "llama-server")
	libSrc := filepath.Join(engineDir, "libfake.so.1")
	if err := os.WriteFile(binSrc, []byte(fakeLlamaServerScript(pidFile, readyFile)), 0o444); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(libSrc, []byte("fake-shared-lib"), 0o444); err != nil {
		t.Fatal(err)
	}

	t.Cleanup(func() {
		_ = os.Chmod(inputDir, 0o755)
		_ = os.Chmod(engineDir, 0o755)
		_ = os.Chmod(binSrc, 0o644)
		_ = os.Chmod(libSrc, 0o644)
	})

	if err := os.Chmod(engineDir, 0o555); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(inputDir, 0o555); err != nil {
		t.Fatal(err)
	}

	outPath := filepath.Join(kgrunDir, "ro_stage.json")
	cmd := exec.Command("bash", script,
		"--manifest", manifest,
		"--contexts", "512",
		"--nsys", "off",
		"--out", outPath,
	)
	cmd.Env = append(os.Environ(),
		"KGRUN_DIR="+kgrunDir,
		"KAGGLE_INPUT_DIR="+inputDir,
		"KGRUN_HEALTH_WAIT_SECS=10",
		"PATH="+stubDir+":"+os.Getenv("PATH"),
	)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		t.Fatalf("profile.sh failed with read-only KAGGLE_INPUT_DIR: %v\nstdout:\n%s\nstderr:\n%s", err, stdout.String(), stderr.String())
	}

	raw, err := os.ReadFile(outPath)
	if err != nil {
		t.Fatalf("read output JSON: %v", err)
	}
	var rep profileReport
	if err := json.Unmarshal(raw, &rep); err != nil {
		t.Fatalf("unmarshal output JSON: %v\nraw:\n%s", err, raw)
	}
	if len(rep.Benchmarks) != 1 {
		t.Fatalf("expected 1 benchmark entry, got %d", len(rep.Benchmarks))
	}

	stagedBin := filepath.Join(kgrunDir, "bin", "llama-server")
	fi, err := os.Stat(stagedBin)
	if err != nil {
		t.Fatalf("expected staged binary at %s: %v", stagedBin, err)
	}
	if fi.Mode()&0o111 == 0 {
		t.Fatalf("expected staged binary %s to be executable, got mode %o", stagedBin, fi.Mode())
	}

	stagedLib := filepath.Join(kgrunDir, "bin", "libfake.so.1")
	if _, err := os.Stat(stagedLib); err != nil {
		t.Fatalf("expected sibling shared library to be staged at %s: %v", stagedLib, err)
	}

	time.Sleep(100 * time.Millisecond)
	assertNoAlivePIDs(t, pidFile)
}

func TestProfileUnpacksInputTarball(t *testing.T) {
	script := profileScriptPath(t)
	kgrunDir, manifest, stubDir, pidFile := setupMockEnv(t, false)
	tmp := t.TempDir()

	// Remove pre-populated binary so profile.sh must unpack the tarball from KAGGLE_INPUT_DIR.
	if err := os.Remove(filepath.Join(kgrunDir, "bin", "llama-server")); err != nil {
		t.Fatalf("remove pre-populated llama-server: %v", err)
	}

	inputDir := filepath.Join(tmp, "kaggle_input")
	engineDir := filepath.Join(inputDir, "engine")
	if err := os.MkdirAll(engineDir, 0o755); err != nil {
		t.Fatal(err)
	}
	stateDir := filepath.Join(filepath.Dir(pidFile), "state")
	readyFile := filepath.Join(stateDir, "server.ready")

	archivePath := filepath.Join(engineDir, "llama-server-test.tar.gz")
	writeTestTarGz(t, archivePath, "llama-server", []byte(fakeLlamaServerScript(pidFile, readyFile)), 0o444)
	if err := os.Chmod(archivePath, 0o444); err != nil {
		t.Fatal(err)
	}

	t.Cleanup(func() {
		_ = os.Chmod(inputDir, 0o755)
		_ = os.Chmod(engineDir, 0o755)
		_ = os.Chmod(archivePath, 0o644)
	})

	if err := os.Chmod(engineDir, 0o555); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(inputDir, 0o555); err != nil {
		t.Fatal(err)
	}

	outPath := filepath.Join(kgrunDir, "ro_tarball.json")
	cmd := exec.Command("bash", script,
		"--manifest", manifest,
		"--contexts", "512",
		"--nsys", "off",
		"--out", outPath,
	)
	cmd.Env = append(os.Environ(),
		"KGRUN_DIR="+kgrunDir,
		"KAGGLE_INPUT_DIR="+inputDir,
		"KGRUN_HEALTH_WAIT_SECS=10",
		"PATH="+stubDir+":"+os.Getenv("PATH"),
	)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		t.Fatalf("profile.sh failed to unpack tarball from read-only KAGGLE_INPUT_DIR: %v\nstdout:\n%s\nstderr:\n%s", err, stdout.String(), stderr.String())
	}

	raw, err := os.ReadFile(outPath)
	if err != nil {
		t.Fatalf("read output JSON: %v", err)
	}
	var rep profileReport
	if err := json.Unmarshal(raw, &rep); err != nil {
		t.Fatalf("unmarshal output JSON: %v\nraw:\n%s", err, raw)
	}
	if len(rep.Benchmarks) != 1 {
		t.Fatalf("expected 1 benchmark entry, got %d", len(rep.Benchmarks))
	}

	stagedBin := filepath.Join(kgrunDir, "bin", "llama-server")
	fi, err := os.Stat(stagedBin)
	if err != nil {
		t.Fatalf("expected unpacked binary at %s: %v", stagedBin, err)
	}
	if fi.Mode()&0o111 == 0 {
		t.Fatalf("expected unpacked binary %s to be executable, got mode %o", stagedBin, fi.Mode())
	}

	time.Sleep(100 * time.Millisecond)
	assertNoAlivePIDs(t, pidFile)
}

func TestProfileSpecMetricsB13710(t *testing.T) {
	script := profileScriptPath(t)
	kgrunDir, manifest, stubDir, pidFile := setupMockEnv(t, false)
	stateDir := filepath.Join(filepath.Dir(pidFile), "state")
	readyFile := filepath.Join(stateDir, "server.ready")

	// Override fake curl so /metrics emits ONLY llama.cpp b13710 counter names.
	writeExec(t, filepath.Join(stubDir, "curl"), fmt.Sprintf(`#!/usr/bin/env bash
url=""
for a in "$@"; do
  case "$a" in
    http://*|https://*) url="$a" ;;
  esac
done
case "$url" in
  */health)
    if [[ ! -f %q ]]; then
      exit 22
    fi
    printf '{"status":"ok"}\n'
    ;;
  */metrics)
    count_file=%q
    c=0
    if [[ -f "$count_file" ]]; then c="$(cat "$count_file")"; fi
    c=$((c + 1))
    echo "$c" > "$count_file"
    case "$c" in
      1) draft=100; acc=60 ;;
      2) draft=125; acc=78 ;;
      3) draft=125; acc=78 ;;
      *) draft=160; acc=102 ;;
    esac
    printf '# HELP llamacpp:spec_decode_num_draft_tokens_total Draft tokens\n'
    printf 'llamacpp:spec_decode_num_draft_tokens_total %%d\n' "$draft"
    printf 'llamacpp:spec_decode_num_accepted_tokens_total %%d\n' "$acc"
    ;;
  */v1/chat/completions)
    req_file=%q
    rc=0
    if [[ -f "$req_file" ]]; then rc="$(cat "$req_file")"; fi
    rc=$((rc + 1))
    echo "$rc" > "$req_file"
    if [[ "$rc" -eq 1 ]]; then
      printf '{"choices":[{"message":{"content":"ok"}}],"timings":{"prompt_per_second":512.5,"predicted_per_second":64.25}}\n'
    else
      printf '{"choices":[{"message":{"content":"ok"}}],"timings":{"prompt_per_second":1024.75,"predicted_per_second":58.5}}\n'
    fi
    ;;
  *)
    exit 1
    ;;
esac
`, readyFile, filepath.Join(stateDir, "metrics_b13710_count"), filepath.Join(stateDir, "chat_b13710_count")))

	outPath := filepath.Join(kgrunDir, "b13710_metrics.json")
	cmd := exec.Command("bash", script,
		"--manifest", manifest,
		"--contexts", "512,2048",
		"--nsys", "off",
		"--out", outPath,
	)
	cmd.Env = append(os.Environ(),
		"KGRUN_DIR="+kgrunDir,
		"KGRUN_HEALTH_WAIT_SECS=10",
		"PATH="+stubDir+":"+os.Getenv("PATH"),
	)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		t.Fatalf("profile.sh failed: %v\nstdout:\n%s\nstderr:\n%s", err, stdout.String(), stderr.String())
	}

	raw, err := os.ReadFile(outPath)
	if err != nil {
		t.Fatalf("read output JSON: %v", err)
	}
	var rep profileReport
	if err := json.Unmarshal(raw, &rep); err != nil {
		t.Fatalf("unmarshal output JSON: %v\nraw:\n%s", err, raw)
	}
	if len(rep.Benchmarks) != 2 {
		t.Fatalf("len(benchmarks)=%d, want 2", len(rep.Benchmarks))
	}
	b0, b1 := rep.Benchmarks[0], rep.Benchmarks[1]
	if b0.DraftTokens != 25 || b0.DraftTokensAccepted != 18 {
		t.Fatalf("benchmark[0] b13710 deltas: got draft=%d accepted=%d, want 25/18", b0.DraftTokens, b0.DraftTokensAccepted)
	}
	if b1.DraftTokens != 35 || b1.DraftTokensAccepted != 24 {
		t.Fatalf("benchmark[1] b13710 deltas: got draft=%d accepted=%d, want 35/24", b1.DraftTokens, b1.DraftTokensAccepted)
	}

	time.Sleep(100 * time.Millisecond)
	assertNoAlivePIDs(t, pidFile)
}

func TestProfileLogHintsB13710(t *testing.T) {
	script := profileScriptPath(t)
	kgrunDir, manifest, stubDir, pidFile := setupMockEnv(t, false)
	stateDir := filepath.Join(filepath.Dir(pidFile), "state")
	readyFile := filepath.Join(stateDir, "server.ready")

	// Fake llama-server emitting real llama.cpp b13710 lines; flush cuda_graph on TERM to verify post-stop copy.
	writeExec(t, filepath.Join(kgrunDir, "bin", "llama-server"), fmt.Sprintf(`#!/usr/bin/env bash
echo "$$" >> %q
echo "ggml_cuda_init: found 2 CUDA devices"
echo "load_tensors: offloaded 41/41 layers to GPU"
echo "CUDA0 model buffer size = 10240.00 MiB"
echo "CUDA1 model buffer size = 9800.00 MiB"
echo "llama_context: flash_attn_type = auto (enabled)"
echo "llama_kv_cache: size = 1024.00 MiB"
echo "llama_memory_breakdown_print: | memory breakdown"
echo "speculative: using ngram-mod"
touch %q
trap 'echo "ggml_cuda_graph: use_graphs = 1"; rm -f %q; exit 0' TERM INT
while true; do sleep 0.2; done
`, pidFile, readyFile, readyFile))

	outPath := filepath.Join(kgrunDir, "b13710_hints.json")
	cmd := exec.Command("bash", script,
		"--manifest", manifest,
		"--contexts", "512",
		"--nsys", "off",
		"--out", outPath,
	)
	cmd.Env = append(os.Environ(),
		"KGRUN_DIR="+kgrunDir,
		"KGRUN_HEALTH_WAIT_SECS=10",
		"PATH="+stubDir+":"+os.Getenv("PATH"),
	)
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("profile.sh failed: %v\n%s", err, out)
	}

	raw, err := os.ReadFile(outPath)
	if err != nil {
		t.Fatalf("read output JSON: %v", err)
	}
	var rep profileReport
	if err := json.Unmarshal(raw, &rep); err != nil {
		t.Fatalf("unmarshal output JSON: %v\nraw:\n%s", err, raw)
	}
	lh := rep.LogHints
	if !lh.FlashAttn {
		t.Fatalf("expected flash_attn=true for flash_attn_type = auto (enabled), got %+v", lh)
	}
	if !strings.Contains(lh.KVCache, "llama_kv_cache") || !strings.Contains(lh.KVCache, "llama_memory_breakdown_print") {
		t.Fatalf("unexpected kv_cache: %q", lh.KVCache)
	}
	if !strings.Contains(lh.LayerSplit, "offloaded") || !strings.Contains(lh.LayerSplit, "CUDA0 model buffer size") || !strings.Contains(lh.LayerSplit, "CUDA1 model buffer size") {
		t.Fatalf("unexpected layer_split: %q", lh.LayerSplit)
	}
	if !strings.Contains(lh.SpeculativeInit, "ngram-mod") {
		t.Fatalf("unexpected speculative_init: %q", lh.SpeculativeInit)
	}
	if !strings.Contains(lh.CUDAGraphs, "use_graphs") {
		t.Fatalf("expected cuda_graphs from post-stop flushed log, got %q", lh.CUDAGraphs)
	}

	time.Sleep(100 * time.Millisecond)
	assertNoAlivePIDs(t, pidFile)
}

func TestProfileActiveVsOverallDmon(t *testing.T) {
	script := profileScriptPath(t)
	kgrunDir, manifest, stubDir, pidFile := setupMockEnv(t, false)
	stateDir := filepath.Join(filepath.Dir(pidFile), "state")

	// Override nvidia-smi dmon so boot phase emits idle samples and active phase emits loaded samples.
	writeExec(t, filepath.Join(stubDir, "nvidia-smi"), fmt.Sprintf(`#!/usr/bin/env bash
if [[ "${1:-}" == "dmon" ]]; then
  echo "$$" >> %q
  cnt_file=%q
  c=0
  if [[ -f "$cnt_file" ]]; then c="$(cat "$cnt_file")"; fi
  c=$((c + 1))
  echo "$c" > "$cnt_file"
  if [[ "$c" -eq 1 ]]; then
    cat <<'DMON'
# gpu   pwr  gtemp  mtemp     sm    mem    enc    dec    jpg    ofa   mclk   pclk     fb   bar1
    0    15     40      -      0      0      0      0      0      0    405    300    500     10
    0    16     41      -      0      0      0      0      0      0    405    300    500     10
DMON
  else
    cat <<'DMON'
# gpu   pwr  gtemp  mtemp     sm    mem    enc    dec    jpg    ofa   mclk   pclk     fb   bar1
    0    68     64      -     85     60      0      0      0      0   5001   1500  12500     10
    0    68     64      -     85     60      0      0      0      0   5001   1500  12500     10
DMON
  fi
  exec sleep 300
fi
if [[ "${1:-}" == "topo" && "${2:-}" == "-m" ]]; then
  printf '\tGPU0\n'
  printf 'GPU0\t X \n'
  exit 0
fi
for a in "$@"; do
  case "$a" in
    --query-gpu=index,name,memory.used,memory.free,memory.total)
      printf '0, Tesla T4, 12000, 3360, 15360\n'
      exit 0
      ;;
    --query-gpu=index,memory.free)
      printf '0, 3200\n'
      exit 0
      ;;
    --query-gpu=index,name,pci.bus_id,*)
      printf '0, Tesla T4, 0000:00:04.0, 3, 3, 16, 16, 70.00, 70.00, 1590, 5001, 1500, 5001, 64, 0x0, Not Active, Not Active, Not Active\n'
      exit 0
      ;;
  esac
done
exit 0
`, pidFile, filepath.Join(stateDir, "dmon_phase_count")))

	outPath := filepath.Join(kgrunDir, "dmon_active_vs_overall.json")
	cmd := exec.Command("bash", script,
		"--manifest", manifest,
		"--contexts", "512",
		"--nsys", "off",
		"--out", outPath,
	)
	cmd.Env = append(os.Environ(),
		"KGRUN_DIR="+kgrunDir,
		"KGRUN_HEALTH_WAIT_SECS=10",
		"PATH="+stubDir+":"+os.Getenv("PATH"),
	)
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("profile.sh failed: %v\n%s", err, out)
	}

	raw, err := os.ReadFile(outPath)
	if err != nil {
		t.Fatalf("read output JSON: %v", err)
	}
	var rep profileReport
	if err := json.Unmarshal(raw, &rep); err != nil {
		t.Fatalf("unmarshal output JSON: %v\nraw:\n%s", err, raw)
	}

	if len(rep.Dmon) != 1 || len(rep.DmonActive) != 1 || len(rep.DmonOverall) != 1 {
		t.Fatalf("expected 1 GPU entry in dmon/dmon_active/dmon_overall, got %d/%d/%d", len(rep.Dmon), len(rep.DmonActive), len(rep.DmonOverall))
	}
	act := rep.DmonActive[0]
	if act.SMAvgPct != 85 || act.MemAvgPct != 60 || act.PowerAvgW != 68 || act.SMClockAvgMHz != 1500 ||
		act.GTempAvgC != 64 || act.MClkAvgMHz != 5001 || act.ActiveSamples != 2 || act.ActiveDutyPct != 100 || act.Samples != 2 {
		t.Fatalf("unexpected dmon_active[0]: %+v", act)
	}
	if rep.Dmon[0].SMAvgPct != act.SMAvgPct || rep.Dmon[0].ActiveDutyPct != act.ActiveDutyPct {
		t.Fatalf("expected dmon to mirror dmon_active: dmon=%+v active=%+v", rep.Dmon[0], act)
	}
	ov := rep.DmonOverall[0]
	if ov.Samples != 4 || ov.ActiveSamples != 2 || ov.ActiveDutyPct != 50 || ov.SMAvgPct >= act.SMAvgPct {
		t.Fatalf("expected dmon_overall to include boot idle + active samples, got %+v", ov)
	}

	time.Sleep(100 * time.Millisecond)
	assertNoAlivePIDs(t, pidFile)
}

func TestProfileNsysIsolatedPrefillDecode(t *testing.T) {
	script := profileScriptPath(t)
	kgrunDir, manifest, stubDir, pidFile := setupMockEnv(t, false)
	stateDir := filepath.Join(filepath.Dir(pidFile), "state")
	outPath := filepath.Join(kgrunDir, "nsys_isolated.json")

	cmd := exec.Command("bash", script,
		"--manifest", manifest,
		"--contexts", "512",
		"--nsys", "on",
		"--out", outPath,
	)
	cmd.Env = append(os.Environ(),
		"KGRUN_DIR="+kgrunDir,
		"KGRUN_HEALTH_WAIT_SECS=10",
		"PATH="+stubDir+":"+os.Getenv("PATH"),
	)
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("profile.sh failed: %v\n%s", err, out)
	}

	logRaw, err := os.ReadFile(filepath.Join(stateDir, "nsys.log"))
	if err != nil {
		t.Fatalf("read nsys.log: %v", err)
	}
	gotOrder := strings.TrimSpace(string(logRaw))
	wantOrder := "launch\nstart:profile_prefill\nstop\nstart:profile_decode\nstop\nshutdown"
	if gotOrder != wantOrder {
		t.Fatalf("unexpected nsys subcommand order:\ngot:\n%s\nwant:\n%s", gotOrder, wantOrder)
	}

	raw, err := os.ReadFile(outPath)
	if err != nil {
		t.Fatalf("read output JSON: %v", err)
	}
	var rep profileReport
	if err := json.Unmarshal(raw, &rep); err != nil {
		t.Fatalf("unmarshal output JSON: %v\nraw:\n%s", err, raw)
	}
	if rep.Nsys.CaptureMode != "interactive_isolated" || !rep.Nsys.Enabled {
		t.Fatalf("unexpected nsys header: %+v", rep.Nsys)
	}
	if !rep.Nsys.Prefill.Enabled || !rep.Nsys.Decode.Enabled {
		t.Fatalf("expected both prefill and decode enabled: prefill=%+v decode=%+v", rep.Nsys.Prefill, rep.Nsys.Decode)
	}
	if rep.Nsys.Prefill.TopKernels[0].Name != "void prefill_gemm_kernel(int)" {
		t.Fatalf("unexpected prefill kernel: %+v", rep.Nsys.Prefill.TopKernels)
	}
	if rep.Nsys.Decode.TopKernels[0].Name != "void mmq_kernel<float>(int, int)" {
		t.Fatalf("unexpected decode kernel: %+v", rep.Nsys.Decode.TopKernels)
	}
	if rep.Nsys.Prefill.GPUKernelSumNS != 100000000 || rep.Nsys.Decode.GPUKernelSumNS != 80500000 {
		t.Fatalf("unexpected kernel sums: prefill=%d decode=%d", rep.Nsys.Prefill.GPUKernelSumNS, rep.Nsys.Decode.GPUKernelSumNS)
	}
	if rep.Nsys.Prefill.MemoryTransfers.HtoDNS != 12000000 || rep.Nsys.Decode.MemoryTransfers.HtoDNS != 4000000 {
		t.Fatalf("unexpected HtoD separation: prefill=%d decode=%d", rep.Nsys.Prefill.MemoryTransfers.HtoDNS, rep.Nsys.Decode.MemoryTransfers.HtoDNS)
	}
	if rep.Nsys.Prefill.PromptN != 512 || rep.Nsys.Prefill.CacheN != 0 {
		t.Fatalf("unexpected prefill timings tokens: prompt_n=%d cache_n=%d, want 512/0", rep.Nsys.Prefill.PromptN, rep.Nsys.Prefill.CacheN)
	}
	if rep.Nsys.Decode.PromptN != 1 || rep.Nsys.Decode.CacheN != 511 {
		t.Fatalf("unexpected decode timings tokens: prompt_n=%d cache_n=%d, want 1/511", rep.Nsys.Decode.PromptN, rep.Nsys.Decode.CacheN)
	}
	if rep.Nsys.Decode.KernelToWallRatio <= 0 {
		t.Fatalf("expected positive kernel_to_wall_ratio: %+v", rep.Nsys.Decode)
	}

	time.Sleep(100 * time.Millisecond)
	assertNoAlivePIDs(t, pidFile)
}

func TestProfileNsysFailureModes(t *testing.T) {
	script := profileScriptPath(t)

	t.Run("nsys_start_failed", func(t *testing.T) {
		kgrunDir, manifest, stubDir, pidFile := setupMockEnv(t, false)
		stateDir := filepath.Join(filepath.Dir(pidFile), "state")
		writeExec(t, filepath.Join(stubDir, "nsys"), fmt.Sprintf(`#!/usr/bin/env bash
sub="${1:-}"
shift || true
state_dir=%q
if [[ "$sub" == "launch" ]]; then
  sess=""
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --session-new=*) sess="${1#*=}"; shift ;;
      --session-new) sess="$2"; shift 2 ;;
      --*) shift ;;
      *) break ;;
    esac
  done
  "$@" &
  child=$!
  echo "$child" > "${state_dir}/nsys_child_${sess}.pid"
  trap 'kill -TERM "$child" 2>/dev/null || true; wait "$child" 2>/dev/null || true; exit 0' TERM INT
  wait "$child" 2>/dev/null || true
  exit 0
fi
if [[ "$sub" == "start" ]]; then
  echo "simulated nsys start failure" >&2
  exit 1
fi
if [[ "$sub" == "shutdown" ]]; then
  sess=""
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --session=*) sess="${1#*=}"; shift ;;
      --session) sess="$2"; shift 2 ;;
      *) shift ;;
    esac
  done
  cpid_file="${state_dir}/nsys_child_${sess}.pid"
  if [[ -f "$cpid_file" ]]; then
    kill -TERM "$(cat "$cpid_file")" 2>/dev/null || true
    rm -f "$cpid_file"
  fi
  exit 0
fi
exit 0
`, stateDir))

		outPath := filepath.Join(kgrunDir, "nsys_start_fail.json")
		cmd := exec.Command("bash", script, "--manifest", manifest, "--contexts", "512", "--nsys", "on", "--out", outPath)
		cmd.Env = append(os.Environ(), "KGRUN_DIR="+kgrunDir, "KGRUN_HEALTH_WAIT_SECS=10", "PATH="+stubDir+":"+os.Getenv("PATH"))
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("profile.sh should degrade cleanly on nsys start failure: %v\n%s", err, out)
		}
		raw, err := os.ReadFile(outPath)
		if err != nil {
			t.Fatalf("read output JSON: %v", err)
		}
		var rep profileReport
		if err := json.Unmarshal(raw, &rep); err != nil {
			t.Fatalf("unmarshal output JSON: %v\nraw:\n%s", err, raw)
		}
		if rep.Nsys.Enabled || rep.Nsys.Reason != "nsys_start_failed" {
			t.Fatalf("expected nsys_start_failed, got %+v", rep.Nsys)
		}
		if rep.Nsys.Prefill.Reason != "nsys_start_failed" || rep.Nsys.Decode.Reason != "nsys_start_failed" {
			t.Fatalf("expected both phases nsys_start_failed, got prefill=%+v decode=%+v", rep.Nsys.Prefill, rep.Nsys.Decode)
		}
		time.Sleep(100 * time.Millisecond)
		assertNoAlivePIDs(t, pidFile)
	})

	t.Run("nsys_request_failed", func(t *testing.T) {
		kgrunDir, manifest, stubDir, pidFile := setupMockEnv(t, false)
		stateDir := filepath.Join(filepath.Dir(pidFile), "state")
		readyFile := filepath.Join(stateDir, "server.ready")
		writeExec(t, filepath.Join(stubDir, "curl"), fmt.Sprintf(`#!/usr/bin/env bash
url=""
for a in "$@"; do
  case "$a" in
    http://*|https://*) url="$a" ;;
  esac
done
case "$url" in
  */health)
    if [[ ! -f %q ]]; then exit 22; fi
    printf '{"status":"ok"}\n'
    ;;
  */metrics)
    printf 'llamacpp:draft_tokens_total 0\nllamacpp:draft_tokens_accepted_total 0\n'
    ;;
  */v1/chat/completions)
    req_file=%q
    rc=0
    if [[ -f "$req_file" ]]; then rc="$(cat "$req_file")"; fi
    rc=$((rc + 1))
    echo "$rc" > "$req_file"
    if [[ "$rc" -ge 3 ]]; then
      echo "simulated chat failure" >&2
      exit 52
    fi
    printf '{"choices":[{"message":{"content":"ok"}}],"timings":{"prompt_per_second":512.5,"predicted_per_second":64.25,"prompt_n":512,"cache_n":0}}\n'
    ;;
  *) exit 1 ;;
esac
`, readyFile, filepath.Join(stateDir, "chat_fail_count")))

		outPath := filepath.Join(kgrunDir, "nsys_req_fail.json")
		cmd := exec.Command("bash", script, "--manifest", manifest, "--contexts", "512", "--nsys", "on", "--out", outPath)
		cmd.Env = append(os.Environ(), "KGRUN_DIR="+kgrunDir, "KGRUN_HEALTH_WAIT_SECS=10", "PATH="+stubDir+":"+os.Getenv("PATH"))
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("profile.sh should degrade cleanly on nsys curl failure: %v\n%s", err, out)
		}
		raw, err := os.ReadFile(outPath)
		if err != nil {
			t.Fatalf("read output JSON: %v", err)
		}
		var rep profileReport
		if err := json.Unmarshal(raw, &rep); err != nil {
			t.Fatalf("unmarshal output JSON: %v\nraw:\n%s", err, raw)
		}
		if rep.Nsys.Enabled || rep.Nsys.Reason != "nsys_request_failed" {
			t.Fatalf("expected nsys_request_failed, got %+v", rep.Nsys)
		}
		if rep.Nsys.Prefill.Reason != "nsys_request_failed" || rep.Nsys.Decode.Reason != "nsys_request_failed" {
			t.Fatalf("expected both phases nsys_request_failed, got prefill=%+v decode=%+v", rep.Nsys.Prefill, rep.Nsys.Decode)
		}
		time.Sleep(100 * time.Millisecond)
		assertNoAlivePIDs(t, pidFile)
	})
}

func TestProfileHardwareProfileAndDegradation(t *testing.T) {
	script := profileScriptPath(t)

	t.Run("with_nvidia_smi", func(t *testing.T) {
		kgrunDir, manifest, stubDir, pidFile := setupMockEnv(t, false)
		outPath := filepath.Join(kgrunDir, "hw_profile.json")

		cmd := exec.Command("bash", script,
			"--manifest", manifest,
			"--contexts", "512",
			"--nsys", "off",
			"--out", outPath,
		)
		cmd.Env = append(os.Environ(),
			"KGRUN_DIR="+kgrunDir,
			"KGRUN_HEALTH_WAIT_SECS=10",
			"PATH="+stubDir+":"+os.Getenv("PATH"),
		)
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("profile.sh failed: %v\n%s", err, out)
		}

		raw, err := os.ReadFile(outPath)
		if err != nil {
			t.Fatalf("read output JSON: %v", err)
		}
		var rep profileReport
		if err := json.Unmarshal(raw, &rep); err != nil {
			t.Fatalf("unmarshal output JSON: %v\nraw:\n%s", err, raw)
		}
		hw := rep.HardwareProfile
		if !hw.NvidiaSmiAvailable {
			t.Fatalf("expected nvidia_smi_available=true")
		}
		if len(hw.TopoLinks) != 1 || hw.TopoLinks[0].GPUA != 0 || hw.TopoLinks[0].GPUB != 1 || hw.TopoLinks[0].Link != "PHB" {
			t.Fatalf("unexpected topo_links: %+v", hw.TopoLinks)
		}
		if len(hw.GPUs) != 2 || len(hw.PreBench) != 2 || len(hw.PostBench) != 2 {
			t.Fatalf("expected 2 gpus/pre_bench/post_bench GPUs, got %d/%d/%d", len(hw.GPUs), len(hw.PreBench), len(hw.PostBench))
		}
		pre := hw.PreBench[0]
		if pre.Index != 0 || pre.PCIeGenCurrent != 3 || pre.PCIeWidthCurrent != 16 || pre.PowerLimitW != 70 || pre.ClocksMaxSMMHz != 1590 || pre.TempGPUC != 52 || pre.ThrottleSWPowerCap {
			t.Fatalf("unexpected pre_bench[0]: %+v", pre)
		}
		post := hw.PostBench[0]
		if !post.ThrottleSWPowerCap || post.TempGPUC != 68 {
			t.Fatalf("expected post_bench[0].throttle_sw_power_cap=true temp_gpu_c=68, got %+v", post)
		}
		if hw.Host.CPUCores <= 0 {
			t.Fatalf("expected host.cpu_cores > 0, got %+v", hw.Host)
		}

		time.Sleep(100 * time.Millisecond)
		assertNoAlivePIDs(t, pidFile)
	})

	t.Run("without_nvidia_smi", func(t *testing.T) {
		kgrunDir, manifest, stubDir, pidFile := setupMockEnv(t, false)
		noSmiDir := filepath.Join(t.TempDir(), "bin_no_smi")
		if err := os.MkdirAll(noSmiDir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink(filepath.Join(stubDir, "curl"), filepath.Join(noSmiDir, "curl")); err != nil {
			t.Fatal(err)
		}
		var pathParts []string
		pathParts = append(pathParts, noSmiDir)
		for _, dir := range filepath.SplitList(os.Getenv("PATH")) {
			if dir == "" {
				continue
			}
			if _, err := os.Stat(filepath.Join(dir, "nvidia-smi")); err == nil {
				continue
			}
			pathParts = append(pathParts, dir)
		}

		outPath := filepath.Join(kgrunDir, "hw_degraded.json")
		cmd := exec.Command("bash", script,
			"--manifest", manifest,
			"--contexts", "512",
			"--nsys", "off",
			"--out", outPath,
		)
		cmd.Env = append(os.Environ(),
			"KGRUN_DIR="+kgrunDir,
			"KGRUN_HEALTH_WAIT_SECS=10",
			"PATH="+strings.Join(pathParts, string(os.PathListSeparator)),
		)
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("profile.sh failed without nvidia-smi: %v\n%s", err, out)
		}

		raw, err := os.ReadFile(outPath)
		if err != nil {
			t.Fatalf("read output JSON: %v", err)
		}
		var rep profileReport
		if err := json.Unmarshal(raw, &rep); err != nil {
			t.Fatalf("unmarshal output JSON: %v\nraw:\n%s", err, raw)
		}
		hw := rep.HardwareProfile
		if hw.NvidiaSmiAvailable {
			t.Fatalf("expected nvidia_smi_available=false")
		}
		if len(hw.TopoLinks) != 0 || len(hw.GPUs) != 0 || len(hw.PreBench) != 0 || len(hw.PostBench) != 0 {
			t.Fatalf("expected empty topo_links/gpus/pre_bench/post_bench, got %+v", hw)
		}
		if hw.Host.CPUCores <= 0 {
			t.Fatalf("expected host.cpu_cores > 0 even without nvidia-smi, got %+v", hw.Host)
		}

		time.Sleep(100 * time.Millisecond)
		assertNoAlivePIDs(t, pidFile)
	})
}
