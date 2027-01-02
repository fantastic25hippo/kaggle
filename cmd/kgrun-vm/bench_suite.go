package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"strings"
	"sync"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/vmutil"
)

// bench-suite is the Go port of verify's localBenchPython: it runs the
// cold/warm prompt phases (bracketed by continuous nvidia-smi
// sampling), tool-call parity cases, and the multi-turn soak against
// the on-VM loopback chat server, emitting the same JSON result
// schema ({cold,warm:{ms,timings},prefill_smi,decode_smi,tools,
// soak_ok,soak_http_err,soak_timeout}) plus per-phase ttft_ms/tok_s.
// Requests stream (SSE); a plain JSON response is also accepted.
const defaultBenchBaseURL = "http://127.0.0.1:8080"

// benchSMIArgs matches localBenchPython's smi command exactly (PR-4a
// integration alignment): collect.ParseSMIWindow expects the 4-column
// clocks/power-cap output, so the utilization/memory query would
// silently yield nil prefill/decode windows.
var benchSMIArgs = []string{
	"nvidia-smi", "--query-gpu=clocks.current.sm,clocks.current.memory,power.draw,clocks_event_reasons.sw_power_cap",
	"--format=csv,noheader,nounits", "-lms", "250",
}

type benchToolCaseIn struct {
	Prompt string            `json:"prompt"`
	Tools  []json.RawMessage `json:"tools"`
}

type benchConfig struct {
	ColdPrompt      string            `json:"cold_prompt"`
	ToolCases       []benchToolCaseIn `json:"tool_cases"`
	SoakTurns       []string          `json:"soak_turns"`
	BaseURL         string            `json:"base_url,omitempty"`
	SampleVRAM      bool              `json:"sample_vram,omitempty"`
	CollectNsys     bool              `json:"collect_nsys,omitempty"`
	NsysTracePath   string            `json:"nsys_trace_path,omitempty"`
	NsysAPIPath     string            `json:"nsys_api_path,omitempty"`
	NsysMemPath     string            `json:"nsys_mem_path,omitempty"`
	NsysDecodeSteps int               `json:"nsys_decode_steps,omitempty"`
	DmonLogPath     string            `json:"dmon_log_path,omitempty"`
}

type benchPhase struct {
	MS      float64            `json:"ms"`
	TTFTMS  float64            `json:"ttft_ms"`
	TokS    float64            `json:"tok_s"`
	Timings map[string]float64 `json:"timings"`
}

type benchToolCall struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type benchToolResult struct {
	FinishReason string          `json:"finish_reason"`
	ToolCalls    []benchToolCall `json:"tool_calls"`
}

type benchResult struct {
	Cold              benchPhase          `json:"cold"`
	Warm              benchPhase          `json:"warm"`
	PrefillSMI        string              `json:"prefill_smi"`
	DecodeSMI         string              `json:"decode_smi"`
	Tools             []benchToolResult   `json:"tools"`
	SoakOK            int                 `json:"soak_ok"`
	SoakOOM           int                 `json:"soak_oom"`
	SoakHang          int                 `json:"soak_hang"`
	SoakHTTPErr       int                 `json:"soak_http_err"`
	SoakTimeout       int                 `json:"soak_timeout"`
	PeakVRAMPerGPUMiB []int               `json:"peak_vram_per_gpu_mib,omitempty"`
	Nsys              *vmutil.NsysSummary `json:"nsys,omitempty"`
	DmonLog           string              `json:"dmon_log,omitempty"`
}

// smiStarter starts continuous nvidia-smi sampling and returns a stop
// function yielding the captured output (mirrors Python stop_smi:
// terminate, then kill after a grace period). Injectable for tests.
type smiStarter func() (stop func() string, err error)

func defaultSMIStarter() (func() string, error) {
	cmd := exec.Command(benchSMIArgs[0], benchSMIArgs[1:]...)
	pr, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	var buf bytes.Buffer
	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		_, _ = io.Copy(&buf, pr)
	}()
	done := make(chan struct{})
	go func() { _ = cmd.Wait(); close(done) }()
	return func() string {
		_ = cmd.Process.Signal(os.Interrupt)
		select {
		case <-done:
		case <-time.After(2 * time.Second):
			_ = cmd.Process.Kill()
			<-done
		}
		wg.Wait()
		return buf.String()
	}, nil
}

// benchRunner executes the suite against baseURL.
type benchRunner struct {
	baseURL    string
	client     *http.Client
	startSMI   smiStarter
	gpuQueryFn func() map[int]gpuRow // injectable for VRAM peak sampling in tests
	timeout    time.Duration         // per-request; python urlopen used 120s
}

func newBenchRunner(baseURL string) *benchRunner {
	if baseURL == "" {
		baseURL = defaultBenchBaseURL
	}
	return &benchRunner{
		baseURL:  strings.TrimRight(baseURL, "/"),
		client:   &http.Client{},
		startSMI: defaultSMIStarter,
		timeout:  120 * time.Second,
	}
}

type streamToolCall struct {
	id   string
	name string
	args string
}

type streamResult struct {
	content       string
	toolCalls     []streamToolCall // assembled by delta index
	finishReason  string
	timings       map[string]float64
	ttft          time.Duration
	total         time.Duration
	usageTokens   int
	contentChunks int
}

type sseChunk struct {
	Choices []struct {
		Delta struct {
			Content   string `json:"content"`
			ToolCalls []struct {
				Index    int    `json:"index"`
				ID       string `json:"id"`
				Function struct {
					Name      string `json:"name"`
					Arguments string `json:"arguments"`
				} `json:"function"`
			} `json:"tool_calls"`
		} `json:"delta"`
		Message struct {
			Content   string `json:"content"`
			ToolCalls []struct {
				ID       string `json:"id"`
				Function struct {
					Name      string `json:"name"`
					Arguments string `json:"arguments"`
				} `json:"function"`
			} `json:"tool_calls"`
		} `json:"message"`
		FinishReason *string `json:"finish_reason"`
	} `json:"choices"`
	Timings map[string]float64 `json:"timings"`
	Usage   *struct {
		CompletionTokens int `json:"completion_tokens"`
	} `json:"usage"`
}

func (r *benchRunner) postStream(ctx context.Context, payload map[string]any) (*streamResult, error) {
	payload["stream"] = true
	body, err := json.Marshal(payload)
	if err != nil {
		return nil, err
	}
	reqCtx := ctx
	var cancel context.CancelFunc
	if r.timeout > 0 {
		reqCtx, cancel = context.WithTimeout(ctx, r.timeout)
		defer cancel()
	}
	req, err := http.NewRequestWithContext(reqCtx, http.MethodPost, r.baseURL+"/v1/chat/completions", bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "text/event-stream")
	start := time.Now()
	resp, err := r.client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close() //nolint:errcheck
	if resp.StatusCode != http.StatusOK {
		snippet, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
		return nil, fmt.Errorf("chat completions HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(snippet)))
	}
	res := &streamResult{timings: map[string]float64{}}
	byIndex := map[int]*streamToolCall{}
	var order []int
	noteFirst := func() {
		if res.ttft == 0 {
			res.ttft = time.Since(start)
		}
	}
	apply := func(ch *sseChunk) {
		if ch.Timings != nil {
			res.timings = ch.Timings
		}
		if ch.Usage != nil && ch.Usage.CompletionTokens > 0 {
			res.usageTokens = ch.Usage.CompletionTokens
		}
		for _, choice := range ch.Choices {
			if choice.Delta.Content != "" {
				noteFirst()
				res.content += choice.Delta.Content
				res.contentChunks++
			}
			for _, tc := range choice.Delta.ToolCalls {
				noteFirst()
				cur, ok := byIndex[tc.Index]
				if !ok {
					cur = &streamToolCall{id: tc.ID}
					byIndex[tc.Index] = cur
					order = append(order, tc.Index)
				}
				cur.name += tc.Function.Name
				cur.args += tc.Function.Arguments
			}
			// Non-streaming fallback shape.
			if choice.Message.Content != "" {
				noteFirst()
				res.content += choice.Message.Content
				res.contentChunks++
			}
			for _, tc := range choice.Message.ToolCalls {
				noteFirst()
				res.toolCalls = append(res.toolCalls, streamToolCall{id: tc.ID, name: tc.Function.Name, args: tc.Function.Arguments})
			}
			if choice.FinishReason != nil {
				res.finishReason = *choice.FinishReason
			}
		}
	}
	ct := resp.Header.Get("Content-Type")
	if strings.Contains(ct, "text/event-stream") {
		reader := bufio.NewReader(resp.Body)
		for {
			line, rerr := reader.ReadString('\n')
			line = strings.TrimSpace(line)
			if strings.HasPrefix(line, "data:") {
				data := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
				if data == "[DONE]" {
					break
				}
				if data != "" {
					var ch sseChunk
					if jerr := json.Unmarshal([]byte(data), &ch); jerr == nil {
						apply(&ch)
					}
				}
			}
			if rerr != nil {
				if rerr != io.EOF {
					return nil, rerr
				}
				break
			}
		}
	} else {
		raw, rerr := io.ReadAll(resp.Body)
		if rerr != nil {
			return nil, rerr
		}
		var ch sseChunk
		if jerr := json.Unmarshal(raw, &ch); jerr != nil {
			return nil, jerr
		}
		apply(&ch)
	}
	for _, idx := range order {
		res.toolCalls = append(res.toolCalls, *byIndex[idx])
	}
	if res.ttft == 0 {
		res.ttft = time.Since(start)
	}
	res.total = time.Since(start)
	return res, nil
}

func (s *streamResult) tokPerSec() float64 {
	if s.timings != nil {
		if v := s.timings["predicted_per_second"]; v > 0 {
			return v
		}
	}
	tokens := s.usageTokens
	if tokens == 0 {
		tokens = s.contentChunks
	}
	decode := s.total - s.ttft
	if tokens == 0 || decode <= 0 {
		return 0
	}
	return float64(tokens) / decode.Seconds()
}

func (s *streamResult) phase() benchPhase {
	return benchPhase{
		MS:      float64(s.total.Microseconds()) / 1000.0,
		TTFTMS:  float64(s.ttft.Microseconds()) / 1000.0,
		TokS:    s.tokPerSec(),
		Timings: s.timings,
	}
}

func chatPayload(messages []map[string]any, maxTokens int, extra map[string]any) map[string]any {
	p := map[string]any{
		"messages":    messages,
		"max_tokens":  maxTokens,
		"temperature": 0,
	}
	for k, v := range extra {
		p[k] = v
	}
	return p
}

func userMsg(content string) map[string]any {
	return map[string]any{"role": "user", "content": content}
}

func isTimeoutErr(err error) bool {
	if errors.Is(err, context.DeadlineExceeded) {
		return true
	}
	var nerr net.Error
	return errors.As(err, &nerr) && nerr.Timeout()
}

// runBenchSuiteWith executes the full suite (cold/warm/tools/soak) plus
// optional on-VM VRAM peak sampling, nsys CSV summarization, and dmon log
// capture. Cold/warm/tool errors are fatal; soak errors are counted per turn.
func (r *benchRunner) runBenchSuiteWith(ctx context.Context, cfg benchConfig) (*benchResult, error) {
	out := &benchResult{Tools: []benchToolResult{}}
	var vramMon *gpuMonitor
	if cfg.SampleVRAM {
		vramMon = newGPUMonitor(r.gpuQueryFn)
		vramMon.start()
		defer vramMon.stop()
	}
	runPhase := func(cachePrompt bool) (*streamResult, string, error) {
		stop, _ := r.startSMI()
		var smiOut string
		res, err := r.postStream(ctx, chatPayload(
			[]map[string]any{userMsg(cfg.ColdPrompt)}, 32,
			map[string]any{"cache_prompt": cachePrompt}))
		if stop != nil {
			smiOut = stop()
		}
		return res, smiOut, err
	}
	coldRes, prefillSMI, err := runPhase(false)
	if err != nil {
		return nil, fmt.Errorf("cold phase: %w", err)
	}
	out.Cold = coldRes.phase()
	out.PrefillSMI = prefillSMI

	warmRes, decodeSMI, err := runPhase(true)
	if err != nil {
		return nil, fmt.Errorf("warm phase: %w", err)
	}
	out.Warm = warmRes.phase()
	out.DecodeSMI = decodeSMI

	for _, tc := range cfg.ToolCases {
		tools := make([]any, 0, len(tc.Tools))
		for _, raw := range tc.Tools {
			tools = append(tools, raw)
		}
		res, err := r.postStream(ctx, chatPayload(
			[]map[string]any{userMsg(tc.Prompt)}, 512,
			map[string]any{"tools": tools}))
		if err != nil {
			return nil, fmt.Errorf("tool case: %w", err)
		}
		tr := benchToolResult{FinishReason: res.finishReason, ToolCalls: []benchToolCall{}}
		for _, call := range res.toolCalls {
			if call.name == "" {
				continue
			}
			tr.ToolCalls = append(tr.ToolCalls, benchToolCall{Name: call.name, Arguments: call.args})
		}
		out.Tools = append(out.Tools, tr)
	}

	var hist []map[string]any
	for _, turn := range cfg.SoakTurns {
		hist = append(hist, userMsg(turn))
		res, err := r.postStream(ctx, chatPayload(hist, 64, nil))
		if err != nil {
			hist = hist[:len(hist)-1]
			low := strings.ToLower(err.Error())
			switch {
			case strings.Contains(low, "out of memory") || strings.Contains(low, "cudamalloc") || strings.Contains(low, "oom_kill"):
				out.SoakOOM++
			case isTimeoutErr(err):
				out.SoakTimeout++
			default:
				out.SoakHTTPErr++
			}
			continue
		}
		hist = append(hist, map[string]any{"role": "assistant", "content": res.content})
		out.SoakOK++
	}
	collectBenchTelemetry(cfg, vramMon, out)
	return out, nil
}

const benchSuiteUsage = "usage: kgrun-vm bench-suite [--config path] [--base-url url]  (config JSON on stdin when --config omitted)\n"

func runBenchSuite(args []string, stdin io.Reader, stdout, stderr io.Writer) int {
	cfg, baseURL, code, ok := loadJSONConfigCLI[benchConfig]("bench-suite", benchSuiteUsage, args, stdin, stdout, stderr)
	if !ok {
		return code
	}
	if baseURL == "" {
		baseURL = cfg.BaseURL
	}
	res, err := newBenchRunner(baseURL).runBenchSuiteWith(context.Background(), cfg)
	if err != nil {
		fmt.Fprintf(stderr, "kgrun-vm bench-suite: %v\n", err)
		return 1
	}
	_ = json.NewEncoder(stdout).Encode(res)
	return 0
}
