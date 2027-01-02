package main

import (
	"errors"
	"fmt"
	"io"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func TestParseSMILine(t *testing.T) {
	cases := []struct {
		line string
		idx  int
		row  gpuRow
		ok   bool
	}{
		{"0, 1024, 15360", 0, gpuRow{1024, 15360}, true},
		{"  1 , 2048.5 , 15360.0 ", 1, gpuRow{2048.5, 15360}, true},
		{"0, 0, 15360, extra", 0, gpuRow{0, 15360}, true},
		{"", 0, gpuRow{}, false},
		{"0, 1024", 0, gpuRow{}, false},
		{"bad, 1024, 15360", 0, gpuRow{}, false},
		{"0, N/A, 15360", 0, gpuRow{}, false},
		{"0, 1024, [Not Supported]", 0, gpuRow{}, false},
	}
	for _, tc := range cases {
		idx, row, ok := parseSMILine(tc.line)
		if ok != tc.ok || idx != tc.idx || row != tc.row {
			t.Errorf("parseSMILine(%q) = (%d, %+v, %v), want (%d, %+v, %v)", tc.line, idx, row, ok, tc.idx, tc.row, tc.ok)
		}
	}
}

func TestGPUMonitorStreamMultiGPUPeakAndSweeps(t *testing.T) {
	pr, pw := io.Pipe()
	var interrupted atomic.Int32
	mon := &gpuMonitor{
		available: true,
		peakMiB:   map[int]float64{},
		streamStart: func() (*gpuStream, error) {
			return &gpuStream{stdout: pr, interrupt: func() error { interrupted.Add(1); return pw.Close() }}, nil
		},
	}
	mon.start()
	for _, l := range []string{
		"0, 100, 15360\n", "1, 200, 15360\n", "malformed partial line\n",
		"0, 500, 15360\n", "1, 150, 15360\n", "0, 300\n",
		"0, 250, 15360\n", "1, 600, 15360\n",
	} {
		if _, err := io.WriteString(pw, l); err != nil {
			t.Fatal(err)
		}
	}
	for deadline := time.Now().Add(2 * time.Second); time.Now().Before(deadline); time.Sleep(5 * time.Millisecond) {
		if mon.snapshot().Samples == 3 && mon.snapshot().PeakMiB["1"] == 600 {
			break
		}
	}
	mon.stop()
	mon.stop() // idempotent no-op
	if interrupted.Load() != 1 {
		t.Fatalf("interrupt calls = %d, want 1", interrupted.Load())
	}
	snap := mon.snapshot()
	if !snap.Available || snap.Samples != 3 || snap.PeakMiB["0"] != 500 || snap.PeakMiB["1"] != 600 {
		t.Fatalf("stream snapshot wrong: %+v", snap)
	}
}

func TestGPUMonitorStreamUnexpectedEOFAndStartError(t *testing.T) {
	// Unexpected EOF after 2 sweeps preserves peaks and does not hang stop().
	mon := &gpuMonitor{
		available: true,
		peakMiB:   map[int]float64{},
		streamStart: func() (*gpuStream, error) {
			data := "0, 111, 15360\n1, 222, 15360\n0, 333, 15360\n1, 111, 15360\n"
			return &gpuStream{stdout: io.NopCloser(strings.NewReader(data))}, nil
		},
	}
	mon.start()
	select {
	case <-mon.doneCh:
	case <-time.After(2 * time.Second):
		t.Fatal("reader did not finish on unexpected EOF")
	}
	mon.stop()
	mon.stop()
	if snap := mon.snapshot(); snap.Samples != 2 || snap.PeakMiB["0"] != 333 || snap.PeakMiB["1"] != 222 {
		t.Fatalf("unexpected EOF snapshot wrong: %+v", snap)
	}
	// Start error and unavailable/unstarted stop must be safe no-ops.
	monErr := &gpuMonitor{
		available: true, peakMiB: map[int]float64{},
		streamStart: func() (*gpuStream, error) { return nil, errors.New("boom") },
	}
	monErr.start()
	monErr.stop()
	monErr.stop()
	if monErr.snapshot().Samples != 0 {
		t.Fatalf("failed start samples = %d, want 0", monErr.snapshot().Samples)
	}
	unavail := &gpuMonitor{available: false, peakMiB: map[int]float64{}}
	unavail.start()
	unavail.stop()
}

func TestGPUMonitorStreamInterruptThenKillAndSingleProcess(t *testing.T) {
	// Interrupt timeout falls back to kill.
	pr, pw := io.Pipe()
	var interrupted, killed atomic.Int32
	monKill := &gpuMonitor{
		available: true, peakMiB: map[int]float64{}, stopTimeout: 40 * time.Millisecond,
		streamStart: func() (*gpuStream, error) {
			return &gpuStream{
				stdout:    pr,
				interrupt: func() error { interrupted.Add(1); return nil },
				kill:      func() error { killed.Add(1); return pw.Close() },
			}, nil
		},
	}
	monKill.start()
	monKill.stop()
	if interrupted.Load() != 1 || killed.Load() != 1 {
		t.Fatalf("expected interrupt=1 kill=1, got interrupt=%d kill=%d", interrupted.Load(), killed.Load())
	}

	// Regression: multi-tick run invokes streamStart once instead of per 50ms tick.
	var starts atomic.Int32
	stopEmit := make(chan struct{})
	pr2, pw2 := io.Pipe()
	mon := &gpuMonitor{
		available: true, peakMiB: map[int]float64{},
		streamStart: func() (*gpuStream, error) {
			starts.Add(1)
			go func() {
				defer func() { _ = pw2.Close() }()
				tick := time.NewTicker(25 * time.Millisecond)
				defer tick.Stop()
				for i := 1; ; i++ {
					select {
					case <-stopEmit:
						return
					case <-tick.C:
						_, _ = fmt.Fprintf(pw2, "0, %d, 15360\n1, %d, 15360\n", i*10, i*20)
					}
				}
			}()
			return &gpuStream{stdout: pr2, interrupt: func() error { close(stopEmit); return nil }}, nil
		},
	}
	mon.start()
	time.Sleep(220 * time.Millisecond)
	mon.stop()
	if starts.Load() != 1 {
		t.Fatalf("streamStart invocations = %d, want 1", starts.Load())
	}
	if snap := mon.snapshot(); snap.Samples < 3 {
		t.Fatalf("expected >= 3 streamed sweeps, got %+v", snap)
	}
}
