package main

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestClipIOTimesOutStalledCommand(t *testing.T) {
	prevTO := clipIOTimeout
	prevWD := clipIOWaitDelay
	clipIOTimeout = 100 * time.Millisecond
	clipIOWaitDelay = 100 * time.Millisecond
	t.Cleanup(func() {
		clipIOTimeout = prevTO
		clipIOWaitDelay = prevWD
	})

	binDir := t.TempDir()
	for _, name := range []string{"xclip", "wl-paste", "wl-copy"} {
		script := filepath.Join(binDir, name)
		if err := os.WriteFile(script, []byte("#!/bin/sh\nsleep 30\n"), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	t.Setenv("PATH", binDir+string(os.PathListSeparator)+os.Getenv("PATH"))
	t.Setenv("WAYLAND_DISPLAY", "")

	t.Run("read_xclip_stalled", func(t *testing.T) {
		start := time.Now()
		_, tool, ok, err := clipIO(context.Background(), "")
		elapsed := time.Since(start)
		if !ok || tool != "xclip" {
			t.Fatalf("ok=%v tool=%q want true/xclip", ok, tool)
		}
		if !errors.Is(err, context.DeadlineExceeded) {
			t.Fatalf("err=%v want context.DeadlineExceeded", err)
		}
		if elapsed > time.Second {
			t.Fatalf("stalled xclip read took %v", elapsed)
		}
	})

	t.Run("clear_xclip_stalled", func(t *testing.T) {
		start := time.Now()
		_, _, ok, err := clipIO(context.Background(), "xclip")
		elapsed := time.Since(start)
		if !ok {
			t.Fatalf("expected ok=true for xclip clear")
		}
		if !errors.Is(err, context.DeadlineExceeded) {
			t.Fatalf("err=%v want context.DeadlineExceeded", err)
		}
		if elapsed > time.Second {
			t.Fatalf("stalled xclip clear took %v", elapsed)
		}
	})

	t.Run("read_wl_paste_stalled", func(t *testing.T) {
		t.Setenv("WAYLAND_DISPLAY", "wayland-0")
		start := time.Now()
		_, tool, ok, err := clipIO(context.Background(), "")
		elapsed := time.Since(start)
		if !ok || tool != "wl-paste" {
			t.Fatalf("ok=%v tool=%q want true/wl-paste", ok, tool)
		}
		if !errors.Is(err, context.DeadlineExceeded) {
			t.Fatalf("err=%v want context.DeadlineExceeded", err)
		}
		if elapsed > time.Second {
			t.Fatalf("stalled wl-paste read took %v", elapsed)
		}
	})
}
