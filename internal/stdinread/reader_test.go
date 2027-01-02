package stdinread

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"syscall"
	"testing"
	"time"
)

func TestReaderPipeTimeoutAndNoGoroutineLeak(t *testing.T) {
	pr, pw, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	defer pr.Close()
	defer pw.Close()

	runtime.GC()
	before := runtime.NumGoroutine()

	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Millisecond)
	defer cancel()
	dr := NewReader(ctx, pr, 0)
	defer dr.Close()

	start := time.Now()
	buf := make([]byte, 32)
	_, rerr := dr.Read(buf)
	elapsed := time.Since(start)

	if !errors.Is(rerr, context.DeadlineExceeded) {
		t.Fatalf("err=%v want context.DeadlineExceeded", rerr)
	}
	if elapsed < 30*time.Millisecond || elapsed > 500*time.Millisecond {
		t.Fatalf("elapsed=%v outside expected timeout window", elapsed)
	}

	_ = dr.Close()
	runtime.GC()
	after := runtime.NumGoroutine()
	if after > before+1 {
		t.Fatalf("goroutine leak detected: before=%d after=%d", before, after)
	}
}

func TestReaderBlockingPipeEpollTimeoutAndCancel(t *testing.T) {
	if runtime.GOOS != "linux" {
		t.Skip("epoll blocking pipe test requires Linux")
	}
	var fds [2]int
	if err := syscall.Pipe(fds[:]); err != nil {
		t.Fatal(err)
	}
	// os.NewFile on a blocking pipe fd mirrors an inherited blocking os.Stdin.
	pr := os.NewFile(uintptr(fds[0]), "blocking-pipe-r")
	pw := os.NewFile(uintptr(fds[1]), "blocking-pipe-w")
	defer pr.Close()
	defer pw.Close()

	t.Run("timeout", func(t *testing.T) {
		runtime.GC()
		before := runtime.NumGoroutine()

		ctx, cancel := context.WithTimeout(context.Background(), 60*time.Millisecond)
		defer cancel()
		dr := NewReader(ctx, pr, 0)
		defer dr.Close()
		if dr.mode != modePoll {
			t.Fatalf("mode=%v want modePoll for blocking pipe", dr.mode)
		}

		start := time.Now()
		buf := make([]byte, 32)
		_, rerr := dr.Read(buf)
		elapsed := time.Since(start)
		if !errors.Is(rerr, context.DeadlineExceeded) {
			t.Fatalf("err=%v want context.DeadlineExceeded", rerr)
		}
		if elapsed > 500*time.Millisecond {
			t.Fatalf("elapsed=%v too slow", elapsed)
		}
		_ = dr.Close()
		runtime.GC()
		after := runtime.NumGoroutine()
		if after > before+1 {
			t.Fatalf("goroutine leak detected: before=%d after=%d", before, after)
		}
	})

	t.Run("cancel", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		dr := NewReader(ctx, pr, 0)
		defer dr.Close()

		go func() {
			time.Sleep(40 * time.Millisecond)
			cancel()
		}()
		start := time.Now()
		buf := make([]byte, 32)
		_, rerr := dr.Read(buf)
		elapsed := time.Since(start)
		if !errors.Is(rerr, context.Canceled) {
			t.Fatalf("err=%v want context.Canceled", rerr)
		}
		if elapsed > 500*time.Millisecond {
			t.Fatalf("cancel took %v", elapsed)
		}
	})

	t.Run("reads_data_immediately", func(t *testing.T) {
		if _, err := pw.WriteString("hello-pipe\n"); err != nil {
			t.Fatal(err)
		}
		ctx, cancel := context.WithTimeout(context.Background(), time.Second)
		defer cancel()
		dr := NewReader(ctx, pr, 0)
		defer dr.Close()

		buf := make([]byte, 32)
		n, err := dr.Read(buf)
		if err != nil {
			t.Fatalf("Read: %v", err)
		}
		if got := string(buf[:n]); got != "hello-pipe\n" {
			t.Fatalf("got %q want %q", got, "hello-pipe\n")
		}
	})
}

func TestReaderFIFOTimeoutNoLeak(t *testing.T) {
	if runtime.GOOS != "linux" {
		t.Skip("FIFO test requires Linux")
	}
	fifoPath := filepath.Join(t.TempDir(), "test.fifo")
	if err := syscall.Mkfifo(fifoPath, 0o600); err != nil {
		t.Fatal(err)
	}
	// Open O_RDWR so open() does not block waiting for a writer.
	f, err := os.OpenFile(fifoPath, os.O_RDWR, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()

	runtime.GC()
	before := runtime.NumGoroutine()

	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Millisecond)
	defer cancel()
	dr := NewReader(ctx, f, 0)
	defer dr.Close()

	buf := make([]byte, 16)
	_, rerr := dr.Read(buf)
	if !errors.Is(rerr, context.DeadlineExceeded) {
		t.Fatalf("err=%v want context.DeadlineExceeded", rerr)
	}
	_ = dr.Close()
	runtime.GC()
	after := runtime.NumGoroutine()
	if after > before+1 {
		t.Fatalf("goroutine leak on FIFO: before=%d after=%d", before, after)
	}
}

func TestReaderNonFileAndRegularFile(t *testing.T) {
	data, err := ReadAll(context.Background(), strings.NewReader("abc"), 1024, 50*time.Millisecond)
	if err != nil || string(data) != "abc" {
		t.Fatalf("got %q err=%v", string(data), err)
	}

	p := filepath.Join(t.TempDir(), "in.txt")
	if err := os.WriteFile(p, []byte("from-file\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(p)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	data, err = ReadAll(context.Background(), f, 1024, 50*time.Millisecond)
	if err != nil || string(data) != "from-file\n" {
		t.Fatalf("got %q err=%v", string(data), err)
	}
}
