package stdinread

import (
	"context"
	"errors"
	"io"
	"os"
	"runtime"
	"time"
)

// IsTTY reports whether r is a terminal/character-device file (e.g. an
// interactive TTY or PTY). Non-file readers and stat errors return false.
func IsTTY(r io.Reader) bool {
	f, ok := r.(*os.File)
	if !ok {
		return false
	}
	fi, err := f.Stat()
	return err == nil && fi.Mode()&os.ModeCharDevice != 0
}

type readMode uint8

const (
	modeDirect readMode = iota
	modeFileDeadline
	modePoll
)

// Reader wraps an io.Reader with context cancellation and optional per-read
// idle deadlines without leaking background reader goroutines on pollable
// pipes, FIFOs, sockets, or PTYs.
type Reader struct {
	ctx         context.Context
	r           io.Reader
	idleTimeout time.Duration

	file       *os.File
	mode       readMode
	stopCancel func() bool
	poller     *fdPoller
}

// NewReader returns a Reader bounded by ctx and an optional idleTimeout (when
// > 0, each Read must make progress within idleTimeout, capped by ctx's
// deadline if earlier). Call Close when done to clear any read deadline and
// release polling resources; Close does not close the underlying io.Reader.
func NewReader(ctx context.Context, r io.Reader, idleTimeout time.Duration) *Reader {
	if ctx == nil {
		ctx = context.Background()
	}
	rd := &Reader{
		ctx:         ctx,
		r:           r,
		idleTimeout: idleTimeout,
		mode:        modeDirect,
	}
	f, ok := r.(*os.File)
	if !ok || f == nil {
		return rd
	}
	rd.file = f
	if err := f.SetReadDeadline(time.Time{}); err == nil {
		rd.mode = modeFileDeadline
		rd.stopCancel = context.AfterFunc(ctx, func() {
			_ = f.SetReadDeadline(time.Now())
		})
		return rd
	} else if errors.Is(err, os.ErrNoDeadline) {
		if fi, serr := f.Stat(); serr == nil && !fi.Mode().IsRegular() {
			if poller, perr := newFDPoller(ctx, int(f.Fd())); perr == nil {
				rd.mode = modePoll
				rd.poller = poller
			}
		}
	}
	return rd
}

func (r *Reader) readDeadline() (time.Time, bool) {
	dl, hasCtxDL := r.ctx.Deadline()
	if r.idleTimeout > 0 {
		idleDL := time.Now().Add(r.idleTimeout)
		if !hasCtxDL || idleDL.Before(dl) {
			return idleDL, true
		}
	}
	return dl, hasCtxDL
}

// Read implements io.Reader with context cancellation and deadline enforcement.
func (r *Reader) Read(p []byte) (int, error) {
	if err := r.ctx.Err(); err != nil {
		return 0, err
	}
	dl, hasDL := r.readDeadline()
	if hasDL && !time.Now().Before(dl) {
		return 0, context.DeadlineExceeded
	}

	switch r.mode {
	case modeFileDeadline:
		if hasDL {
			_ = r.file.SetReadDeadline(dl)
		} else {
			_ = r.file.SetReadDeadline(time.Time{})
		}
		if err := r.ctx.Err(); err != nil {
			return 0, err
		}
		n, err := r.file.Read(p)
		if err != nil {
			if cerr := r.ctx.Err(); cerr != nil {
				return n, cerr
			}
			if errors.Is(err, os.ErrDeadlineExceeded) {
				return n, context.DeadlineExceeded
			}
		}
		return n, err

	case modePoll:
		if err := r.poller.wait(r.ctx, dl, hasDL); err != nil {
			return 0, err
		}
		n, err := r.file.Read(p)
		runtime.KeepAlive(r.file)
		if err != nil {
			if cerr := r.ctx.Err(); cerr != nil {
				return n, cerr
			}
			if errors.Is(err, os.ErrDeadlineExceeded) {
				return n, context.DeadlineExceeded
			}
		}
		return n, err

	default:
		return r.r.Read(p)
	}
}

// Close releases internal polling handles and clears any read deadline set on
// an underlying *os.File. It does not close the wrapped io.Reader.
func (r *Reader) Close() error {
	if r.stopCancel != nil {
		r.stopCancel()
		r.stopCancel = nil
	}
	if r.mode == modeFileDeadline && r.file != nil {
		_ = r.file.SetReadDeadline(time.Time{})
	}
	if r.poller != nil {
		r.poller.close()
		r.poller = nil
	}
	return nil
}

// ReadAll reads up to maxBytes from r (if maxBytes > 0) bounded by ctx and an
// optional per-read idleTimeout.
func ReadAll(ctx context.Context, r io.Reader, maxBytes int64, idleTimeout time.Duration) ([]byte, error) {
	dr := NewReader(ctx, r, idleTimeout)
	defer dr.Close()
	var src io.Reader = dr
	if maxBytes > 0 {
		src = io.LimitReader(dr, maxBytes)
	}
	return io.ReadAll(src)
}
