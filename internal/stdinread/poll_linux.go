//go:build linux

package stdinread

import (
	"context"
	"errors"
	"sync"
	"syscall"
	"time"
)

type fdPoller struct {
	epfd     int
	targetFD int
	wakeR    int
	wakeW    int

	mu         sync.Mutex
	closed     bool
	stopCancel func() bool
}

func newFDPoller(ctx context.Context, targetFD int) (*fdPoller, error) {
	epfd, err := syscall.EpollCreate1(syscall.EPOLL_CLOEXEC)
	if err != nil {
		return nil, err
	}
	var wake [2]int
	if err := syscall.Pipe2(wake[:], syscall.O_CLOEXEC|syscall.O_NONBLOCK); err != nil {
		_ = syscall.Close(epfd)
		return nil, err
	}
	evTarget := syscall.EpollEvent{Events: syscall.EPOLLIN, Fd: int32(targetFD)}
	if err := syscall.EpollCtl(epfd, syscall.EPOLL_CTL_ADD, targetFD, &evTarget); err != nil {
		_ = syscall.Close(wake[0])
		_ = syscall.Close(wake[1])
		_ = syscall.Close(epfd)
		return nil, err
	}
	evWake := syscall.EpollEvent{Events: syscall.EPOLLIN, Fd: int32(wake[0])}
	if err := syscall.EpollCtl(epfd, syscall.EPOLL_CTL_ADD, wake[0], &evWake); err != nil {
		_ = syscall.Close(wake[0])
		_ = syscall.Close(wake[1])
		_ = syscall.Close(epfd)
		return nil, err
	}

	p := &fdPoller{
		epfd:     epfd,
		targetFD: targetFD,
		wakeR:    wake[0],
		wakeW:    wake[1],
	}
	p.stopCancel = context.AfterFunc(ctx, func() {
		p.mu.Lock()
		defer p.mu.Unlock()
		if !p.closed {
			var b [1]byte
			_, _ = syscall.Write(p.wakeW, b[:])
		}
	})
	return p, nil
}

func (p *fdPoller) wait(ctx context.Context, dl time.Time, hasDL bool) error {
	var events [4]syscall.EpollEvent
	for {
		if err := ctx.Err(); err != nil {
			return err
		}
		timeoutMS := -1
		if hasDL {
			rem := time.Until(dl)
			if rem <= 0 {
				return context.DeadlineExceeded
			}
			ms := rem.Milliseconds()
			if ms <= 0 {
				ms = 1
			}
			if ms > int64(^uint32(0)>>1) {
				ms = int64(^uint32(0) >> 1)
			}
			timeoutMS = int(ms)
		}
		n, err := syscall.EpollWait(p.epfd, events[:], timeoutMS)
		if err != nil {
			if errors.Is(err, syscall.EINTR) {
				continue
			}
			return err
		}
		if n == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
			if hasDL && !time.Now().Before(dl) {
				return context.DeadlineExceeded
			}
			continue
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		for i := 0; i < n; i++ {
			if events[i].Fd == int32(p.targetFD) {
				return nil
			}
		}
	}
}

func (p *fdPoller) close() {
	if p.stopCancel != nil {
		p.stopCancel()
	}
	p.mu.Lock()
	if p.closed {
		p.mu.Unlock()
		return
	}
	p.closed = true
	wakeW := p.wakeW
	wakeR := p.wakeR
	epfd := p.epfd
	p.mu.Unlock()

	_ = syscall.Close(wakeW)
	_ = syscall.Close(wakeR)
	_ = syscall.Close(epfd)
}
