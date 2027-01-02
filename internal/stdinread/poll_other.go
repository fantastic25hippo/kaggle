//go:build !linux

package stdinread

import (
	"context"
	"os"
	"time"
)

type fdPoller struct{}

func newFDPoller(context.Context, int) (*fdPoller, error) {
	return nil, os.ErrNoDeadline
}

func (*fdPoller) wait(context.Context, time.Time, bool) error {
	return os.ErrNoDeadline
}

func (*fdPoller) close() {}
