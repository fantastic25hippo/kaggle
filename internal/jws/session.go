package jws

import (
	"bufio"
	"cmp"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/url"
	"strings"
	"sync"
	"syscall"
	"time"
)

const (
	wsPongWriteTO  = 5 * time.Second
	wsCloseWriteTO = 500 * time.Millisecond
)

var errWSClosedBeforeReply = errors.New("websocket closed before execute_reply")

type wsPending struct {
	msgID       string
	res         *ExecResult
	stdoutBuf   strings.Builder
	stderrBuf   strings.Builder
	st          wsExecState
	receivedAny bool
	done        chan error
}

type wsDialCall struct {
	done chan struct{}
	sess *wsSession
	err  error
}

type wsSession struct {
	kernelID string
	sid      string
	conn     net.Conn
	br       *bufio.Reader
	onEvict  func(*wsSession)

	writeMu          sync.Mutex
	startReadingOnce sync.Once
	firstWriteDone   chan struct{}

	mu      sync.Mutex
	pending map[string]*wsPending
	closed  bool
	closeCh chan struct{}
	err     error
}

// Close cleanly tears down all cached persistent kernel WebSocket sessions.
func (c *Client) Close() error {
	if c == nil {
		return nil
	}
	c.sessMu.Lock()
	sessions := c.sessions
	c.sessions = nil
	c.sessMu.Unlock()
	for _, s := range sessions {
		s.closeGraceful()
	}
	return nil
}

func (c *Client) evictSession(kernelID string, target *wsSession) *wsSession {
	c.sessMu.Lock()
	defer c.sessMu.Unlock()
	cur := c.sessions[kernelID]
	if cur == nil || (target != nil && cur != target) {
		return nil
	}
	delete(c.sessions, kernelID)
	return cur
}

func (c *Client) closeKernelSession(kernelID string) {
	if s := c.evictSession(kernelID, nil); s != nil {
		s.closeGraceful()
	}
}

func (c *Client) getOrDialSession(ctx context.Context, kernelID string) (*wsSession, bool, error) {
	for {
		c.sessMu.Lock()
		if s := c.sessions[kernelID]; s != nil && !s.isClosed() {
			c.sessMu.Unlock()
			return s, true, nil
		}
		if dc := c.dialing[kernelID]; dc != nil {
			c.sessMu.Unlock()
			select {
			case <-dc.done:
				if dc.err == nil && dc.sess != nil && !dc.sess.isClosed() {
					return dc.sess, true, nil
				}
				if errors.Is(dc.err, ErrSessionExpired) || ctx.Err() != nil {
					return nil, false, cmp.Or(dc.err, ctx.Err())
				}
				if dc.err != nil {
					return nil, false, dc.err
				}
				continue
			case <-ctx.Done():
				return nil, false, ctx.Err()
			}
		}
		dc := &wsDialCall{done: make(chan struct{})}
		if c.dialing == nil {
			c.dialing = make(map[string]*wsDialCall)
		}
		c.dialing[kernelID] = dc
		c.sessMu.Unlock()

		sess, err := c.dialSession(ctx, kernelID)

		c.sessMu.Lock()
		delete(c.dialing, kernelID)
		if err == nil {
			if c.sessions == nil {
				c.sessions = make(map[string]*wsSession)
			}
			c.sessions[kernelID] = sess
		}
		dc.sess, dc.err = sess, err
		close(dc.done)
		c.sessMu.Unlock()
		return sess, false, err
	}
}

func (c *Client) dialSession(ctx context.Context, kernelID string) (*wsSession, error) {
	sid := randHex(8)
	wsKey := base64.StdEncoding.EncodeToString(randBytes(16))
	subPath := "/api/kernels/" + url.PathEscape(kernelID) + "/channels?session_id=" + sid

	var (
		conn           net.Conn
		br             *bufio.Reader
		sessionExpired bool
	)
	err := c.Base.WithTarget(subPath, func(scheme, host, reqURI string) error {
		var derr error
		conn, br, derr = dialWSConn(ctx, scheme, host, reqURI, wsKey)
		if errors.Is(derr, ErrSessionExpired) {
			sessionExpired = true
		}
		return derr
	})
	if sessionExpired {
		return nil, ErrSessionExpired
	}
	if err != nil {
		return nil, err
	}
	s := &wsSession{
		kernelID:       kernelID,
		sid:            sid,
		conn:           conn,
		br:             br,
		firstWriteDone: make(chan struct{}),
		pending:        make(map[string]*wsPending),
		closeCh:        make(chan struct{}),
		onEvict: func(dead *wsSession) {
			c.evictSession(kernelID, dead)
		},
	}
	go s.readLoop()
	return s, nil
}

func (s *wsSession) isClosed() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.closed
}

func (s *wsSession) writeFrame(op byte, payload []byte, deadline time.Time) error {
	s.writeMu.Lock()
	defer s.writeMu.Unlock()
	if !deadline.IsZero() {
		_ = s.conn.SetWriteDeadline(deadline)
		defer func() { _ = s.conn.SetWriteDeadline(time.Time{}) }()
	}
	return writeMaskedFrame(s.conn, op, payload)
}

func (s *wsSession) registerAndSend(ctx context.Context, p *wsPending, payload []byte) error {
	s.mu.Lock()
	if s.closed {
		err := cmp.Or(s.err, io.EOF)
		s.mu.Unlock()
		return err
	}
	s.pending[p.msgID] = p
	s.mu.Unlock()

	var dl time.Time
	if d, ok := ctx.Deadline(); ok {
		dl = d
	}
	if err := s.writeFrame(0x1, payload, dl); err != nil {
		s.mu.Lock()
		delete(s.pending, p.msgID)
		s.mu.Unlock()
		return err
	}
	s.startReadingOnce.Do(func() { close(s.firstWriteDone) })
	return nil
}

func (s *wsSession) cancelPending(msgID string) {
	s.mu.Lock()
	delete(s.pending, msgID)
	s.mu.Unlock()
}

func (s *wsSession) readLoop() {
	select {
	case <-s.firstWriteDone:
	case <-s.closeCh:
		return
	}
	var frag []byte
	for {
		op, fin, data, err := readFrame(s.br)
		if err != nil {
			s.failAll(err, false)
			return
		}
		switch op {
		case 0x8:
			s.failAll(nil, true)
			return
		case 0x9:
			if err := s.writeFrame(0xA, data, time.Now().Add(wsPongWriteTO)); err != nil {
				s.failAll(fmt.Errorf("pong write failed: %w", err), false)
				return
			}
		case 0x0, 0x1, 0x2:
			frag = append(frag, data...)
			if len(frag) > maxWSFrameBytes {
				s.failAll(errors.New("websocket message too large"), false)
				return
			}
			if !fin {
				continue
			}
			s.dispatchMessage(frag)
			frag = frag[:0]
		}
	}
}

func (s *wsSession) dispatchMessage(raw []byte) {
	var env struct {
		ParentHeader struct {
			MsgID string `json:"msg_id"`
		} `json:"parent_header"`
	}
	if err := json.Unmarshal(raw, &env); err != nil || env.ParentHeader.MsgID == "" {
		return
	}
	s.mu.Lock()
	p := s.pending[env.ParentHeader.MsgID]
	if p != nil {
		p.receivedAny = true
		if handleWSMessage(raw, p.msgID, &p.stdoutBuf, &p.stderrBuf, p.res, &p.st) {
			delete(s.pending, env.ParentHeader.MsgID)
			p.done <- p.st.replyErr
		}
	}
	s.mu.Unlock()
}

func (s *wsSession) failAll(err error, wsClosed bool) {
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return
	}
	s.closed = true
	if wsClosed {
		s.err = errWSClosedBeforeReply
	} else {
		s.err = cmp.Or(err, io.EOF)
	}
	close(s.closeCh)
	pending := s.pending
	s.pending = nil
	for _, p := range pending {
		var deliver error
		if p.st.gotReply && (wsClosed || errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF)) {
			deliver = p.st.replyErr
		} else if wsClosed {
			deliver = errWSClosedBeforeReply
		} else {
			deliver = cmp.Or(err, io.EOF)
		}
		p.done <- deliver
	}
	s.mu.Unlock()
	_ = s.conn.Close()
	if s.onEvict != nil {
		s.onEvict(s)
	}
}

func isIdleDropError(err error) bool {
	if err == nil || errors.Is(err, ErrSessionExpired) {
		return false
	}
	return errors.Is(err, io.EOF) ||
		errors.Is(err, io.ErrUnexpectedEOF) ||
		errors.Is(err, errWSClosedBeforeReply) ||
		errors.Is(err, net.ErrClosed) ||
		errors.Is(err, syscall.ECONNRESET) ||
		errors.Is(err, syscall.EPIPE)
}

func (s *wsSession) closeGraceful() {
	if !s.isClosed() {
		_ = s.writeFrame(0x8, nil, time.Now().Add(wsCloseWriteTO))
	}
	s.failAll(net.ErrClosed, false)
}
