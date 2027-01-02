package main

import (
	"context"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"syscall"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/httpbody"
)

// backendProc is the minimal process surface BackendDaemon needs;
// *os.Process satisfies it via osBackendProc, tests inject fakes.
type backendProc interface {
	Pid() int
	Terminate() error
	Kill() error
	Wait() (int, error)
}

type osBackendProc struct{ cmd *exec.Cmd }

func (p *osBackendProc) Pid() int {
	if p.cmd == nil || p.cmd.Process == nil {
		return 0
	}
	return p.cmd.Process.Pid
}
func (p *osBackendProc) usePgid() bool {
	return p.cmd != nil && p.cmd.SysProcAttr != nil && p.cmd.SysProcAttr.Setpgid
}
func (p *osBackendProc) Terminate() error {
	if p.cmd == nil || p.cmd.Process == nil {
		return nil
	}
	if p.usePgid() {
		if err := syscall.Kill(-p.cmd.Process.Pid, syscall.SIGTERM); err == nil || err == syscall.ESRCH {
			return nil
		}
	}
	return p.cmd.Process.Signal(syscall.SIGTERM)
}
func (p *osBackendProc) Kill() error {
	if p.cmd == nil || p.cmd.Process == nil {
		return nil
	}
	if p.usePgid() {
		if err := syscall.Kill(-p.cmd.Process.Pid, syscall.SIGKILL); err == nil || err == syscall.ESRCH {
			return nil
		}
	}
	return p.cmd.Process.Kill()
}
func (p *osBackendProc) Wait() (int, error) {
	if p.cmd == nil {
		return 0, nil
	}
	err := p.cmd.Wait()
	if err == nil {
		return 0, nil
	}
	if ee, ok := err.(*exec.ExitError); ok {
		return ee.ExitCode(), nil
	}
	return -1, err
}

// backendStarter launches a backend process with stdout+stderr to
// logPath. Injectable for unit tests.
type backendStarter func(name, binary string, argv, env []string, logPath string) (backendProc, error)

func defaultBackendStarter(_, binary string, argv, env []string, logPath string) (backendProc, error) {
	f, err := os.Create(logPath) //nolint:gosec // log path under operator-configured observation dir
	if err != nil {
		return nil, err
	}
	cmd := exec.Command(binary, argv...) //nolint:gosec // launches configured inference backend binary
	cmd.Stdout = f
	cmd.Stderr = f
	cmd.Stdin = nil
	cmd.Env = env
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	if err := cmd.Start(); err != nil {
		_ = f.Close()
		return nil, err
	}
	_ = f.Close()
	return &osBackendProc{cmd: cmd}, nil
}

func pickFreePort(host string) (int, error) {
	ln, err := net.Listen("tcp", net.JoinHostPort(host, "0"))
	if err != nil {
		return 0, err
	}
	defer ln.Close() //nolint:errcheck // best-effort close of ephemeral port probe listener
	return ln.Addr().(*net.TCPAddr).Port, nil
}

// backendDaemon ports verify_e2e.py's BackendDaemon lifecycle.
type backendDaemon struct {
	name       string
	binary     string
	launchArgs []string
	env        []string // extra env KEY=VAL entries
	host       string
	port       int
	obsDir     string
	backendArg []string

	envFull        bool // env already includes os.Environ (fragment mode may unset vars)
	startBackend   backendStarter
	startupTimeout time.Duration
	requestTimeout time.Duration
	httpClient     *http.Client

	proc    backendProc
	logPath string
	done    bool
	waitCh  chan int
}

func (d *backendDaemon) baseURL() string {
	return fmt.Sprintf("http://%s:%d", d.host, d.port)
}

func (d *backendDaemon) httpHealth(timeout time.Duration) bool {
	if d.httpClient == nil {
		d.httpClient = &http.Client{}
	}
	ctx := context.Background()
	if timeout > 0 {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, timeout)
		defer cancel()
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, d.baseURL()+"/health", nil)
	if err != nil {
		return false
	}
	resp, err := d.httpClient.Do(req) //nolint:bodyclose // closed by httpbody.DrainAndClose
	if err != nil {
		return false
	}
	defer httpbody.DrainAndClose(resp.Body)
	return resp.StatusCode >= 200 && resp.StatusCode < 300
}

func (d *backendDaemon) start() error {
	if d.port == 0 {
		port, err := pickFreePort(d.host)
		if err != nil {
			return err
		}
		d.port = port
	}
	if err := os.MkdirAll(d.obsDir, 0o750); err != nil {
		return err
	}
	argv := append([]string{}, d.launchArgs...)
	argv = append(argv, "--host", d.host, "--port", fmt.Sprint(d.port))
	argv = append(argv, d.backendArg...)
	// Never pass CLI prompt/generation flags to the HTTP daemon.
	for _, forbidden := range []string{"-p", "--prompt", "-n", "--n-predict"} {
		for _, a := range argv {
			if a == forbidden {
				return fmt.Errorf("refusing to pass CLI %s to llama-server HTTP daemon", forbidden)
			}
		}
	}
	d.logPath = filepath.Join(d.obsDir, "server.log")
	starter := d.startBackend
	if starter == nil {
		starter = defaultBackendStarter
	}
	env := append(os.Environ(), d.env...)
	if d.envFull {
		env = d.env
	}
	proc, err := starter(d.name, d.binary, argv, env, d.logPath)
	if err != nil {
		return fmt.Errorf("backend %s start: %w", d.name, err)
	}
	d.proc = proc
	d.waitCh = make(chan int, 1)
	go func() {
		code, _ := proc.Wait()
		d.waitCh <- code
	}()
	timeout := d.startupTimeout
	if timeout <= 0 {
		timeout = 900 * time.Second
	}
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		if d.httpHealth(1 * time.Second) {
			return nil
		}
		if rc, exited := d.exited(); exited {
			return fmt.Errorf("backend %s exited rc=%d during startup: %s", d.name, rc, d.logTail(600))
		}
		time.Sleep(100 * time.Millisecond)
	}
	d.terminateNow()
	return fmt.Errorf("backend %s /health timed out after startup_timeout", d.name)
}

// exited reports the process exit code if it has finished.
func (d *backendDaemon) exited() (int, bool) {
	if d.waitCh == nil {
		return -1, false
	}
	select {
	case rc := <-d.waitCh:
		d.waitCh <- rc // keep the code available for later readers
		return rc, true
	default:
		return -1, false
	}
}

func (d *backendDaemon) logTail(n int) string {
	data, err := os.ReadFile(d.logPath)
	if err != nil {
		return ""
	}
	s := string(data)
	if len(s) > n {
		s = s[len(s)-n:]
	}
	return s
}

func (d *backendDaemon) terminateNow() {
	if d.done {
		return
	}
	d.done = true
	if d.proc != nil {
		_ = d.proc.Kill()
		if d.waitCh != nil {
			select {
			case <-d.waitCh:
			case <-time.After(5 * time.Second):
			}
		}
	}
}

func (d *backendDaemon) shutdown() string {
	if d.done {
		return d.logTail(600)
	}
	d.done = true
	if d.proc != nil {
		_ = d.proc.Terminate() // SIGTERM flushes T4X2_OBS_MOE on teardown
		select {
		case <-d.waitCh:
		case <-time.After(30 * time.Second):
			_ = d.proc.Kill()
			select {
			case <-d.waitCh:
			case <-time.After(5 * time.Second):
			}
		}
	}
	return d.logTail(600)
}

func (d *backendDaemon) complete(ctx context.Context, prompt string, nPredict int) (*completionResult, error) {
	timeout := d.requestTimeout
	if timeout <= 0 {
		timeout = 900 * time.Second
	}
	return httpCompletion(ctx, d.baseURL(), prompt, nPredict, 42, timeout, d.httpClient)
}
