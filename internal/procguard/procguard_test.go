package procguard

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"syscall"
	"testing"
	"time"
)

func writeFakeProc(t *testing.T, root string, pid int, comm string, state byte, pgrp int, starttime, cmdline string) {
	t.Helper()
	dir := filepath.Join(root, strconv.Itoa(pid))
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	// Fields after "(comm) ":
	// 0:state 1:ppid 2:pgrp 3:session 4:tty_nr 5:tpgid 6:flags 7:minflt 8:cminflt
	// 9:majflt 10:cmajflt 11:utime 12:stime 13:cutime 14:cstime 15:priority
	// 16:nice 17:num_threads 18:itrealvalue 19:starttime
	stat := fmt.Sprintf("%d (%s) %c 1 %d %d 0 -1 4194304 0 0 0 0 0 0 0 0 20 0 1 0 %s 1000 100\n",
		pid, comm, state, pgrp, pgrp, starttime)
	if err := os.WriteFile(filepath.Join(dir, "stat"), []byte(stat), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "cmdline"), []byte(cmdline), 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestReadStatCommWithSpacesAndParens(t *testing.T) {
	root := t.TempDir()
	writeFakeProc(t, root, 4242, "a (b) c", 'S', 4242, "987654321", "llama-server\x00--port\x008080")
	st, err := ReadStat(root, 4242)
	if err != nil {
		t.Fatalf("ReadStat: %v", err)
	}
	if st.State != 'S' || st.PGRP != 4242 || st.Starttime != "987654321" {
		t.Fatalf("unexpected Stat: %+v", st)
	}
	cmd, err := ReadCmdline(root, 4242)
	if err != nil {
		t.Fatalf("ReadCmdline: %v", err)
	}
	if cmd != "llama-server --port 8080" {
		t.Fatalf("unexpected cmdline: %q", cmd)
	}
}

func TestVerifyCases(t *testing.T) {
	root := t.TempDir()
	pidFile := filepath.Join(t.TempDir(), "job.pid")
	if err := os.WriteFile(pidFile, []byte("1001\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	writeFakeProc(t, root, 1001, "llama-server", 'S', 1001, "55555", "/tmp/kgrun/cache/engine/llama-server\x00--port\x008080")
	writeFakeProc(t, root, 1002, "llama-server", 'Z', 1002, "55556", "/tmp/kgrun/cache/engine/llama-server")
	writeFakeProc(t, root, 1003, "python3", 'R', 9999, "77777", "python3\x00worker.py")

	cases := []struct {
		name string
		spec Spec
		want CheckStatus
	}{
		{
			name: "live_match_group_and_cmdline",
			spec: Spec{PID: 1001, PGID: 1001, Starttime: "55555", CmdlineMatch: "llama-server", RequireCmdline: true, ProcessGroup: true},
			want: StatusMatch,
		},
		{
			name: "live_match_with_pidfile",
			spec: Spec{PID: 1001, PGID: 1001, Starttime: "55555", ProcessGroup: true, PIDFile: pidFile},
			want: StatusMatch,
		},
		{
			name: "absent_pid_is_gone",
			spec: Spec{PID: 99999, PGID: 99999, Starttime: "55555", CmdlineMatch: "llama-server", RequireCmdline: true, ProcessGroup: true},
			want: StatusGone,
		},
		{
			name: "zero_pid_is_gone",
			spec: Spec{PID: 0, Starttime: "55555"},
			want: StatusGone,
		},
		{
			name: "zombie_process_is_gone",
			spec: Spec{PID: 1002, PGID: 1002, Starttime: "55556", CmdlineMatch: "llama-server", RequireCmdline: true, ProcessGroup: true},
			want: StatusGone,
		},
		{
			name: "pid_reuse_mismatched_starttime",
			spec: Spec{PID: 1001, PGID: 1001, Starttime: "99999", CmdlineMatch: "llama-server", RequireCmdline: true, ProcessGroup: true},
			want: StatusMismatch,
		},
		{
			name: "empty_starttime_fails_closed",
			spec: Spec{PID: 1001, PGID: 1001, Starttime: "", CmdlineMatch: "llama-server", RequireCmdline: true, ProcessGroup: true},
			want: StatusMismatch,
		},
		{
			name: "wrong_pgrp_fails_closed",
			spec: Spec{PID: 1001, PGID: 2002, Starttime: "55555", CmdlineMatch: "llama-server", RequireCmdline: true, ProcessGroup: true},
			want: StatusMismatch,
		},
		{
			name: "zero_pgid_with_process_group_fails_closed",
			spec: Spec{PID: 1001, PGID: 0, Starttime: "55555", CmdlineMatch: "llama-server", RequireCmdline: true, ProcessGroup: true},
			want: StatusMismatch,
		},
		{
			name: "mismatched_cmdline_fails_closed",
			spec: Spec{PID: 1003, PGID: 9999, Starttime: "77777", CmdlineMatch: "llama-server", RequireCmdline: true, ProcessGroup: true},
			want: StatusMismatch,
		},
		{
			name: "empty_cmdline_match_when_required_fails_closed",
			spec: Spec{PID: 1001, PGID: 1001, Starttime: "55555", CmdlineMatch: "", RequireCmdline: true, ProcessGroup: true},
			want: StatusMismatch,
		},
		{
			name: "pidfile_mismatch_fails_closed",
			spec: Spec{PID: 1003, PGID: 9999, Starttime: "77777", ProcessGroup: true, PIDFile: pidFile},
			want: StatusMismatch,
		},
		{
			name: "missing_pidfile_fails_closed",
			spec: Spec{PID: 1001, PGID: 1001, Starttime: "55555", ProcessGroup: true, PIDFile: filepath.Join(root, "missing.pid")},
			want: StatusMismatch,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := Verify(root, tc.spec); got != tc.want {
				t.Fatalf("Verify(%+v) = %v, want %v", tc.spec, got, tc.want)
			}
		})
	}
}

func TestTerminateFakeProcRefusesMismatchAndEscalates(t *testing.T) {
	root := t.TempDir()
	writeFakeProc(t, root, 2001, "llama-server", 'S', 2001, "11111", "llama-server --port 8080")

	var sigs []struct {
		pid int
		sig syscall.Signal
	}
	fakeKill := func(pid int, sig syscall.Signal) error {
		sigs = append(sigs, struct {
			pid int
			sig syscall.Signal
		}{pid, sig})
		return nil
	}

	// Mismatch must send zero signals.
	res := Terminate(root, Spec{
		PID: 2001, PGID: 2001, Starttime: "22222", CmdlineMatch: "llama-server", RequireCmdline: true, ProcessGroup: true,
	}, 50*time.Millisecond, fakeKill)
	if res != ResultMismatch || len(sigs) != 0 {
		t.Fatalf("expected ResultMismatch with 0 signals, got res=%s sigs=%v", res, sigs)
	}

	// Matching process that stays alive escalates SIGTERM -> SIGKILL on -PGID.
	res = Terminate(root, Spec{
		PID: 2001, PGID: 2001, Starttime: "11111", CmdlineMatch: "llama-server", RequireCmdline: true, ProcessGroup: true,
	}, 60*time.Millisecond, fakeKill)
	if res != ResultKilled {
		t.Fatalf("expected ResultKilled, got %s", res)
	}
	if len(sigs) != 2 || sigs[0].pid != -2001 || sigs[0].sig != syscall.SIGTERM || sigs[1].pid != -2001 || sigs[1].sig != syscall.SIGKILL {
		t.Fatalf("unexpected signals: %+v", sigs)
	}
}

func TestTerminateRealProcessGroup(t *testing.T) {
	cmd := exec.Command("bash", "-c", "trap '' TERM; sleep 30")
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	pid := cmd.Process.Pid
	t.Cleanup(func() {
		_ = syscall.Kill(-pid, syscall.SIGKILL)
		_ = cmd.Wait()
	})
	st, err := ReadStat(DefaultProcRoot, pid)
	if err != nil {
		t.Fatalf("ReadStat real pid %d: %v", pid, err)
	}
	res := Terminate(DefaultProcRoot, Spec{
		PID: pid, PGID: pid, Starttime: st.Starttime, CmdlineMatch: "sleep 30", RequireCmdline: true, ProcessGroup: true,
	}, 150*time.Millisecond, nil)
	if res != ResultKilled && res != ResultTermed {
		t.Fatalf("expected ResultKilled or ResultTermed, got %s", res)
	}
	_ = cmd.Wait()
	if Verify(DefaultProcRoot, Spec{PID: pid, PGID: pid, Starttime: st.Starttime, ProcessGroup: true}) != StatusGone {
		t.Fatalf("expected process %d to be gone after Terminate", pid)
	}
}
