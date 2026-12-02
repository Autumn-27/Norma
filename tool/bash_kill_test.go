//go:build !windows

package tool

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"
)

// These tests pin the synchronous Bash path (runBashSync, used when no task
// manager is configured) to the process-group semantics the task manager
// already had: a timed-out command takes its whole process tree with it, and
// nothing that outlives the shell can keep Run blocked on the output pipes.
//
// Survival is checked by pid rather than by scanning for "sleep" by name: the
// children record their own pids, so an unrelated sleep on the host cannot
// fail the test and a survivor cannot hide behind a different argv.

// processAlive reports whether pid names a live, non-zombie process. On the
// timeout path the children die with the shell, but reaping them is init's
// job, and a zombie must not read as a survivor — which is exactly what would
// happen with the test binary as PID 1 in a container.
func processAlive(pid int) bool {
	if runtime.GOOS == "linux" {
		b, err := os.ReadFile("/proc/" + strconv.Itoa(pid) + "/stat")
		if err != nil {
			return false
		}
		// The state letter follows "(comm)", which may itself contain spaces
		// and parentheses, so anchor on the last ')'.
		i := bytes.LastIndexByte(b, ')')
		return i >= 0 && i+2 < len(b) && b[i+2] != 'Z'
	}
	return syscall.Kill(pid, 0) != syscall.ESRCH
}

// pidsInFile reads the pids a command recorded in path, empty if it has not
// (yet) or the file is unreadable.
func pidsInFile(path string) []int {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil
	}
	var pids []int
	for _, f := range strings.Fields(string(b)) {
		if pid, err := strconv.Atoi(f); err == nil {
			pids = append(pids, pid)
		}
	}
	return pids
}

// readPids is pidsInFile for a command that has run to completion: a missing
// or empty file is a broken test, not an empty answer.
func readPids(t *testing.T, path string) []int {
	t.Helper()
	pids := pidsInFile(path)
	if len(pids) == 0 {
		t.Fatalf("the command did not record its children in %s", path)
	}
	return pids
}

// assertGone waits up to grace for every pid to leave the process table.
func assertGone(t *testing.T, pids []int, grace time.Duration) {
	t.Helper()
	deadline := time.Now().Add(grace)
	for {
		var alive []int
		for _, pid := range pids {
			if processAlive(pid) {
				alive = append(alive, pid)
			}
		}
		if len(alive) == 0 {
			return
		}
		if time.Now().After(deadline) {
			t.Fatalf("processes survived the Bash timeout: %v", alive)
		}
		time.Sleep(20 * time.Millisecond)
	}
}

// killPids is the safety net for children a failing test would otherwise
// leave behind: each pid, and the process group it may lead.
func killPids(pids []int) {
	for _, pid := range pids {
		_ = syscall.Kill(-pid, syscall.SIGKILL)
		_ = syscall.Kill(pid, syscall.SIGKILL)
	}
}

// callBashSync runs the Bash tool with no task manager — the synchronous
// path — and fails the test if it does not return within limit. Before the
// fix Run blocked for as long as the longest survivor held the pipe, so a
// hang is the bug itself and must fail fast rather than stall the suite.
func callBashSync(t *testing.T, input map[string]any, limit time.Duration) Result {
	t.Helper()
	raw, _ := json.Marshal(input)
	type outcome struct {
		res Result
		err error
	}
	ch := make(chan outcome, 1)
	go func() {
		res, err := NewBash().Call(context.Background(), raw, &ToolContext{})
		ch <- outcome{res, err}
	}()
	select {
	case o := <-ch:
		if o.err != nil {
			t.Fatalf("Bash: %v", o.err)
		}
		return o.res
	case <-time.After(limit):
		t.Fatalf("Bash did not return within %s: Run is blocked on a pipe held by a process that outlived the shell", limit)
		return Result{}
	}
}

// TestBashSyncTimeoutKillsProcessGroup reproduces the shape of a production
// incident: a command forks background children that outlive it, the Bash
// timeout fires, and exec's default Cancel killed only the shell. The children
// — and everything they forked in turn — stayed behind in the container,
// holding the stdout/stderr pipe and keeping Run blocked. After the fix the
// whole group dies with the shell, Run returns at the timeout, and the error
// text hosts may match on is unchanged.
func TestBashSyncTimeoutKillsProcessGroup(t *testing.T) {
	pidFile := filepath.Join(t.TempDir(), "pids")
	command := fmt.Sprintf(`sleep 30 & p1=$!; sleep 30 & p2=$!; echo $p1 $p2 > %s; wait`, pidFile)

	// Registered before the call so a regression that orphans the children
	// (and blocks the call) still gets them cleaned up.
	t.Cleanup(func() { killPids(pidsInFile(pidFile)) })
	res := callBashSync(t, map[string]any{"command": command, "timeout_ms": 300}, 10*time.Second)
	out := res.Flatten()
	if !res.IsError || !strings.Contains(out, "[command timed out after 300ms]") {
		t.Fatalf("expected the unchanged timeout error, got %q (isError=%v)", out, res.IsError)
	}

	assertGone(t, readPids(t, pidFile), 3*time.Second)
}

// TestBashSyncWaitDelayUnblocksPipe covers the other face of the same bug: the
// shell exits on its own — no timeout involved — but a descendant that left
// the process group keeps the stdout/stderr pipe open, so Run blocked on the
// copy goroutines forever. WaitDelay closes the pipe, and because the shell
// itself exited cleanly the command's success is what gets reported.
func TestBashSyncWaitDelayUnblocksPipe(t *testing.T) {
	old := bashWaitDelay
	bashWaitDelay = 200 * time.Millisecond
	t.Cleanup(func() { bashWaitDelay = old })

	pidFile := filepath.Join(t.TempDir(), "pid")
	// `set -m` puts the background job in a process group of its own, out of
	// the group kill's reach — the one shape WaitDelay exists for. It is
	// meant to outlive the call, so the test takes it down afterwards.
	command := fmt.Sprintf(`set -m; sleep 30 & echo $! > %s; echo started`, pidFile)
	t.Cleanup(func() { killPids(pidsInFile(pidFile)) })

	res := callBashSync(t, map[string]any{"command": command}, 10*time.Second)
	out := res.Flatten()
	if res.IsError || !strings.Contains(out, "started") {
		t.Fatalf("expected the command's own success, got %q (isError=%v)", out, res.IsError)
	}
	readPids(t, pidFile)
}

// TestBashSyncExitOutcomesUnchanged checks that the ordinary paths through the
// new setup read exactly as before: output is still combined, a non-zero exit
// is still an error naming the code, and success is still plain text.
func TestBashSyncExitOutcomesUnchanged(t *testing.T) {
	cases := []struct {
		name    string
		command string
		want    string
		isError bool
	}{
		// The error path appends "\n\n[exit code N]" to the command's own output
		// as written, so "partial\n" gains one more newline than the shell wrote.
		{"success", `printf 'out\n'; printf 'err\n' >&2`, "out\nerr\n", false},
		{"nonzero exit", `printf 'partial\n'; exit 3`, "partial\n\n\n[exit code 3]", true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			res := callBashSync(t, map[string]any{"command": tc.command}, 10*time.Second)
			if got := res.Flatten(); got != tc.want || res.IsError != tc.isError {
				t.Fatalf("got %q (isError=%v), want %q (isError=%v)", got, res.IsError, tc.want, tc.isError)
			}
		})
	}
}
