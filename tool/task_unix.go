//go:build !windows

package tool

import (
	"os"
	"os/exec"
	"syscall"
)

// setDetached puts the child in its own process group so it survives the
// per-turn context and can be killed as a whole tree.
func setDetached(cmd *exec.Cmd) {
	if cmd.SysProcAttr == nil {
		cmd.SysProcAttr = &syscall.SysProcAttr{}
	}
	cmd.SysProcAttr.Setpgid = true
}

// treeKill terminates the process group, falling back to the lone process.
func treeKill(p *os.Process) {
	if err := syscall.Kill(-p.Pid, syscall.SIGKILL); err != nil {
		_ = p.Kill()
	}
}

// cancelGroup is the exec.Cmd.Cancel for a command started with setDetached.
// exec's default Cancel signals the direct child alone, so on a context
// timeout everything the child had forked would be orphaned; with the child
// leading its own group the signal goes to the group and the whole tree dies
// with it. os.ErrProcessDone tells exec the group was already gone instead of
// injecting an error for a process that had exited on its own.
func cancelGroup(cmd *exec.Cmd) error {
	if cmd.Process == nil {
		return os.ErrProcessDone
	}
	err := syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL)
	if err == syscall.ESRCH {
		return os.ErrProcessDone
	}
	return err
}
