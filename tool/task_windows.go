//go:build windows

package tool

import (
	"os"
	"os/exec"
	"strconv"
	"syscall"
)

// createNewProcessGroup isolates the child from our console so it survives the
// per-turn context.
const createNewProcessGroup = 0x00000200 // CREATE_NEW_PROCESS_GROUP

func setDetached(cmd *exec.Cmd) {
	if cmd.SysProcAttr == nil {
		cmd.SysProcAttr = &syscall.SysProcAttr{}
	}
	cmd.SysProcAttr.CreationFlags |= createNewProcessGroup
}

// treeKill terminates the process and its descendants via taskkill.
func treeKill(p *os.Process) {
	_ = exec.Command("taskkill", "/T", "/F", "/PID", strconv.Itoa(p.Pid)).Run()
}

// cancelGroup is the exec.Cmd.Cancel for a command started with setDetached.
// exec's default Cancel terminates the direct child alone; taskkill /T takes
// the subtree with it. A taskkill failure is not reported as a cancel error —
// the common one is "process not found" for a child that already exited.
func cancelGroup(cmd *exec.Cmd) error {
	if cmd.Process == nil {
		return os.ErrProcessDone
	}
	treeKill(cmd.Process)
	return nil
}
