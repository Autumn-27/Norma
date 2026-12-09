package tool

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os/exec"
	"regexp"
	"strings"
	"time"

	"github.com/Autumn-27/norma/permission"
)

// catastrophicBash matches a small set of irreversibly destructive commands
// that are hard-denied regardless of mode (NFR-10). This is a safety floor, not
// a full sandbox — hosts should still gate Bash via CanUseTool.
var catastrophicBash = []*regexp.Regexp{
	regexp.MustCompile(`\brm\s+(-[a-zA-Z]*\s+)*-[a-zA-Z]*[rf][a-zA-Z]*\s+(-[a-zA-Z]+\s+)*/(\s|$)`), // rm -rf /
	regexp.MustCompile(`:\s*\(\s*\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;`),                               // fork bomb
	regexp.MustCompile(`\bmkfs\.\w+\s+/dev/`),                                                      // format a device
	regexp.MustCompile(`\bdd\b[^\n]*\bof=/dev/(sd|nvme|hd)`),                                       // overwrite a disk
}

// disallowedAutoBackground lists commands that must never be silently moved to
// the background on timeout.
var disallowedAutoBackground = []string{"sleep"}

// bashWaitDelay bounds how long a synchronous Bash Run keeps waiting on the
// command's stdout/stderr once the shell is gone. A descendant that left the
// process group (setsid) can hold the pipe open indefinitely, and without a
// bound Run would block on it forever; this leaves time to drain what a tree
// still being torn down has to say. A var so tests can shorten it.
var bashWaitDelay = 5 * time.Second

// interpreterCommands are invocations that run a *script* rather than a standalone
// program. A timed-out interpreter is killed, never moved to the background: a
// script that hits the timeout is finished or wedged — it never "produces results
// later" the way a long scan or download does. Meanwhile a self-recursive script
// is the most common fork-bomb shape: in production a `cd dir && python3 x.py`
// moved to the background kept spawning until 479 interpreters exhausted the
// container's cgroup and the parent service was OOM-killed 16 times.
var interpreterCommands = map[string]bool{
	"python": true, "python2": true, "python3": true,
	"python3.9": true, "python3.10": true, "python3.11": true, "python3.12": true, "python3.13": true,
	"bash": true, "sh": true, "zsh": true, "dash": true, "ksh": true,
	"node": true, "perl": true, "ruby": true, "php": true, "lua": true, "Rscript": true,
}

// NewBash builds the Bash tool: run a shell command with a timeout, optionally in
// the background.
func NewBash() CoreTool {
	props := map[string]any{
		"command":    map[string]any{"type": "string", "description": "The shell command to execute."},
		"timeout_ms": map[string]any{"type": "integer", "description": "Timeout in ms (default 120000, max 600000)."},
	}
	desc := "Executes a shell command in the working directory and returns combined stdout and stderr. Use for running tests, builds, package managers, and git. Prefer the dedicated file tools for file work."
	// Only advertise the cap where it is actually enforced: the guard needs
	// /proc (linux) and the task manager (runBashSync has no watchdog), and the
	// cap can be switched off outright. Promising a bound that never fires is
	// worse than saying nothing.
	if limit := memCapBytes(); memGuardSupported && limit > 0 && !BackgroundTasksDisabled() {
		desc += fmt.Sprintf(" A per-command memory cap (%s) kills a command whose process group exceeds it; the error names the cap.", humanBytes(limit))
	}
	prompt := "The command runs through the shell, so you are not limited to one command: chain steps with && or ;, use pipes, and pass multi-line scripts or heredocs. For anything beyond a simple one-liner — loops, parsing, string/JSON handling, HTTP logic, computation — prefer writing a short script (Python, Node, shell, etc.) and executing it (e.g. via a heredoc or by writing a file then running it) rather than forcing everything into a single command. A timeout (default 120s, max 600s) applies. Avoid commands needing interactive input."
	if !BackgroundTasksDisabled() {
		props["run_in_background"] = map[string]any{
			"type":        "boolean",
			"description": "Run in the background and return immediately; read its output later with TaskOutput or Read, and you are notified when it completes. A foreground command that exceeds its timeout is also moved to the background automatically.",
		}
		desc += " Set run_in_background to return immediately and read the output later."
	}
	return Build(Spec{
		Name:        "Bash",
		Description: desc,
		Prompt:      prompt,
		Schema: map[string]any{
			"type":       "object",
			"properties": props,
			"required":   []any{"command"},
		},
		Permissions: bashPermissions,
		Run:         runBash,
	})
}

func bashPermissions(_ context.Context, input json.RawMessage, _ permission.Context) permission.Decision {
	var in struct {
		Command string `json:"command"`
	}
	_ = json.Unmarshal(input, &in)
	for _, re := range catastrophicBash {
		if re.MatchString(in.Command) {
			return permission.Denied("denied: command appears irreversibly destructive and is blocked by the safety floor")
		}
	}
	return permission.AskUser("run shell command: " + in.Command)
}

func runBash(ctx context.Context, input json.RawMessage, tc *ToolContext) (Result, error) {
	var in struct {
		Command         string `json:"command"`
		TimeoutMS       int    `json:"timeout_ms"`
		RunInBackground bool   `json:"run_in_background"`
	}
	if err := json.Unmarshal(input, &in); err != nil {
		return Result{}, err
	}
	if strings.TrimSpace(in.Command) == "" {
		return Errorf("Error: command is required"), nil
	}
	timeout := 120 * time.Second
	if in.TimeoutMS > 0 {
		timeout = time.Duration(in.TimeoutMS) * time.Millisecond
		if timeout > 600*time.Second {
			timeout = 600 * time.Second
		}
	}

	// Background-capable path: requires a task manager on the context.
	if tc != nil && tc.Tasks != nil && !BackgroundTasksDisabled() {
		return runBashManaged(ctx, tc, in.Command, timeout, in.RunInBackground)
	}
	// Fallback: synchronous execution (unchanged legacy behavior).
	return runBashSync(ctx, tc, in.Command, timeout)
}

// runBashManaged runs the command through the task manager, supporting explicit
// background launch and timeout auto-backgrounding.
func runBashManaged(ctx context.Context, tc *ToolContext, command string, timeout time.Duration, explicitBG bool) (Result, error) {
	spec := SpawnSpec{Command: command, Kind: KindBash, WorkingDir: tc.WorkingDir, Description: short(command), Env: tc.Env}

	if explicitBG {
		t, err := tc.Tasks.Spawn(spec)
		if err != nil {
			return Errorf("Error: failed to start background command: " + err.Error()), nil
		}
		tc.Tasks.Background(t.ID)
		return Text(fmt.Sprintf(
			"Running in background as %s. Output file: %s\nUse TaskOutput{task_id:%q} or Read to read its output; you are notified when it completes.",
			t.ID, t.OutputPath, t.ID)), nil
	}

	t, finished, output, err := tc.Tasks.RunForeground(ctx, spec, timeout)
	if err != nil {
		if t != nil {
			tc.Tasks.Forget(t.ID)
		}
		return Errorf("Error: " + err.Error()), nil
	}
	if finished {
		info, _ := tc.Tasks.Get(t.ID)
		tc.Tasks.Forget(t.ID)
		if info.Status == TaskFailed {
			if strings.TrimSpace(output) == "" {
				output = "(no output)"
			}
			// A watchdog kill carries no exit code of its own; the bare code
			// would read as a cryptic failure, so name the cap that fired and
			// what to change about the command.
			switch info.Reason {
			case terminateMemory:
				return Errorf(Capture(tc, output) + fmt.Sprintf(
					"\n\n[terminated: the command's process group exceeded the %s per-command memory cap and was killed — stream or page the data instead of accumulating it in memory]",
					humanBytes(memCapBytes()))), nil
			case terminateOversize:
				return Errorf(Capture(tc, output) + fmt.Sprintf(
					"\n\n[terminated: output exceeded the %s per-task output cap]",
					humanBytes(maxTaskOutputBytes))), nil
			}
			return Errorf(fmt.Sprintf("%s\n\n[exit code %d]", Capture(tc, output), info.ExitCode)), nil
		}
		if strings.TrimSpace(output) == "" {
			output = "(command produced no output)"
		}
		return Text(Capture(tc, output)), nil
	}

	// Timed out while still running.
	if autoBackgroundAllowed(command) {
		tc.Tasks.Background(t.ID)
		return Text(fmt.Sprintf(
			"Command still running after %s; moved to background as %s. Output file: %s\nUse TaskOutput{task_id:%q} to read its output; you are notified when it completes.",
			timeout, t.ID, t.OutputPath, t.ID)), nil
	}
	out, _ := tc.Tasks.Output(t.ID, 0)
	tc.Tasks.Kill(t.ID)
	tc.Tasks.Forget(t.ID)
	return Errorf(Capture(tc, out) + fmt.Sprintf("\n\n[command timed out after %s]", timeout)), nil
}

// runBashSync is the original blocking implementation, used when no task manager
// is available (background execution disabled).
func runBashSync(ctx context.Context, tc *ToolContext, command string, timeout time.Duration) (Result, error) {
	cctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	shell, flags := shellCmd()
	cmd := exec.CommandContext(cctx, shell, append(flags, command)...)
	// The shell leads its own process group and Cancel kills that whole group.
	// exec's default Cancel signals the shell alone, so on timeout every process
	// the command had forked was orphaned and kept running — and because they
	// inherit the stdout/stderr pipe below, they kept Run blocked on its copy
	// goroutines long after the shell itself was dead. WaitDelay bounds that
	// wait for whatever escapes the group (a descendant that calls setsid).
	setDetached(cmd)
	cmd.Cancel = func() error { return cancelGroup(cmd) }
	cmd.WaitDelay = bashWaitDelay
	if tc != nil {
		cmd.Dir = tc.WorkingDir
		cmd.Env = withEnv(tc.Env)
	} else {
		cmd.Env = withEnv(nil)
	}
	var buf bytes.Buffer
	cmd.Stdout = &buf
	cmd.Stderr = &buf
	err := cmd.Run()

	out := Capture(tc, buf.String())
	if cctx.Err() == context.DeadlineExceeded {
		return Errorf(out + fmt.Sprintf("\n\n[command timed out after %s]", timeout)), nil
	}
	// ErrWaitDelay with a zero exit means the shell finished normally and only
	// a descendant that had left the process group was still holding the pipe
	// when WaitDelay closed it: the command succeeded, its output is just cut
	// at that point. Report the success rather than a failure to run.
	if err != nil && errors.Is(err, exec.ErrWaitDelay) && cmd.ProcessState != nil && cmd.ProcessState.Success() {
		err = nil
	}
	if err != nil {
		var ee *exec.ExitError
		if errors.As(err, &ee) {
			if out == "" {
				out = "(no output)"
			}
			return Errorf(fmt.Sprintf("%s\n\n[exit code %d]", out, ee.ExitCode())), nil
		}
		return Errorf(fmt.Sprintf("%s\n\n[failed to run: %v]", out, err)), nil
	}
	if strings.TrimSpace(out) == "" {
		out = "(command produced no output)"
	}
	return Text(out), nil
}

// autoBackgroundAllowed reports whether a timed-out command may be moved to the
// background instead of being killed.
func autoBackgroundAllowed(command string) bool {
	fields := strings.Fields(command)
	if len(fields) == 0 {
		return false
	}
	base := fields[0]
	if i := strings.LastIndexAny(base, "/\\"); i >= 0 {
		base = base[i+1:]
	}
	for _, d := range disallowedAutoBackground {
		if base == d {
			return false
		}
	}
	// Interpreter rule: look at the first token of every &&/||/;/|-separated
	// segment, because `cd dir && python3 x.py` is the dominant shape and its
	// first token is `cd`. Splitting ignores quoting, but only ever makes the
	// decision more conservative (towards killing). The original `sleep` rule
	// above stays first-token-only on purpose: a `sleep` inside a loop body
	// (`while true; do echo tick; sleep 0.1; done`) is a legitimate long poll.
	for _, seg := range strings.FieldsFunc(command, func(r rune) bool {
		return r == '&' || r == '|' || r == ';' || r == '\n'
	}) {
		f := strings.Fields(seg)
		// Skip leading VAR=value assignments so `FOO=1 python3 x.py` is caught.
		for len(f) > 0 && strings.Contains(f[0], "=") && !strings.HasPrefix(f[0], "=") {
			f = f[1:]
		}
		if len(f) == 0 {
			continue
		}
		b := f[0]
		if i := strings.LastIndexAny(b, "/\\"); i >= 0 {
			b = b[i+1:]
		}
		if interpreterCommands[b] {
			return false
		}
	}
	return true
}
