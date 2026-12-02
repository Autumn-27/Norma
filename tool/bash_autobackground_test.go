package tool

import "testing"

// TestAutoBackgroundAllowedInterpreters pins the rule that a timed-out interpreter
// is killed rather than moved to the background.
//
// Production incident (artex, 2026-12-01): worker ran
//
//	cd /app/data/tasks/337/i14292 && python3 v14292.py 843
//
// whose script recursed without a terminator. On timeout norma moved it to the
// background by design; it kept forking — 479 interpreters × 17 MB exhausted the
// 4 GB cgroup and the parent service was OOM-killed 16 times.
func TestAutoBackgroundAllowedInterpreters(t *testing.T) {
	cases := []struct {
		cmd  string
		want bool // true = may be backgrounded
		why  string
	}{
		{"nmap -sT -Pn 10.0.0.0/24", true, "standalone scanner: long, may finish later"},
		{"curl -s -o dump.bin https://x/big", true, "download: may finish later"},
		{"while true; do echo tick; sleep 0.1; done", true, "loop with sleep inside is a legit long poll (sleep rule is first-token-only)"},
		{"sleep 5", false, "bare sleep: never backgrounded (pre-existing rule)"},
		{"python3 x.py", false, "interpreter: killed on timeout"},
		{"/usr/bin/python3 x.py", false, "interpreter by path: basename counts"},
		{"cd dir && python3 x.py", false, "the production shape: first token is cd"},
		{"cd dir && python3 x.py; echo RC=$?", false, "trailing segment does not rescue it"},
		{"FOO=1 python3 -m http.server", false, "env prefix then interpreter"},
		{"cat x | bash", false, "interpreter as pipe target"},
		{"echo hi && ls", true, "no interpreter anywhere"},
		{"./run.sh --flag", true, "script via shebang is not an interpreter invocation (heuristic boundary, documented)"},
		{"", false, "empty: nothing to background"},
	}
	for _, c := range cases {
		if got := autoBackgroundAllowed(c.cmd); got != c.want {
			t.Errorf("autoBackgroundAllowed(%q) = %v, want %v — %s", c.cmd, got, c.want, c.why)
		}
	}
}
